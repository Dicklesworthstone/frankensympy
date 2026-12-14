//! Independent bounded real root-box verification by interval automatic
//! differentiation and the Krawczyk fixed-point test.
//!
//! The checker uses the original typed expressions, never a symbolic
//! differentiator, compiled program, candidate solver, or sampled derivative.
//! It checks C1 domain obligations on the entire closed box, strict interior
//! inclusion of the Krawczyk image, and an exact rational contraction bound.
//! These establish one unique nonsingular real root in that box.
//!
//! Reference: Burr, Lee and Leykin (2019), Theorem 3, Remark 4 and equation (5):
//! https://arxiv.org/html/1901.10384v2#S2.SS2
//!
//! This is a bounded native checker, not a compatibility/profile promotion.

use crate::{BallError, BigInt, BigRational, Constant, Expr, RealBall, Symbol};
use fsym_budget::{BudgetMeter, Dimension, MeterError, Unbounded};
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde::de::{Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::{fmt, marker::PhantomData};
use thiserror::Error;

pub mod artifact;
pub mod integral_artifact;
pub mod isolation_artifact;
pub mod scalar_bracket_artifact;

mod contraction;
pub use contraction::ContractionNorm;
use contraction::{certify_contraction, jacobian_defect};

mod floating_enclosure;
pub use floating_enclosure::{FloatingEnclosureError, FloatingResidualJacobianEnclosure};

mod quadrature;
pub use quadrature::*;

mod objective;
pub use objective::*;

mod stationary;
pub use stationary::*;

mod extremum;
pub use extremum::*;

mod box_optimization;
pub use box_optimization::*;

mod root_isolation;
pub use root_isolation::*;

mod scalar_bracket;
pub use scalar_bracket::*;

mod parametric_root;
pub use parametric_root::*;

mod parametric_cover;
pub use parametric_cover::*;

mod parametric_sensitivity;
pub use parametric_sensitivity::*;

mod continuous;
mod lambert;
mod lipschitz;
mod piecewise;
mod reciprocal_inverse;

// These precise internal refusals distinguish nonsmooth corners from other
// domain failures. Global value bounds may retry them in the separate
// Lipschitz lane; C1/C2 derivative and Krawczyk verifiers never do so.
const ABSOLUTE_VALUE_CORNER: &str = "absolute value argument is not strictly separated from zero";
const MIN_MAX_CORNER: &str = "Min/Max winner is not strictly separated on this box";

pub const MAX_ROOT_BOX_NODES: usize = 16_384;
pub const MAX_ROOT_BOX_DEPTH: usize = 32;
pub const MAX_ROOT_BOX_LIMBS: u64 = 1_024;
pub const MAX_ROOT_BOX_PRECISION: u32 = 128;
pub const MAX_ROOT_BOX_VARIABLES: usize = 16;
pub const MAX_ROOT_BOX_RESIDUALS: usize = 64;
pub const MAX_ROOT_BOX_JACOBIAN_ENTRIES: usize = 1024;
pub const MAX_ROOT_BOX_STEPS: u64 = 100_000_000;
pub const MAX_ROOT_BOX_ALLOCATION_BYTES: u64 = 256 * 1024 * 1024;

/// Untrusted square-system witness. The matrix is row-major and multiplies
/// the residual vector on the left. No numerical solver or matrix inverse is
/// trusted: acceptance recomputes the original source on the entire box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RootBoxWitness {
    pub domain: Vec<RealBall>,
    pub center: Vec<BigRational>,
    pub preconditioner: Vec<Vec<BigRational>>,
    pub precision_digits: u32,
}

/// Source-bound acceptance of a unique nonsingular real root in one closed
/// box. This makes no assertion about roots outside the box. It deliberately
/// has no public fields, unchecked constructor, or Deserialize implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootBoxReceipt {
    residuals: Vec<Expr>,
    variables: Vec<Symbol>,
    witness: RootBoxWitness,
    root_enclosure: Vec<RealBall>,
    contraction_norm: ContractionNorm,
    contraction_bound: BigRational,
}

impl RootBoxReceipt {
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }
    pub fn witness(&self) -> &RootBoxWitness {
        &self.witness
    }
    pub fn root_enclosure(&self) -> &[RealBall] {
        &self.root_enclosure
    }
    pub fn contraction_norm(&self) -> ContractionNorm {
        self.contraction_norm
    }
    /// Exact Lipschitz upper bound in the reported contraction norm.
    pub fn contraction_bound(&self) -> &BigRational {
        &self.contraction_bound
    }
}

/// Independently checked residual and Jacobian enclosures on a closed real
/// coordinate box. Rectangular systems and point coordinates are admitted.
/// This object asserts whole-box C1 bounds, not existence of a root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualJacobianEnclosure {
    residuals: Vec<Expr>,
    variables: Vec<Symbol>,
    domain: Vec<RealBall>,
    precision_digits: u32,
    residual_values: Vec<RealBall>,
    jacobian: Vec<Vec<RealBall>>,
}

impl ResidualJacobianEnclosure {
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }
    pub fn domain(&self) -> &[RealBall] {
        &self.domain
    }
    pub fn precision_digits(&self) -> u32 {
        self.precision_digits
    }
    pub fn residual_values(&self) -> &[RealBall] {
        &self.residual_values
    }
    pub fn jacobian(&self) -> &[Vec<RealBall>] {
        &self.jacobian
    }
}

// Decode each sequence before reserving or decoding an excess element. A
// hostile size_hint is not an allocation instruction. The scalar wrappers
// impose this check on limbs before constructing BigInts or taking a gcd.
struct Bounded<T, const N: usize>(Vec<T>);
struct RejectExtra;
impl<'de> Deserialize<'de> for RejectExtra {
    fn deserialize<D: Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(D::Error::custom(
            "root-box sequence length exceeds its bound",
        ))
    }
}
impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for Bounded<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoundedVisitor<T, const N: usize>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for BoundedVisitor<T, N> {
            type Value = Bounded<T, N>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a sequence with at most {N} entries")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if seq.size_hint().is_some_and(|size| size > N) {
                    return Err(A::Error::custom(
                        "root-box sequence length exceeds its bound",
                    ));
                }
                let mut values = Vec::new();
                while values.len() < N {
                    let Some(value) = seq.next_element()? else {
                        return Ok(Bounded(values));
                    };
                    values
                        .try_reserve(1)
                        .map_err(|_| A::Error::custom("root-box decoding allocation"))?;
                    values.push(value);
                }
                let _ = seq.next_element::<RejectExtra>()?;
                Ok(Bounded(values))
            }
        }
        deserializer.deserialize_seq(BoundedVisitor::<T, N>(PhantomData))
    }
}

struct BoundedInteger(BigInt);
impl<'de> Deserialize<'de> for BoundedInteger {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct IntegerVisitor;
        impl<'de> Visitor<'de> for IntegerVisitor {
            type Value = BoundedInteger;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a canonical bounded sign/u32-magnitude integer")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let sign: i8 = seq
                    .next_element()?
                    .ok_or_else(|| A::Error::custom("missing integer sign"))?;
                if !(-1..=1).contains(&sign) {
                    return Err(A::Error::custom("invalid integer sign"));
                }
                let digits = if sign == 0 {
                    seq.next_element::<Bounded<u32, 0>>()?.map(|x| x.0)
                } else {
                    seq.next_element::<Bounded<u32, { MAX_ROOT_BOX_LIMBS as usize * 2 }>>()?
                        .map(|x| x.0)
                }
                .ok_or_else(|| A::Error::custom("missing integer magnitude"))?;
                if digits.last() == Some(&0) || (sign != 0 && digits.is_empty()) {
                    return Err(A::Error::custom("noncanonical integer magnitude"));
                }
                let _ = seq.next_element::<RejectExtra>()?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(digits.len() * 4)
                    .map_err(|_| A::Error::custom("root-box decoding allocation"))?;
                for digit in digits {
                    bytes.extend_from_slice(&digit.to_le_bytes());
                }
                let value = BigInt::from_bytes_le(&bytes);
                Ok(BoundedInteger(if sign < 0 { -value } else { value }))
            }
        }
        deserializer.deserialize_tuple(2, IntegerVisitor)
    }
}

struct BoundedRational(BigRational);
impl<'de> Deserialize<'de> for BoundedRational {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (BoundedInteger(n), BoundedInteger(d)) = Deserialize::deserialize(deserializer)?;
        if !d.is_positive() || !n.gcd(&d).is_one() {
            return Err(D::Error::custom(
                "root-box rational must have positive coprime denominator",
            ));
        }
        Ok(Self(BigRational::new(n, d)))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundedBall {
    midpoint: BoundedRational,
    radius: BoundedRational,
}
impl BoundedBall {
    fn into_ball<E: serde::de::Error>(self) -> Result<RealBall, E> {
        RealBall::new(self.midpoint.0, self.radius.0).map_err(E::custom)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WitnessWire {
    domain: Bounded<BoundedBall, MAX_ROOT_BOX_VARIABLES>,
    center: Bounded<BoundedRational, MAX_ROOT_BOX_VARIABLES>,
    preconditioner:
        Bounded<Bounded<BoundedRational, MAX_ROOT_BOX_VARIABLES>, MAX_ROOT_BOX_VARIABLES>,
    precision_digits: u32,
}
impl<'de> Deserialize<'de> for RootBoxWitness {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = WitnessWire::deserialize(deserializer)?;
        Ok(Self {
            domain: wire
                .domain
                .0
                .into_iter()
                .map(BoundedBall::into_ball)
                .collect::<Result<_, D::Error>>()?,
            center: wire.center.0.into_iter().map(|x| x.0).collect(),
            preconditioner: wire
                .preconditioner
                .0
                .into_iter()
                .map(|row| row.0.into_iter().map(|x| x.0).collect())
                .collect(),
            precision_digits: wire.precision_digits,
        })
    }
}

/// Untrusted proposed box, center and rational preconditioner. Deserialization
/// does not confer verified status; the independent checker must be called.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RootBoxWitness2 {
    pub domain: [RealBall; 2],
    pub center: [BigRational; 2],
    pub preconditioner: [[BigRational; 2]; 2],
    pub precision_digits: u32,
}

impl<'de> Deserialize<'de> for RootBoxWitness2 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let witness = RootBoxWitness::deserialize(deserializer)?;
        let dimension_error = || D::Error::custom("legacy root box requires dimension two");
        let preconditioner: Vec<[BigRational; 2]> = witness
            .preconditioner
            .into_iter()
            .map(|row| row.try_into().map_err(|_| dimension_error()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            domain: witness.domain.try_into().map_err(|_| dimension_error())?,
            center: witness.center.try_into().map_err(|_| dimension_error())?,
            preconditioner: preconditioner.try_into().map_err(|_| dimension_error())?,
            precision_digits: witness.precision_digits,
        })
    }
}

/// Immutable acceptance bound to the exact equations and variable identities.
/// The enclosure contains the unique nonsingular real root in witness.domain.
/// There is no unchecked decoder or public mutable field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootBoxReceipt2 {
    residuals: [Expr; 2],
    variables: [Symbol; 2],
    witness: RootBoxWitness2,
    root_enclosure: [RealBall; 2],
    contraction_norm: ContractionNorm,
    contraction_bound: BigRational,
}

impl RootBoxReceipt2 {
    pub fn residuals(&self) -> &[Expr; 2] {
        &self.residuals
    }
    pub fn variables(&self) -> &[Symbol; 2] {
        &self.variables
    }
    pub fn witness(&self) -> &RootBoxWitness2 {
        &self.witness
    }
    pub fn root_enclosure(&self) -> &[RealBall; 2] {
        &self.root_enclosure
    }
    pub fn contraction_norm(&self) -> ContractionNorm {
        self.contraction_norm
    }
    /// Exact Lipschitz upper bound in the reported contraction norm.
    pub fn contraction_bound(&self) -> &BigRational {
        &self.contraction_bound
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RootBoxError {
    #[error("root-box dimensions are inconsistent or exceed the supported bounds")]
    DimensionMismatch,
    #[error("root-box variables must be distinct")]
    DuplicateVariable,
    #[error("root-box coordinate {coordinate} must have strictly positive radius")]
    DegenerateBox { coordinate: usize },
    #[error("center coordinate {coordinate} is outside the proposed box")]
    CenterOutsideBox { coordinate: usize },
    #[error("root-box precision must be between 8 and 128 decimal digits")]
    InvalidPrecision,
    #[error("rational preconditioner is singular")]
    SingularPreconditioner,
    #[error("expression lies outside the root-box checker subset: {0}")]
    Unsupported(&'static str),
    #[error("the original expression is not certified C1 throughout the box: {0}")]
    Domain(&'static str),
    #[error("Krawczyk image is not strictly inside coordinate {coordinate}")]
    NoInteriorInclusion { coordinate: usize },
    #[error("the exact Jacobian contraction bound is not strictly below one")]
    NotContractive,
    #[error("root-box resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("root-box arithmetic refused: {0}")]
    Ball(#[from] BallError),
    #[error("root-box work stopped: {0}")]
    Meter(#[from] MeterError),
}

/// Convenience checker with explicit fixed resource caps and no caller meter.
pub fn certify_root_box_2x2(
    residuals: &[Expr; 2],
    variables: &[Symbol; 2],
    witness: &RootBoxWitness2,
) -> Result<RootBoxReceipt2, RootBoxError> {
    verify_root_box_2x2(residuals, variables, witness, &mut Unbounded)
}

/// Independently recompute all domain, enclosure and contraction obligations.
/// Cancellation is checked at every expression node and matrix work unit;
/// existing ball kernels also enforce their own fixed numeric envelopes.
pub fn verify_root_box_2x2(
    residuals: &[Expr; 2],
    variables: &[Symbol; 2],
    witness: &RootBoxWitness2,
    meter: &mut impl BudgetMeter,
) -> Result<RootBoxReceipt2, RootBoxError> {
    meter.checkpoint()?;
    for ball in &witness.domain {
        check_ball(ball)?;
    }
    for q in witness
        .center
        .iter()
        .chain(witness.preconditioner.iter().flatten())
    {
        check_rational(q)?;
    }
    meter.charge_batch(&[
        (Dimension::MemoryBytes, 1024 * 1024),
        (Dimension::AllocationCount, 8),
    ])?;
    let generic = RootBoxWitness {
        domain: witness.domain.to_vec(),
        center: witness.center.to_vec(),
        preconditioner: witness
            .preconditioner
            .iter()
            .map(|row| row.to_vec())
            .collect(),
        precision_digits: witness.precision_digits,
    };
    let receipt = verify_root_box_impl(residuals, variables, &generic, meter, true)?;
    let root_enclosure = receipt
        .root_enclosure
        .try_into()
        .map_err(|_| RootBoxError::DimensionMismatch)?;
    let result = RootBoxReceipt2 {
        residuals: residuals.clone(),
        variables: variables.clone(),
        witness: witness.clone(),
        root_enclosure,
        contraction_norm: receipt.contraction_norm,
        contraction_bound: receipt.contraction_bound,
    };
    meter.checkpoint()?;
    Ok(result)
}

/// Check a 1..16 dimensional square system with explicit intrinsic limits.
pub fn certify_root_box(
    residuals: &[Expr],
    variables: &[Symbol],
    witness: &RootBoxWitness,
) -> Result<RootBoxReceipt, RootBoxError> {
    verify_root_box(residuals, variables, witness, &mut Unbounded)
}

/// Independently check the original source, whole-box C1 domain, strict
/// Krawczyk inclusion and contraction. Rational preconditioner entries are
/// untrusted. The norm bound itself proves the square C and every J(x)
/// nonsingular, since ||I-CJ(x)||<1 implies invertibility by the Neumann series.
pub fn verify_root_box(
    residuals: &[Expr],
    variables: &[Symbol],
    witness: &RootBoxWitness,
    meter: &mut impl BudgetMeter,
) -> Result<RootBoxReceipt, RootBoxError> {
    verify_root_box_impl(residuals, variables, witness, meter, false)
}

fn validate_inputs(
    residuals: &[Expr],
    variables: &[Symbol],
    domain: &[RealBall],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(), RootBoxError> {
    let n = variables.len();
    if !(1..=MAX_ROOT_BOX_VARIABLES).contains(&n)
        || !(1..=MAX_ROOT_BOX_RESIDUALS).contains(&residuals.len())
        || residuals.len() * n > MAX_ROOT_BOX_JACOBIAN_ENTRIES
        || domain.len() != n
    {
        return Err(RootBoxError::DimensionMismatch);
    }
    if !(8..=MAX_ROOT_BOX_PRECISION).contains(&work.precision) {
        return Err(RootBoxError::InvalidPrecision);
    }
    for (i, variable) in variables.iter().enumerate() {
        if variable.name.len() > 4096 {
            return Err(RootBoxError::ResourceLimit("symbol length"));
        }
        if variables[..i].contains(variable) {
            return Err(RootBoxError::DuplicateVariable);
        }
    }
    for ball in domain {
        check_ball(ball)?;
    }
    preflight_expressions(residuals, work)?;
    work.charge(
        1,
        (n * n * 256) as u64 + binding_bytes(variables, domain),
        8,
    )?;
    Ok(())
}

/// Reusable complete-box enclosures for rectangular residual/Jacobian systems.
pub fn enclose_residual_jacobian(
    residuals: &[Expr],
    variables: &[Symbol],
    domain: &[RealBall],
    precision_digits: u32,
) -> Result<ResidualJacobianEnclosure, RootBoxError> {
    metered_enclose_residual_jacobian(
        residuals,
        variables,
        domain,
        precision_digits,
        &mut Unbounded,
    )
}

pub fn metered_enclose_residual_jacobian(
    residuals: &[Expr],
    variables: &[Symbol],
    domain: &[RealBall],
    precision_digits: u32,
    meter: &mut impl BudgetMeter,
) -> Result<ResidualJacobianEnclosure, RootBoxError> {
    let mut work = Work::new(meter, precision_digits)?;
    validate_inputs(residuals, variables, domain, &mut work)?;
    let mut residual_values = Vec::with_capacity(residuals.len());
    let mut jacobian = Vec::with_capacity(residuals.len());
    for residual in residuals {
        let jet = work.eval(residual, variables, domain, 0)?;
        residual_values.push(jet.value);
        jacobian.push(jet.gradient);
    }
    work.charge(1, work.source_bytes + binding_bytes(variables, domain), 4)?;
    let result = ResidualJacobianEnclosure {
        residuals: residuals.to_vec(),
        variables: variables.to_vec(),
        domain: domain.to_vec(),
        precision_digits,
        residual_values,
        jacobian,
    };
    work.step()?;
    Ok(result)
}

fn verify_root_box_impl(
    residuals: &[Expr],
    variables: &[Symbol],
    witness: &RootBoxWitness,
    meter: &mut impl BudgetMeter,
    legacy_determinant: bool,
) -> Result<RootBoxReceipt, RootBoxError> {
    let mut work = Work::new(meter, witness.precision_digits)?;
    validate_inputs(residuals, variables, &witness.domain, &mut work)?;
    verify_root_box_preflighted(
        residuals,
        variables,
        witness,
        &mut work,
        legacy_determinant,
        false,
    )
}

/// The source forest has already passed `validate_inputs`. Reusing this
/// checker in one bounded phase avoids restarting scratch reservations,
/// source accounting and arithmetic budgets for every local proposal.
/// Standalone checking retains its existing traversal accounting; reusable
/// phases restart only the node counter for each complete source traversal.
fn verify_root_box_preflighted(
    residuals: &[Expr],
    variables: &[Symbol],
    witness: &RootBoxWitness,
    work: &mut Work<'_, impl BudgetMeter>,
    legacy_determinant: bool,
    reset_traversals: bool,
) -> Result<RootBoxReceipt, RootBoxError> {
    let n = variables.len();
    if residuals.len() != n
        || witness.domain.len() != n
        || witness.center.len() != n
        || witness.preconditioner.len() != n
        || witness.preconditioner.iter().any(|row| row.len() != n)
    {
        return Err(RootBoxError::DimensionMismatch);
    }
    if witness.precision_digits != work.precision {
        return Err(RootBoxError::InvalidPrecision);
    }
    for q in witness
        .center
        .iter()
        .chain(witness.preconditioner.iter().flatten())
    {
        check_rational(q)?;
    }
    for (i, (ball, center)) in witness.domain.iter().zip(&witness.center).enumerate() {
        work.arithmetic(&[ball], &[center])?;
        if ball.radius().is_zero() {
            return Err(RootBoxError::DegenerateBox { coordinate: i });
        }
        if !ball.contains(center) {
            return Err(RootBoxError::CenterOutsideBox { coordinate: i });
        }
    }
    if legacy_determinant {
        let c = &witness.preconditioner;
        work.arithmetic(&[], &[&c[0][0], &c[0][1], &c[1][0], &c[1][1]])?;
        if &c[0][0] * &c[1][1] - &c[0][1] * &c[1][0] == BigRational::zero() {
            return Err(RootBoxError::SingularPreconditioner);
        }
    }
    let mut jets = Vec::with_capacity(n);
    if reset_traversals {
        work.nodes = 0;
    }
    for residual in residuals {
        jets.push(work.eval(residual, variables, &witness.domain, 0)?);
    }
    work.charge(1, (n * n * 512) as u64, (n * n + 4) as u64)?;
    let point: Vec<_> = witness
        .center
        .iter()
        .cloned()
        .map(RealBall::exact)
        .collect();
    let mut values = Vec::with_capacity(n);
    if reset_traversals {
        work.nodes = 0;
    }
    for residual in residuals {
        values.push(work.eval(residual, variables, &point, 0)?.value);
    }
    let defect = jacobian_defect(&jets, &witness.preconditioner, work)?;
    let (contraction_norm, norm) = certify_contraction(&defect, &witness.domain, work)?;
    let mut delta = Vec::with_capacity(n);
    for (ball, center) in witness.domain.iter().zip(&point) {
        delta.push(work.sub(ball, center)?);
    }
    let mut image = point;
    for (i, coordinate) in image.iter_mut().enumerate() {
        for j in 0..n {
            let term = work.scale(&values[j], &witness.preconditioner[i][j])?;
            *coordinate = work.sub(coordinate, &term)?;
            let term = work.mul(&defect[i][j], &delta[j])?;
            *coordinate = work.add(coordinate, &term)?;
        }
        work.arithmetic(&[coordinate, &witness.domain[i]], &[])?;
        if coordinate.lower() <= witness.domain[i].lower()
            || coordinate.upper() >= witness.domain[i].upper()
        {
            return Err(RootBoxError::NoInteriorInclusion { coordinate: i });
        }
    }
    let witness_bytes = witness
        .center
        .iter()
        .chain(witness.preconditioner.iter().flatten())
        .map(|q| 128 + 16 * rational_limbs(q))
        .sum::<u64>();
    work.charge(
        1,
        work.source_bytes + witness_bytes + binding_bytes(variables, &witness.domain),
        (n + 6) as u64,
    )?;
    let result = RootBoxReceipt {
        residuals: residuals.to_vec(),
        variables: variables.to_vec(),
        witness: witness.clone(),
        root_enclosure: image,
        contraction_norm,
        contraction_bound: norm,
    };
    work.step()?;
    Ok(result)
}

#[derive(Clone)]
struct Jet {
    value: RealBall,
    gradient: Vec<RealBall>,
}

impl Jet {
    fn constant(value: RealBall, dimension: usize) -> Self {
        Self {
            value,
            gradient: vec![RealBall::from_i64(0); dimension],
        }
    }
    fn checked(self) -> Result<Self, RootBoxError> {
        check_ball(&self.value)?;
        for derivative in &self.gradient {
            check_ball(derivative)?;
        }
        Ok(self)
    }
}

// Quadrature alone opts in. The cache belongs to one live work envelope and
// never enters a portable receipt or a resumable root/optimization checkpoint.
const MAX_EXP_ENDPOINT_CACHE: usize = 512;

struct ExpEndpoint {
    argument: BigRational,
    precision: u32,
    value: RealBall,
}

struct Work<'a, M> {
    meter: &'a mut M,
    nodes: usize,
    precision: u32,
    steps: u64,
    allocation_bytes: u64,
    source_bytes: u64,
    exp_endpoints: Option<Vec<ExpEndpoint>>,
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M, precision: u32) -> Result<Self, RootBoxError> {
        let mut work = Self {
            meter,
            nodes: 0,
            precision,
            steps: 0,
            allocation_bytes: 0,
            source_bytes: 0,
            exp_endpoints: None,
        };
        // This is a conservative reservation for the bounded elementary ball
        // kernels. Their fixed internal envelopes remain in force; no claim
        // of a universal cancellation latency inside one bigint call is made.
        work.charge(1, 64 * 1024 * 1024, 1)?;
        Ok(work)
    }
    fn charge(&mut self, steps: u64, bytes: u64, allocations: u64) -> Result<(), RootBoxError> {
        self.meter.checkpoint()?;
        let total_steps = self
            .steps
            .checked_add(steps)
            .filter(|n| *n <= MAX_ROOT_BOX_STEPS)
            .ok_or(RootBoxError::ResourceLimit("cumulative arithmetic work"))?;
        let total_bytes = self
            .allocation_bytes
            .checked_add(bytes)
            .filter(|n| *n <= MAX_ROOT_BOX_ALLOCATION_BYTES)
            .ok_or(RootBoxError::ResourceLimit("cumulative allocation"))?;
        let requested = [
            (Dimension::ComputeSteps, steps),
            (Dimension::MemoryBytes, bytes),
            (Dimension::AllocationCount, allocations),
        ];
        // Budget rejects zero-amount ledger entries. Keep a single atomic
        // batch for the dimensions actually consumed, without allocating a
        // temporary vector or weakening cumulative accounting/checkpoints.
        let mut charges = [(Dimension::ComputeSteps, 0); 3];
        let mut count = 0;
        for (dimension, amount) in requested {
            if amount != 0 {
                charges[count] = (dimension, amount);
                count += 1;
            }
        }
        if count != 0 {
            self.meter.charge_batch(&charges[..count])?;
        }
        self.steps = total_steps;
        self.allocation_bytes = total_bytes;
        Ok(())
    }
    fn step(&mut self) -> Result<(), RootBoxError> {
        self.charge(1, 0, 0)
    }
    fn arithmetic(
        &mut self,
        balls: &[&RealBall],
        rationals: &[&BigRational],
    ) -> Result<(), RootBoxError> {
        let mut limbs = 1;
        for q in rationals.iter().copied().chain(
            balls
                .iter()
                .flat_map(|ball| [ball.midpoint(), ball.radius()]),
        ) {
            check_rational(q)?;
            limbs = limbs.max(rational_limbs(q));
        }
        // Limb-weighted conservative bounds cover rational products, sums and
        // reductions, rather than charging a constant for arbitrary widths.
        self.charge(64 * (limbs + 1).pow(2), 128 * (limbs + 1), 16)
    }
    fn elementary(&mut self, ball: &RealBall) -> Result<(), RootBoxError> {
        check_ball(ball)?;
        let width = rational_limbs(ball.midpoint()).max(rational_limbs(ball.radius()))
            + u64::from(self.precision)
            + 1;
        self.charge(64 * width.pow(2), 4096 * width, 64)
    }
    fn add(&mut self, a: &RealBall, b: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        checked(a.add(b))
    }
    fn sub(&mut self, a: &RealBall, b: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        checked(a.sub(b))
    }
    fn mul(&mut self, a: &RealBall, b: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        checked(a.mul(b))
    }
    fn div(&mut self, a: &RealBall, b: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        checked(a.div(b)?)
    }
    fn inv(&mut self, a: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a], &[])?;
        checked(a.inv()?)
    }
    /// Pointwise min/max is monotone in both arguments. Endpoint-wise
    /// selection therefore encloses every value, including branch ties,
    /// without granting any derivative or smoothness property.
    fn minmax_range(
        &mut self,
        a: &RealBall,
        b: &RealBall,
        minimum: bool,
    ) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        let (lower, upper) = if minimum {
            (a.lower().min(b.lower()), a.upper().min(b.upper()))
        } else {
            (a.lower().max(b.lower()), a.upper().max(b.upper()))
        };
        self.interval_bounds(lower, upper)
    }

    fn interval_hull(&mut self, a: &RealBall, b: &RealBall) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a, b], &[])?;
        self.interval_bounds(a.lower().min(b.lower()), a.upper().max(b.upper()))
    }

    fn interval_bounds(
        &mut self,
        lower: BigRational,
        upper: BigRational,
    ) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[], &[&lower, &upper])?;
        let two = BigRational::from_integer(2.into());
        checked(RealBall::new(
            (&lower + &upper) / &two,
            (upper - lower) / two,
        )?)
    }

    /// All original operands must already have passed their domain checks.
    /// A single winner strictly separated from every other range remains the
    /// winner on a neighborhood of the whole box. An intermediate tie among
    /// losing operands is harmless; a tie at the final extremum is refused.
    fn strict_minmax_branch<T>(
        &mut self,
        branches: Vec<T>,
        minimum: bool,
        value: impl Fn(&T) -> &RealBall,
    ) -> Result<T, RootBoxError> {
        if branches.is_empty() {
            return Err(RootBoxError::Unsupported("Min/Max requires an argument"));
        }
        let mut winner = 0;
        for (index, branch) in branches.iter().enumerate().skip(1) {
            let candidate = value(branch);
            let incumbent = value(&branches[winner]);
            self.arithmetic(&[candidate, incumbent], &[])?;
            let better = if minimum {
                candidate.upper() < incumbent.upper()
            } else {
                candidate.lower() > incumbent.lower()
            };
            if better {
                winner = index;
            }
        }
        for (index, branch) in branches.iter().enumerate() {
            if index == winner {
                continue;
            }
            let selected = value(&branches[winner]);
            let other = value(branch);
            self.arithmetic(&[selected, other], &[])?;
            let separated = if minimum {
                selected.upper() < other.lower()
            } else {
                selected.lower() > other.upper()
            };
            if !separated {
                return Err(RootBoxError::Domain(MIN_MAX_CORNER));
            }
        }
        branches
            .into_iter()
            .nth(winner)
            .ok_or(RootBoxError::Unsupported("Min/Max requires an argument"))
    }
    /// Absolute value is affine only after the complete argument enclosure
    /// establishes one strict sign. This local rule does not claim a derivative
    /// at zero, or infer a global sign from a midpoint/sample. The caller first
    /// checks the original argument, including every held domain obligation.
    fn absolute_branch(
        &mut self,
        argument: &RealBall,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        self.arithmetic(&[argument], &[])?;
        let positive = argument.is_positive();
        self.arithmetic(&[argument], &[])?;
        let negative = argument.is_negative();
        if !positive && !negative {
            return Err(RootBoxError::Domain(ABSOLUTE_VALUE_CORNER));
        }
        self.arithmetic(&[argument], &[])?;
        if positive {
            Ok((argument.clone(), RealBall::from_i64(1)))
        } else {
            Ok((argument.neg(), RealBall::from_i64(-1)))
        }
    }
    fn scale(&mut self, a: &RealBall, q: &BigRational) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a], &[q])?;
        checked(a.mul(&RealBall::exact(q.clone())))
    }
    fn power(&mut self, a: &RealBall, k: i32) -> Result<RealBall, RootBoxError> {
        self.arithmetic(&[a], &[])?;
        let width = rational_limbs(a.midpoint()).max(rational_limbs(a.radius())) + 1;
        self.charge(
            (u64::from(k.unsigned_abs()) + 1) * 32 * width.pow(2),
            128 * width * (u64::from(k.unsigned_abs()) + 1),
            16,
        )?;
        checked(a.pow(k)?)
    }
    /// Reserve the actual absolute-exp schedule for one exact endpoint.
    /// The elementary allowance alone does not cover the magnitude guard:
    /// exp(400) needs many more Taylor terms/grid digits than exp(1).
    fn reserve_exp_endpoint(&mut self, value: &BigRational) -> Result<(), RootBoxError> {
        self.arithmetic(&[], &[value])?;
        if value.is_zero() {
            return self.step();
        }
        let failure = || RootBoxError::ResourceLimit("exponential work schedule");
        // The rational height check/charge above bounds these shifted
        // temporaries by the existing input height plus one bit. This finds
        // the same minimal s with |value|/2^s <= 1/2 without an uncharged loop.
        let mut squarings =
            u32::try_from((value.numer().bits() + 1).saturating_sub(value.denom().bits()))
                .map_err(|_| failure())?;
        if (value.numer().abs() << 1u32) > (value.denom() << squarings) {
            squarings += 1;
        }
        let magnitude_guard = if value.is_positive() {
            let quotient = value.numer() / value.denom();
            let remainder = value.numer() % value.denom();
            quotient
                .to_u64()
                .and_then(|whole| whole.checked_add(u64::from(!remainder.is_zero())))
                .ok_or_else(failure)?
        } else {
            0
        };
        // Match RealBall::exp and exp_series_interval. The initial degree
        // n=D+8 already suffices: 2^n*(n+1)! >= 10^(n-4) > 10^(D+2).
        let series_digits = u64::from(self.precision)
            .checked_add(3 + 2 * u64::from(squarings))
            .and_then(|digits| digits.checked_add(magnitude_guard))
            .ok_or_else(failure)?;
        let terms = series_digits.checked_add(8).ok_or_else(failure)?;
        let grid = series_digits.checked_add(12).ok_or_else(failure)?;
        let input_bits = value
            .height()
            .max_bits()
            .checked_add(u64::from(squarings))
            .ok_or_else(failure)?;
        let series_bits = grid
            .checked_mul(4)
            .and_then(|bits| bits.checked_add(32))
            .map(|bits| bits.max(input_bits))
            .ok_or_else(failure)?;
        // exp(q) < 10^ceil(q) for q>0, so the final numerator may also
        // carry magnitude_guard digits. Negative endpoints stay below one.
        let square_bits = grid
            .checked_add(magnitude_guard)
            .and_then(|digits| digits.checked_mul(4))
            .and_then(|bits| bits.checked_add(32))
            .map(|bits| bits.max(input_bits))
            .ok_or_else(failure)?;
        // Four limb-weighted arithmetic allowances per recurrence, matching
        // the Gaussian kernel's policy. Allocation/byte counts accumulate
        // over every term; they cover factorial/tail and rounding temporaries.
        let price = |count: u64, bits: u64| -> Option<(u64, u64, u64)> {
            let width = bits.div_ceil(64).checked_add(2)?;
            Some((
                count
                    .checked_mul(256)?
                    .checked_mul(width)?
                    .checked_mul(width)?,
                count.checked_mul(1024)?.checked_mul(width)?,
                count.checked_mul(128)?,
            ))
        };
        let (term_steps, term_bytes, term_allocations) =
            price(terms, series_bits).ok_or_else(failure)?;
        let (square_steps, square_bytes, square_allocations) =
            price(u64::from(squarings) + 2, square_bits).ok_or_else(failure)?;
        self.charge(
            term_steps.checked_add(square_steps).ok_or_else(failure)?,
            term_bytes.checked_add(square_bytes).ok_or_else(failure)?,
            term_allocations
                .checked_add(square_allocations)
                .ok_or_else(failure)?,
        )
    }

    fn exp(&mut self, a: &RealBall) -> Result<RealBall, RootBoxError> {
        self.elementary(a)?;
        interval_exp(a, self)
    }

    /// Reuse only a checked numerical exp(q), never a source or domain claim.
    /// All original expression walks run before reaching this primitive.
    fn exp_endpoint(&mut self, argument: &BigRational) -> Result<RealBall, RootBoxError> {
        if self.exp_endpoints.is_none() {
            self.reserve_exp_endpoint(argument)?;
            return checked(RealBall::exact(argument.clone()).exp(self.precision)?);
        }
        self.step()?;
        check_rational(argument)?;
        let argument_limbs = rational_limbs(argument);
        let length = self.exp_endpoints.as_ref().expect("enabled cache").len();
        for index in 0..length {
            let entry_limbs = rational_limbs(
                &self.exp_endpoints.as_ref().expect("enabled cache")[index].argument,
            );
            // Canonical rational equality compares numerator/denominator
            // limbs directly, with no cross multiplication or allocation.
            self.charge(2 * (argument_limbs + entry_limbs + 1), 0, 0)?;
            let entry = &self.exp_endpoints.as_ref().expect("enabled cache")[index];
            if entry.precision == self.precision && &entry.argument == argument {
                let limbs =
                    rational_limbs(entry.value.midpoint()) + rational_limbs(entry.value.radius());
                self.charge(
                    4 * (limbs + 1),
                    std::mem::size_of::<RealBall>() as u64 + 16 * limbs,
                    4,
                )?;
                let value = self.exp_endpoints.as_ref().expect("enabled cache")[index]
                    .value
                    .clone();
                self.step()?;
                return Ok(value);
            }
        }
        self.reserve_exp_endpoint(argument)?;
        let value = checked(RealBall::exact(argument.clone()).exp(self.precision)?)?;
        // Capacity exhaustion changes only reuse: ordinary evaluation stays
        // charged to this same envelope. No failed operation is retried.
        if length < MAX_EXP_ENDPOINT_CACHE {
            if self
                .exp_endpoints
                .as_ref()
                .expect("enabled cache")
                .capacity()
                == 0
            {
                self.charge(
                    1,
                    MAX_EXP_ENDPOINT_CACHE as u64
                        * (std::mem::size_of::<ExpEndpoint>() as u64 + 16),
                    1,
                )?;
                self.exp_endpoints
                    .as_mut()
                    .expect("enabled cache")
                    .try_reserve_exact(MAX_EXP_ENDPOINT_CACHE)
                    .map_err(|_| {
                        RootBoxError::ResourceLimit("exponential endpoint cache allocation")
                    })?;
            }
            let limbs =
                argument_limbs + rational_limbs(value.midpoint()) + rational_limbs(value.radius());
            self.charge(8 * (limbs + 1), 16 * limbs, 6)?;
            self.exp_endpoints
                .as_mut()
                .expect("enabled cache")
                .push(ExpEndpoint {
                    argument: argument.clone(),
                    precision: self.precision,
                    value: value.clone(),
                });
        }
        self.step()?;
        Ok(value)
    }
    /// Direct reciprocal circular rules. The denominator enclosure must
    /// exclude zero on the whole box before either value or slope is formed.
    /// In particular, a vanishing outer chain factor cannot erase a pole.
    fn reciprocal_circular(
        &mut self,
        argument: &RealBall,
        name: &str,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        self.elementary(argument)?;
        let sine = checked(argument.sin(self.precision)?)?;
        self.elementary(argument)?;
        let cosine = checked(argument.cos(self.precision)?)?;
        match name {
            "cot" => {
                let inverse = self.inv(&sine)?;
                let value = self.mul(&cosine, &inverse)?;
                let slope = self.power(&inverse, 2)?.neg();
                Ok((value, slope))
            }
            "sec" => {
                let value = self.inv(&cosine)?;
                let square = self.power(&value, 2)?;
                let slope = self.mul(&sine, &square)?;
                Ok((value, slope))
            }
            "csc" => {
                let value = self.inv(&sine)?;
                let square = self.power(&value, 2)?;
                let slope = self.mul(&cosine, &square)?.neg();
                Ok((value, slope))
            }
            _ => Err(RootBoxError::Unsupported("reciprocal circular function")),
        }
    }
    /// Real hyperbolic reciprocals from independently enclosed exponentials.
    /// The quotient uses the complete interval, never its midpoint or a
    /// sampled sign. Coth and csch therefore refuse a possible sinh zero;
    /// sech is admitted across zero whenever its positive cosh is resolved.
    fn reciprocal_hyperbolic(
        &mut self,
        argument: &RealBall,
        name: &str,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        let plus = self.exp(argument)?;
        let minus = self.exp(&argument.neg())?;
        let difference = self.sub(&plus, &minus)?;
        let sum = self.add(&plus, &minus)?;
        let sinh = self.div(&difference, &RealBall::from_i64(2))?;
        let cosh = self.div(&sum, &RealBall::from_i64(2))?;
        match name {
            "coth" => {
                let inverse = self.inv(&sinh)?;
                let value = self.mul(&cosh, &inverse)?;
                let slope = self.power(&inverse, 2)?.neg();
                Ok((value, slope))
            }
            "sech" => {
                let value = self.inv(&cosh)?;
                let square = self.power(&value, 2)?;
                let slope = self.mul(&sinh, &square)?.neg();
                Ok((value, slope))
            }
            "csch" => {
                let value = self.inv(&sinh)?;
                let square = self.power(&value, 2)?;
                let slope = self.mul(&cosh, &square)?.neg();
                Ok((value, slope))
            }
            _ => Err(RootBoxError::Unsupported("reciprocal hyperbolic function")),
        }
    }
    /// Analytic sinc at every real argument, including boxes crossing zero.
    /// This independently recomputes the jet from the original source; the
    /// numerical differentiator's private derivative nodes are not trusted.
    fn sinc(&mut self, argument: &RealBall) -> Result<[RealBall; 3], RootBoxError> {
        self.arithmetic(&[argument], &[])?;
        let digits = self.precision;
        let jet = argument.sinc_jet_with_work(digits, &mut |steps, bytes, allocations| {
            self.charge(steps, bytes, allocations)
        })?;
        for value in &jet {
            check_ball(value)?;
        }
        self.step()?;
        Ok(jet)
    }
    /// Entire real error functions and their Gaussian first derivative.
    /// The original argument is evaluated before a zero chain factor can
    /// erase one of its own domain obligations.
    fn error_function(
        &mut self,
        argument: &RealBall,
        complementary: bool,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        self.arithmetic(&[argument], &[])?;
        let digits = self.precision;
        let value = checked(argument.error_function_with_work(
            digits,
            complementary,
            &mut |steps, bytes, allocations| self.charge(steps, bytes, allocations),
        )?)?;
        let square = self.power(argument, 2)?;
        // Evaluate the reciprocal of positive exp, so a small Gaussian
        // derivative keeps a positive relative enclosure in the tail.
        let exponential = checked(
            square.positive_exp_with_work(self.precision, &mut |steps, bytes, allocations| {
                self.charge(steps, bytes, allocations)
            })?,
        )?;
        let gaussian = self.inv(&exponential)?;
        self.elementary(&RealBall::from_i64(4))?;
        let pi = checked(RealBall::pi(self.precision + 4)?)?;
        self.elementary(&pi)?;
        let root_pi = checked(pi.sqrt(self.precision.saturating_mul(4).saturating_add(80))?)?;
        let scale = self.div(&RealBall::from_i64(2), &root_pi)?;
        let slope = self.mul(&scale, &gaussian)?;
        self.step()?;
        Ok((value, if complementary { slope.neg() } else { slope }))
    }
    /// Principal real inverse circular value and first derivative. Scalar
    /// values at +/-1 exist, but no C1/C2 neighborhood does. This whole-box
    /// obligation survives even when a caller's chain multiplier is zero.
    fn inverse_circular(
        &mut self,
        argument: &RealBall,
        cosine: bool,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        let square = self.power(argument, 2)?;
        let complement = self.sub(&RealBall::from_i64(1), &square)?;
        if !complement.is_positive() {
            return Err(RootBoxError::Domain(
                "inverse circular argument is not strictly inside (-1, 1)",
            ));
        }
        // Two endpoint square roots/arctangents, their possible pi reductions,
        // and the enclosing compositions are bounded elementary kernels. Charge
        // all eight allowances before entering the convenience value routine.
        for _ in 0..8 {
            self.elementary(argument)?;
        }
        let value = checked(if cosine {
            argument.acos(self.precision)?
        } else {
            argument.asin(self.precision)?
        })?;
        self.elementary(&complement)?;
        let root = checked(complement.sqrt(self.precision.saturating_mul(4).saturating_add(64))?)?;
        let inverse = self.inv(&root)?;
        let slope = if cosine { inverse.neg() } else { inverse };
        Ok((value, slope))
    }

    /// Principal real inverse hyperbolic value and derivative. Check the
    /// complete original argument before any zero chain multiplier can erase
    /// a pole or a nonsmooth endpoint. Shared by first- and second-order AD.
    fn inverse_hyperbolic(
        &mut self,
        argument: &RealBall,
        name: &str,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        self.arithmetic(&[argument], &[])?;
        if name == "acosh" && argument.lower() <= BigRational::one() {
            return Err(RootBoxError::Domain(
                "acosh argument is not strictly above one",
            ));
        }
        if name == "atanh"
            && (argument.lower() <= -BigRational::one() || argument.upper() >= BigRational::one())
        {
            return Err(RootBoxError::Domain(
                "atanh argument is not strictly inside (-1, 1)",
            ));
        }
        // Prepay both monotone endpoint evaluations, their square roots or
        // rational quotients, logarithms and enclosing compositions.
        for _ in 0..8 {
            self.elementary(argument)?;
        }
        let value = checked(match name {
            "asinh" => argument.asinh(self.precision)?,
            "acosh" => argument.acosh(self.precision)?,
            "atanh" => argument.atanh(self.precision)?,
            _ => return Err(RootBoxError::Unsupported("inverse hyperbolic function")),
        })?;
        let square = self.power(argument, 2)?;
        let denominator = match name {
            "asinh" => self.add(&RealBall::from_i64(1), &square)?,
            "acosh" => self.sub(&square, &RealBall::from_i64(1))?,
            _ => self.sub(&RealBall::from_i64(1), &square)?,
        };
        let slope = if name == "atanh" {
            self.inv(&denominator)?
        } else {
            self.elementary(&denominator)?;
            let root =
                checked(denominator.sqrt(self.precision.saturating_mul(4).saturating_add(64))?)?;
            self.inv(&root)?
        };
        Ok((value, slope))
    }

    /// Principal real angle and both first partial derivatives. The whole
    /// original rectangle must have a smooth neighborhood: even the defined
    /// value at (y=0, x<0) is not an admitted C1/C2 point. Original children
    /// are evaluated before callers enter this shared admission boundary.
    fn atan2(
        &mut self,
        y: &RealBall,
        x: &RealBall,
    ) -> Result<(RealBall, RealBall, RealBall), RootBoxError> {
        self.arithmetic(&[y, x], &[])?;
        if y.contains_zero() && !x.is_positive() {
            return Err(RootBoxError::Domain(
                "atan2 rectangle meets the origin or negative-axis branch cut",
            ));
        }
        // Four rational corner ratios, their atan/pi reductions and the
        // enclosing hull share this reservation. Charge both argument heights
        // before entering the bounded convenience kernel, then checkpoint again
        // before returning its result. No fallback resets consumed work.
        for _ in 0..8 {
            self.elementary(y)?;
            self.elementary(x)?;
        }
        let value = checked(y.atan2(x, self.precision)?)?;
        let y_squared = self.power(y, 2)?;
        let x_squared = self.power(x, 2)?;
        let denominator = self.add(&y_squared, &x_squared)?;
        let inverse = self.inv(&denominator)?;
        let dy = self.mul(x, &inverse)?;
        let dx = self.mul(y, &inverse)?.neg();
        self.step()?;
        Ok((value, dy, dx))
    }

    fn jet_add(&mut self, a: Jet, b: Jet) -> Result<Jet, RootBoxError> {
        let value = self.add(&a.value, &b.value)?;
        let mut gradient = Vec::with_capacity(a.gradient.len());
        for (left, right) in a.gradient.iter().zip(&b.gradient) {
            gradient.push(self.add(left, right)?);
        }
        Jet { value, gradient }.checked()
    }
    fn jet_mul(&mut self, a: Jet, b: Jet) -> Result<Jet, RootBoxError> {
        let value = self.mul(&a.value, &b.value)?;
        let mut gradient = Vec::with_capacity(a.gradient.len());
        for (left, right) in a.gradient.iter().zip(&b.gradient) {
            let first = self.mul(left, &b.value)?;
            let second = self.mul(&a.value, right)?;
            gradient.push(self.add(&first, &second)?);
        }
        Jet { value, gradient }.checked()
    }
    fn chain(&mut self, a: Jet, value: RealBall, slope: RealBall) -> Result<Jet, RootBoxError> {
        let mut gradient = Vec::with_capacity(a.gradient.len());
        for derivative in &a.gradient {
            gradient.push(self.mul(derivative, &slope)?);
        }
        Jet { value, gradient }.checked()
    }

    /// Values and first derivatives of a smooth scalar primitive on its whole
    /// argument interval. The input must already retain all original child
    /// domains. This rule does not accept absolute-value corners or relax the
    /// ordinary C1 domain policy; a separate caller may compose these smooth
    /// primitives with its own Lipschitz slope bounds.
    fn smooth_unary_rule(
        &mut self,
        name: &str,
        argument: &RealBall,
    ) -> Result<(RealBall, RealBall), RootBoxError> {
        self.elementary(argument)?;
        let digits = self.precision;
        let result = match name {
            "sin" => (argument.sin(digits)?, argument.cos(digits)?),
            "cos" => (argument.cos(digits)?, argument.sin(digits)?.neg()),
            "exp" => {
                let value = self.exp(argument)?;
                (value.clone(), value)
            }
            "log" | "ln" => {
                if !argument.is_positive() {
                    return Err(RootBoxError::Domain(
                        "logarithm argument is not strictly positive",
                    ));
                }
                (argument.ln(digits)?, self.inv(argument)?)
            }
            "sqrt" => {
                if !argument.is_positive() {
                    return Err(RootBoxError::Domain("square root is not C1 on this box"));
                }
                let value = argument.sqrt(digits.saturating_mul(4).saturating_add(64))?;
                let twice = self.mul(&value, &RealBall::from_i64(2))?;
                (value, self.inv(&twice)?)
            }
            "asin" | "acos" => self.inverse_circular(argument, name == "acos")?,
            "asinh" | "acosh" | "atanh" => self.inverse_hyperbolic(argument, name)?,
            "acot" | "acoth" | "asec" | "acsc" | "asech" | "acsch" => {
                self.reciprocal_inverse(argument, name)?
            }
            "erf" | "erfc" => self.error_function(argument, name == "erfc")?,
            "sinc" => {
                let [value, slope, _] = self.sinc(argument)?;
                (value, slope)
            }
            "atan" => {
                let square = self.power(argument, 2)?;
                let denominator = self.add(&RealBall::from_i64(1), &square)?;
                let slope = self.inv(&denominator)?;
                (argument.atan(digits)?, slope)
            }
            "tan" => {
                let cosine = argument.cos(digits)?;
                let inverse = self.inv(&cosine)?;
                (
                    self.mul(&argument.sin(digits)?, &inverse)?,
                    self.power(&inverse, 2)?,
                )
            }
            "cot" | "sec" | "csc" => self.reciprocal_circular(argument, name)?,
            "coth" | "sech" | "csch" => self.reciprocal_hyperbolic(argument, name)?,
            "sinh" | "cosh" | "tanh" => {
                let plus = self.exp(argument)?;
                let minus = self.exp(&argument.neg())?;
                let difference = self.sub(&plus, &minus)?;
                let sum = self.add(&plus, &minus)?;
                let sinh = self.div(&difference, &RealBall::from_i64(2))?;
                let cosh = self.div(&sum, &RealBall::from_i64(2))?;
                match name {
                    "sinh" => (sinh, cosh),
                    "cosh" => (cosh, sinh),
                    _ => {
                        let inverse = self.inv(&cosh)?;
                        (self.div(&sinh, &cosh)?, self.power(&inverse, 2)?)
                    }
                }
            }
            _ => {
                return Err(RootBoxError::Unsupported(
                    "function has no C1 interval rule",
                ));
            }
        };
        Ok(result)
    }

    fn eval(
        &mut self,
        expression: &Expr,
        variables: &[Symbol],
        domain: &[RealBall],
        depth: usize,
    ) -> Result<Jet, RootBoxError> {
        self.step()?;
        if depth > MAX_ROOT_BOX_DEPTH || self.nodes >= MAX_ROOT_BOX_NODES * 2 {
            return Err(RootBoxError::ResourceLimit(
                "expression depth or node count",
            ));
        }
        self.charge(1, 512 + (variables.len() as u64) * 128, 16)?;
        self.nodes += 1;
        let digits = self.precision;
        let result = match expression {
            Expr::Integer(n) => {
                if n.limb_count() > MAX_ROOT_BOX_LIMBS {
                    return Err(RootBoxError::ResourceLimit("integer height"));
                }
                self.charge(1, 128 + n.limb_count() * 16, 2)?;
                Jet::constant(
                    RealBall::exact(BigRational::from_integer(n.clone())),
                    variables.len(),
                )
            }
            Expr::Rational(q) => {
                self.arithmetic(&[], &[q])?;
                Jet::constant(RealBall::exact(q.clone()), variables.len())
            }
            Expr::Const(Constant::Pi) => {
                self.elementary(&RealBall::from_i64(1))?;
                Jet::constant(RealBall::pi(digits)?, variables.len())
            }
            Expr::Const(Constant::E) => {
                Jet::constant(self.exp(&RealBall::from_i64(1))?, variables.len())
            }
            Expr::Const(_) => return Err(RootBoxError::Domain("non-real or non-finite constant")),
            Expr::Sym(s) => {
                if s.name.len() > 4096 {
                    return Err(RootBoxError::ResourceLimit("symbol length"));
                }
                let index = variables
                    .iter()
                    .position(|v| v == s)
                    .ok_or(RootBoxError::Unsupported("unbound symbol identity"))?;
                self.arithmetic(&[&domain[index]], &[])?;
                let mut result = Jet::constant(domain[index].clone(), variables.len());
                result.gradient[index] = RealBall::from_i64(1);
                result
            }
            Expr::Add(args) | Expr::Mul(args) => {
                if args.len() > MAX_ROOT_BOX_NODES {
                    return Err(RootBoxError::ResourceLimit("variadic expression width"));
                }
                let is_sum = matches!(expression, Expr::Add(_));
                let mut result = Jet::constant(
                    RealBall::from_i64(if is_sum { 0 } else { 1 }),
                    variables.len(),
                );
                for arg in args {
                    // Never simplify away a child's original domain obligation.
                    let next = self.eval(arg, variables, domain, depth + 1)?;
                    result = if is_sum {
                        self.jet_add(result, next)?
                    } else {
                        self.jet_mul(result, next)?
                    };
                }
                result
            }
            Expr::Pow(base, exponent) => {
                let b = self.eval(base, variables, domain, depth + 1)?;
                let e = self.eval(exponent, variables, domain, depth + 1)?;
                let integer = match exponent.as_ref() {
                    Expr::Integer(n) => Some(n),
                    Expr::Rational(q) if q.denom().is_one() => Some(q.numer()),
                    _ => None,
                };
                if let Some(integer) = integer {
                    let k = integer
                        .to_i32()
                        .filter(|k| (-64..=64).contains(k))
                        .ok_or(RootBoxError::ResourceLimit("integer exponent"))?;
                    let value = self.power(&b.value, k)?;
                    let slope = match k {
                        0 => RealBall::from_i64(0),
                        1 => RealBall::from_i64(1),
                        _ => {
                            let power = self.power(&b.value, k - 1)?;
                            self.mul(&power, &RealBall::from_i64(i64::from(k)))?
                        }
                    };
                    self.chain(b, value, slope)?
                } else {
                    // Real principal power is C1 on a neighborhood of the
                    // complete box only after this strict domain obligation.
                    if !b.value.is_positive() {
                        return Err(RootBoxError::Domain(
                            "noninteger power base is not strictly positive",
                        ));
                    }
                    self.elementary(&b.value)?;
                    let logarithm = checked(b.value.ln(digits)?)?;
                    let exponent = self.mul(&e.value, &logarithm)?;
                    let value = self.exp(&exponent)?;
                    let mut gradient = vec![RealBall::from_i64(0); variables.len()];
                    for (i, derivative) in gradient.iter_mut().enumerate() {
                        let left = self.mul(&e.gradient[i], &logarithm)?;
                        let quotient = self.div(&b.gradient[i], &b.value)?;
                        let right = self.mul(&e.value, &quotient)?;
                        let chain = self.add(&left, &right)?;
                        *derivative = self.mul(&value, &chain)?;
                    }
                    Jet { value, gradient }
                }
            }
            Expr::Function(name, args) => {
                if name == "Piecewise" {
                    let selected = self.select_stable_piecewise(args, variables, domain, depth)?;
                    return self.eval(selected, variables, domain, depth + 2);
                }
                if matches!(name.as_str(), "Min" | "Max") {
                    self.charge(1, (args.len() * size_of::<Jet>()) as u64, 1)?;
                    let mut branches = Vec::new();
                    branches
                        .try_reserve_exact(args.len())
                        .map_err(|_| RootBoxError::ResourceLimit("Min/Max branch allocation"))?;
                    for argument in args {
                        // Selection never erases a losing operand's pole or
                        // other original-source domain obligation.
                        branches.push(self.eval(argument, variables, domain, depth + 1)?);
                    }
                    return self.strict_minmax_branch(branches, name == "Min", |jet| &jet.value);
                }
                if name == "atan2" {
                    let [y, x] = args.as_slice() else {
                        return Err(RootBoxError::Unsupported("atan2 requires two arguments"));
                    };
                    let y = self.eval(y, variables, domain, depth + 1)?;
                    let x = self.eval(x, variables, domain, depth + 1)?;
                    let (value, dy, dx) = self.atan2(&y.value, &x.value)?;
                    let mut gradient = Vec::with_capacity(variables.len());
                    for (y_derivative, x_derivative) in y.gradient.iter().zip(&x.gradient) {
                        let y_term = self.mul(&dy, y_derivative)?;
                        let x_term = self.mul(&dx, x_derivative)?;
                        gradient.push(self.add(&y_term, &x_term)?);
                    }
                    return Jet { value, gradient }.checked();
                }
                if name == "LambertW" {
                    let (argument, branch) = lambert::argument(args)?;
                    let a = self.eval(argument, variables, domain, depth + 1)?;
                    let (value, slope) = self.lambert_w(&a.value, branch)?;
                    return self.chain(a, value, slope);
                }
                let [arg] = args.as_slice() else {
                    return Err(RootBoxError::Unsupported("non-unary function"));
                };
                let a = self.eval(arg, variables, domain, depth + 1)?;
                if matches!(name.as_str(), "abs" | "Abs") {
                    let (value, slope) = self.absolute_branch(&a.value)?;
                    return self.chain(a, value, slope);
                }
                let (value, slope) = self.smooth_unary_rule(name, &a.value)?;
                self.chain(a, value, slope)?
            }
        };
        result.checked()
    }
}

/// Check shape iteratively before the recursive interval evaluator can consume
/// stack space. The admitted depth is tested on the normal thread stack.
fn preflight_expressions(
    residuals: &[Expr],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(), RootBoxError> {
    work.charge(
        1,
        (MAX_ROOT_BOX_NODES * std::mem::size_of::<(&Expr, usize)>()) as u64,
        1,
    )?;
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(MAX_ROOT_BOX_NODES)
        .map_err(|_| RootBoxError::ResourceLimit("preflight allocation"))?;
    stack.extend(residuals.iter().map(|expression| (expression, 0usize)));
    let mut visited = 0usize;
    while let Some((expression, depth)) = stack.pop() {
        work.step()?;
        if depth > MAX_ROOT_BOX_DEPTH || visited >= MAX_ROOT_BOX_NODES {
            return Err(RootBoxError::ResourceLimit(
                "expression depth or node count",
            ));
        }
        visited += 1;
        // Scalar/identity bounds precede any cloned source or arithmetic.
        let bytes = match expression {
            Expr::Integer(integer) => {
                if integer.limb_count() > MAX_ROOT_BOX_LIMBS {
                    return Err(RootBoxError::ResourceLimit("integer height"));
                }
                128 + 16 * integer.limb_count()
            }
            Expr::Rational(rational) => {
                check_rational(rational)?;
                128 + 16 * rational_limbs(rational)
            }
            Expr::Sym(symbol) => {
                if symbol.name.len() > 4096 {
                    return Err(RootBoxError::ResourceLimit("symbol length"));
                }
                128 + symbol.name.len() as u64
            }
            Expr::Function(name, _) => {
                if name.len() > 4096 {
                    return Err(RootBoxError::ResourceLimit("function name length"));
                }
                128 + name.len() as u64
            }
            _ => 128,
        };
        work.charge(1, bytes, 1)?;
        work.source_bytes += bytes;
        match expression {
            Expr::Add(args) | Expr::Mul(args) | Expr::Function(_, args) => {
                if args.len() > MAX_ROOT_BOX_NODES.saturating_sub(visited + stack.len()) {
                    return Err(RootBoxError::ResourceLimit("variadic expression width"));
                }
                stack.extend(args.iter().map(|arg| (arg, depth + 1)));
            }
            Expr::Pow(base, exponent) => {
                if visited + stack.len() + 2 > MAX_ROOT_BOX_NODES {
                    return Err(RootBoxError::ResourceLimit("expression node count"));
                }
                stack.push((base.as_ref(), depth + 1));
                stack.push((exponent.as_ref(), depth + 1));
            }
            _ => {}
        }
    }
    Ok(())
}

/// RealBall::exp promises an absolute output-radius target and therefore
/// refuses wide input balls. The interval extension instead uses monotonicity
/// and certified exact-endpoint evaluations; it retains the full range width.
fn interval_exp(
    argument: &RealBall,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<RealBall, RootBoxError> {
    if argument.radius().is_zero() {
        return work.exp_endpoint(argument.midpoint());
    }
    let lower = argument.lower();
    let lower = work.exp_endpoint(&lower)?;
    work.arithmetic(&[&lower], &[])?;
    let lower = lower.lower();
    let upper = argument.upper();
    let upper = work.exp_endpoint(&upper)?;
    work.arithmetic(&[&upper], &[])?;
    let upper = upper.upper();
    work.arithmetic(&[], &[&lower, &upper])?;
    let two = BigRational::from_integer(2.into());
    checked(RealBall::new(
        (&lower + &upper) / &two,
        (upper - lower) / two,
    )?)
}

fn check_rational(value: &BigRational) -> Result<(), RootBoxError> {
    if value.numer().limb_count() > MAX_ROOT_BOX_LIMBS
        || value.denom().limb_count() > MAX_ROOT_BOX_LIMBS
    {
        return Err(RootBoxError::ResourceLimit("rational height"));
    }
    Ok(())
}

fn rational_limbs(value: &BigRational) -> u64 {
    value.numer().limb_count() + value.denom().limb_count()
}

fn binding_bytes(variables: &[Symbol], domain: &[RealBall]) -> u64 {
    variables
        .iter()
        .map(|v| 256 + 2 * v.name.len() as u64)
        .sum::<u64>()
        + domain
            .iter()
            .map(|b| 256 + 16 * (rational_limbs(b.midpoint()) + rational_limbs(b.radius())))
            .sum::<u64>()
}

fn check_ball(value: &RealBall) -> Result<(), RootBoxError> {
    check_rational(value.midpoint())?;
    check_rational(value.radius())
}

fn checked(value: RealBall) -> Result<RealBall, RootBoxError> {
    check_ball(&value)?;
    Ok(value)
}
