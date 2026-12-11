//! Complete complex roots of bounded rational polynomials, with checked decimals.
//!
//! For a real polynomial P, Re(P(x+i*y)) = Im(P(x+i*y)) = 0 is an exact
//! bijection between its complex roots and the real solutions of two rational
//! equations. The existing independently checked real RUR supplies that entire
//! real solution set. A square-free candidate Q avoids repeated complex-system
//! factors. Independent exact Q|P and P|Q^deg(P) checks establish equal zero
//! sets, while a separate Horner expansion binds both equations to Q rather
//! than trusting the generator's binomial expansion. Original complex
//! derivatives establish multiplicities, independently of nilpotent multiplicity
//! in the real-system representation. Each coordinate then uses the existing
//! checked algebraic enclosure and decimal-rounding boundary.
//!
//! This is an in-process composition of existing receipts, not a portable new
//! proof-kernel certificate. Original degree is at most sixty-four, while
//! each reduced root source remains degree at most four and the quotient degree
//! at most sixteen. A larger source may compose rational factors inside the
//! explicit factorization envelope. An independent metered product, square-free
//! and coprimality check binds their exponents to the original polynomial;
//! every root retains its own factor's RUR. Modular composition keeps original
//! derivatives bounded; a separate reference Taylor jet checks their exact
//! vanishing orders in the unsplit path.
//! Shape recognition and all existing work/growth limits remain explicit errors.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError};
use fsym_core::real_roots::{
    MAX_REAL_ROOT_DEGREE, MAX_REAL_ROOT_DIGITS, RealRootError, real_root_polynomial_zero,
};
use fsym_core::{BigInt, BigRational, Expr, Symbol};
use fsym_polys::{
    CompleteFactorization, MAX_FACTOR_COEFF_BITS, MultivariatePoly, PolyError, UnivariatePoly,
    metered_propose_complete_factorization, metered_square_free_decomposition,
};
use num_traits::{One, Zero};
use thiserror::Error;

use crate::SolverError;
use crate::real_equation::{
    RealEquationError, VerifiedAlgebraicValue, metered_evaluate_real_algebraic,
};
use crate::real_rur::{VerifiedRealRurSystem, metered_solve_real_rur_system};

/// Maximum degree of the reduced source used to construct the real RUR.
pub const MAX_COMPLEX_ROOT_DEGREE: usize = 4;
/// Maximum original degree; repeated factors do not enlarge the RUR envelope.
pub const MAX_COMPLEX_ROOT_INPUT_DEGREE: usize = MAX_REAL_ROOT_DEGREE;
pub const MAX_COMPLEX_ROOT_INPUT_BITS: u64 = 4096;
/// Additional coefficient bound for the rational factor-composition lane.
/// The existing unsplit lane retains its 4096-bit admission.
pub const MAX_COMPLEX_ROOT_FACTOR_BITS: u64 = MAX_FACTOR_COEFF_BITS as u64;
pub const MAX_COMPLEX_ROOT_DIGITS: u32 = MAX_REAL_ROOT_DIGITS;
const MAX_QUOTIENT_DEGREE: usize = MAX_COMPLEX_ROOT_DEGREE * MAX_COMPLEX_ROOT_DEGREE;
const MAX_WORK_BITS: u64 = 32_768;
const MAX_COMPUTE: u64 = 200_000_000;
const MAX_MEMORY: u64 = 512 * 1024 * 1024;
const MAX_FACTOR_SYMBOL_BYTES: usize = 1024;

type Poly = Vec<BigRational>;
type Terms = BTreeMap<Vec<u32>, BigRational>;
type Result<T> = std::result::Result<T, ComplexRootError>;

#[derive(Debug, Error)]
pub enum ComplexRootError {
    #[error("the zero polynomial does not have a finite complex root set")]
    ZeroPolynomial,
    #[error("complex-root precision must be in 1..=512")]
    InvalidPrecision,
    #[error("complex-root resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("nonreal polynomial roots require rational factors of degree at most four")]
    UnsupportedDistinctDegree,
    #[error("complex-root representation could not be established within its bounded search")]
    UnsupportedRepresentation,
    #[error("invalid complex-root composition: {0}")]
    InvalidCertificate(&'static str),
    #[error("complex-root work stopped: {0}")]
    Meter(#[from] MeterError),
    #[error(transparent)]
    System(#[from] SolverError),
    #[error(transparent)]
    Polynomial(#[from] PolyError),
    #[error(transparent)]
    Roots(#[from] RealRootError),
    #[error(transparent)]
    Algebraic(#[from] RealEquationError),
}

/// One distinct complex root at one exact indexed real RUR parameter.
/// Its two decimals are rounded approximations; the retained component
/// receipts also expose exact rational enclosing intervals.
#[derive(Debug, Clone)]
pub struct VerifiedComplexRoot {
    representation_index: usize,
    parameter_index: usize,
    multiplicity: usize,
    real: VerifiedAlgebraicValue,
    imaginary: VerifiedAlgebraicValue,
}

impl VerifiedComplexRoot {
    /// Index into [`VerifiedComplexRoots::representations`]. A parameter index
    /// is meaningful only inside this particular representation.
    pub fn representation_index(&self) -> usize {
        self.representation_index
    }

    pub fn parameter_index(&self) -> usize {
        self.parameter_index
    }

    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    pub fn real(&self) -> &VerifiedAlgebraicValue {
        &self.real
    }

    pub fn imaginary(&self) -> &VerifiedAlgebraicValue {
        &self.imaginary
    }

    /// Realness is an exact zero-value decision, never a small-imaginary cutoff.
    pub fn is_real(&self) -> bool {
        self.imaginary.lower().is_zero() && self.imaginary.upper().is_zero()
    }
}

/// One exact source segment and its accepted real-system representation.
/// In the unsplit path the source is the original polynomial and the outer
/// multiplicity is one. In the factorwise path the source is a square-free
/// rational factor and the multiplicity is its independently checked exponent
/// in the original polynomial.
#[derive(Debug, Clone)]
pub struct VerifiedComplexRootFactor {
    coefficients: Poly,
    multiplicity: usize,
    representation: VerifiedRealRurSystem,
}

impl VerifiedComplexRootFactor {
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    pub fn representation(&self) -> &VerifiedRealRurSystem {
        &self.representation
    }
}

/// A complete complex root set bound to every original input coefficient.
///
/// Roots are real first, then sorted by the exact rational values of the
/// returned rounded real/imaginary decimals. Ties retain source-segment order,
/// then RUR parameter order within each segment.
/// This is display ordering, not a claim of exact complex-algebraic root order.
#[derive(Debug, Clone)]
pub struct VerifiedComplexRoots {
    coefficients: Poly,
    precision: u32,
    representations: Vec<VerifiedComplexRootFactor>,
    roots: Vec<VerifiedComplexRoot>,
}

impl VerifiedComplexRoots {
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn precision(&self) -> u32 {
        self.precision
    }

    /// The sole real RUR when there is exactly one source segment. Constants
    /// and factorwise results with multiple RURs return `None`; callers that
    /// support composition must use `representations()` and each root's
    /// `representation_index()` instead.
    pub fn representation(&self) -> Option<&VerifiedRealRurSystem> {
        (self.representations.len() == 1).then(|| &self.representations[0].representation)
    }

    pub fn representations(&self) -> &[VerifiedComplexRootFactor] {
        &self.representations
    }

    pub fn roots(&self) -> &[VerifiedComplexRoot] {
        &self.roots
    }
}

/// Intrinsic limits span every nested operation and refinement, including
/// calls made with an Unbounded outer meter. The two phases stay separate.
struct Capped<'a, M> {
    inner: &'a mut M,
    used: [u64; 3],
}

impl<M: BudgetMeter> BudgetMeter for Capped<'_, M> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        let mut next = self.used;
        for &(dimension, amount) in charges {
            let (index, limit) = match dimension {
                Dimension::ComputeSteps => (0, MAX_COMPUTE),
                Dimension::MemoryBytes => (1, MAX_MEMORY),
                Dimension::AllocationCount => (2, MAX_COMPUTE),
                _ => continue,
            };
            let remaining = limit.saturating_sub(next[index]);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            next[index] += amount;
        }
        self.inner.charge_batch(charges)?;
        self.used = next;
        Ok(())
    }

    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        self.inner.checkpoint()
    }
}

struct Work<'a, M> {
    meter: &'a mut M,
}

fn bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn trim(polynomial: &mut Poly) {
    while polynomial.len() > 1 && polynomial.last().is_some_and(Zero::is_zero) {
        polynomial.pop();
    }
}

impl<M: BudgetMeter> Work<'_, M> {
    fn charge(&mut self, steps: u64, bytes: u64) -> Result<()> {
        self.meter.checkpoint()?;
        self.meter.charge_batch(&[
            (Dimension::ComputeSteps, steps.max(1)),
            (Dimension::MemoryBytes, bytes.max(1)),
            (Dimension::AllocationCount, 1),
        ])?;
        Ok(())
    }

    fn scalar(&mut self, value: &BigRational) -> Result<()> {
        if bits(value) > MAX_WORK_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "intermediate coefficient bits",
            ));
        }
        self.charge(
            1,
            64 + (value.numer().bits() + value.denom().bits()).div_ceil(8),
        )
    }

    fn binary(&mut self, left: &BigRational, right: &BigRational) -> Result<()> {
        let growth = bits(left).saturating_add(bits(right)).saturating_add(1);
        if growth > MAX_WORK_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "rational arithmetic growth",
            ));
        }
        let limbs = growth.div_ceil(32);
        self.charge(limbs * limbs, 64 + growth.div_ceil(8) * 8)
    }

    fn add(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.binary(left, right)?;
        Ok(left + right)
    }

    fn multiply(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.binary(left, right)?;
        Ok(left * right)
    }

    fn subtract(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.binary(left, right)?;
        Ok(left - right)
    }

    fn divide(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        if right.is_zero() {
            return Err(ComplexRootError::InvalidCertificate(
                "zero polynomial divisor",
            ));
        }
        self.binary(left, right)?;
        Ok(left / right)
    }

    fn negate(&mut self, value: &BigRational) -> Result<BigRational> {
        self.scalar(value)?;
        Ok(-value)
    }

    fn copy(&mut self, values: &[BigRational]) -> Result<Poly> {
        if values.is_empty() || values.len() > 65 {
            return Err(ComplexRootError::ResourceLimit(
                "polynomial coefficient count",
            ));
        }
        self.charge(values.len() as u64, values.len() as u64 * 64)?;
        for value in values {
            self.scalar(value)?;
        }
        Ok(values.to_vec())
    }

    fn zeros(&mut self, count: usize) -> Result<Poly> {
        if count == 0 || count > 65 {
            return Err(ComplexRootError::ResourceLimit(
                "composed polynomial degree",
            ));
        }
        self.charge(count as u64, count as u64 * 64)?;
        Ok(vec![BigRational::zero(); count])
    }

    fn sum(&mut self, left: &[BigRational], right: &[BigRational], negative: bool) -> Result<Poly> {
        let mut result = self.zeros(left.len().max(right.len()))?;
        for (index, value) in left.iter().enumerate() {
            self.scalar(value)?;
            result[index] = value.clone();
        }
        for (index, value) in right.iter().enumerate() {
            let value = if negative {
                self.negate(value)?
            } else {
                self.scalar(value)?;
                value.clone()
            };
            result[index] = self.add(&result[index], &value)?;
        }
        trim(&mut result);
        Ok(result)
    }

    fn product(&mut self, left: &[BigRational], right: &[BigRational]) -> Result<Poly> {
        let mut result = self.zeros(left.len() + right.len() - 1)?;
        for (i, a) in left.iter().enumerate() {
            for (j, b) in right.iter().enumerate() {
                let value = self.multiply(a, b)?;
                result[i + j] = self.add(&result[i + j], &value)?;
            }
        }
        trim(&mut result);
        Ok(result)
    }

    fn division(&mut self, left: &[BigRational], right: &[BigRational]) -> Result<(Poly, Poly)> {
        if right.is_empty() || right.last().is_some_and(Zero::is_zero) {
            return Err(ComplexRootError::InvalidCertificate(
                "zero polynomial divisor",
            ));
        }
        let mut remainder = self.copy(left)?;
        let mut quotient = self.zeros(left.len().saturating_sub(right.len()) + 1)?;
        while remainder.len() >= right.len() && !remainder.iter().all(Zero::is_zero) {
            let shift = remainder.len() - right.len();
            let coefficient = self.divide(remainder.last().unwrap(), right.last().unwrap())?;
            for (index, value) in right.iter().enumerate() {
                let product = self.multiply(value, &coefficient)?;
                remainder[index + shift] = self.subtract(&remainder[index + shift], &product)?;
            }
            quotient[shift] = coefficient;
            trim(&mut remainder);
        }
        trim(&mut quotient);
        Ok((quotient, remainder))
    }

    fn scale(&mut self, values: &[BigRational], scalar: &BigRational) -> Result<Poly> {
        let mut result = self.zeros(values.len())?;
        for (target, value) in result.iter_mut().zip(values) {
            *target = self.multiply(value, scalar)?;
        }
        trim(&mut result);
        Ok(result)
    }
}

fn admit_factor_symbol(variable: &Symbol, work: &mut Work<'_, impl BudgetMeter>) -> Result<()> {
    if variable.name.len() > MAX_FACTOR_SYMBOL_BYTES {
        return Err(ComplexRootError::ResourceLimit(
            "factor generator name exceeds 1024 bytes",
        ));
    }
    // The optional typed identity has fixed size; only the printed name has
    // variable-sized comparison/copy work. Admit it before either operation.
    work.charge(
        variable.name.len() as u64 + 1,
        variable.name.len() as u64 + 64,
    )
}

fn factor_shape(
    factor: &UnivariatePoly,
    variable: &Symbol,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    admit_factor_symbol(variable, work)?;
    admit_factor_symbol(&factor.gen_sym, work)?;
    if factor.gen_sym != *variable || factor.coeffs.len() < 2 {
        return Err(ComplexRootError::InvalidCertificate(
            "factor generator or degree",
        ));
    }
    if factor.coeffs.len() > MAX_COMPLEX_ROOT_DEGREE + 1 {
        return Err(ComplexRootError::UnsupportedDistinctDegree);
    }
    for value in &factor.coeffs {
        if bits(value) > MAX_COMPLEX_ROOT_FACTOR_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "factor coefficient exceeds 2048 bits",
            ));
        }
        work.scalar(value)?;
    }
    if !factor.coeffs.last().is_some_and(One::is_one) {
        return Err(ComplexRootError::InvalidCertificate("factor is not monic"));
    }
    Ok(())
}

/// Reference Euclidean test, independent of modular factor generation. Small
/// monic factor degrees bound every polynomial division in this verifier.
fn verify_coprime(
    left: &[BigRational],
    right: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let mut left = work.copy(left)?;
    let mut right = work.copy(right)?;
    while !right.iter().all(Zero::is_zero) {
        let (_, remainder) = work.division(&left, &right)?;
        left = right;
        right = remainder;
    }
    if left.len() != 1 || left[0].is_zero() {
        return Err(ComplexRootError::InvalidCertificate(
            "factors are not square-free and pairwise coprime",
        ));
    }
    Ok(())
}

/// Independently accept the exact factor product used by complex-root
/// composition. No irreducibility claim is needed or accepted: monic,
/// square-free, pairwise coprime factors of degree <=4 and their positive
/// exponents must reconstruct every original coefficient. These conditions
/// make the union of the complete factor root sets complete for the original
/// polynomial, with precisely the claimed multiplicities.
pub fn verify_complex_root_factorization(
    values: &[BigRational],
    variable: &Symbol,
    proposal: &CompleteFactorization,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    let mut capped = Capped {
        inner: meter,
        used: [0; 3],
    };
    let mut work = Work { meter: &mut capped };
    admit_factor_symbol(variable, &mut work)?;
    let original = input(values, &mut work)?;
    let degree = original.len() - 1;
    if degree == 0 || proposal.factors.is_empty() || proposal.factors.len() > degree {
        return Err(ComplexRootError::InvalidCertificate("factor count"));
    }
    for value in &original {
        if bits(value) > MAX_COMPLEX_ROOT_FACTOR_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "factorwise input coefficient exceeds 2048 bits",
            ));
        }
    }
    work.scalar(&proposal.scale)?;
    if proposal.scale != *original.last().unwrap() {
        return Err(ComplexRootError::InvalidCertificate("factor leading scale"));
    }
    // Admit every shape and weighted degree before exponentiation or product
    // storage, including malformed candidates supplied directly to this API.
    let mut weighted_degree = 0usize;
    for factor in &proposal.factors {
        factor_shape(&factor.poly, variable, &mut work)?;
        if factor.multiplicity == 0 || factor.multiplicity > degree {
            return Err(ComplexRootError::InvalidCertificate("factor multiplicity"));
        }
        weighted_degree += (factor.poly.coeffs.len() - 1) * factor.multiplicity;
        if weighted_degree > degree {
            return Err(ComplexRootError::InvalidCertificate(
                "factor weighted degree",
            ));
        }
    }
    if weighted_degree != degree {
        return Err(ComplexRootError::InvalidCertificate(
            "incomplete factor degree",
        ));
    }
    for (index, factor) in proposal.factors.iter().enumerate() {
        let coefficients = &factor.poly.coeffs;
        let mut derivative = work.zeros(coefficients.len() - 1)?;
        for power in 1..coefficients.len() {
            derivative[power - 1] =
                work.multiply(&coefficients[power], &BigRational::from(power as i64))?;
        }
        verify_coprime(coefficients, &derivative, &mut work)?;
        for previous in &proposal.factors[..index] {
            verify_coprime(coefficients, &previous.poly.coeffs, &mut work)?;
        }
    }
    let mut product = work.copy(std::slice::from_ref(&proposal.scale))?;
    for factor in &proposal.factors {
        for _ in 0..factor.multiplicity {
            product = work.product(&product, &factor.poly.coeffs)?;
        }
    }
    work.charge(product.len() as u64, 64)?;
    if product != original {
        return Err(ComplexRootError::InvalidCertificate(
            "factor product differs from original",
        ));
    }
    work.meter.checkpoint()?;
    Ok(())
}

fn propose_factorization(
    original: &[BigRational],
    root_source: &[BigRational],
    variable: &Symbol,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<CompleteFactorization> {
    for value in original.iter().chain(root_source) {
        if bits(value) > MAX_COMPLEX_ROOT_FACTOR_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "factorwise input coefficient exceeds 2048 bits",
            ));
        }
    }
    // Factor only the reduced source. Applying Yun to a degree-64 repeated
    // polynomial would spend its conservative growth envelope unnecessarily.
    // Exact reconstruction of original, not this proposal, grants acceptance.
    let mut reduced = work.zeros(root_source.len())?;
    for (target, value) in reduced.iter_mut().zip(root_source) {
        *target = work.divide(value, root_source.last().unwrap())?;
        if bits(target) > MAX_COMPLEX_ROOT_FACTOR_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "factorwise normalized coefficient exceeds 2048 bits",
            ));
        }
    }
    admit_factor_symbol(variable, work)?;
    work.charge(
        variable.name.len() as u64 + 1,
        variable.name.len() as u64 + 256,
    )?;
    let polynomial = UnivariatePoly::new(variable.clone(), reduced);
    let mut proposal = metered_propose_complete_factorization(&polynomial, work.meter)?;
    if proposal.factors.is_empty() || proposal.factors.len() >= original.len() {
        return Err(ComplexRootError::InvalidCertificate(
            "proposed factor count",
        ));
    }
    for factor in &proposal.factors {
        factor_shape(&factor.poly, variable, work)?;
    }
    let mut remainder = work.copy(original)?;
    for factor in &mut proposal.factors {
        let mut multiplicity = 0;
        while remainder.len() >= factor.poly.coeffs.len() {
            let (quotient, residual) = work.division(&remainder, &factor.poly.coeffs)?;
            if !residual.iter().all(Zero::is_zero) {
                break;
            }
            multiplicity += 1;
            remainder = quotient;
        }
        if multiplicity == 0 {
            return Err(ComplexRootError::InvalidCertificate(
                "proposed factor does not divide original",
            ));
        }
        factor.multiplicity = multiplicity;
    }
    work.scalar(original.last().unwrap())?;
    proposal.scale = original.last().unwrap().clone();
    if remainder.len() != 1 || remainder[0] != proposal.scale {
        return Err(ComplexRootError::InvalidCertificate(
            "proposed factors omit original roots",
        ));
    }
    Ok(proposal)
}

/// Independent reference reduction uses one coefficient shift at a time,
/// rather than the generator's dense product and long division. Its largest
/// temporary has modulus.len() coefficients, including for degree-64 P.
fn reference_shift(
    remainder: &[BigRational],
    modulus: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Poly> {
    if modulus.len() < 2
        || modulus.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1
        || modulus.last().is_some_and(Zero::is_zero)
        || remainder.is_empty()
        || remainder.len() >= modulus.len()
    {
        return Err(ComplexRootError::InvalidCertificate(
            "reference polynomial modulus or remainder",
        ));
    }
    let mut shifted = work.zeros(remainder.len() + 1)?;
    for (index, value) in remainder.iter().enumerate() {
        work.scalar(value)?;
        shifted[index + 1] = value.clone();
    }
    if shifted.len() == modulus.len() && !shifted.last().unwrap().is_zero() {
        let leading = work.divide(shifted.last().unwrap(), modulus.last().unwrap())?;
        for (target, coefficient) in shifted.iter_mut().zip(modulus) {
            let correction = work.multiply(&leading, coefficient)?;
            *target = work.subtract(target, &correction)?;
        }
    }
    trim(&mut shifted);
    Ok(shifted)
}

fn reference_remainder(
    values: &[BigRational],
    modulus: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Poly> {
    if modulus.len() < 2
        || modulus.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1
        || modulus.last().is_some_and(Zero::is_zero)
    {
        return Err(ComplexRootError::InvalidCertificate(
            "reference polynomial modulus",
        ));
    }
    if values.is_empty() || values.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1 {
        return Err(ComplexRootError::ResourceLimit(
            "reference polynomial coefficient count",
        ));
    }
    if values.len() < modulus.len() {
        return work.copy(values);
    }
    let mut remainder = work.zeros(1)?;
    for coefficient in values.iter().rev() {
        remainder = reference_shift(&remainder, modulus, work)?;
        remainder[0] = work.add(&remainder[0], coefficient)?;
    }
    trim(&mut remainder);
    Ok(remainder)
}

fn reference_modular_product(
    left: &[BigRational],
    right: &[BigRational],
    modulus: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Poly> {
    if right.is_empty() || right.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1 {
        return Err(ComplexRootError::ResourceLimit(
            "reference polynomial coefficient count",
        ));
    }
    let left = reference_remainder(left, modulus, work)?;
    let mut result = work.zeros(1)?;
    for coefficient in right.iter().rev() {
        let shifted = reference_shift(&result, modulus, work)?;
        let scaled = work.scale(&left, coefficient)?;
        result = work.sum(&shifted, &scaled, false)?;
    }
    Ok(result)
}

fn input(values: &[BigRational], work: &mut Work<'_, impl BudgetMeter>) -> Result<Poly> {
    work.meter.checkpoint()?;
    if values.is_empty() || values.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1 {
        return Err(ComplexRootError::ResourceLimit(
            "input degree exceeds sixty-four",
        ));
    }
    for value in values {
        if bits(value) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootError::ResourceLimit(
                "input coefficient exceeds 4096 bits",
            ));
        }
    }
    let mut result = work.copy(values)?;
    trim(&mut result);
    if result.iter().all(Zero::is_zero) {
        return Err(ComplexRootError::ZeroPolynomial);
    }
    Ok(result)
}

/// Low-degree formulas, Yun, or Euclidean reduction propose a smaller source;
/// acceptance never trusts their square-freeness or factorization claims.
/// The reference boundary separately checks exact divisibility both ways.
fn propose_root_source(
    values: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Poly> {
    if values.len() <= 2 {
        return work.copy(values);
    }
    if values.len() == 3 {
        // Avoid Yun's deliberately conservative coefficient-growth precharge
        // for a quadratic: its exact discriminant decides repeated roots.
        let square = work.multiply(&values[1], &values[1])?;
        let product = work.multiply(&values[0], &values[2])?;
        let product = work.multiply(&BigRational::from(4), &product)?;
        if square != product {
            return work.copy(values);
        }
        // Q=P'/2 has the original leading coefficient. Its support is still
        // checked independently; this formula alone confers no acceptance.
        let constant = work.divide(&values[1], &BigRational::from(2))?;
        work.charge(2, 128)?;
        work.scalar(&values[2])?;
        return Ok(vec![constant, values[2].clone()]);
    }
    if values.len() > MAX_COMPLEX_ROOT_DEGREE + 1 {
        // A directly metered remainder sequence avoids Yun's conservative
        // whole-batch growth precharge for a high-multiplicity source. This
        // only proposes Q=P/gcd(P,P'); independent support and multiplicity
        // checks below grant acceptance. Normalize each nonzero remainder to
        // limit coefficient swell without changing its root set.
        let mut derivative = work.zeros(values.len() - 1)?;
        for (power, value) in values.iter().enumerate().skip(1) {
            derivative[power - 1] = work.multiply(
                value,
                &BigRational::from_integer(BigInt::from(power as u64)),
            )?;
        }
        let mut left = work.copy(values)?;
        let mut right = derivative;
        while !right.iter().all(Zero::is_zero) {
            let (_, mut remainder) = work.division(&left, &right)?;
            if !remainder.iter().all(Zero::is_zero) {
                work.scalar(remainder.last().unwrap())?;
                let leading = remainder.last().unwrap().clone();
                for coefficient in &mut remainder {
                    *coefficient = work.divide(coefficient, &leading)?;
                }
            }
            left = right;
            right = remainder;
        }
        work.scalar(left.last().unwrap())?;
        let leading = left.last().unwrap().clone();
        for coefficient in &mut left {
            *coefficient = work.divide(coefficient, &leading)?;
        }
        let (source, remainder) = work.division(values, &left)?;
        if !remainder.iter().all(Zero::is_zero) {
            return Err(ComplexRootError::InvalidCertificate(
                "root source GCD remainder",
            ));
        }
        return Ok(source);
    }
    work.charge(1, 256)?;
    let polynomial = UnivariatePoly::new(Symbol::new("_fsym_complex_source"), work.copy(values)?);
    let proposal = metered_square_free_decomposition(&polynomial, work.meter)?;
    if proposal.factors.is_empty() || proposal.factors.len() >= values.len() {
        return Err(ComplexRootError::InvalidCertificate(
            "root source factor count",
        ));
    }
    let mut result = work.copy(&values[values.len() - 1..])?;
    for factor in proposal.factors {
        if factor.poly.coeffs.len() < 2
            || factor.poly.coeffs.len() > values.len()
            || factor.multiplicity == 0
            || factor.multiplicity >= values.len()
            || result.len() + factor.poly.coeffs.len() - 1 > values.len()
        {
            return Err(ComplexRootError::InvalidCertificate(
                "root source factor shape",
            ));
        }
        result = work.product(&result, &factor.poly.coeffs)?;
    }
    Ok(result)
}

fn insert(
    terms: &mut Terms,
    powers: Vec<u32>,
    value: BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.charge(1, 128)?;
    let value = if let Some(previous) = terms.get(&powers) {
        work.add(previous, &value)?
    } else {
        value
    };
    if value.is_zero() {
        terms.remove(&powers);
    } else {
        terms.insert(powers, value);
    }
    Ok(())
}

fn split_binomial(
    values: &[BigRational],
    variables: &[Symbol],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<[MultivariatePoly; 2]> {
    let mut parts = [Terms::new(), Terms::new()];
    for (degree, coefficient) in values.iter().enumerate() {
        let mut choose = 1u64;
        for imaginary in 0..=degree {
            let multiplier = BigRational::from_integer(BigInt::from(choose));
            let mut value = work.multiply(coefficient, &multiplier)?;
            if imaginary % 4 >= 2 {
                value = work.negate(&value)?;
            }
            insert(
                &mut parts[imaginary % 2],
                vec![(degree - imaginary) as u32, imaginary as u32],
                value,
                work,
            )?;
            if imaginary < degree {
                choose = choose * (degree - imaginary) as u64 / (imaginary + 1) as u64;
            }
        }
    }
    let [real, imaginary] = parts;
    work.charge(2, 512)?;
    Ok([
        MultivariatePoly::new(variables.to_vec(), real)?,
        MultivariatePoly::new(variables.to_vec(), imaginary)?,
    ])
}

/// Reference expansion by repeated multiplication with x+i*y, without
/// binomial coefficients or the generator's already constructed term maps.
fn split_horner(
    values: &[BigRational],
    variables: &[Symbol],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<[MultivariatePoly; 2]> {
    let mut parts = [Terms::new(), Terms::new()];
    for coefficient in values.iter().rev() {
        let mut next = [Terms::new(), Terms::new()];
        for (part, terms) in parts.iter().enumerate() {
            for (powers, value) in terms {
                work.charge(2, 32)?;
                let mut x = powers.clone();
                let mut y = powers.clone();
                x[0] += 1;
                y[1] += 1;
                work.scalar(value)?;
                insert(&mut next[part], x, value.clone(), work)?;
                let value = if part == 1 {
                    work.negate(value)?
                } else {
                    work.scalar(value)?;
                    value.clone()
                };
                insert(&mut next[1 - part], y, value, work)?;
            }
        }
        work.scalar(coefficient)?;
        insert(&mut next[0], vec![0, 0], coefficient.clone(), work)?;
        parts = next;
    }
    let [real, imaginary] = parts;
    work.charge(2, 512)?;
    Ok([
        MultivariatePoly::new(variables.to_vec(), real)?,
        MultivariatePoly::new(variables.to_vec(), imaginary)?,
    ])
}

fn verify_source(
    values: &[BigRational],
    representation: &VerifiedRealRurSystem,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    if representation.variables().len() != 2
        || representation.equations().len() != 2
        || representation.coordinates().len() != 2
        || representation.eliminant().len() < 2
        || representation.eliminant().len() > MAX_QUOTIENT_DEGREE + 1
        || representation.eliminant().last().is_some_and(Zero::is_zero)
        || representation
            .coordinates()
            .iter()
            .any(|c| c.is_empty() || c.len() > MAX_QUOTIENT_DEGREE)
        || representation.roots().intervals().len() > values.len() - 1
    {
        return Err(ComplexRootError::InvalidCertificate(
            "real representation dimensions",
        ));
    }
    // Recover Q from Re(Q(x+i*y)) at y=0, independently of the proposal.
    let mut source = work.zeros(values.len())?;
    for (powers, coefficient) in representation.equations()[0].terms() {
        if powers.len() != 2 || powers[0] as usize >= values.len() {
            return Err(ComplexRootError::InvalidCertificate("root source degree"));
        }
        if powers[1] == 0 {
            work.scalar(coefficient)?;
            source[powers[0] as usize] = coefficient.clone();
        }
    }
    trim(&mut source);
    if source.len() < 2
        || source.len() > MAX_COMPLEX_ROOT_DEGREE + 1
        || source.last() != values.last()
    {
        return Err(ComplexRootError::InvalidCertificate(
            "root source degree or original leading coefficient",
        ));
    }
    let expected = split_horner(&source, representation.variables(), work)?;
    if representation.equations() != expected {
        return Err(ComplexRootError::InvalidCertificate(
            "real equations do not represent the recovered complex root source",
        ));
    }
    if source != values {
        // Q | P and P | Q^deg(P) prove equal complex zero sets without
        // trusting Yun, factor multiplicities, or a square-freeness claim.
        // Retain the full forward multiplication identity. For the reverse
        // inclusion, the separate reference reducer computes Q^deg(P) mod P
        // without materializing a polynomial as large as degree 256.
        let (quotient, remainder) = work.division(values, &source)?;
        if !remainder.iter().all(Zero::is_zero) || work.product(&source, &quotient)? != values {
            return Err(ComplexRootError::InvalidCertificate(
                "root source does not divide the original polynomial",
            ));
        }
        let mut power = reference_remainder(&source, values, work)?;
        for _ in 1..values.len() - 1 {
            power = reference_modular_product(&power, &source, values, work)?;
        }
        if !power.iter().all(Zero::is_zero) {
            return Err(ComplexRootError::InvalidCertificate(
                "root source omits an original complex root",
            ));
        }
    }
    work.meter.checkpoint()?;
    Ok(())
}

fn compose_horner(
    values: &[BigRational],
    coordinates: &[Poly],
    modulus: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<[Poly; 2]> {
    let mut real = vec![BigRational::zero()];
    let mut imaginary = vec![BigRational::zero()];
    work.charge(2, 128)?;
    for value in values.iter().rev() {
        // The accepted RUR's parameter satisfies modulus=0. Reducing each
        // product preserves its value at every parameter root while keeping
        // degree below sixteen regardless of original multiplicity.
        let rr = work.product(&real, &coordinates[0])?;
        let ii = work.product(&imaginary, &coordinates[1])?;
        let ri = work.product(&real, &coordinates[1])?;
        let ir = work.product(&imaginary, &coordinates[0])?;
        let rr = work.division(&rr, modulus)?.1;
        let ii = work.division(&ii, modulus)?.1;
        let ri = work.division(&ri, modulus)?.1;
        let ir = work.division(&ir, modulus)?.1;
        real = work.sum(&rr, &ii, true)?;
        real[0] = work.add(&real[0], value)?;
        imaginary = work.sum(&ri, &ir, false)?;
    }
    trim(&mut real);
    Ok([real, imaginary])
}

fn vanish(
    parts: &[Poly; 2],
    representation: &VerifiedRealRurSystem,
    index: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<bool> {
    let real = real_root_polynomial_zero(representation.roots(), index, &parts[0], work.meter)?;
    let imaginary =
        real_root_polynomial_zero(representation.roots(), index, &parts[1], work.meter)?;
    Ok(real && imaginary)
}

fn propose_multiplicities(
    values: &[BigRational],
    representation: &VerifiedRealRurSystem,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<usize>> {
    let degree = values.len() - 1;
    let count = representation.roots().intervals().len();
    work.charge(count as u64 + 1, count as u64 * 8 + 8)?;
    let mut result = vec![0; count];
    let mut derivative = work.copy(values)?;
    for order in 0..=degree {
        let parts = compose_horner(
            &derivative,
            representation.coordinates(),
            representation.eliminant(),
            work,
        )?;
        for (index, multiplicity) in result.iter_mut().enumerate() {
            if *multiplicity == 0 && !vanish(&parts, representation, index, work)? {
                if order == 0 {
                    return Err(ComplexRootError::InvalidCertificate(
                        "original complex residual is nonzero",
                    ));
                }
                *multiplicity = order;
            }
        }
        if order > 0 && result.iter().all(|&m| m > 0) {
            break;
        }
        let mut next = work.zeros(derivative.len().saturating_sub(1).max(1))?;
        for (power, value) in derivative.iter().enumerate().skip(1) {
            next[power - 1] = work.multiply(
                value,
                &BigRational::from_integer(BigInt::from(power as u64)),
            )?;
        }
        derivative = next;
    }
    Ok(result)
}

/// Coefficients of P(z+t), so entry k is P^(k)(z)/k!. Over QQ(i),
/// division by the nonzero integer k! preserves the vanishing order exactly.
/// Descending updates preserve the previous jet, and the separate streaming
/// reducer avoids sharing the generator's product/division algorithm.
fn reference_taylor_jet(
    values: &[BigRational],
    order: usize,
    coordinates: &[Poly],
    modulus: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<[Poly; 2]>> {
    if order >= values.len() || coordinates.len() != 2 {
        return Err(ComplexRootError::InvalidCertificate("derivative jet shape"));
    }
    work.charge(order as u64 + 1, (order as u64 + 1) * 64)?;
    let mut jet = Vec::with_capacity(order + 1);
    for _ in 0..=order {
        jet.push([work.zeros(1)?, work.zeros(1)?]);
    }
    for (processed, coefficient) in values.iter().rev().enumerate() {
        for index in (0..=order.min(processed)).rev() {
            let rr = reference_modular_product(&jet[index][0], &coordinates[0], modulus, work)?;
            let ii = reference_modular_product(&jet[index][1], &coordinates[1], modulus, work)?;
            let ri = reference_modular_product(&jet[index][0], &coordinates[1], modulus, work)?;
            let ir = reference_modular_product(&jet[index][1], &coordinates[0], modulus, work)?;
            let mut real = work.sum(&rr, &ii, true)?;
            let mut imaginary = work.sum(&ri, &ir, false)?;
            if index == 0 {
                real[0] = work.add(&real[0], coefficient)?;
            } else {
                real = work.sum(&real, &jet[index - 1][0], false)?;
                imaginary = work.sum(&imaginary, &jet[index - 1][1], false)?;
            }
            jet[index] = [real, imaginary];
        }
    }
    Ok(jet)
}

/// Independently check the original complex source and every proposed
/// multiplicity against an already accepted real-system representation.
/// `multiplicities` follows exact RUR parameter order, before display sorting.
pub fn verify_complex_root_multiplicities(
    values: &[BigRational],
    representation: &VerifiedRealRurSystem,
    multiplicities: &[usize],
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    let mut capped = Capped {
        inner: meter,
        used: [0; 3],
    };
    let mut work = Work { meter: &mut capped };
    let polynomial = input(values, &mut work)?;
    verify_source(&polynomial, representation, &mut work)?;
    let degree = polynomial.len() - 1;
    if multiplicities.len() != representation.roots().intervals().len()
        || multiplicities.iter().any(|&m| m == 0 || m > degree)
        || multiplicities.iter().sum::<usize>() != degree
    {
        return Err(ComplexRootError::InvalidCertificate(
            "incomplete or invalid original multiplicities",
        ));
    }
    let jet = reference_taylor_jet(
        &polynomial,
        multiplicities.iter().copied().max().unwrap_or(0),
        representation.coordinates(),
        representation.eliminant(),
        &mut work,
    )?;
    for (order, parts) in jet.iter().enumerate() {
        for (index, &multiplicity) in multiplicities.iter().enumerate() {
            if order <= multiplicity
                && vanish(parts, representation, index, &mut work)? != (order < multiplicity)
            {
                return Err(ComplexRootError::InvalidCertificate(
                    "original derivative does not establish the proposed multiplicity",
                ));
            }
        }
    }
    work.meter.checkpoint()?;
    Ok(())
}

fn coordinate_expression(
    values: &[BigRational],
    variable: &Symbol,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Expr> {
    let values = work.copy(values)?;
    work.charge(
        values.len() as u64 * 4,
        values.len() as u64 * (256 + variable.name.len() as u64),
    )?;
    let mut terms = Vec::new();
    for (power, coefficient) in values.into_iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        let coefficient = Expr::Rational(coefficient);
        let term = match power {
            0 => coefficient,
            1 => Expr::Mul(vec![coefficient, Expr::Sym(variable.clone())]),
            _ => Expr::Mul(vec![
                coefficient,
                Expr::Pow(
                    Arc::new(Expr::Sym(variable.clone())),
                    Arc::new(Expr::from_i64(power as i64)),
                ),
            ]),
        };
        terms.push(term);
    }
    Ok(match terms.len() {
        0 => Expr::from_i64(0),
        1 => terms.pop().unwrap(),
        _ => Expr::Add(terms),
    })
}

fn decimal_value(text: &str, work: &mut Work<'_, impl BudgetMeter>) -> Result<BigRational> {
    if text == "0" {
        return Ok(BigRational::zero());
    }
    if text.len() > MAX_COMPLEX_ROOT_DIGITS as usize + 64 {
        return Err(ComplexRootError::ResourceLimit("generated decimal length"));
    }
    let (mantissa, exponent) = text
        .split_once('e')
        .ok_or(ComplexRootError::InvalidCertificate(
            "generated decimal exponent",
        ))?;
    let exponent = exponent
        .parse::<i64>()
        .map_err(|_| ComplexRootError::InvalidCertificate("generated decimal exponent"))?;
    let fractional = mantissa.split_once('.').map_or(0, |(_, tail)| tail.len());
    let exponent = exponent
        .checked_sub(fractional as i64)
        .ok_or(ComplexRootError::ResourceLimit("decimal exponent"))?;
    let power = u32::try_from(exponent.unsigned_abs())
        .map_err(|_| ComplexRootError::ResourceLimit("decimal exponent"))?;
    if u64::from(power) * 4 > MAX_WORK_BITS {
        return Err(ComplexRootError::ResourceLimit("decimal exponent bits"));
    }
    work.charge(
        (u64::from(power) + 1) * 8,
        (u64::from(power) + 1) * 8 + text.len() as u64 * 2,
    )?;
    let mantissa = BigInt::parse_bytes(mantissa.replace('.', "").as_bytes(), 10).ok_or(
        ComplexRootError::InvalidCertificate("generated decimal mantissa"),
    )?;
    let scale = BigInt::from(10).pow(power);
    let result = if exponent >= 0 {
        BigRational::from_integer(mantissa * scale)
    } else {
        BigRational::new(mantissa, scale)
    };
    work.scalar(&result)?;
    Ok(result)
}

/// Produce the complete root set of a nonzero rational polynomial, with
/// original multiplicities and correctly rounded component decimals.
///
/// Coefficients are ascending. Original degree <=64, reduced source degree
/// <=4, coefficient height <=4096 bits and precision 1..=512 are admitted by
/// the unsplit path. Larger reduced sources require a bounded rational
/// decomposition into factors of degree <=4 and coefficients <=2048 bits.
/// All preexisting factorization/RUR/algebraic limits apply. Every
/// phase uses cumulative separate caller meters. Failure returns no partial
/// list, and no binary64 approximation or numerical cleanup is used.
pub fn metered_complex_root_decimals(
    values: &[BigRational],
    digits: u32,
    generator_meter: &mut impl BudgetMeter,
    verifier_meter: &mut impl BudgetMeter,
) -> Result<VerifiedComplexRoots> {
    let mut generator = Capped {
        inner: generator_meter,
        used: [0; 3],
    };
    let mut verifier = Capped {
        inner: verifier_meter,
        used: [0; 3],
    };
    generator.checkpoint()?;
    verifier.checkpoint()?;
    if !(1..=MAX_COMPLEX_ROOT_DIGITS).contains(&digits) {
        return Err(ComplexRootError::InvalidPrecision);
    }
    let polynomial = input(
        values,
        &mut Work {
            meter: &mut generator,
        },
    )?;
    let original = Work {
        meter: &mut generator,
    }
    .copy(values)?;
    if polynomial.len() == 1 {
        generator.checkpoint()?;
        verifier.checkpoint()?;
        return Ok(VerifiedComplexRoots {
            coefficients: original,
            precision: digits,
            representations: Vec::new(),
            roots: Vec::new(),
        });
    }
    let root_source = propose_root_source(
        &polynomial,
        &mut Work {
            meter: &mut generator,
        },
    )?;
    if root_source.len() < 2 {
        return Err(ComplexRootError::InvalidCertificate(
            "nonconstant polynomial has an empty reduced root source",
        ));
    }
    if root_source.len() > MAX_COMPLEX_ROOT_DEGREE + 1 {
        return compose_factor_roots(
            original,
            &polynomial,
            &root_source,
            digits,
            &mut generator,
            &mut verifier,
        );
    }
    let (component, roots) = solve_component(
        &polynomial,
        &root_source,
        digits,
        0,
        1,
        &mut generator,
        &mut verifier,
    )?;
    Work {
        meter: &mut generator,
    }
    .charge(1, 512)?;
    finish_result(
        original,
        digits,
        vec![component],
        roots,
        &mut generator,
        &mut verifier,
    )
}

type RootWithKeys = (VerifiedComplexRoot, BigRational, BigRational);

#[allow(clippy::too_many_arguments)]
fn solve_component(
    polynomial: &[BigRational],
    root_source: &[BigRational],
    digits: u32,
    representation_index: usize,
    factor_multiplicity: usize,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<(VerifiedComplexRootFactor, Vec<RootWithKeys>)> {
    Work { meter: generator }.charge(2, 512)?;
    let variables = [
        Symbol::new("_fsym_complex_real"),
        Symbol::new("_fsym_complex_imaginary"),
    ];
    let sources = split_binomial(root_source, &variables, &mut Work { meter: generator })?;
    // Account for coefficient storage and expression nodes before converting
    // either source; fixed-size estimates alone miss large rational inputs.
    for source in &sources {
        let mut work = Work { meter: generator };
        work.charge(2, 512)?;
        for coefficient in source.terms().values() {
            work.charge(64, 2048)?;
            work.scalar(coefficient)?;
        }
    }
    let equations = [sources[0].to_expr()?, sources[1].to_expr()?];
    let representation =
        metered_solve_real_rur_system(&equations, &variables, generator, verifier)?
            .ok_or(ComplexRootError::UnsupportedRepresentation)?;
    verify_source(polynomial, &representation, &mut Work { meter: verifier })?;
    let multiplicities =
        propose_multiplicities(polynomial, &representation, &mut Work { meter: generator })?;
    verify_complex_root_multiplicities(polynomial, &representation, &multiplicities, verifier)?;
    let real_expression = coordinate_expression(
        &representation.coordinates()[0],
        representation.parameter(),
        &mut Work { meter: generator },
    )?;
    let imaginary_expression = coordinate_expression(
        &representation.coordinates()[1],
        representation.parameter(),
        &mut Work { meter: generator },
    )?;
    Work { meter: generator }.charge(
        multiplicities.len() as u64,
        multiplicities.len() as u64 * 512,
    )?;
    let mut roots = Vec::with_capacity(multiplicities.len());
    for (index, multiplicity) in multiplicities.into_iter().enumerate() {
        let real = metered_evaluate_real_algebraic(
            &real_expression,
            representation.parameter(),
            representation.eliminant(),
            index,
            digits,
            generator,
            verifier,
        )?
        .ok_or(ComplexRootError::InvalidCertificate(
            "real coordinate grammar",
        ))?;
        let imaginary = metered_evaluate_real_algebraic(
            &imaginary_expression,
            representation.parameter(),
            representation.eliminant(),
            index,
            digits,
            generator,
            verifier,
        )?
        .ok_or(ComplexRootError::InvalidCertificate(
            "imaginary coordinate grammar",
        ))?;
        let real_key = decimal_value(real.decimal(), &mut Work { meter: generator })?;
        let imaginary_key = decimal_value(imaginary.decimal(), &mut Work { meter: generator })?;
        roots.push((
            VerifiedComplexRoot {
                representation_index,
                parameter_index: index,
                multiplicity: multiplicity * factor_multiplicity,
                real,
                imaginary,
            },
            real_key,
            imaginary_key,
        ));
    }
    let coefficients = Work { meter: generator }.copy(polynomial)?;
    Work { meter: generator }.charge(1, 512)?;
    Ok((
        VerifiedComplexRootFactor {
            coefficients,
            multiplicity: factor_multiplicity,
            representation,
        },
        roots,
    ))
}

/// Verify ownership after composing accepted factor receipts. A parameter
/// index without its factor index would alias unrelated RURs; checking both
/// receipt sources and exact coordinate expressions prevents that rebinding.
fn verify_factor_owners(
    representations: &[VerifiedComplexRootFactor],
    roots: &[RootWithKeys],
    digits: u32,
    degree: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    if representations.is_empty()
        || representations.len() > degree
        || roots.is_empty()
        || roots.len() > degree
        || degree > MAX_COMPLEX_ROOT_INPUT_DEGREE
    {
        return Err(ComplexRootError::InvalidCertificate(
            "factor root collection shape",
        ));
    }
    let mut weighted_degree = 0;
    for (component_index, component) in representations.iter().enumerate() {
        let representation = &component.representation;
        if component.coefficients.len() < 2
            || component.coefficients.len() > MAX_COMPLEX_ROOT_DEGREE + 1
            || component.multiplicity == 0
            || component.multiplicity > degree
            || representation.roots().intervals().len() != component.coefficients.len() - 1
        {
            return Err(ComplexRootError::InvalidCertificate(
                "factor root completeness",
            ));
        }
        weighted_degree += (component.coefficients.len() - 1) * component.multiplicity;
        if weighted_degree > degree {
            return Err(ComplexRootError::InvalidCertificate(
                "factor root multiplicities",
            ));
        }
        verify_source(&component.coefficients, representation, work)?;
        let expressions = [
            coordinate_expression(
                &representation.coordinates()[0],
                representation.parameter(),
                work,
            )?,
            coordinate_expression(
                &representation.coordinates()[1],
                representation.parameter(),
                work,
            )?,
        ];
        let mut count = 0;
        for (position, (root, _, _)) in roots.iter().enumerate() {
            work.charge(1, 64)?;
            if root.representation_index != component_index {
                continue;
            }
            count += 1;
            if root.parameter_index >= representation.roots().intervals().len()
                || root.multiplicity != component.multiplicity
            {
                return Err(ComplexRootError::InvalidCertificate(
                    "factor root index or multiplicity",
                ));
            }
            for (previous, _, _) in &roots[..position] {
                work.charge(1, 64)?;
                if previous.representation_index == component_index
                    && previous.parameter_index == root.parameter_index
                {
                    return Err(ComplexRootError::InvalidCertificate(
                        "duplicate factor root",
                    ));
                }
            }
            for (value, expression) in [&root.real, &root.imaginary].into_iter().zip(&expressions) {
                for coefficient in value.defining_polynomial() {
                    work.scalar(coefficient)?;
                }
                if value.index() != root.parameter_index
                    || value.variable() != representation.parameter()
                    || value.defining_polynomial() != representation.eliminant()
                    || value.expression() != expression
                    || value.precision() != digits
                {
                    return Err(ComplexRootError::InvalidCertificate(
                        "algebraic component has a different RUR owner",
                    ));
                }
            }
        }
        if count != representation.roots().intervals().len() {
            return Err(ComplexRootError::InvalidCertificate("missing factor roots"));
        }
    }
    if weighted_degree != degree
        || roots
            .iter()
            .any(|(root, _, _)| root.representation_index >= representations.len())
    {
        return Err(ComplexRootError::InvalidCertificate(
            "incomplete factor root ownership",
        ));
    }
    work.meter.checkpoint()?;
    Ok(())
}

fn compose_factor_roots(
    original: Poly,
    polynomial: &[BigRational],
    root_source: &[BigRational],
    digits: u32,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedComplexRoots> {
    Work { meter: generator }.charge(1, 256)?;
    let variable = Symbol::new("_fsym_complex_source");
    let proposal = propose_factorization(
        polynomial,
        root_source,
        &variable,
        &mut Work { meter: generator },
    )?;
    verify_complex_root_factorization(polynomial, &variable, &proposal, verifier)?;
    let distinct_degree: usize = proposal
        .factors
        .iter()
        .map(|factor| factor.poly.coeffs.len() - 1)
        .sum();
    Work { meter: generator }.charge(
        (proposal.factors.len() + distinct_degree + 1) as u64,
        (proposal.factors.len() + distinct_degree + 1) as u64 * 512,
    )?;
    let mut representations = Vec::with_capacity(proposal.factors.len());
    let mut roots = Vec::with_capacity(distinct_degree);
    // Both references are the same outer capped meters used for source
    // reduction and factor generation. Neither intrinsic nor caller budgets
    // restart for a later factor; any error aborts the entire composition.
    for (index, factor) in proposal.factors.into_iter().enumerate() {
        let (component, component_roots) = solve_component(
            &factor.poly.coeffs,
            &factor.poly.coeffs,
            digits,
            index,
            factor.multiplicity,
            generator,
            verifier,
        )?;
        representations.push(component);
        roots.extend(component_roots);
    }
    verify_factor_owners(
        &representations,
        &roots,
        digits,
        polynomial.len() - 1,
        &mut Work { meter: verifier },
    )?;
    finish_result(
        original,
        digits,
        representations,
        roots,
        generator,
        verifier,
    )
}

fn finish_result(
    original: Poly,
    digits: u32,
    representations: Vec<VerifiedComplexRootFactor>,
    mut roots: Vec<RootWithKeys>,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedComplexRoots> {
    // A fallible insertion sort keeps exact numeric comparisons metered.
    for position in 1..roots.len() {
        let mut index = position;
        while index > 0 {
            let left = &roots[index - 1];
            let right = &roots[index];
            let mut ordering = right.0.is_real().cmp(&left.0.is_real());
            if ordering == Ordering::Equal {
                Work { meter: generator }.binary(&left.1, &right.1)?;
                ordering = left.1.cmp(&right.1);
            }
            if ordering == Ordering::Equal {
                Work { meter: generator }.binary(&left.2, &right.2)?;
                ordering = left.2.cmp(&right.2);
            }
            if ordering != Ordering::Greater {
                break;
            }
            roots.swap(index - 1, index);
            index -= 1;
        }
    }
    Work { meter: generator }.charge(roots.len() as u64 + 1, roots.len() as u64 * 256 + 128)?;
    let result = VerifiedComplexRoots {
        coefficients: original,
        precision: digits,
        representations,
        roots: roots.into_iter().map(|(root, _, _)| root).collect(),
    };
    generator.checkpoint()?;
    verifier.checkpoint()?;
    Ok(result)
}

#[cfg(test)]
mod factor_ownership_tests {
    use super::*;
    use fsym_budget::Unbounded;

    fn reject(result: &VerifiedComplexRoots) {
        let roots: Vec<_> = result
            .roots
            .iter()
            .cloned()
            .map(|root| (root, BigRational::zero(), BigRational::zero()))
            .collect();
        assert!(
            verify_factor_owners(
                &result.representations,
                &roots,
                result.precision,
                6,
                &mut Work {
                    meter: &mut Unbounded
                }
            )
            .is_err()
        );
    }

    #[test]
    fn factorwise_reference_rejects_rebound_rur_owners_and_missing_roots() {
        // (x^2+1)(x^2+2)(x^2+3), using literal independently expanded input.
        let original: Vec<_> = [6, 0, 11, 0, 6, 0, 1]
            .into_iter()
            .map(BigRational::from)
            .collect();
        let accepted =
            metered_complex_root_decimals(&original, 12, &mut Unbounded, &mut Unbounded).unwrap();
        let first = 0;
        let other = accepted
            .roots
            .iter()
            .position(|root| {
                root.representation_index != accepted.roots[first].representation_index
            })
            .unwrap();
        let mut swapped_indices = accepted.clone();
        let owner = swapped_indices.roots[first].representation_index;
        swapped_indices.roots[first].representation_index =
            swapped_indices.roots[other].representation_index;
        swapped_indices.roots[other].representation_index = owner;
        reject(&swapped_indices);

        let mut foreign_coordinate = accepted.clone();
        foreign_coordinate.roots[first].imaginary =
            foreign_coordinate.roots[other].imaginary.clone();
        reject(&foreign_coordinate);

        let mut swapped_representations = accepted.clone();
        let other_representation = swapped_representations.representations[1]
            .representation
            .clone();
        swapped_representations.representations[1].representation = swapped_representations
            .representations[0]
            .representation
            .clone();
        swapped_representations.representations[0].representation = other_representation;
        reject(&swapped_representations);

        let mut duplicate = accepted.clone();
        duplicate.roots[first] = duplicate.roots[other].clone();
        reject(&duplicate);
        let mut wrong_multiplicity = accepted.clone();
        wrong_multiplicity.roots[first].multiplicity += 1;
        reject(&wrong_multiplicity);
        let mut wrong_index = accepted.clone();
        wrong_index.roots[first].parameter_index = usize::MAX;
        reject(&wrong_index);
        let mut missing = accepted;
        missing.roots.pop();
        reject(&missing);
    }
}
