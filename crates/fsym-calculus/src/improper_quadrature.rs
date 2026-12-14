//! Certified improper quadrature of rational and rational-exponential sources.
//!
//! Each infinite tail is mapped exactly onto `[0, 1]`. An independent kernel
//! checker establishes the substitution and continuous endpoint extension;
//! the existing proper quadrature checker then establishes the enclosure.
//! Original held inverse guards are checked on the entire original domain,
//! including every finite anchor. No principal values, removable source holes,
//! singular finite endpoints, or conditional convergence are inferred.
//!
//! This initial lane admits rational coefficients and degree at most 32, with
//! at least quadratic decay at infinity (or a domain-defined zero source).
//! A whole-line integral is split at zero. Each phase retains one cumulative
//! caller meter and a 200M-step / 512MiB / 2M-allocation intrinsic envelope.
//!
//! Rationally weighted polynomial exponentials instead use finite prefixes
//! and independently proved absolute tail bounds. Their original amplitude,
//! exponent and all held guards remain part of the accepted statement.

mod exponential;
pub use exponential::{ExponentialIntegralPieceWitness, ExponentialQuadratureWitness};

use crate::quadrature::{QuadratureOptions, propose_integral_enclosure};
use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{
    BallError, BigRational, Expr, MAX_QUADRATURE_INTERVALS, QuadratureError, QuadratureWitness,
    RealBall, Symbol, validate_integral_request, verify_integral_enclosure,
};
use fsym_polys::{
    MultivariatePoly, PolyError, RationalSourceCertificate, propose_rational_source,
    verify_rational_source,
};
use fsym_proof_kernel::exponential_tail::ExponentialTailError;
use fsym_proof_kernel::rational_compactification::{
    MAX_COMPACTIFICATION_DEGREE, MAX_COMPACTIFICATION_INPUT_BITS, RationalCompactificationError,
    RationalTailDirection, verify_rational_tail_compactification,
};
use fsym_proof_kernel::rational_definite::{
    RationalDefiniteIntegralVerificationError, verify_rational_integral_domain,
};
use num_traits::{One, Signed, Zero};
use std::mem::size_of;
use std::sync::Arc;
use thiserror::Error;

pub use fsym_proof_kernel::rational_definite::RationalIntegralEndpoint as ImproperIntegralEndpoint;

const MAX_STEPS: u64 = 200_000_000;
const MAX_MEMORY: u64 = 512 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 2_000_000;
const MAX_SUM_BITS: u64 = 262_144;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImproperIntegralPieceWitness {
    pub compactified_source: Expr,
    pub quadrature: QuadratureWitness,
}

/// Untrusted, bounded in-process proposal; neither a portable artifact nor an
/// accepted receipt. Rechecking binds all pieces to the receiver's held source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RationalImproperQuadratureWitness {
    pub rational_source: RationalSourceCertificate,
    pub pieces: Vec<ImproperIntegralPieceWitness>,
}

/// Distinct proof obligations for rational compactification and exponential
/// tail truncation. Neither variant can be admitted through the other checker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImproperQuadratureWitness {
    Rational(RationalImproperQuadratureWitness),
    Exponential(ExponentialQuadratureWitness),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImproperIntegralEnclosureReceipt {
    integrand: Expr,
    variable: Symbol,
    lower: ImproperIntegralEndpoint,
    upper: ImproperIntegralEndpoint,
    absolute_tolerance: BigRational,
    enclosure: RealBall,
    witness: ImproperQuadratureWitness,
}

impl ImproperIntegralEnclosureReceipt {
    pub fn integrand(&self) -> &Expr {
        &self.integrand
    }
    pub fn variable(&self) -> &Symbol {
        &self.variable
    }
    pub fn lower(&self) -> &ImproperIntegralEndpoint {
        &self.lower
    }
    pub fn upper(&self) -> &ImproperIntegralEndpoint {
        &self.upper
    }
    pub fn absolute_tolerance(&self) -> &BigRational {
        &self.absolute_tolerance
    }
    pub fn enclosure(&self) -> &RealBall {
        &self.enclosure
    }
    pub fn witness(&self) -> &ImproperQuadratureWitness {
        &self.witness
    }
    pub fn piece_count(&self) -> usize {
        match &self.witness {
            ImproperQuadratureWitness::Rational(witness) => witness.pieces.len(),
            ImproperQuadratureWitness::Exponential(witness) => witness.pieces.len(),
        }
    }
    /// Finite quadrature cells: compactified cells for rational sources, or
    /// finite-prefix cells for exponential sources. Analytic tails add no cells.
    pub fn interval_count(&self) -> usize {
        match &self.witness {
            ImproperQuadratureWitness::Rational(witness) => witness
                .pieces
                .iter()
                .map(|piece| piece.quadrature.partition.len() - 1)
                .sum(),
            ImproperQuadratureWitness::Exponential(witness) => witness
                .pieces
                .iter()
                .map(|piece| piece.quadrature.partition.len() - 1)
                .sum(),
        }
    }
    pub fn precision_digits(&self) -> u32 {
        match &self.witness {
            ImproperQuadratureWitness::Rational(witness) => {
                witness.pieces[0].quadrature.precision_digits
            }
            ImproperQuadratureWitness::Exponential(witness) => {
                witness.pieces[0].quadrature.precision_digits
            }
        }
    }
}

#[derive(Debug, Error)]
pub enum ImproperQuadratureError {
    #[error("invalid improper integral request: {0}")]
    InvalidRequest(&'static str),
    #[error("invalid improper integral witness: {0}")]
    InvalidWitness(&'static str),
    #[error("improper quadrature resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("{0}")]
    Source(#[from] PolyError),
    #[error("{0}")]
    Domain(#[source] RationalDefiniteIntegralVerificationError),
    #[error("{0}")]
    Compactification(#[from] RationalCompactificationError),
    #[error("{0}")]
    Exponential(#[source] ExponentialTailError),
    #[error("{0}")]
    Quadrature(#[from] QuadratureError),
    #[error("{0}")]
    Meter(#[from] MeterError),
    #[error("{0}")]
    Arithmetic(#[from] RationalArithmeticError),
    #[error("{0}")]
    Ball(#[from] BallError),
}

impl From<ExponentialTailError> for ImproperQuadratureError {
    fn from(error: ExponentialTailError) -> Self {
        match error {
            // Preserve operational refusal typing at the public boundary;
            // unsupported mathematical families remain exponential errors.
            ExponentialTailError::ResourceLimit(reason) => Self::ResourceLimit(reason),
            error => Self::Exponential(error),
        }
    }
}

impl From<RationalDefiniteIntegralVerificationError> for ImproperQuadratureError {
    fn from(error: RationalDefiniteIntegralVerificationError) -> Self {
        match error {
            // The older domain error uses transparent wrappers, so its
            // Error::source chain alone does not retain a leaf meter error.
            RationalDefiniteIntegralVerificationError::Meter(error)
            | RationalDefiniteIntegralVerificationError::Arithmetic(
                RationalArithmeticError::Meter(error),
            ) => Self::Meter(error),
            error => Self::Domain(error),
        }
    }
}

type Result<T> = std::result::Result<T, ImproperQuadratureError>;

/// One cumulative envelope covers source reduction, every domain obligation,
/// every tail, arithmetic, and retained receipt storage. Capturing the first
/// meter failure also preserves its type across legacy polynomial errors.
struct Work<'a, M> {
    meter: &'a mut M,
    steps: u64,
    memory: u64,
    allocations: u64,
    failure: Option<MeterError>,
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M) -> Self {
        Self {
            meter,
            steps: 0,
            memory: 0,
            allocations: 0,
            failure: None,
        }
    }

    fn tick(&mut self, amount: u64) -> Result<()> {
        self.checkpoint()?;
        self.charge(Dimension::ComputeSteps, amount.max(1))?;
        Ok(())
    }

    fn reserve(&mut self, bytes: u64, allocations: u64) -> Result<()> {
        self.checkpoint()?;
        self.charge_batch(&[
            (Dimension::MemoryBytes, bytes.max(1)),
            (Dimension::AllocationCount, allocations.max(1)),
        ])?;
        Ok(())
    }

    fn source_error(&self, error: PolyError) -> ImproperQuadratureError {
        self.failure.map_or(
            ImproperQuadratureError::Source(error),
            ImproperQuadratureError::Meter,
        )
    }

    fn scalar_copy(&mut self, value: &BigRational) -> Result<BigRational> {
        self.reserve(scalar_storage(value), 2)?;
        Ok(value.clone())
    }
}

impl<M: BudgetMeter> BudgetMeter for Work<'_, M> {
    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        self.meter
            .checkpoint()
            .inspect_err(|error| self.failure = Some(*error))
    }

    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let mut steps = self.steps;
        let mut memory = self.memory;
        let mut allocations = self.allocations;
        for &(dimension, amount) in charges {
            let (counter, cap) = match dimension {
                Dimension::ComputeSteps => (&mut steps, MAX_STEPS),
                Dimension::MemoryBytes => (&mut memory, MAX_MEMORY),
                Dimension::AllocationCount => (&mut allocations, MAX_ALLOCATIONS),
                _ => continue,
            };
            let remaining = cap.saturating_sub(*counter);
            if amount > remaining {
                let error = MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                });
                self.failure = Some(error);
                return Err(error);
            }
            *counter += amount;
        }
        self.meter
            .charge_batch(charges)
            .inspect_err(|error| self.failure = Some(*error))?;
        self.steps = steps;
        self.memory = memory;
        self.allocations = allocations;
        Ok(())
    }
}

fn scalar_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn scalar_storage(value: &BigRational) -> u64 {
    size_of::<BigRational>() as u64 + 2 * scalar_bits(value).div_ceil(8)
}

struct Tail {
    anchor: BigRational,
    direction: RationalTailDirection,
}

fn plan(
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(bool, Vec<Tail>)> {
    use ImproperIntegralEndpoint::{Finite, NegativeInfinity, PositiveInfinity};
    work.tick(1)?;
    validate_integral_request(&BigRational::zero(), &BigRational::one(), tolerance)?;
    for endpoint in [lower, upper] {
        if let Finite(value) = endpoint {
            if scalar_bits(value) > MAX_COMPACTIFICATION_INPUT_BITS || !value.denom().is_positive()
            {
                return Err(ImproperQuadratureError::ResourceLimit(
                    "finite anchor exceeds 4096 bits",
                ));
            }
        }
    }
    let reversed = match (lower, upper) {
        (Finite(_), Finite(_)) => {
            return Err(ImproperQuadratureError::InvalidRequest(
                "use proper quadrature for two finite endpoints",
            ));
        }
        (NegativeInfinity, NegativeInfinity) | (PositiveInfinity, PositiveInfinity) => {
            return Err(ImproperQuadratureError::InvalidRequest(
                "equal infinite endpoints do not define an integral",
            ));
        }
        (PositiveInfinity, _) | (_, NegativeInfinity) => true,
        _ => false,
    };
    let (start, end) = if reversed {
        (upper, lower)
    } else {
        (lower, upper)
    };
    work.reserve(2 * size_of::<Tail>() as u64, 1)?;
    let tails = match (start, end) {
        (Finite(anchor), PositiveInfinity) => vec![Tail {
            anchor: work.scalar_copy(anchor)?,
            direction: RationalTailDirection::Right,
        }],
        (NegativeInfinity, Finite(anchor)) => vec![Tail {
            anchor: work.scalar_copy(anchor)?,
            direction: RationalTailDirection::Left,
        }],
        (NegativeInfinity, PositiveInfinity) => vec![
            Tail {
                anchor: BigRational::zero(),
                direction: RationalTailDirection::Left,
            },
            Tail {
                anchor: BigRational::zero(),
                direction: RationalTailDirection::Right,
            },
        ],
        _ => {
            return Err(ImproperQuadratureError::InvalidRequest(
                "unsupported endpoint ordering",
            ));
        }
    };
    Ok((reversed, tails))
}

fn dense(
    polynomial: &MultivariatePoly,
    variable: &Symbol,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<BigRational>> {
    work.tick(1)?;
    if polynomial.generators() != std::slice::from_ref(variable)
        || polynomial.terms().len() > MAX_COMPACTIFICATION_DEGREE + 1
    {
        return Err(ImproperQuadratureError::ResourceLimit(
            "source must have one typed variable and degree at most 32",
        ));
    }
    let mut degree = 0;
    for (powers, coefficient) in polynomial.terms() {
        work.tick(1)?;
        if powers.len() != 1
            || powers[0] as usize > MAX_COMPACTIFICATION_DEGREE
            || scalar_bits(coefficient) > MAX_COMPACTIFICATION_INPUT_BITS
        {
            return Err(ImproperQuadratureError::ResourceLimit(
                "rational source degree or coefficient height limit",
            ));
        }
        degree = degree.max(powers[0] as usize);
    }
    work.reserve(
        (degree + 1) as u64 * (size_of::<BigRational>() as u64 + 16),
        (2 * degree + 3) as u64,
    )?;
    let mut values = vec![BigRational::zero(); degree + 1];
    for (powers, coefficient) in polynomial.terms() {
        values[powers[0] as usize] = work.scalar_copy(coefficient)?;
    }
    Ok(values)
}

#[allow(clippy::too_many_arguments)]
fn check_domains(
    denominator: &[BigRational],
    guards: &[MultivariatePoly],
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tails: &[Tail],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    fn check(
        polynomial: &[BigRational],
        lower: &ImproperIntegralEndpoint,
        upper: &ImproperIntegralEndpoint,
        tails: &[Tail],
        work: &mut Work<'_, impl BudgetMeter>,
    ) -> Result<()> {
        verify_rational_integral_domain(polynomial, lower, upper, work)?;
        for tail in tails {
            let endpoint = ImproperIntegralEndpoint::Finite(work.scalar_copy(&tail.anchor)?);
            // The generic Sturm checker excludes open-interval roots. A
            // degenerate finite domain separately proves the anchor nonzero.
            verify_rational_integral_domain(polynomial, &endpoint, &endpoint, work)?;
        }
        Ok(())
    }
    check(denominator, lower, upper, tails, work)?;
    for guard in guards {
        let coefficients = dense(guard, variable, work)?;
        check(&coefficients, lower, upper, tails, work)?;
    }
    Ok(())
}

fn variable_power(
    variable: &Symbol,
    power: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Expr> {
    work.tick(1)?;
    work.reserve(
        3 * size_of::<Expr>() as u64 + variable.name.len() as u64 + 48,
        5,
    )?;
    Ok(if power == 0 {
        Expr::from_i64(1)
    } else if power == 1 {
        Expr::Sym(variable.clone())
    } else {
        Expr::Pow(
            Arc::new(Expr::Sym(variable.clone())),
            Arc::new(Expr::from_i64(power as i64)),
        )
    })
}

fn homogeneous(
    coefficients: &[BigRational],
    variable: &Symbol,
    affine: &Arc<Expr>,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Expr> {
    if coefficients.len() == 1 && coefficients[0].is_zero() {
        work.reserve(size_of::<Expr>() as u64 + 8, 1)?;
        return Ok(Expr::from_i64(0));
    }
    work.reserve(
        (coefficients.len() + 1) as u64 * size_of::<Expr>() as u64,
        1,
    )?;
    let mut terms = Vec::with_capacity(coefficients.len());
    for (index, coefficient) in coefficients.iter().enumerate() {
        work.tick(1)?;
        if coefficient.is_zero() {
            continue;
        }
        work.reserve(6 * size_of::<Expr>() as u64 + 48, 4)?;
        let mut factors = Vec::with_capacity(3);
        if !coefficient.is_one() {
            factors.push(Expr::Rational(work.scalar_copy(coefficient)?));
        }
        let t_degree = coefficients.len() - 1 - index;
        if t_degree != 0 {
            factors.push(variable_power(variable, t_degree, work)?);
        }
        if index == 1 {
            reserve_expression(affine, work, 0, &mut 0)?;
            factors.push(affine.as_ref().clone());
        } else if index > 1 {
            factors.push(Expr::Pow(
                Arc::clone(affine),
                Arc::new(Expr::from_i64(index as i64)),
            ));
        }
        terms.push(match factors.len() {
            0 => Expr::from_i64(1),
            1 => factors.pop().expect("one retained homogeneous factor"),
            _ => Expr::Mul(factors),
        });
    }
    Ok(if terms.len() == 1 {
        terms.pop().expect("one nonzero homogeneous term")
    } else {
        Expr::Add(terms)
    })
}

fn compactify(
    numerator: &[BigRational],
    denominator: &[BigRational],
    variable: &Symbol,
    tail: &Tail,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Expr> {
    let power = if numerator.len() == 1 && numerator[0].is_zero() {
        0
    } else {
        denominator
            .len()
            .checked_sub(numerator.len() + 2)
            .ok_or(RationalCompactificationError::InsufficientDecay)?
    };
    let slope = tail.anchor.metered_sub(
        &BigRational::from_integer(tail.direction.sign().into()),
        work,
    )?;
    work.reserve(
        12 * size_of::<Expr>() as u64 + variable.name.len() as u64 + 128,
        10,
    )?;
    let affine = Arc::new(if slope.is_zero() {
        Expr::from_i64(tail.direction.sign())
    } else {
        let linear = if slope.is_one() {
            Expr::Sym(variable.clone())
        } else {
            Expr::Mul(vec![Expr::Rational(slope), Expr::Sym(variable.clone())])
        };
        Expr::Add(vec![Expr::from_i64(tail.direction.sign()), linear])
    });
    // Omit formal units before interval evaluation. The independent checker
    // derives exactly which factors are units from the original coefficients;
    // this does not simplify or remove any original source-domain obligation.
    let mut factors = Vec::with_capacity(3);
    if power != 0 {
        factors.push(variable_power(variable, power, work)?);
    }
    if numerator.len() != 1 || !numerator[0].is_one() {
        factors.push(homogeneous(numerator, variable, &affine, work)?);
    }
    let denominator = homogeneous(denominator, variable, &affine, work)?;
    factors.push(Expr::Pow(
        Arc::new(denominator),
        Arc::new(Expr::from_i64(-1)),
    ));
    Ok(if factors.len() == 1 {
        factors.pop().expect("retained denominator inverse")
    } else {
        Expr::Mul(factors)
    })
}

fn part_tolerance(
    tolerance: &BigRational,
    pieces: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<BigRational> {
    Ok(tolerance.metered_div(&BigRational::from_integer((pieces as u64).into()), work)?)
}

/// Propose one or two finite quadrature witnesses without granting improper
/// integral evidence. All reduction, domain preparation and adaptive work uses
/// the supplied generator meter; the verifier is a separate public operation.
#[allow(clippy::too_many_arguments)]
pub fn propose_improper_integral_enclosure(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    options: QuadratureOptions,
    meter: &mut impl BudgetMeter,
) -> Result<ImproperQuadratureWitness> {
    let mut work = Work::new(meter);
    let (_, tails) = plan(lower, upper, tolerance, &mut work)?;
    if !(1..=MAX_QUADRATURE_INTERVALS).contains(&options.max_intervals) {
        return Err(ImproperQuadratureError::ResourceLimit(
            "interval cap must be 1 through 1024 per tail",
        ));
    }
    if exponential::routes_to_exponential(source, &mut work)? {
        let witness = exponential::propose(
            source, variable, lower, upper, tolerance, options, &tails, &mut work,
        )?;
        return Ok(ImproperQuadratureWitness::Exponential(witness));
    }
    let rational_source =
        propose_rational_source(source, std::slice::from_ref(variable), &mut work)
            .map_err(|error| work.source_error(error))?;
    let numerator = dense(&rational_source.fraction.numerator, variable, &mut work)?;
    let denominator = dense(&rational_source.fraction.denominator, variable, &mut work)?;
    check_domains(
        &denominator,
        &rational_source.guards,
        variable,
        lower,
        upper,
        &tails,
        &mut work,
    )?;
    let piece_tolerance = part_tolerance(tolerance, tails.len(), &mut work)?;
    work.reserve(
        tails.len() as u64 * size_of::<ImproperIntegralPieceWitness>() as u64,
        1,
    )?;
    let mut pieces = Vec::with_capacity(tails.len());
    for tail in tails {
        let compactified_source = compactify(&numerator, &denominator, variable, &tail, &mut work)?;
        let quadrature = propose_integral_enclosure(
            &compactified_source,
            variable,
            &BigRational::zero(),
            &BigRational::one(),
            &piece_tolerance,
            options,
            &mut work,
        )?;
        pieces.push(ImproperIntegralPieceWitness {
            compactified_source,
            quadrature,
        });
    }
    work.checkpoint()?;
    Ok(ImproperQuadratureWitness::Rational(
        RationalImproperQuadratureWitness {
            rational_source,
            pieces,
        },
    ))
}

fn reserve_expression(
    source: &Expr,
    work: &mut Work<'_, impl BudgetMeter>,
    depth: usize,
    nodes: &mut usize,
) -> Result<()> {
    *nodes += 1;
    if *nodes > 16_384 || depth > 64 {
        return Err(ImproperQuadratureError::ResourceLimit(
            "retained source storage limit",
        ));
    }
    work.tick(1)?;
    work.reserve(size_of::<Expr>() as u64 + 32, 1)?;
    match source {
        Expr::Integer(value) => work.reserve(value.bits().max(1).div_ceil(8), 1)?,
        Expr::Rational(value) => work.reserve(scalar_storage(value), 2)?,
        Expr::Sym(symbol) => {
            work.reserve(symbol.name.len() as u64 + size_of::<Symbol>() as u64, 1)?
        }
        Expr::Const(_) => {}
        Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
            if let Expr::Function(name, _) = source {
                work.reserve(name.len() as u64, 1)?;
            }
            work.reserve(children.len() as u64 * size_of::<Expr>() as u64, 1)?;
            for child in children {
                reserve_expression(child, work, depth + 1, nodes)?;
            }
        }
        Expr::Pow(base, power) => {
            reserve_expression(base, work, depth + 1, nodes)?;
            reserve_expression(power, work, depth + 1, nodes)?;
        }
    }
    Ok(())
}

fn reserve_certificate(
    certificate: &RationalSourceCertificate,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    for polynomial in [
        &certificate.fraction.numerator,
        &certificate.fraction.denominator,
    ]
    .into_iter()
    .chain(&certificate.guards)
    {
        // Sparse-map clones can allocate a full BTreeMap leaf even for a
        // single term, plus a distinct exponent vector for every entry.
        work.reserve(
            size_of::<MultivariatePoly>() as u64 + polynomial.terms().len() as u64 * 2048,
            2 * polynomial.terms().len() as u64 + 2,
        )?;
        for variable in polynomial.generators() {
            work.reserve(variable.name.len() as u64 + size_of::<Symbol>() as u64, 1)?;
        }
        for coefficient in polynomial.terms().values() {
            work.reserve(scalar_storage(coefficient), 2)?;
        }
    }
    Ok(())
}

fn sum_scalar(
    left: &BigRational,
    right: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<BigRational> {
    if scalar_bits(left)
        .saturating_add(scalar_bits(right))
        .saturating_add(1)
        > MAX_SUM_BITS
    {
        return Err(ImproperQuadratureError::ResourceLimit(
            "enclosure sum scalar growth limit",
        ));
    }
    Ok(left.metered_add(right, work)?)
}

/// Independently bind and verify every source, guard, substitution, proper
/// partition and enclosure. The accepted receipt has private fields and no
/// unchecked deserializer. No call into the proposal generator occurs here.
#[allow(clippy::too_many_arguments)]
pub fn verify_improper_integral_enclosure(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    witness: &ImproperQuadratureWitness,
    meter: &mut impl BudgetMeter,
) -> Result<ImproperIntegralEnclosureReceipt> {
    let mut work = Work::new(meter);
    let (reversed, tails) = plan(lower, upper, tolerance, &mut work)?;
    let witness = match witness {
        ImproperQuadratureWitness::Exponential(witness) => {
            return exponential::verify(
                source, variable, lower, upper, tolerance, reversed, &tails, witness, &mut work,
            );
        }
        ImproperQuadratureWitness::Rational(witness) => witness,
    };
    if witness.pieces.len() != tails.len() {
        return Err(ImproperQuadratureError::InvalidWitness(
            "wrong number of infinite tails",
        ));
    }
    if witness.pieces.iter().any(|piece| {
        piece.quadrature.precision_digits != witness.pieces[0].quadrature.precision_digits
    }) {
        return Err(ImproperQuadratureError::InvalidWitness(
            "tail precision settings disagree",
        ));
    }
    let verified_source = verify_rational_source(
        source,
        std::slice::from_ref(variable),
        &witness.rational_source,
        &mut work,
    )
    .map_err(|error| work.source_error(error))?;
    let numerator = dense(&verified_source.fraction().numerator, variable, &mut work)?;
    let denominator = dense(&verified_source.fraction().denominator, variable, &mut work)?;
    check_domains(
        &denominator,
        verified_source.guards(),
        variable,
        lower,
        upper,
        &tails,
        &mut work,
    )?;
    let piece_tolerance = part_tolerance(tolerance, tails.len(), &mut work)?;
    let mut midpoint = BigRational::zero();
    let mut radius = BigRational::zero();
    for (tail, piece) in tails.iter().zip(&witness.pieces) {
        verify_rational_tail_compactification(
            &numerator,
            &denominator,
            &tail.anchor,
            tail.direction,
            variable,
            &piece.compactified_source,
            &mut work,
        )?;
        let receipt = verify_integral_enclosure(
            &piece.compactified_source,
            variable,
            &BigRational::zero(),
            &BigRational::one(),
            &piece_tolerance,
            &piece.quadrature,
            &mut work,
        )?;
        midpoint = sum_scalar(&midpoint, receipt.enclosure().midpoint(), &mut work)?;
        radius = sum_scalar(&radius, receipt.enclosure().radius(), &mut work)?;
    }
    let width = radius.metered_mul(&BigRational::from_integer(2.into()), &mut work)?;
    if width.metered_sub(tolerance, &mut work)?.is_positive() {
        return Err(ImproperQuadratureError::Quadrature(
            QuadratureError::AccuracyNotReached,
        ));
    }
    if reversed {
        midpoint = midpoint.metered_mul(&BigRational::from_integer((-1).into()), &mut work)?;
    }
    let enclosure = RealBall::new(midpoint, radius)?;
    reserve_expression(source, &mut work, 0, &mut 0)?;
    reserve_certificate(verified_source.certificate(), &mut work)?;
    work.reserve(
        size_of::<ImproperIntegralEnclosureReceipt>() as u64
            + variable.name.len() as u64
            + 2 * size_of::<ImproperIntegralPieceWitness>() as u64,
        4,
    )?;
    for endpoint in [lower, upper] {
        if let ImproperIntegralEndpoint::Finite(value) = endpoint {
            work.reserve(scalar_storage(value), 2)?;
        }
    }
    work.reserve(scalar_storage(tolerance), 2)?;
    for piece in &witness.pieces {
        reserve_expression(&piece.compactified_source, &mut work, 0, &mut 0)?;
        work.reserve(
            piece.quadrature.partition.len() as u64 * size_of::<BigRational>() as u64,
            1,
        )?;
        for point in &piece.quadrature.partition {
            work.reserve(scalar_storage(point), 2)?;
        }
    }
    let accepted = ImproperIntegralEnclosureReceipt {
        integrand: source.clone(),
        variable: variable.clone(),
        lower: lower.clone(),
        upper: upper.clone(),
        absolute_tolerance: tolerance.clone(),
        enclosure,
        witness: ImproperQuadratureWitness::Rational(RationalImproperQuadratureWitness {
            rational_source: verified_source.certificate().clone(),
            pieces: witness.pieces.clone(),
        }),
    };
    work.checkpoint()?;
    Ok(accepted)
}

#[allow(clippy::too_many_arguments)]
pub fn metered_certified_improper_integral(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    options: QuadratureOptions,
    generator_meter: &mut impl BudgetMeter,
    verifier_meter: &mut impl BudgetMeter,
) -> Result<ImproperIntegralEnclosureReceipt> {
    let witness = propose_improper_integral_enclosure(
        source,
        variable,
        lower,
        upper,
        tolerance,
        options,
        generator_meter,
    )?;
    let receipt = verify_improper_integral_enclosure(
        source,
        variable,
        lower,
        upper,
        tolerance,
        &witness,
        verifier_meter,
    )?;
    generator_meter.checkpoint()?;
    Ok(receipt)
}

pub fn certified_improper_integral(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    options: QuadratureOptions,
) -> Result<ImproperIntegralEnclosureReceipt> {
    metered_certified_improper_integral(
        source,
        variable,
        lower,
        upper,
        tolerance,
        options,
        &mut Unbounded,
        &mut Unbounded,
    )
}
