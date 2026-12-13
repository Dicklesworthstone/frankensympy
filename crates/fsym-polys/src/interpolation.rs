//! Bounded exact interpolation over the rational field.
//!
//! Generation uses Newton divided differences and expands their nested form
//! into ascending coefficients. The independent checker uses only the original
//! points and a candidate: all abscissas must be distinct, the degree must be
//! smaller than the number of points, and Horner evaluation must match EVERY
//! original ordinate exactly. These conditions prove the unique interpolant in
//! that degree range over QQ; they do not certify approximation between nodes.
//! With no points the conventional result is zero, without a uniqueness claim.
//!
//! Both phases admit at most 64 points with 4096-bit numerator/denominator
//! components. Coefficients and conservative pre-arithmetic growth envelopes
//! are bounded to 16384 bits; a valid result may still exceed its conservative
//! admission or work envelope. Each phase has cumulative intrinsic limits of
//! 20 million compute units, 128 MiB logical storage and one million allocation
//! charges, nested inside the caller's meter. A caller may impose lower limits.
//! Budget and cancellation errors are terminal; no fallback resets accounting.
//! These immutable in-process receipts are not portable proof-kernel objects.

#![forbid(unsafe_code)]

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::BigRational;
use fsym_core::arith::RationalArithmeticError;
use num_traits::Zero;
use std::cmp::Ordering;
use std::mem::size_of;
use thiserror::Error;

const MAX_POINTS: usize = 64;
const MAX_INPUT_BITS: u64 = 4096;
const MAX_BITS: u64 = 16_384;
const MAX_COMPUTE: u64 = 20_000_000;
const MAX_MEMORY: u64 = 128 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 1_000_000;

/// Why a bounded exact interpolation or its independent check was refused.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum InterpolationError {
    #[error("invalid interpolation source: {0}")]
    InvalidSource(&'static str),
    #[error("interpolation resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("interpolation verification failed: {0}")]
    Verification(&'static str),
    #[error(transparent)]
    Meter(#[from] MeterError),
    #[error(transparent)]
    Arithmetic(RationalArithmeticError),
}

impl From<RationalArithmeticError> for InterpolationError {
    fn from(error: RationalArithmeticError) -> Self {
        match error {
            RationalArithmeticError::Meter(error) => Self::Meter(error),
            error => Self::Arithmetic(error),
        }
    }
}

type Result<T> = std::result::Result<T, InterpolationError>;

/// Untrusted ascending coefficients. Zero is represented by exactly [0].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpolationCertificate {
    pub coefficients: Vec<BigRational>,
}

/// Independently checked coefficients bound to the complete ordered source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedInterpolation {
    points: Vec<(BigRational, BigRational)>,
    coefficients: Vec<BigRational>,
}

impl VerifiedInterpolation {
    pub fn points(&self) -> &[(BigRational, BigRational)] {
        &self.points
    }

    /// Ascending coefficients, with no trailing zero except for the zero [0].
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn into_coefficients(self) -> Vec<BigRational> {
        self.coefficients
    }

    /// Whether uniqueness holds among polynomials of degree below point count.
    ///
    /// Empty input selects zero by convention and makes no uniqueness claim.
    pub fn has_unique_interpolant(&self) -> bool {
        !self.points.is_empty()
    }
}

struct Work<'a, M> {
    meter: &'a mut M,
    used: [u64; 3],
}

impl<M: BudgetMeter> BudgetMeter for Work<'_, M> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        self.meter.checkpoint()?;
        let mut next = self.used;
        for &(dimension, amount) in charges {
            let (index, cap) = match dimension {
                Dimension::ComputeSteps => (0, MAX_COMPUTE),
                Dimension::MemoryBytes => (1, MAX_MEMORY),
                Dimension::AllocationCount => (2, MAX_ALLOCATIONS),
                _ => continue,
            };
            let remaining = cap.saturating_sub(next[index]);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            next[index] += amount;
        }
        self.meter.charge_batch(charges)?;
        self.used = next;
        Ok(())
    }

    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        self.meter.checkpoint()
    }
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M) -> Self {
        Self {
            meter,
            used: [0; 3],
        }
    }

    fn tick(&mut self, amount: u64) -> Result<()> {
        self.checkpoint()?;
        self.charge(Dimension::ComputeSteps, amount)?;
        Ok(())
    }

    fn scalar(&mut self, value: &BigRational, cap: u64) -> Result<()> {
        self.tick(1)?;
        if value.denom().is_zero() || value.denom().is_negative() {
            return Err(InterpolationError::InvalidSource(
                "rational denominators must be positive",
            ));
        }
        if height(value) > cap {
            return Err(InterpolationError::ResourceLimit("coefficient height"));
        }
        Ok(())
    }

    fn vector<T>(&mut self, capacity: usize) -> Result<Vec<T>> {
        self.tick(1)?;
        let mut result = Vec::new();
        if capacity != 0 {
            let bytes = capacity
                .checked_mul(size_of::<T>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or(InterpolationError::ResourceLimit("buffer size overflow"))?;
            self.charge_batch(&[
                (Dimension::MemoryBytes, bytes),
                (Dimension::AllocationCount, 1),
            ])?;
            self.checkpoint()?;
            if result.try_reserve_exact(capacity).is_err() {
                self.checkpoint()?;
                return Err(InterpolationError::ResourceLimit(
                    "buffer allocation refused",
                ));
            }
        }
        Ok(result)
    }

    fn copy_scalar(&mut self, value: &BigRational) -> Result<BigRational> {
        self.scalar(value, MAX_BITS)?;
        // A canonical rational contains two bounded integer buffers. Charge
        // their logical storage and digit-copy work before the substrate
        // clones; those small substrate allocations remain infallible.
        let digits = value.numer().bits().div_ceil(32) + value.denom().bits().div_ceil(32);
        self.charge_batch(&[
            (Dimension::ComputeSteps, digits + 1),
            (Dimension::MemoryBytes, 64 + digits * 4),
            (Dimension::AllocationCount, 2),
        ])?;
        self.checkpoint()?;
        let result = value.clone();
        self.checkpoint()?;
        Ok(result)
    }

    fn preflight(&mut self, left: &BigRational, right: &BigRational) -> Result<()> {
        self.tick(1)?;
        if height(left).saturating_add(height(right)).saturating_add(2) > MAX_BITS {
            return Err(InterpolationError::ResourceLimit(
                "intermediate coefficient height",
            ));
        }
        Ok(())
    }

    fn add(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        let result = left.metered_add(right, self)?;
        self.scalar(&result, MAX_BITS)?;
        Ok(result)
    }

    fn sub(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        let result = left.metered_sub(right, self)?;
        self.scalar(&result, MAX_BITS)?;
        Ok(result)
    }

    fn mul(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        let result = left.metered_mul(right, self)?;
        self.scalar(&result, MAX_BITS)?;
        Ok(result)
    }

    fn div(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        let result = left.metered_div(right, self)?;
        self.scalar(&result, MAX_BITS)?;
        Ok(result)
    }

    fn equal(&mut self, left: &BigRational, right: &BigRational) -> Result<bool> {
        self.tick(1)?;
        Ok(left.metered_cmp(right, self)? == Ordering::Equal)
    }
}

fn height(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits())
}

fn admit(
    points: &[(BigRational, BigRational)],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.tick(1)?;
    if points.len() > MAX_POINTS {
        return Err(InterpolationError::ResourceLimit(
            "at most 64 interpolation points",
        ));
    }
    // Admit every original ordinate even for a constant/zero interpolant.
    for (abscissa, ordinate) in points {
        work.scalar(abscissa, MAX_INPUT_BITS)?;
        work.scalar(ordinate, MAX_INPUT_BITS)?;
    }
    // Exact distinctness is part of the uniqueness theorem, not just a guard
    // against one particular generator's division by zero.
    for (index, (abscissa, _)) in points.iter().enumerate() {
        for (previous, _) in &points[..index] {
            if work.equal(abscissa, previous)? {
                return Err(InterpolationError::InvalidSource(
                    "duplicate interpolation abscissa",
                ));
            }
        }
    }
    Ok(())
}

fn trim(coefficients: &mut Vec<BigRational>, work: &mut Work<'_, impl BudgetMeter>) -> Result<()> {
    while coefficients.len() > 1 {
        work.tick(1)?;
        if !coefficients.last().is_some_and(Zero::is_zero) {
            break;
        }
        coefficients.pop();
    }
    Ok(())
}

/// Generate an untrusted Newton interpolation candidate on exact rational data.
///
/// No proof is granted by this function. Use the independent verifier or the
/// composed metered_interpolate entry point before accepting its coefficients.
pub fn generate_interpolation_certificate(
    points: &[(BigRational, BigRational)],
    meter: &mut impl BudgetMeter,
) -> Result<InterpolationCertificate> {
    let mut work = Work::new(meter);
    admit(points, &mut work)?;
    let mut differences = work.vector(points.len())?;
    for (_, ordinate) in points {
        differences.push(work.copy_scalar(ordinate)?);
    }
    for order in 1..points.len() {
        for index in (order..points.len()).rev() {
            let numerator = work.sub(&differences[index], &differences[index - 1])?;
            let denominator = work.sub(&points[index].0, &points[index - order].0)?;
            differences[index] = work.div(&numerator, &denominator)?;
        }
    }

    let mut coefficients = work.vector(1)?;
    coefficients.push(match differences.last() {
        Some(value) => work.copy_scalar(value)?,
        None => work.copy_scalar(&BigRational::zero())?,
    });
    for index in (0..points.len().saturating_sub(1)).rev() {
        let mut next = work.vector(coefficients.len() + 1)?;
        let product = work.mul(&points[index].0, &coefficients[0])?;
        next.push(work.sub(&differences[index], &product)?);
        for pair in coefficients.windows(2) {
            let product = work.mul(&points[index].0, &pair[1])?;
            next.push(work.sub(&pair[0], &product)?);
        }
        next.push(work.copy_scalar(&coefficients[coefficients.len() - 1])?);
        trim(&mut next, &mut work)?;
        coefficients = next;
    }
    work.checkpoint()?;
    Ok(InterpolationCertificate { coefficients })
}

/// Independently check the complete interpolation claim against the source.
///
/// The verifier never computes divided differences or regenerates a candidate.
/// It accepts only a canonical polynomial of degree < n matching every one of
/// n distinct rational nodes. A nonzero multiple of the node polynomial is
/// therefore rejected even when it vanishes at all supplied abscissas.
pub fn verify_interpolation_certificate(
    points: &[(BigRational, BigRational)],
    certificate: InterpolationCertificate,
    meter: &mut impl BudgetMeter,
) -> Result<VerifiedInterpolation> {
    let mut work = Work::new(meter);
    admit(points, &mut work)?;
    let coefficients = &certificate.coefficients;
    work.tick(1)?;
    if coefficients.is_empty() || coefficients.len() > points.len().max(1) {
        return Err(InterpolationError::Verification(
            "interpolant degree must be below the number of points",
        ));
    }
    for coefficient in coefficients {
        work.scalar(coefficient, MAX_BITS)?;
    }
    if coefficients.len() > 1 && coefficients.last().is_some_and(Zero::is_zero) {
        return Err(InterpolationError::Verification(
            "coefficient vector is not canonical",
        ));
    }
    if points.is_empty() && !coefficients[0].is_zero() {
        return Err(InterpolationError::Verification(
            "empty interpolation selects only the conventional zero",
        ));
    }

    for (abscissa, ordinate) in points {
        let mut value = BigRational::zero();
        for coefficient in coefficients.iter().rev() {
            let product = work.mul(&value, abscissa)?;
            value = work.add(&product, coefficient)?;
        }
        if !work.equal(&value, ordinate)? {
            return Err(InterpolationError::Verification(
                "candidate does not reproduce every original ordinate",
            ));
        }
    }

    let mut retained = work.vector(points.len())?;
    for (abscissa, ordinate) in points {
        retained.push((work.copy_scalar(abscissa)?, work.copy_scalar(ordinate)?));
    }
    // Copy the accepted coefficients into separately charged retained storage.
    // A caller-supplied candidate does not bypass output accounting merely
    // because its allocation happened outside this verifier.
    let mut accepted_coefficients = work.vector(coefficients.len())?;
    for coefficient in coefficients {
        accepted_coefficients.push(work.copy_scalar(coefficient)?);
    }
    let accepted = VerifiedInterpolation {
        points: retained,
        coefficients: accepted_coefficients,
    };
    work.checkpoint()?;
    Ok(accepted)
}

/// Generate and independently verify using separate cumulative phase meters.
///
/// The last checkpoints cover both the completed verifier result and the
/// generator's request before any accepted receipt is returned.
pub fn metered_interpolate(
    points: &[(BigRational, BigRational)],
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedInterpolation> {
    let candidate = generate_interpolation_certificate(points, generator)?;
    let accepted = verify_interpolation_certificate(points, candidate, verifier)?;
    generator.checkpoint()?;
    verifier.checkpoint()?;
    Ok(accepted)
}

/// Convenience entry point retaining the same intrinsic bounded envelopes.
pub fn interpolate(points: &[(BigRational, BigRational)]) -> Result<VerifiedInterpolation> {
    metered_interpolate(points, &mut Unbounded, &mut Unbounded)
}
