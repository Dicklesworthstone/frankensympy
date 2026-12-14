//! Bounded complete complex-root disks for exact rational polynomials.
//!
//! Binary64 Aberth iteration supplies proposals only. Exact rational Newton
//! steps, rounded onto a bounded dyadic grid, refine those proposals beyond
//! binary64 precision. The independent `fsym-core` checker must establish one
//! simple root in every disjoint disk and account for the original degree.
//! No approximate residual, small imaginary component, or iteration status is
//! evidence of a root. Repeated roots and difficult starting configurations
//! can be inconclusive; the existing algebraic/CRootOf representation is not
//! changed and the center ordering is not an algebraic root-index convention.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::f64::consts::{PI, TAU};

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError};
use fsym_core::complex_root_disks::{
    ComplexRootDisk, ComplexRootDiskCertificate, ComplexRootDiskError, MAX_COMPLEX_ROOT_INPUT_BITS,
    MAX_COMPLEX_ROOT_WORK_BITS, verify_complex_root_disks_with_meter,
};
use fsym_core::{BigInt, BigRational};
use num_traits::{Signed, Zero};
use thiserror::Error;

/// Maximum degree admitted by the candidate generator. The independent
/// checker has its own, larger admission envelope.
pub const MAX_COMPLEX_ROOT_ISOLATION_DEGREE: usize = 32;
/// A single bound on all simultaneous floating and exact Newton sweeps.
pub const MAX_COMPLEX_ROOT_ITERATIONS: usize = 1024;
pub const DEFAULT_COMPLEX_ROOT_ITERATIONS: usize = 128;

const MAX_COMPUTE: u64 = 200_000_000;
const MAX_MEMORY: u64 = 512 * 1024 * 1024;
const SEED_RELATIVE_STEP: f64 = 1.0e-10;
// Grid error stays far below a proposed disk radius. These are proposal bits,
// not a proof margin: only the independent strict inequality can accept them.
const DYADIC_GUARD_BITS: u64 = 12;

type Result<T> = std::result::Result<T, ComplexRootIsolationError>;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ComplexRootIsolationError {
    #[error("complex-root iterations must be in 1..=1024")]
    InvalidIterations,
    #[error("complex-root candidate resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("complete simple-root disks were not established: {0}")]
    Inconclusive(&'static str),
    #[error("complex-root candidate work stopped: {0}")]
    Meter(#[from] MeterError),
    #[error("complex-root disk verification failed: {0}")]
    Certificate(#[from] ComplexRootDiskError),
}

/// Intrinsic limits cover all proposal work, including failed candidate
/// checks. Adaptive verification never receives a fresh allowance.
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

#[derive(Debug, Clone)]
struct ExactComplex {
    re: BigRational,
    im: BigRational,
}

impl ExactComplex {
    fn zero() -> Self {
        Self {
            re: BigRational::zero(),
            im: BigRational::zero(),
        }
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
        if bits(value) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "intermediate rational bits",
            ));
        }
        self.charge(
            1,
            64 + (value.numer().bits() + value.denom().bits()).div_ceil(8),
        )
    }

    fn binary(&mut self, left: &BigRational, right: &BigRational) -> Result<()> {
        let growth = bits(left).saturating_add(bits(right)).saturating_add(1);
        if growth > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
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

    fn sub(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.binary(left, right)?;
        Ok(left - right)
    }

    fn mul(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.binary(left, right)?;
        Ok(left * right)
    }

    fn div(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        if right.is_zero() {
            return Err(ComplexRootIsolationError::Inconclusive(
                "a Newton derivative vanished",
            ));
        }
        self.binary(left, right)?;
        Ok(left / right)
    }

    fn cmp(&mut self, left: &BigRational, right: &BigRational) -> Result<Ordering> {
        self.binary(left, right)?;
        Ok(left.cmp(right))
    }

    fn absolute(&mut self, value: &BigRational) -> Result<BigRational> {
        self.scalar(value)?;
        Ok(value.abs())
    }

    fn complex_mul(&mut self, a: &ExactComplex, b: &ExactComplex) -> Result<ExactComplex> {
        let rr = self.mul(&a.re, &b.re)?;
        let ii = self.mul(&a.im, &b.im)?;
        let ri = self.mul(&a.re, &b.im)?;
        let ir = self.mul(&a.im, &b.re)?;
        Ok(ExactComplex {
            re: self.sub(&rr, &ii)?,
            im: self.add(&ri, &ir)?,
        })
    }

    fn complex_div(&mut self, a: &ExactComplex, b: &ExactComplex) -> Result<ExactComplex> {
        let rr = self.mul(&b.re, &b.re)?;
        let ii = self.mul(&b.im, &b.im)?;
        let norm = self.add(&rr, &ii)?;
        if norm.is_zero() {
            return Err(ComplexRootIsolationError::Inconclusive(
                "a Newton derivative vanished",
            ));
        }
        let rr = self.mul(&a.re, &b.re)?;
        let ii = self.mul(&a.im, &b.im)?;
        let ir = self.mul(&a.im, &b.re)?;
        let ri = self.mul(&a.re, &b.im)?;
        let real = self.add(&rr, &ii)?;
        let imaginary = self.sub(&ir, &ri)?;
        Ok(ExactComplex {
            re: self.div(&real, &norm)?,
            im: self.div(&imaginary, &norm)?,
        })
    }

    /// Horner value and first derivative only. The reference checker uses a
    /// separate Taylor expansion and never imports this evaluation routine.
    fn value_derivative(
        &mut self,
        coefficients: &[BigRational],
        center: &ExactComplex,
    ) -> Result<(ExactComplex, ExactComplex)> {
        let mut value = ExactComplex::zero();
        let mut derivative = ExactComplex::zero();
        for coefficient in coefficients.iter().rev() {
            let next = self.complex_mul(&derivative, center)?;
            derivative = ExactComplex {
                re: self.add(&next.re, &value.re)?,
                im: self.add(&next.im, &value.im)?,
            };
            value = self.complex_mul(&value, center)?;
            value.re = self.add(&value.re, coefficient)?;
        }
        Ok((value, derivative))
    }

    /// This conversion preserves the exact binary64 proposal, without
    /// declaring that its rounded components enclose any root.
    fn float_rational(&mut self, value: f64) -> Result<BigRational> {
        if !value.is_finite() {
            return Err(ComplexRootIsolationError::Inconclusive(
                "a seed is outside the finite binary64 range",
            ));
        }
        self.charge(64, 512)?;
        let raw = value.to_bits();
        let negative = raw >> 63 != 0;
        let exponent = ((raw >> 52) & 0x7ff) as i32;
        let fraction = raw & ((1u64 << 52) - 1);
        if exponent == 0 && fraction == 0 {
            return Ok(BigRational::zero());
        }
        let (mantissa, shift) = if exponent == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1u64 << 52), exponent - 1023 - 52)
        };
        let mut numerator = BigInt::from(mantissa);
        if negative {
            numerator = -numerator;
        }
        Ok(if shift >= 0 {
            BigRational::from_integer(numerator << shift as u32)
        } else {
            BigRational::new(numerator, BigInt::one() << (-shift) as u32)
        })
    }

    fn round_dyadic(&mut self, value: &BigRational, precision: u32) -> Result<BigRational> {
        let growth = value.numer().bits().saturating_add(u64::from(precision));
        if growth > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "dyadic rounding growth",
            ));
        }
        let limbs = growth.max(value.denom().bits()).div_ceil(32).max(1);
        self.charge(limbs * limbs, 64 + growth.div_ceil(8) * 8)?;
        // Truncation has error less than 2^-precision. Only the independent
        // final inequality may accept the resulting disk.
        let numerator = (value.numer() << precision) / value.denom();
        let result = BigRational::new(numerator, BigInt::one() << precision);
        if bits(&result) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "dyadic center bits",
            ));
        }
        Ok(result)
    }

    /// Keep the full Taylor arithmetic dyadic when its source is dyadic.
    /// Copying a decimal tolerance into every radius would introduce powers
    /// of five into otherwise binary denominators and force general GCD work
    /// at each higher Taylor term. The requested tolerance is still retained
    /// and checked independently against this smaller exact radius.
    fn dyadic_radius_limit(&mut self, tolerance: &BigRational) -> Result<BigRational> {
        let exponent = tolerance.numer().bits() as i64 - tolerance.denom().bits() as i64;
        let shift = exponent.unsigned_abs();
        self.charge(shift.div_ceil(32).max(1), 64 + shift.div_ceil(8) * 2)?;
        let power = BigInt::one() << shift as u32;
        let mut radius = if exponent >= 0 {
            BigRational::from_integer(power)
        } else {
            BigRational::new(BigInt::one(), power)
        };
        if self.cmp(&radius, tolerance)? == Ordering::Greater {
            radius = self.div(&radius, &BigRational::from(2))?;
        }
        if bits(&radius) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "dyadic radius bits",
            ));
        }
        Ok(radius)
    }

    fn grid_precision(&mut self, disks: &[ComplexRootDisk]) -> Result<u32> {
        let mut precision = 32u64;
        for disk in disks {
            self.charge(1, 1)?;
            // The extra two bits cover a subsequent radius halving. Using
            // each disk's separation bound also preserves very small roots;
            // a fixed absolute binary64 grid could merge them at zero.
            precision = precision.max(
                disk.radius
                    .denom()
                    .bits()
                    .saturating_sub(disk.radius.numer().bits())
                    + DYADIC_GUARD_BITS
                    + 2,
            );
        }
        if precision >= MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "required dyadic precision",
            ));
        }
        Ok(precision as u32)
    }

    fn disks(
        &mut self,
        centers: &[ExactComplex],
        radius_limit: &BigRational,
    ) -> Result<Vec<ComplexRootDisk>> {
        self.charge(centers.len() as u64, centers.len() as u64 * 192)?;
        let mut disks = Vec::with_capacity(centers.len());
        for (index, center) in centers.iter().enumerate() {
            self.scalar(radius_limit)?;
            let mut radius = radius_limit.clone();
            for other in centers
                .iter()
                .skip(index + 1)
                .chain(centers.iter().take(index))
            {
                let dr = self.sub(&center.re, &other.re)?;
                let di = self.sub(&center.im, &other.im)?;
                let dr = self.absolute(&dr)?;
                let di = self.absolute(&di)?;
                let separation = if self.cmp(&dr, &di)? == Ordering::Less {
                    di
                } else {
                    dr
                };
                if separation.is_zero() {
                    return Err(ComplexRootIsolationError::Inconclusive(
                        "distinct root proposals collided",
                    ));
                }
                let bound = self.div(&separation, &BigRational::from(8))?;
                if self.cmp(&bound, &radius)? == Ordering::Less {
                    radius = bound;
                }
            }
            self.scalar(&center.re)?;
            self.scalar(&center.im)?;
            disks.push(ComplexRootDisk {
                re: center.re.clone(),
                im: center.im.clone(),
                radius,
            });
        }
        // A bounded, metered insertion sort makes output deterministic. This
        // is ordering by rational centers, not an exact ordering of roots.
        for index in 1..disks.len() {
            let mut current = index;
            while current > 0 {
                let left = &disks[current - 1];
                let right = &disks[current];
                let real = self.cmp(&left.re, &right.re)?;
                let order = if real == Ordering::Equal {
                    self.cmp(&left.im, &right.im)?
                } else {
                    real
                };
                if order != Ordering::Greater {
                    break;
                }
                disks.swap(current - 1, current);
                current -= 1;
            }
        }
        Ok(disks)
    }
}

#[derive(Clone, Copy)]
struct FloatComplex {
    re: f64,
    im: f64,
}

impl FloatComplex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    fn div(self, other: Self) -> Option<Self> {
        if !other.finite() || (other.re == 0.0 && other.im == 0.0) {
            return None;
        }
        // Smith's ratio form avoids squaring a large/small denominator.
        let result = if other.re.abs() >= other.im.abs() {
            let ratio = other.im / other.re;
            let denominator = other.re + other.im * ratio;
            Self {
                re: (self.re + self.im * ratio) / denominator,
                im: (self.im - self.re * ratio) / denominator,
            }
        } else {
            let ratio = other.re / other.im;
            let denominator = other.im + other.re * ratio;
            Self {
                re: (self.re * ratio + self.im) / denominator,
                im: (self.im * ratio - self.re) / denominator,
            }
        };
        result.finite().then_some(result)
    }

    fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite() && self.norm().is_finite()
    }
}

/// Scaled Horner avoids large powers when a root seed is far from the unit
/// circle. This computation supplies only a Newton proposal.
fn float_correction(coefficients: &[f64], root: FloatComplex) -> Option<FloatComplex> {
    let reverse = root.norm() > 1.0;
    let argument = if reverse {
        FloatComplex::ONE.div(root)?
    } else {
        root
    };
    let mut value = FloatComplex::ZERO;
    let mut derivative = FloatComplex::ZERO;
    for index in 0..coefficients.len() {
        let coefficient = if reverse {
            coefficients[index]
        } else {
            coefficients[coefficients.len() - 1 - index]
        };
        derivative = derivative.mul(argument).add(value);
        value = value.mul(argument).add(FloatComplex::real(coefficient));
    }
    if !value.finite() || !derivative.finite() {
        return None;
    }
    if value.re == 0.0 && value.im == 0.0 {
        return Some(FloatComplex::ZERO);
    }
    if reverse {
        let denominator = value
            .mul(FloatComplex::real((coefficients.len() - 1) as f64))
            .sub(argument.mul(derivative));
        let correction = value.div(denominator)?.mul(root);
        correction.finite().then_some(correction)
    } else {
        value.div(derivative)
    }
}

fn float_seeds<M: BudgetMeter>(
    coefficients: &[BigRational],
    remaining: &mut usize,
    work: &mut Work<'_, M>,
) -> Result<Vec<ExactComplex>> {
    let zero_root = coefficients[0].is_zero();
    if zero_root && coefficients[1].is_zero() {
        return Err(ComplexRootIsolationError::Inconclusive(
            "a repeated zero cannot have disjoint simple-root disks",
        ));
    }
    let source = if zero_root {
        &coefficients[1..]
    } else {
        coefficients
    };
    let mut scale = BigRational::zero();
    for coefficient in source {
        let magnitude = work.absolute(coefficient)?;
        if work.cmp(&magnitude, &scale)? == Ordering::Greater {
            scale = magnitude;
        }
    }
    work.charge(source.len() as u64, source.len() as u64 * 8)?;
    let mut floating = Vec::with_capacity(source.len());
    for coefficient in source {
        let normalized = work.div(coefficient, &scale)?;
        let value = normalized.metered_to_f64(work.meter)?.ok_or(
            ComplexRootIsolationError::Inconclusive(
                "coefficient conversion exceeds the binary64 seed lane",
            ),
        )?;
        if !value.is_finite() || (!coefficient.is_zero() && value.abs() < f64::MIN_POSITIVE) {
            return Err(ComplexRootIsolationError::Inconclusive(
                "coefficient scaling loses binary64 seed precision",
            ));
        }
        floating.push(value);
    }
    let degree = floating.len() - 1;
    work.charge((degree + 1) as u64, (degree + 1) as u64 * 48)?;
    let mut roots = Vec::with_capacity(degree);
    if degree == 1 {
        roots.push(FloatComplex::real(-floating[0] / floating[1]));
    } else if degree > 1 {
        // The upper Newton polygon gives a deterministic circle for each
        // root-magnitude group; one huge circle need not seed every root.
        let mut hull: Vec<(usize, f64)> = Vec::with_capacity(floating.len());
        for (power, &coefficient) in floating.iter().enumerate() {
            work.charge(4, 32)?;
            if coefficient == 0.0 {
                continue;
            }
            let point = (power, coefficient.abs().ln());
            while hull.len() >= 2 {
                work.charge(8, 1)?;
                let left = hull[hull.len() - 2];
                let middle = hull[hull.len() - 1];
                let old_slope = (middle.1 - left.1) / (middle.0 - left.0) as f64;
                let new_slope = (point.1 - middle.1) / (point.0 - middle.0) as f64;
                if old_slope > new_slope {
                    break;
                }
                hull.pop();
            }
            hull.push(point);
        }
        for pair in hull.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            let count = right.0 - left.0;
            let radius = ((left.1 - right.1) / count as f64).exp();
            if radius == 0.0 || !radius.is_finite() {
                return Err(ComplexRootIsolationError::Inconclusive(
                    "a starting root scale exceeds binary64",
                ));
            }
            let left_phase = if floating[left.0] > 0.0 { PI } else { 0.0 };
            let right_phase = if floating[right.0] < 0.0 { PI } else { 0.0 };
            for index in 0..count {
                work.charge(32, 16)?;
                let angle =
                    (left_phase - right_phase + TAU * (index as f64 + 0.125)) / count as f64;
                roots.push(FloatComplex {
                    re: radius * angle.cos(),
                    im: radius * angle.sin(),
                });
            }
        }
        loop {
            if *remaining == 0 {
                return Err(ComplexRootIsolationError::Inconclusive(
                    "the iteration limit was reached while generating seeds",
                ));
            }
            *remaining -= 1;
            work.charge(degree as u64, degree as u64 * 16)?;
            let mut next = Vec::with_capacity(degree);
            let mut converged = true;
            for (index, root) in roots.iter().copied().enumerate() {
                work.charge((floating.len() as u64) * 32, 32)?;
                let correction = float_correction(&floating, root).ok_or(
                    ComplexRootIsolationError::Inconclusive(
                        "a floating Newton correction is singular or nonfinite",
                    ),
                )?;
                let mut repulsion = FloatComplex::ZERO;
                for (other_index, other) in roots.iter().copied().enumerate() {
                    if index == other_index {
                        continue;
                    }
                    work.charge(32, 16)?;
                    let inverse = FloatComplex::ONE.div(root.sub(other)).ok_or(
                        ComplexRootIsolationError::Inconclusive("floating root proposals collided"),
                    )?;
                    repulsion = repulsion.add(inverse);
                }
                let denominator = FloatComplex::ONE.sub(correction.mul(repulsion));
                let step =
                    correction
                        .div(denominator)
                        .ok_or(ComplexRootIsolationError::Inconclusive(
                            "an Aberth correction is singular or nonfinite",
                        ))?;
                let candidate = root.sub(step);
                if !candidate.finite() {
                    return Err(ComplexRootIsolationError::Inconclusive(
                        "a floating root proposal is nonfinite",
                    ));
                }
                if step.norm() > SEED_RELATIVE_STEP * candidate.norm().max(f64::MIN_POSITIVE) {
                    converged = false;
                }
                next.push(candidate);
            }
            roots = next;
            if converged {
                break;
            }
        }
    }
    work.charge(coefficients.len() as u64, coefficients.len() as u64 * 128)?;
    let mut exact = Vec::with_capacity(coefficients.len() - 1);
    if zero_root {
        exact.push(ExactComplex::zero());
    }
    for root in roots {
        exact.push(ExactComplex {
            re: work.float_rational(root.re)?,
            im: work.float_rational(root.im)?,
        });
    }
    Ok(exact)
}

fn admit<M: BudgetMeter>(
    coefficients: &[BigRational],
    tolerance: &BigRational,
    max_iterations: usize,
    work: &mut Work<'_, M>,
) -> Result<()> {
    work.meter.checkpoint()?;
    if !(1..=MAX_COMPLEX_ROOT_ITERATIONS).contains(&max_iterations) {
        return Err(ComplexRootIsolationError::InvalidIterations);
    }
    if coefficients.len() > MAX_COMPLEX_ROOT_ISOLATION_DEGREE + 1 {
        return Err(ComplexRootIsolationError::ResourceLimit(
            "polynomial degree",
        ));
    }
    if coefficients.is_empty() {
        return Err(ComplexRootDiskError::InvalidPolynomial("empty coefficient sequence").into());
    }
    for coefficient in coefficients {
        if bits(coefficient) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "input coefficient bits",
            ));
        }
        work.scalar(coefficient)?;
    }
    if coefficients.iter().all(Zero::is_zero) {
        return Err(ComplexRootDiskError::ZeroPolynomial.into());
    }
    if coefficients.len() < 2 || coefficients.last().is_some_and(Zero::is_zero) {
        return Err(ComplexRootDiskError::InvalidPolynomial(
            "a canonical nonconstant polynomial is required",
        )
        .into());
    }
    if bits(tolerance) > MAX_COMPLEX_ROOT_INPUT_BITS {
        return Err(ComplexRootIsolationError::ResourceLimit("tolerance bits"));
    }
    work.scalar(tolerance)?;
    if !tolerance.is_positive() {
        return Err(ComplexRootDiskError::InvalidTolerance.into());
    }
    Ok(())
}

/// Propose a complete list of rational complex disks for an exact polynomial.
///
/// Coefficients are in **ascending** powers and must form a canonical,
/// nonconstant polynomial of degree at most 32. Tolerance is a positive
/// rational upper bound on every radius. `max_iterations` bounds the sum of
/// all simultaneous Aberth sweeps and rational Newton sweeps, with no hidden
/// restarts or uncounted polishing. The generator cannot guarantee success
/// for all square-free inputs inside the degree/height envelope.
///
/// Candidate acceptance is tested by the independent reference checker, using
/// the same cumulative proposal meter. The returned disks remain untrusted
/// data: a publication boundary must replay the reference checker under its
/// own certification authority. No partial list is returned on failure.
pub fn propose_complex_root_disks_with_meter<M: BudgetMeter>(
    coefficients: &[BigRational],
    tolerance: &BigRational,
    max_iterations: usize,
    meter: &mut M,
) -> Result<Vec<ComplexRootDisk>> {
    let mut capped = Capped {
        inner: meter,
        used: [0; 3],
    };
    let mut work = Work { meter: &mut capped };
    admit(coefficients, tolerance, max_iterations, &mut work)?;
    let mut remaining = max_iterations;
    let mut centers = if coefficients.len() == 2 {
        let root = work.div(&coefficients[0], &coefficients[1])?;
        work.scalar(&root)?;
        vec![ExactComplex {
            re: -root,
            im: BigRational::zero(),
        }]
    } else {
        float_seeds(coefficients, &mut remaining, &mut work)?
    };
    let mut radius_limit = if coefficients.len() == 2 {
        // An exact linear root needs neither approximate seeds nor a Taylor
        // tail, so retain its exact center and the caller's requested radius.
        work.scalar(tolerance)?;
        tolerance.clone()
    } else {
        let radius = work.dyadic_radius_limit(tolerance)?;
        let initial_disks = work.disks(&centers, &radius)?;
        let precision = work.grid_precision(&initial_disks)?;
        // Binary64 seeds can carry tiny axis residue with hundreds of exact
        // denominator bits. Round proposals before the first reference check,
        // rather than paying to expand that noise throughout a Taylor shift.
        for center in &mut centers {
            center.re = work.round_dyadic(&center.re, precision)?;
            center.im = work.round_dyadic(&center.im, precision)?;
        }
        radius
    };
    loop {
        let disks = work.disks(&centers, &radius_limit)?;
        match verify_complex_root_disks_with_meter(coefficients, &disks, tolerance, work.meter) {
            Ok(_) => {
                work.meter.checkpoint()?;
                return Ok(disks);
            }
            Err(ComplexRootDiskError::InvalidCertificate(_)) => {}
            Err(error) => return Err(error.into()),
        }
        if remaining == 0 {
            return Err(ComplexRootIsolationError::Inconclusive(
                "the iteration limit was reached before all disks were certified",
            ));
        }
        remaining -= 1;
        radius_limit = work.div(&radius_limit, &BigRational::from(2))?;
        if bits(&radius_limit) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootIsolationError::ResourceLimit(
                "refined radius bits",
            ));
        }
        let precision = work.grid_precision(&disks)?;
        for center in &mut centers {
            let (value, derivative) = work.value_derivative(coefficients, center)?;
            let correction = work.complex_div(&value, &derivative)?;
            let real = work.sub(&center.re, &correction.re)?;
            let imaginary = work.sub(&center.im, &correction.im)?;
            center.re = work.round_dyadic(&real, precision)?;
            center.im = work.round_dyadic(&imaginary, precision)?;
        }
    }
}

/// Generate proposals and independently certify them under separate meters.
/// Runtime callers are responsible for reserving the verifier's authority;
/// this convenience function never replenishes either cumulative meter.
pub fn metered_isolate_complex_root_disks<G: BudgetMeter, V: BudgetMeter>(
    coefficients: &[BigRational],
    tolerance: &BigRational,
    max_iterations: usize,
    generator_meter: &mut G,
    verifier_meter: &mut V,
) -> Result<ComplexRootDiskCertificate> {
    let disks = propose_complex_root_disks_with_meter(
        coefficients,
        tolerance,
        max_iterations,
        generator_meter,
    )?;
    let certificate =
        verify_complex_root_disks_with_meter(coefficients, &disks, tolerance, verifier_meter)?;
    generator_meter.checkpoint()?;
    verifier_meter.checkpoint()?;
    Ok(certificate)
}
