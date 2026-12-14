//! Complete high-degree complex-root decimals from independently checked disks.
//!
//! Exact square-free and parity decompositions here are proposals, not proofs.
//! The reference checker reconstructs the original polynomial, proves complete
//! simple-root disks for every factor, separates every distinct root globally,
//! and decides decimal rounding itself. In particular, multiplicities never
//! come from proximity and a small coordinate never establishes an exact zero.
//! All attempts share one cumulative meter, including discarded candidates.

#![forbid(unsafe_code)]

use std::cmp::Ordering;

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::complex_root_decimals::{
    ComplexRootDecimalCertificate, ComplexRootDecimalError, ComplexRootFactorDisks,
    MAX_COMPLEX_ROOT_DECIMAL_DEGREE, MAX_COMPLEX_ROOT_DECIMAL_DIGITS,
    verify_complex_root_decimals_with_meter,
};
use fsym_core::complex_root_disks::{MAX_COMPLEX_ROOT_INPUT_BITS, MAX_COMPLEX_ROOT_WORK_BITS};
use fsym_core::{BigInt, BigRational};
use num_traits::{Signed, Zero};
use thiserror::Error;

use crate::complex_root_isolation::{
    ComplexRootIsolationError, MAX_COMPLEX_ROOT_ITERATIONS, propose_complex_root_disks_with_meter,
};

const MAX_COMPUTE: u64 = 200_000_000;
const MAX_MEMORY: u64 = 512 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 200_000_000;
/// A finite number of complete rounding proposals, sharing the same allowance.
pub const MAX_COMPLEX_ROOT_DECIMAL_REFINEMENTS: usize = 16;
const ROUNDING_GUARD_BITS: u64 = 16;
const REFINEMENT_BITS: u64 = 32;

type Result<T> = std::result::Result<T, ComplexRootDiskDecimalError>;
type Polynomial = Vec<BigRational>;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ComplexRootDiskDecimalError {
    #[error("complex-root decimal precision must be in 1..=512")]
    InvalidPrecision,
    #[error("complex-root iterations must be in 1..=1024")]
    InvalidIterations,
    #[error("invalid complex-root decimal source: {0}")]
    InvalidPolynomial(&'static str),
    #[error("complex-root decimal proposal resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("complex-root decimal proposal arithmetic invariant: {0}")]
    Arithmetic(&'static str),
    #[error("complete correctly rounded complex roots were not established: {0}")]
    Inconclusive(&'static str),
    #[error("complex-root decimal proposal work stopped: {0}")]
    Meter(#[from] MeterError),
    #[error("complex-root decimal disk isolation failed: {0}")]
    Isolation(#[from] ComplexRootIsolationError),
    #[error("complex-root decimal reference check failed: {0}")]
    Certificate(#[from] ComplexRootDecimalError),
}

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
        self.inner.checkpoint()?;
        let mut next = self.used;
        for &(dimension, amount) in charges {
            let (index, limit) = match dimension {
                Dimension::ComputeSteps => (0, MAX_COMPUTE),
                Dimension::MemoryBytes => (1, MAX_MEMORY),
                Dimension::AllocationCount => (2, MAX_ALLOCATIONS),
                _ => continue,
            };
            let remaining = limit.saturating_sub(next[index]);
            if amount > remaining {
                return Err(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }
                .into());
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

fn height(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn is_one(value: &BigRational) -> bool {
    value.numer().is_one() && value.denom().is_one()
}

fn is_zero(polynomial: &[BigRational]) -> bool {
    polynomial.len() == 1 && polynomial[0].is_zero()
}

impl<M: BudgetMeter> Work<'_, M> {
    fn charge(&mut self, steps: u64, bytes: u64, allocations: u64) -> Result<()> {
        self.meter.checkpoint()?;
        self.meter.charge_batch(&[
            (Dimension::ComputeSteps, steps.max(1)),
            (Dimension::MemoryBytes, bytes.max(1)),
            (Dimension::AllocationCount, allocations.max(1)),
        ])?;
        Ok(())
    }

    fn arithmetic(error: RationalArithmeticError) -> ComplexRootDiskDecimalError {
        match error {
            RationalArithmeticError::Meter(error) => ComplexRootDiskDecimalError::Meter(error),
            RationalArithmeticError::SizeOverflow => {
                ComplexRootDiskDecimalError::ResourceLimit("rational work-buffer size")
            }
            RationalArithmeticError::AllocationFailure => {
                ComplexRootDiskDecimalError::ResourceLimit("rational work-buffer allocation")
            }
            RationalArithmeticError::DivisionByZero => {
                ComplexRootDiskDecimalError::Arithmetic("division by zero")
            }
            RationalArithmeticError::InvariantViolation(reason) => {
                ComplexRootDiskDecimalError::Arithmetic(reason)
            }
        }
    }

    fn scalar(&mut self, value: &BigRational) -> Result<()> {
        self.charge(1, 1, 1)?;
        if height(value) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDiskDecimalError::ResourceLimit(
                "intermediate rational height",
            ));
        }
        Ok(())
    }

    fn copy(&mut self, value: &BigRational) -> Result<BigRational> {
        self.scalar(value)?;
        self.charge(
            height(value).div_ceil(32).max(1),
            64 + (value.numer().bits() + value.denom().bits()).div_ceil(8),
            2,
        )?;
        Ok(value.clone())
    }

    fn integer(&mut self, value: i64) -> Result<BigRational> {
        self.charge(1, 64, 2)?;
        Ok(BigRational::from(value))
    }

    fn negate(&mut self, value: &BigRational) -> Result<BigRational> {
        let result = self.copy(value)?;
        Ok(-result)
    }

    fn absolute(&mut self, value: &BigRational) -> Result<BigRational> {
        if value.is_negative() {
            self.negate(value)
        } else {
            self.copy(value)
        }
    }

    fn preflight(&mut self, a: &BigRational, b: &BigRational) -> Result<()> {
        self.charge(1, 1, 1)?;
        if height(a).saturating_add(height(b)).saturating_add(1) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDiskDecimalError::ResourceLimit(
                "rational operation growth",
            ));
        }
        Ok(())
    }

    fn sub(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational> {
        self.preflight(a, b)?;
        if b.is_zero() {
            self.copy(a)
        } else if a.is_zero() {
            self.negate(b)
        } else {
            a.metered_sub(b, self.meter).map_err(Self::arithmetic)
        }
    }

    fn mul(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational> {
        self.preflight(a, b)?;
        if a.is_zero() || b.is_zero() {
            self.integer(0)
        } else if is_one(a) {
            self.copy(b)
        } else if is_one(b) {
            self.copy(a)
        } else {
            a.metered_mul(b, self.meter).map_err(Self::arithmetic)
        }
    }

    fn div(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational> {
        self.preflight(a, b)?;
        if b.is_zero() {
            return Err(ComplexRootDiskDecimalError::Arithmetic("zero divisor"));
        }
        if a.is_zero() {
            self.integer(0)
        } else if is_one(b) {
            self.copy(a)
        } else {
            a.metered_div(b, self.meter).map_err(Self::arithmetic)
        }
    }

    fn cmp(&mut self, a: &BigRational, b: &BigRational) -> Result<Ordering> {
        self.scalar(a)?;
        self.scalar(b)?;
        a.metered_cmp(b, self.meter).map_err(Self::arithmetic)
    }

    fn vector<T>(&mut self, length: usize) -> Result<Vec<T>> {
        if length > MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
            return Err(ComplexRootDiskDecimalError::ResourceLimit("vector length"));
        }
        self.charge(length as u64, (length * std::mem::size_of::<T>()) as u64, 1)?;
        let mut result = Vec::new();
        result.try_reserve_exact(length).map_err(|_| {
            ComplexRootDiskDecimalError::ResourceLimit("proposal vector allocation")
        })?;
        Ok(result)
    }

    fn copy_poly(&mut self, polynomial: &[BigRational]) -> Result<Polynomial> {
        let mut result = self.vector(polynomial.len())?;
        for coefficient in polynomial {
            result.push(self.copy(coefficient)?);
        }
        Ok(result)
    }

    fn zeros(&mut self, length: usize) -> Result<Polynomial> {
        let mut result = self.vector(length)?;
        for _ in 0..length {
            result.push(self.integer(0)?);
        }
        Ok(result)
    }

    fn trim(&mut self, polynomial: &mut Polynomial) -> Result<()> {
        self.charge(polynomial.len() as u64, 1, 1)?;
        while polynomial.len() > 1 && polynomial.last().is_some_and(Zero::is_zero) {
            polynomial.pop();
        }
        Ok(())
    }

    fn monic(&mut self, mut polynomial: Polynomial) -> Result<Polynomial> {
        self.trim(&mut polynomial)?;
        if is_zero(&polynomial) || is_one(polynomial.last().unwrap()) {
            return Ok(polynomial);
        }
        let leading = self.copy(polynomial.last().unwrap())?;
        for coefficient in &mut polynomial {
            *coefficient = self.div(coefficient, &leading)?;
        }
        Ok(polynomial)
    }

    fn division(
        &mut self,
        dividend: &[BigRational],
        divisor: &[BigRational],
    ) -> Result<(Polynomial, Polynomial)> {
        if divisor.is_empty() || divisor.last().is_some_and(Zero::is_zero) {
            return Err(ComplexRootDiskDecimalError::Arithmetic(
                "noncanonical polynomial divisor",
            ));
        }
        let mut remainder = self.copy_poly(dividend)?;
        let mut quotient = self.zeros(dividend.len().saturating_sub(divisor.len()) + 1)?;
        for _ in 0..=MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
            self.charge(1, 1, 1)?;
            if is_zero(&remainder) || remainder.len() < divisor.len() {
                self.trim(&mut quotient)?;
                return Ok((quotient, remainder));
            }
            let shift = remainder.len() - divisor.len();
            let coefficient = self.div(remainder.last().unwrap(), divisor.last().unwrap())?;
            for (index, value) in divisor.iter().enumerate() {
                self.charge(1, 1, 1)?;
                if !value.is_zero() {
                    let product = self.mul(&coefficient, value)?;
                    remainder[index + shift] = self.sub(&remainder[index + shift], &product)?;
                }
            }
            quotient[shift] = coefficient;
            self.trim(&mut remainder)?;
        }
        Err(ComplexRootDiskDecimalError::Arithmetic(
            "polynomial division failed to lower degree",
        ))
    }

    fn exact_quotient(
        &mut self,
        dividend: &[BigRational],
        divisor: &[BigRational],
    ) -> Result<Polynomial> {
        let (quotient, remainder) = self.division(dividend, divisor)?;
        if !is_zero(&remainder) {
            return Err(ComplexRootDiskDecimalError::Arithmetic(
                "square-free proposal division has a nonzero remainder",
            ));
        }
        Ok(quotient)
    }

    fn gcd(&mut self, left: &[BigRational], right: &[BigRational]) -> Result<Polynomial> {
        let a = self.copy_poly(left)?;
        let b = self.copy_poly(right)?;
        let mut a = self.monic(a)?;
        let mut b = self.monic(b)?;
        for _ in 0..=MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
            self.charge(1, 1, 1)?;
            if is_zero(&b) {
                return self.monic(a);
            }
            let (_, remainder) = self.division(&a, &b)?;
            a = b;
            b = self.monic(remainder)?;
        }
        Err(ComplexRootDiskDecimalError::Arithmetic(
            "polynomial gcd failed to lower degree",
        ))
    }

    fn derivative(&mut self, polynomial: &[BigRational]) -> Result<Polynomial> {
        let mut result = self.vector(polynomial.len() - 1)?;
        for (power, coefficient) in polynomial.iter().enumerate().skip(1) {
            let power = self.integer(power as i64)?;
            result.push(self.mul(coefficient, &power)?);
        }
        self.trim(&mut result)?;
        Ok(result)
    }

    fn dyadic_tolerance(&mut self, precision: u64) -> Result<BigRational> {
        if precision + 1 > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootDiskDecimalError::ResourceLimit(
                "decimal refinement radius height",
            ));
        }
        self.charge(precision.div_ceil(32) + 1, 96 + precision.div_ceil(8), 3)?;
        let numerator = BigInt::one();
        let denominator = BigInt::one() << precision as u32;
        BigRational::metered_new(&numerator, &denominator, self.meter).map_err(Self::arithmetic)
    }
}

fn admit(
    coefficients: &[BigRational],
    digits: u32,
    max_iterations: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.meter.checkpoint()?;
    if !(1..=MAX_COMPLEX_ROOT_DECIMAL_DIGITS).contains(&digits) {
        return Err(ComplexRootDiskDecimalError::InvalidPrecision);
    }
    if !(1..=MAX_COMPLEX_ROOT_ITERATIONS).contains(&max_iterations) {
        return Err(ComplexRootDiskDecimalError::InvalidIterations);
    }
    if coefficients.is_empty() {
        return Err(ComplexRootDiskDecimalError::InvalidPolynomial(
            "empty coefficient sequence",
        ));
    }
    if coefficients.len() > MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
        return Err(ComplexRootDiskDecimalError::ResourceLimit(
            "polynomial degree",
        ));
    }
    for coefficient in coefficients {
        work.scalar(coefficient)?;
        if height(coefficient) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootDiskDecimalError::ResourceLimit(
                "input coefficient height",
            ));
        }
    }
    if coefficients.iter().all(Zero::is_zero) {
        return Err(ComplexRootDecimalError::ZeroPolynomial.into());
    }
    if coefficients.len() < 2 || coefficients.last().is_some_and(Zero::is_zero) {
        return Err(ComplexRootDiskDecimalError::InvalidPolynomial(
            "a canonical nonconstant polynomial is required",
        ));
    }
    Ok(())
}

/// Extract a proposed parity-invariant factor. This exposes exact imaginary
/// roots even when they share their multiplicity with unrelated roots. The
/// final source-product and disk checks independently justify every split.
fn split_parity(
    polynomial: Polynomial,
    multiplicity: usize,
    factors: &mut Vec<ComplexRootFactorDisks>,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let mut reflected = work.copy_poly(&polynomial)?;
    for coefficient in reflected.iter_mut().skip(1).step_by(2) {
        *coefficient = work.negate(coefficient)?;
    }
    let common = work.gcd(&polynomial, &reflected)?;
    let added = if common.len() > 1 && common.len() < polynomial.len() {
        2
    } else {
        1
    };
    if factors.len() + added > factors.capacity() {
        return Err(ComplexRootDiskDecimalError::Arithmetic(
            "factor count exceeded the original degree",
        ));
    }
    work.charge(added as u64, 1, 1)?;
    if common.len() > 1 && common.len() < polynomial.len() {
        let quotient = work.exact_quotient(&polynomial, &common)?;
        factors.push(ComplexRootFactorDisks {
            coefficients: common,
            multiplicity,
            disks: Vec::new(),
        });
        factors.push(ComplexRootFactorDisks {
            coefficients: quotient,
            multiplicity,
            disks: Vec::new(),
        });
    } else {
        factors.push(ComplexRootFactorDisks {
            coefficients: polynomial,
            multiplicity,
            disks: Vec::new(),
        });
    }
    Ok(())
}

fn square_free_factors(
    coefficients: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<ComplexRootFactorDisks>> {
    let source = work.copy_poly(coefficients)?;
    let source = work.monic(source)?;
    let derivative = work.derivative(&source)?;
    let mut repeated = work.gcd(&source, &derivative)?;
    let mut remaining = work.exact_quotient(&source, &repeated)?;
    let mut factors = work.vector(coefficients.len() - 1)?;
    // Yun's characteristic-zero decomposition. Every quotient and GCD step
    // is bounded and metered individually rather than paid by an unbounded
    // algebra-library call or a blanket worst-case precharge.
    for multiplicity in 1..coefficients.len() {
        work.charge(1, 1, 1)?;
        if remaining.len() == 1 {
            if repeated.len() != 1 || !is_one(&remaining[0]) || !is_one(&repeated[0]) {
                return Err(ComplexRootDiskDecimalError::Arithmetic(
                    "incomplete square-free proposal",
                ));
            }
            return Ok(factors);
        }
        let common = work.gcd(&remaining, &repeated)?;
        let component = work.exact_quotient(&remaining, &common)?;
        repeated = work.exact_quotient(&repeated, &common)?;
        remaining = common;
        if component.len() > 1 {
            split_parity(component, multiplicity, &mut factors, work)?;
        }
    }
    if remaining.len() != 1 || repeated.len() != 1 {
        return Err(ComplexRootDiskDecimalError::Arithmetic(
            "square-free multiplicity exceeded the original degree",
        ));
    }
    Ok(factors)
}

fn parity_symmetric(
    coefficients: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<bool> {
    work.charge(coefficients.len() as u64, 1, 1)?;
    let parity = (coefficients.len() - 1) % 2;
    Ok(coefficients
        .iter()
        .enumerate()
        .all(|(power, coefficient)| power % 2 == parity || coefficient.is_zero()))
}

fn propose_axes(
    factor: &mut ComplexRootFactorDisks,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let parity = parity_symmetric(&factor.coefficients, work)?;
    for disk in &mut factor.disks {
        let imaginary = work.absolute(&disk.im)?;
        if work.cmp(&imaginary, &disk.radius)? != Ordering::Greater {
            disk.im = work.integer(0)?;
        }
        if parity {
            let real = work.absolute(&disk.re)?;
            if work.cmp(&real, &disk.radius)? != Ordering::Greater {
                disk.re = work.integer(0)?;
            }
        }
    }
    Ok(())
}

fn required_precision(
    factors: &[ComplexRootFactorDisks],
    base_precision: u64,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<u64> {
    let mut precision = base_precision;
    for factor in factors {
        for disk in &factor.disks {
            for coordinate in [&disk.re, &disk.im] {
                work.scalar(coordinate)?;
                if !coordinate.is_zero() {
                    // The magnitude estimate directs a proposal only. The
                    // checker decides significant-digit rounding by exact
                    // endpoint agreement, not by this logarithmic bound.
                    let smallness = coordinate
                        .denom()
                        .bits()
                        .saturating_sub(coordinate.numer().bits());
                    precision = precision.max(base_precision.saturating_add(smallness));
                }
            }
        }
    }
    Ok(precision)
}

/// Propose source-bound disks with exact multiplicity and decimal witnesses.
///
/// Coefficients are ascending, canonical, rational, and of degree 1..=32;
/// precision is 1..=512 significant decimal digits. `max_iterations` bounds
/// each factor isolation's floating/exact sweeps. There are at most sixteen
/// complete rounding attempts, with one cumulative intrinsic/caller budget
/// covering their decomposition, every factor, and every discarded check.
///
/// Returned factors are still untrusted data. A publication boundary must
/// replay `verify_complex_root_decimals_with_meter` under its own authority.
/// An exact coordinate on an unresolved nonzero decimal rounding boundary
/// may be inconclusive. No partial result or approximate zero is published.
pub fn propose_complex_root_decimal_disks_with_meter<M: BudgetMeter>(
    coefficients: &[BigRational],
    digits: u32,
    max_iterations: usize,
    meter: &mut M,
) -> Result<Vec<ComplexRootFactorDisks>> {
    let mut capped = Capped {
        inner: meter,
        used: [0; 3],
    };
    let mut work = Work { meter: &mut capped };
    admit(coefficients, digits, max_iterations, &mut work)?;
    let mut factors = square_free_factors(coefficients, &mut work)?;
    // 3322/1000 is a strict upper bound on log2(10). Power-of-two radii
    // preserve the dyadic arithmetic of the existing reference disk checker.
    let base_precision = (u64::from(digits) * 3322).div_ceil(1000) + ROUNDING_GUARD_BITS;
    let mut precision = base_precision;
    for _ in 0..MAX_COMPLEX_ROOT_DECIMAL_REFINEMENTS {
        let tolerance = work.dyadic_tolerance(precision)?;
        for factor in &mut factors {
            factor.disks = propose_complex_root_disks_with_meter(
                &factor.coefficients,
                &tolerance,
                max_iterations,
                work.meter,
            )?;
            propose_axes(factor, &mut work)?;
        }
        let relative_precision = required_precision(&factors, base_precision, &mut work)?;
        if relative_precision > precision {
            precision = relative_precision;
            continue;
        }
        match verify_complex_root_decimals_with_meter(coefficients, &factors, digits, work.meter) {
            Ok(_) => {
                work.meter.checkpoint()?;
                return Ok(factors);
            }
            Err(
                ComplexRootDecimalError::AmbiguousRounding
                | ComplexRootDecimalError::OverlappingDisks
                | ComplexRootDecimalError::InvalidDisks(_),
            ) => {}
            Err(error) => return Err(error.into()),
        }
        precision = precision.saturating_add(REFINEMENT_BITS);
    }
    Err(ComplexRootDiskDecimalError::Inconclusive(
        "the bounded refinement attempts did not establish unambiguous component rounding",
    ))
}

/// Compose candidate generation and independent decimal/multiplicity replay.
/// Both caller meters are cumulative and are never replenished by this API.
pub fn metered_complex_root_disk_decimals<G: BudgetMeter, V: BudgetMeter>(
    coefficients: &[BigRational],
    digits: u32,
    max_iterations: usize,
    generator_meter: &mut G,
    verifier_meter: &mut V,
) -> Result<ComplexRootDecimalCertificate> {
    let factors = propose_complex_root_decimal_disks_with_meter(
        coefficients,
        digits,
        max_iterations,
        generator_meter,
    )?;
    let certificate =
        verify_complex_root_decimals_with_meter(coefficients, &factors, digits, verifier_meter)?;
    generator_meter.checkpoint()?;
    verifier_meter.checkpoint()?;
    Ok(certificate)
}
