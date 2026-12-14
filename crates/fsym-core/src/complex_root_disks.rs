//! Independent exact verification of a complete set of simple complex roots.
//!
//! The source is a canonical rational polynomial in ascending coefficient order.
//! A witness supplies one rational-complex disk per degree. For each disk this
//! module independently expands the original polynomial about its center and
//! proves that the linear Taylor term strictly dominates all the other terms
//! on the boundary. Rouché's theorem then gives exactly one root, counted with
//! multiplicity, in that disk. Strict pairwise disjointness and the degree count
//! establish completeness and simplicity. No approximate root, root ordering,
//! algebraic-number identity, or binary floating-point rounding is certified.
//!
//! Candidate generation lives outside this crate. Rational primitives use their
//! cancellation-first metered lanes, with bounded input and intermediate heights
//! and cumulative work/allocation caps even when the caller opts out of a budget.
//! All charges also reach the caller's original meter; retrying never replenishes
//! that meter. A caller requiring protected verifier fuel supplies its authorized
//! verifier meter explicitly.

use crate::BigRational;
use fsym_budget::{BudgetError, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError};
use fsym_rational::RationalArithmeticError;
use num_traits::{Signed, Zero};
use std::cmp::Ordering;
use thiserror::Error;

/// Maximum polynomial degree admitted by the reference disk verifier.
pub const MAX_COMPLEX_ROOT_DEGREE: usize = 64;
/// Maximum numerator or denominator height of any request or witness rational.
pub const MAX_COMPLEX_ROOT_INPUT_BITS: u64 = 4096;
/// Maximum conservative numerator/denominator height during exact verification.
pub const MAX_COMPLEX_ROOT_WORK_BITS: u64 = 32_768;
const MAX_WORK: u64 = 100_000_000;
const MAX_ALLOCATION_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 4_000_000;

/// Untrusted rational disk, with Euclidean radius about `re + im*i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRootDisk {
    pub re: BigRational,
    pub im: BigRational,
    pub radius: BigRational,
}

/// Accepted complete simple-root enclosure, bound to its exact source and tolerance.
///
/// Construction is private and there is no deserialization or unchecked acceptance
/// path. Every disk contains exactly one root of `coefficients()`, every root is
/// represented, and every radius is positive and at most `tolerance()`. Disk order
/// is only witness order, never a `CRootOf` index or a real/complex sort claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRootDiskCertificate {
    coefficients: Vec<BigRational>,
    disks: Vec<ComplexRootDisk>,
    tolerance: BigRational,
}

impl ComplexRootDiskCertificate {
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn disks(&self) -> &[ComplexRootDisk] {
        &self.disks
    }

    pub fn tolerance(&self) -> &BigRational {
        &self.tolerance
    }
}

/// Mathematical candidate refusal is distinct from resource or cancellation failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ComplexRootDiskError {
    #[error("the zero polynomial has no finite complete root set")]
    ZeroPolynomial,
    #[error("invalid source polynomial: {0}")]
    InvalidPolynomial(&'static str),
    #[error("root disk tolerance must be positive")]
    InvalidTolerance,
    #[error("invalid complex root disk certificate: {0}")]
    InvalidCertificate(&'static str),
    #[error("complex root disk verification resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("complex root disk arithmetic invariant: {0}")]
    Arithmetic(&'static str),
    #[error("complex root disk verification work stopped: {0}")]
    Meter(#[from] MeterError),
}

struct Complex {
    re: BigRational,
    im: BigRational,
}

struct Work<'a, M: BudgetMeter + ?Sized> {
    meter: &'a mut M,
    consumed: [u64; DIMENSION_COUNT],
    intrinsic_limit: Option<&'static str>,
}

fn height(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn dimension_limit(dimension: Dimension) -> u64 {
    match dimension {
        Dimension::ComputeSteps => MAX_WORK,
        Dimension::MemoryBytes => MAX_ALLOCATION_BYTES,
        Dimension::AllocationCount => MAX_ALLOCATIONS,
        _ => u64::MAX,
    }
}

// This adapter forwards every accepted charge to the original meter. Its counters
// impose an additional intrinsic envelope; they are not an alternative budget.
impl<M: BudgetMeter + ?Sized> BudgetMeter for Work<'_, M> {
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.meter.checkpoint()
    }

    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        self.meter.checkpoint()?;
        let mut next = self.consumed;
        for &(dimension, amount) in charges {
            if amount == 0 {
                return Err(BudgetError::ZeroCharge.into());
            }
            let slot = &mut next[dimension.index()];
            let remaining = dimension_limit(dimension).saturating_sub(*slot);
            if amount > remaining {
                self.intrinsic_limit = Some(match dimension {
                    Dimension::ComputeSteps => "cumulative verifier compute steps",
                    Dimension::MemoryBytes => "cumulative verifier allocation bytes",
                    Dimension::AllocationCount => "cumulative verifier allocation count",
                    _ => "cumulative verifier resource limit",
                });
                return Err(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }
                .into());
            }
            *slot += amount;
        }
        self.meter.charge_batch(charges)?;
        self.consumed = next;
        Ok(())
    }
}

impl<M: BudgetMeter + ?Sized> Work<'_, M> {
    fn meter_error(&self, error: MeterError) -> ComplexRootDiskError {
        match self.intrinsic_limit {
            Some(reason) => ComplexRootDiskError::ResourceLimit(reason),
            None => ComplexRootDiskError::Meter(error),
        }
    }

    fn arithmetic_error(&self, error: RationalArithmeticError) -> ComplexRootDiskError {
        match error {
            RationalArithmeticError::Meter(error) => self.meter_error(error),
            RationalArithmeticError::SizeOverflow => {
                ComplexRootDiskError::ResourceLimit("rational work-buffer size")
            }
            RationalArithmeticError::AllocationFailure => {
                ComplexRootDiskError::ResourceLimit("rational work-buffer allocation")
            }
            RationalArithmeticError::DivisionByZero => {
                ComplexRootDiskError::Arithmetic("division by zero")
            }
            RationalArithmeticError::InvariantViolation(reason) => {
                ComplexRootDiskError::Arithmetic(reason)
            }
        }
    }

    fn reserve(
        &mut self,
        steps: u64,
        bytes: u64,
        allocations: u64,
    ) -> Result<(), ComplexRootDiskError> {
        let mut charges = [(Dimension::ComputeSteps, 1); 3];
        let mut count = 0;
        for (dimension, amount) in [
            (Dimension::ComputeSteps, steps),
            (Dimension::MemoryBytes, bytes),
            (Dimension::AllocationCount, allocations),
        ] {
            if amount != 0 {
                charges[count] = (dimension, amount);
                count += 1;
            }
        }
        self.charge_batch(&charges[..count])
            .map_err(|error| self.meter_error(error))
    }

    fn input(&mut self, value: &BigRational) -> Result<(), ComplexRootDiskError> {
        self.reserve(1, 0, 0)?;
        // BigRational owns its canonical reduced representation and admits no
        // public raw constructor. Its deserializer also enforces canonicality.
        if height(value) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootDiskError::ResourceLimit("input rational height"));
        }
        Ok(())
    }

    fn preflight(&mut self, a: &BigRational, b: &BigRational) -> Result<(), ComplexRootDiskError> {
        self.reserve(1, 0, 0)?;
        let growth = height(a).saturating_add(height(b)).saturating_add(1);
        if growth > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDiskError::ResourceLimit(
                "rational operation growth",
            ));
        }
        Ok(())
    }

    fn add(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDiskError> {
        self.preflight(a, b)?;
        a.metered_add(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn sub(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDiskError> {
        self.preflight(a, b)?;
        a.metered_sub(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn mul(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDiskError> {
        self.preflight(a, b)?;
        a.metered_mul(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn cmp(&mut self, a: &BigRational, b: &BigRational) -> Result<Ordering, ComplexRootDiskError> {
        self.reserve(1, 0, 0)?;
        if height(a).max(height(b)) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDiskError::ResourceLimit(
                "comparison rational height",
            ));
        }
        a.metered_cmp(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn scalar_allocation(&mut self, value: &BigRational) -> Result<(), ComplexRootDiskError> {
        self.reserve(1, 0, 0)?;
        if height(value) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDiskError::ResourceLimit(
                "copied rational height",
            ));
        }
        let bytes = 32 + (value.numer().bits() + value.denom().bits()).div_ceil(8);
        self.reserve(1, bytes, 2)
    }

    fn copy(&mut self, value: &BigRational) -> Result<BigRational, ComplexRootDiskError> {
        self.scalar_allocation(value)?;
        let result = value.clone();
        self.checkpoint().map_err(|error| self.meter_error(error))?;
        Ok(result)
    }

    fn abs(&mut self, value: &BigRational) -> Result<BigRational, ComplexRootDiskError> {
        self.scalar_allocation(value)?;
        let result = value.abs();
        self.checkpoint().map_err(|error| self.meter_error(error))?;
        Ok(result)
    }

    fn zero(&mut self) -> Result<BigRational, ComplexRootDiskError> {
        self.reserve(1, 32, 2)?;
        Ok(BigRational::zero())
    }

    fn vector<T>(&mut self, length: usize) -> Result<Vec<T>, ComplexRootDiskError> {
        if length > MAX_COMPLEX_ROOT_DEGREE + 1 {
            return Err(ComplexRootDiskError::ResourceLimit("work vector length"));
        }
        self.reserve(1, (length * std::mem::size_of::<T>()).max(1) as u64, 1)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(length)
            .map_err(|_| ComplexRootDiskError::ResourceLimit("work vector allocation"))?;
        self.checkpoint().map_err(|error| self.meter_error(error))?;
        Ok(result)
    }

    fn complex_copy(&mut self, value: &Complex) -> Result<Complex, ComplexRootDiskError> {
        Ok(Complex {
            re: self.copy(&value.re)?,
            im: self.copy(&value.im)?,
        })
    }

    fn complex_mul(
        &mut self,
        value: &Complex,
        re: &BigRational,
        im: &BigRational,
    ) -> Result<Complex, ComplexRootDiskError> {
        let rr = self.mul(&value.re, re)?;
        let ii = self.mul(&value.im, im)?;
        let ri = self.mul(&value.re, im)?;
        let ir = self.mul(&value.im, re)?;
        Ok(Complex {
            re: self.sub(&rr, &ii)?,
            im: self.add(&ri, &ir)?,
        })
    }

    // Shifted polynomial Horner, deliberately independent of a generator's
    // candidate root iteration and value/derivative evaluation.
    fn taylor(
        &mut self,
        coefficients: &[BigRational],
        disk: &ComplexRootDisk,
    ) -> Result<Vec<Complex>, ComplexRootDiskError> {
        let mut shifted = self.vector(coefficients.len())?;
        shifted.push(Complex {
            re: self.copy(&coefficients[coefficients.len() - 1])?,
            im: self.zero()?,
        });
        for coefficient in coefficients[..coefficients.len() - 1].iter().rev() {
            let old_length = shifted.len();
            shifted.push(self.complex_copy(&shifted[old_length - 1])?);
            for power in (1..old_length).rev() {
                let product = self.complex_mul(&shifted[power], &disk.re, &disk.im)?;
                shifted[power] = Complex {
                    re: self.add(&product.re, &shifted[power - 1].re)?,
                    im: self.add(&product.im, &shifted[power - 1].im)?,
                };
            }
            let product = self.complex_mul(&shifted[0], &disk.re, &disk.im)?;
            shifted[0] = Complex {
                re: self.add(&product.re, coefficient)?,
                im: product.im,
            };
        }
        Ok(shifted)
    }

    fn l1_upper(&mut self, value: &Complex) -> Result<BigRational, ComplexRootDiskError> {
        let re = self.abs(&value.re)?;
        let im = self.abs(&value.im)?;
        self.add(&re, &im)
    }

    fn linf_lower(&mut self, value: &Complex) -> Result<BigRational, ComplexRootDiskError> {
        let re = self.abs(&value.re)?;
        let im = self.abs(&value.im)?;
        if self.cmp(&re, &im)? == Ordering::Less {
            Ok(im)
        } else {
            Ok(re)
        }
    }

    fn one_root(
        &mut self,
        coefficients: &[BigRational],
        disk: &ComplexRootDisk,
    ) -> Result<(), ComplexRootDiskError> {
        let shifted = self.taylor(coefficients, disk)?;
        let linear = self.linf_lower(&shifted[1])?;
        let dominant = self.mul(&linear, &disk.radius)?;
        let mut remainder = self.l1_upper(&shifted[0])?;
        let mut radius_power = self.copy(&disk.radius)?;
        for coefficient in &shifted[2..] {
            radius_power = self.mul(&radius_power, &disk.radius)?;
            let norm = self.l1_upper(coefficient)?;
            let term = self.mul(&norm, &radius_power)?;
            remainder = self.add(&remainder, &term)?;
        }
        if self.cmp(&dominant, &remainder)? != Ordering::Greater {
            return Err(ComplexRootDiskError::InvalidCertificate(
                "linear Taylor term does not strictly dominate the remainder",
            ));
        }
        Ok(())
    }

    fn disjoint(
        &mut self,
        a: &ComplexRootDisk,
        b: &ComplexRootDisk,
    ) -> Result<(), ComplexRootDiskError> {
        let re = self.sub(&a.re, &b.re)?;
        let im = self.sub(&a.im, &b.im)?;
        let re_squared = self.mul(&re, &re)?;
        let im_squared = self.mul(&im, &im)?;
        let distance_squared = self.add(&re_squared, &im_squared)?;
        let radius_sum = self.add(&a.radius, &b.radius)?;
        let radius_squared = self.mul(&radius_sum, &radius_sum)?;
        if self.cmp(&distance_squared, &radius_squared)? != Ordering::Greater {
            return Err(ComplexRootDiskError::InvalidCertificate(
                "root disks are not strictly disjoint",
            ));
        }
        Ok(())
    }
}

/// Independently verify a complete set of simple roots of an original rational polynomial.
///
/// Coefficients are in ascending order and must have nonzero leading coefficient
/// and degree `1..=MAX_COMPLEX_ROOT_DEGREE`. All rationals are canonical values of
/// the owned `BigRational` type. Radius and tolerance are exact, positive rational
/// Euclidean distances. A bounded checker may refuse difficult otherwise-valid
/// candidates; only `InvalidCertificate` denotes a failed mathematical witness,
/// and callers must not retry away a budget, cancellation, or resource failure.
pub fn verify_complex_root_disks_with_meter<M: BudgetMeter + ?Sized>(
    coefficients: &[BigRational],
    disks: &[ComplexRootDisk],
    tolerance: &BigRational,
    meter: &mut M,
) -> Result<ComplexRootDiskCertificate, ComplexRootDiskError> {
    let mut work = Work {
        meter,
        consumed: [0; DIMENSION_COUNT],
        intrinsic_limit: None,
    };
    work.reserve(1, 0, 0)?;
    if coefficients.is_empty() {
        return Err(ComplexRootDiskError::ZeroPolynomial);
    }
    if coefficients.len() > MAX_COMPLEX_ROOT_DEGREE + 1 {
        return Err(ComplexRootDiskError::ResourceLimit(
            "source polynomial degree",
        ));
    }
    let mut nonzero = false;
    for coefficient in coefficients {
        work.input(coefficient)?;
        nonzero |= !coefficient.is_zero();
    }
    if !nonzero {
        return Err(ComplexRootDiskError::ZeroPolynomial);
    }
    if coefficients.len() == 1 {
        return Err(ComplexRootDiskError::InvalidPolynomial(
            "positive degree required",
        ));
    }
    if coefficients[coefficients.len() - 1].is_zero() {
        return Err(ComplexRootDiskError::InvalidPolynomial(
            "trailing zero coefficient",
        ));
    }
    work.input(tolerance)?;
    if !tolerance.is_positive() {
        return Err(ComplexRootDiskError::InvalidTolerance);
    }
    if disks.len() != coefficients.len() - 1 {
        return Err(ComplexRootDiskError::InvalidCertificate(
            "disk count differs from degree",
        ));
    }
    for disk in disks {
        work.input(&disk.re)?;
        work.input(&disk.im)?;
        work.input(&disk.radius)?;
        if !disk.radius.is_positive() || work.cmp(&disk.radius, tolerance)? == Ordering::Greater {
            return Err(ComplexRootDiskError::InvalidCertificate(
                "radius must be positive and at most the requested tolerance",
            ));
        }
    }
    for (index, disk) in disks.iter().enumerate() {
        for previous in &disks[..index] {
            work.disjoint(previous, disk)?;
        }
        work.one_root(coefficients, disk)?;
    }
    let mut accepted_coefficients = work.vector(coefficients.len())?;
    for coefficient in coefficients {
        accepted_coefficients.push(work.copy(coefficient)?);
    }
    let mut accepted_disks = work.vector(disks.len())?;
    for disk in disks {
        accepted_disks.push(ComplexRootDisk {
            re: work.copy(&disk.re)?,
            im: work.copy(&disk.im)?,
            radius: work.copy(&disk.radius)?,
        });
    }
    let accepted_tolerance = work.copy(tolerance)?;
    work.checkpoint().map_err(|error| work.meter_error(error))?;
    Ok(ComplexRootDiskCertificate {
        coefficients: accepted_coefficients,
        disks: accepted_disks,
        tolerance: accepted_tolerance,
    })
}
