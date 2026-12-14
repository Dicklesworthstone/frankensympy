//! Complete complex-root decimals with independently checked multiplicities.
//!
//! A candidate supplies monic rational factors, positive multiplicities and a
//! complete simple-root disk set for each factor. This checker reconstructs the
//! original polynomial exactly, invokes the independent disk theorem for every
//! factor and requires strict disjointness between factors. The resulting
//! multiplicities therefore belong to the original source, not to a generator's
//! factorization claim. No factorization or numerical iteration is performed here.
//!
//! Decimal components are computed here, never accepted from candidate text.
//! Their exact rational enclosure endpoints must round to the same significant
//! decimal. A zero component requires a proved symmetry: conjugation for a disk
//! centered on the real axis, or negative conjugation for an even/odd factor's
//! disk centered on the imaginary axis. Small components are never discarded.
//!
//! One intrinsic envelope and the original caller meter cover reconstruction,
//! all factor proofs, cross-factor separation, rounding and receipt publication.
//! Real roots precede nonreal roots, then exact rounded decimal values determine
//! a stable numeric order. This is not an algebraic-root index or exact root order.

use crate::BigRational;
use crate::complex_root_disks::{
    ComplexRootDisk, ComplexRootDiskError, MAX_COMPLEX_ROOT_INPUT_BITS, MAX_COMPLEX_ROOT_WORK_BITS,
    verify_complex_root_disks_with_meter,
};
use crate::real_roots::{MAX_REAL_ROOT_DIGITS, RealRootError, metered_round_rational};
use fsym_budget::{BudgetError, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError};
use fsym_rational::RationalArithmeticError;
use num_traits::{One, Signed, Zero};
use std::cmp::Ordering;
use std::fmt::Write;
use thiserror::Error;

pub const MAX_COMPLEX_ROOT_DECIMAL_DEGREE: usize = 32;
pub const MAX_COMPLEX_ROOT_DECIMAL_DIGITS: u32 = MAX_REAL_ROOT_DIGITS;
const MAX_WORK: u64 = 100_000_000;
const MAX_ALLOCATION_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 4_000_000;

/// Untrusted monic factor, in ascending order, and its distinct simple roots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRootFactorDisks {
    pub coefficients: Vec<BigRational>,
    pub multiplicity: usize,
    pub disks: Vec<ComplexRootDisk>,
}

/// One independently enclosed distinct root, with its original multiplicity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRootDecimal {
    disk: ComplexRootDisk,
    real_decimal: String,
    imaginary_decimal: String,
    multiplicity: usize,
}

impl ComplexRootDecimal {
    pub fn disk(&self) -> &ComplexRootDisk {
        &self.disk
    }

    pub fn real_decimal(&self) -> &str {
        &self.real_decimal
    }

    pub fn imaginary_decimal(&self) -> &str {
        &self.imaginary_decimal
    }

    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }
}

/// Complete root decimals bound to the exact original source and precision.
///
/// Fields are private, with no deserialization or unchecked constructor. Each
/// component is `"0"` or canonical scientific notation. Nonzero components are
/// rounded independently to `precision()` significant digits, ties to even.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRootDecimalCertificate {
    coefficients: Vec<BigRational>,
    precision: u32,
    roots: Vec<ComplexRootDecimal>,
}

impl ComplexRootDecimalCertificate {
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    pub fn precision(&self) -> u32 {
        self.precision
    }

    pub fn roots(&self) -> &[ComplexRootDecimal] {
        &self.roots
    }

    pub fn count_with_multiplicity(&self) -> usize {
        self.coefficients.len() - 1
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ComplexRootDecimalError {
    #[error("the zero polynomial has no finite complete root set")]
    ZeroPolynomial,
    #[error("invalid complex-root decimal source: {0}")]
    InvalidPolynomial(&'static str),
    #[error("complex-root decimal precision must be in 1..=512")]
    InvalidPrecision,
    #[error("invalid complex-root multiplicity certificate: {0}")]
    InvalidCertificate(&'static str),
    #[error("invalid simple-root disks: {0}")]
    InvalidDisks(&'static str),
    #[error("root disks from different factors are not strictly disjoint")]
    OverlappingDisks,
    #[error("root component enclosure does not determine the requested rounding")]
    AmbiguousRounding,
    #[error("complex-root decimal resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("complex-root decimal arithmetic invariant: {0}")]
    Arithmetic(&'static str),
    #[error("complex-root decimal verification stopped: {0}")]
    Meter(#[from] MeterError),
}

struct Work<'a, M: BudgetMeter + ?Sized> {
    meter: &'a mut M,
    consumed: [u64; DIMENSION_COUNT],
    intrinsic_limit: Option<&'static str>,
}

// The existing rounder normalizes a nonzero mantissa into [1, 10), up to
// sign, with the same requested digit count. Comparing sign, exponent and
// equal-exponent magnitudes therefore compares their exact rational decimal
// values without constructing powers of ten. These keys are checker-owned.
struct DecimalKey {
    sign: i8,
    exponent: i64,
    mantissa: String,
}

impl DecimalKey {
    fn compare(&self, other: &Self) -> Ordering {
        let sign = self.sign.cmp(&other.sign);
        if sign != Ordering::Equal || self.sign == 0 {
            return sign;
        }
        let magnitude = self
            .exponent
            .cmp(&other.exponent)
            .then_with(|| self.mantissa.cmp(&other.mantissa));
        if self.sign < 0 {
            magnitude.reverse()
        } else {
            magnitude
        }
    }
}

struct RoundedRoot {
    root: ComplexRootDecimal,
    real_key: DecimalKey,
    imaginary_key: DecimalKey,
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
    fn meter_error(&self, error: MeterError) -> ComplexRootDecimalError {
        match self.intrinsic_limit {
            Some(reason) => ComplexRootDecimalError::ResourceLimit(reason),
            None => ComplexRootDecimalError::Meter(error),
        }
    }

    fn arithmetic_error(&self, error: RationalArithmeticError) -> ComplexRootDecimalError {
        match error {
            RationalArithmeticError::Meter(error) => self.meter_error(error),
            RationalArithmeticError::SizeOverflow => {
                ComplexRootDecimalError::ResourceLimit("rational work-buffer size")
            }
            RationalArithmeticError::AllocationFailure => {
                ComplexRootDecimalError::ResourceLimit("rational work-buffer allocation")
            }
            RationalArithmeticError::DivisionByZero => {
                ComplexRootDecimalError::Arithmetic("division by zero")
            }
            RationalArithmeticError::InvariantViolation(reason) => {
                ComplexRootDecimalError::Arithmetic(reason)
            }
        }
    }

    fn disk_error(&self, error: ComplexRootDiskError) -> ComplexRootDecimalError {
        match error {
            ComplexRootDiskError::Meter(error) => self.meter_error(error),
            ComplexRootDiskError::ResourceLimit(reason) => {
                ComplexRootDecimalError::ResourceLimit(reason)
            }
            ComplexRootDiskError::Arithmetic(reason) => ComplexRootDecimalError::Arithmetic(reason),
            ComplexRootDiskError::InvalidCertificate(reason) => {
                ComplexRootDecimalError::InvalidDisks(reason)
            }
            ComplexRootDiskError::InvalidPolynomial(reason) => {
                ComplexRootDecimalError::InvalidCertificate(reason)
            }
            ComplexRootDiskError::ZeroPolynomial | ComplexRootDiskError::InvalidTolerance => {
                ComplexRootDecimalError::Arithmetic("preflighted factor or radius changed")
            }
        }
    }

    fn rounding_error(&self, error: RealRootError) -> ComplexRootDecimalError {
        match error {
            RealRootError::Meter(error) => self.meter_error(error),
            RealRootError::ResourceLimit(reason) => ComplexRootDecimalError::ResourceLimit(reason),
            RealRootError::Arithmetic(reason) => ComplexRootDecimalError::Arithmetic(reason),
            RealRootError::InvalidPrecision => ComplexRootDecimalError::InvalidPrecision,
            _ => ComplexRootDecimalError::Arithmetic("unexpected rational rounding failure"),
        }
    }

    fn reserve(
        &mut self,
        steps: u64,
        bytes: u64,
        allocations: u64,
    ) -> Result<(), ComplexRootDecimalError> {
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

    fn input(&mut self, value: &BigRational) -> Result<(), ComplexRootDecimalError> {
        self.reserve(1, 0, 0)?;
        if height(value) > MAX_COMPLEX_ROOT_INPUT_BITS {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "input rational height",
            ));
        }
        Ok(())
    }

    fn preflight(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<(), ComplexRootDecimalError> {
        self.reserve(1, 0, 0)?;
        if height(a).saturating_add(height(b)).saturating_add(1) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "rational operation growth",
            ));
        }
        Ok(())
    }

    fn add(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDecimalError> {
        self.preflight(a, b)?;
        a.metered_add(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn sub(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDecimalError> {
        self.preflight(a, b)?;
        a.metered_sub(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn mul(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<BigRational, ComplexRootDecimalError> {
        self.preflight(a, b)?;
        a.metered_mul(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn cmp(
        &mut self,
        a: &BigRational,
        b: &BigRational,
    ) -> Result<Ordering, ComplexRootDecimalError> {
        self.reserve(1, 0, 0)?;
        if height(a).max(height(b)) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "comparison rational height",
            ));
        }
        a.metered_cmp(b, self)
            .map_err(|error| self.arithmetic_error(error))
    }

    fn copy(&mut self, value: &BigRational) -> Result<BigRational, ComplexRootDecimalError> {
        self.reserve(1, 0, 0)?;
        if height(value) > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "copied rational height",
            ));
        }
        let bytes = 32 + (value.numer().bits() + value.denom().bits()).div_ceil(8);
        self.reserve(1, bytes, 2)?;
        let result = value.clone();
        self.checkpoint().map_err(|error| self.meter_error(error))?;
        Ok(result)
    }

    fn zero(&mut self) -> Result<BigRational, ComplexRootDecimalError> {
        self.reserve(1, 32, 2)?;
        Ok(BigRational::zero())
    }

    fn vector<T>(&mut self, length: usize) -> Result<Vec<T>, ComplexRootDecimalError> {
        if length > MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
            return Err(ComplexRootDecimalError::ResourceLimit("work vector length"));
        }
        self.reserve(
            length.max(1) as u64,
            (length * std::mem::size_of::<T>()).max(1) as u64,
            1,
        )?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(length)
            .map_err(|_| ComplexRootDecimalError::ResourceLimit("work vector allocation"))?;
        Ok(result)
    }

    fn string(&mut self, capacity: usize) -> Result<String, ComplexRootDecimalError> {
        if capacity > MAX_COMPLEX_ROOT_DECIMAL_DIGITS as usize + 32 {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "decimal output length",
            ));
        }
        self.reserve(capacity.max(1) as u64, capacity.max(1) as u64, 1)?;
        let mut result = String::new();
        result
            .try_reserve_exact(capacity)
            .map_err(|_| ComplexRootDecimalError::ResourceLimit("decimal output allocation"))?;
        Ok(result)
    }

    fn product(
        &mut self,
        a: &[BigRational],
        b: &[BigRational],
    ) -> Result<Vec<BigRational>, ComplexRootDecimalError> {
        let length = a.len() + b.len() - 1;
        let mut result = self.vector(length)?;
        for _ in 0..length {
            result.push(self.zero()?);
        }
        for (i, left) in a.iter().enumerate() {
            for (j, right) in b.iter().enumerate() {
                self.reserve(1, 0, 0)?;
                if !left.is_zero() && !right.is_zero() {
                    let product = self.mul(left, right)?;
                    result[i + j] = self.add(&result[i + j], &product)?;
                }
            }
        }
        Ok(result)
    }

    fn disjoint(
        &mut self,
        a: &ComplexRootDisk,
        b: &ComplexRootDisk,
    ) -> Result<(), ComplexRootDecimalError> {
        let re = self.sub(&a.re, &b.re)?;
        let im = self.sub(&a.im, &b.im)?;
        let re_squared = self.mul(&re, &re)?;
        let im_squared = self.mul(&im, &im)?;
        let distance_squared = self.add(&re_squared, &im_squared)?;
        let radius_sum = self.add(&a.radius, &b.radius)?;
        let radius_squared = self.mul(&radius_sum, &radius_sum)?;
        if self.cmp(&distance_squared, &radius_squared)? != Ordering::Greater {
            return Err(ComplexRootDecimalError::OverlappingDisks);
        }
        Ok(())
    }

    fn parity_symmetric(
        &mut self,
        coefficients: &[BigRational],
    ) -> Result<bool, ComplexRootDecimalError> {
        let parity = (coefficients.len() - 1) % 2;
        for (power, coefficient) in coefficients.iter().enumerate() {
            self.reserve(1, 0, 0)?;
            if power % 2 != parity && !coefficient.is_zero() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn round(
        &mut self,
        value: &BigRational,
        digits: u32,
    ) -> Result<(String, i64), ComplexRootDecimalError> {
        // Bound the decimal rounder's integer scaling, cross-products and
        // temporary strings before invoking its existing half-even primitive.
        let growth = 3 * height(value) + 8 * u64::from(digits) + 32;
        if growth > MAX_COMPLEX_ROOT_WORK_BITS {
            return Err(ComplexRootDecimalError::ResourceLimit(
                "decimal rounding growth",
            ));
        }
        let limbs = growth.div_ceil(64);
        self.reserve(64 * limbs * limbs, 512 * limbs, 32)?;
        metered_round_rational(value, digits, self).map_err(|error| self.rounding_error(error))
    }

    fn component(
        &mut self,
        center: &BigRational,
        radius: &BigRational,
        exact_zero: bool,
        digits: u32,
    ) -> Result<(String, DecimalKey), ComplexRootDecimalError> {
        if exact_zero {
            let mut result = self.string(1)?;
            result.push('0');
            return Ok((
                result,
                DecimalKey {
                    sign: 0,
                    exponent: 0,
                    mantissa: String::new(),
                },
            ));
        }
        let lower = self.sub(center, radius)?;
        let upper = self.add(center, radius)?;
        if lower.is_zero() || upper.is_zero() || lower.is_negative() != upper.is_negative() {
            return Err(ComplexRootDecimalError::AmbiguousRounding);
        }
        let first = self.round(&lower, digits)?;
        let last = self.round(&upper, digits)?;
        self.reserve((first.0.len() + last.0.len() + 1) as u64, 0, 0)?;
        if first != last {
            return Err(ComplexRootDecimalError::AmbiguousRounding);
        }
        let mut result = self.string(first.0.len() + 24)?;
        write!(&mut result, "{}e{}", first.0, first.1)
            .map_err(|_| ComplexRootDecimalError::Arithmetic("decimal formatting"))?;
        Ok((
            result,
            DecimalKey {
                sign: if lower.is_negative() { -1 } else { 1 },
                exponent: first.1,
                mantissa: first.0,
            },
        ))
    }

    fn compare_roots(
        &mut self,
        a: &RoundedRoot,
        b: &RoundedRoot,
    ) -> Result<Ordering, ComplexRootDecimalError> {
        let steps = 1
            + a.real_key.mantissa.len()
            + b.real_key.mantissa.len()
            + a.imaginary_key.mantissa.len()
            + b.imaginary_key.mantissa.len();
        self.reserve(steps as u64, 0, 0)?;
        Ok((a.imaginary_key.sign != 0)
            .cmp(&(b.imaginary_key.sign != 0))
            .then_with(|| a.real_key.compare(&b.real_key))
            .then_with(|| a.imaginary_key.compare(&b.imaginary_key)))
    }
}

/// Verify complete roots, original multiplicities and their decimal rounding.
///
/// Source degree is 1..=32 and coefficients are canonical ascending rationals.
/// Every factor must be monic, with positive multiplicity and a complete simple
/// disk set. Every source/witness rational is limited to 4096 bits per numerator
/// or denominator; exact work is limited to 32768 bits. The common envelope is
/// 100 million work units, 256 MiB cumulative allocation and 4 million allocations.
/// Requested precision is 1..=512 significant digits per nonzero component.
/// Only invalid disks, overlap or ambiguous rounding can be remedied by refining
/// the same factor witnesses; resource/cancellation failures are terminal.
pub fn verify_complex_root_decimals_with_meter<M: BudgetMeter + ?Sized>(
    coefficients: &[BigRational],
    factors: &[ComplexRootFactorDisks],
    digits: u32,
    meter: &mut M,
) -> Result<ComplexRootDecimalCertificate, ComplexRootDecimalError> {
    let mut work = Work {
        meter,
        consumed: [0; DIMENSION_COUNT],
        intrinsic_limit: None,
    };
    work.reserve(1, 0, 0)?;
    if !(1..=MAX_COMPLEX_ROOT_DECIMAL_DIGITS).contains(&digits) {
        return Err(ComplexRootDecimalError::InvalidPrecision);
    }
    if coefficients.is_empty() {
        return Err(ComplexRootDecimalError::ZeroPolynomial);
    }
    if coefficients.len() > MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 1 {
        return Err(ComplexRootDecimalError::ResourceLimit(
            "source polynomial degree",
        ));
    }
    let mut nonzero = false;
    for coefficient in coefficients {
        work.input(coefficient)?;
        nonzero |= !coefficient.is_zero();
    }
    if !nonzero {
        return Err(ComplexRootDecimalError::ZeroPolynomial);
    }
    if coefficients.len() == 1 || coefficients[coefficients.len() - 1].is_zero() {
        return Err(ComplexRootDecimalError::InvalidPolynomial(
            "positive canonical degree required",
        ));
    }
    let degree = coefficients.len() - 1;
    if factors.is_empty() || factors.len() > degree {
        return Err(ComplexRootDecimalError::InvalidCertificate("factor count"));
    }

    // Check all shapes and heights before multiplying, allocating copies or
    // entering a factor theorem. The weighted degree bounds every later loop.
    let mut weighted_degree = 0usize;
    let mut distinct_roots = 0usize;
    for factor in factors {
        work.reserve(1, 0, 0)?;
        if !(2..=degree + 1).contains(&factor.coefficients.len()) {
            return Err(ComplexRootDecimalError::InvalidCertificate("factor degree"));
        }
        let factor_degree = factor.coefficients.len() - 1;
        if factor.multiplicity == 0
            || factor.multiplicity > degree
            || factor.disks.len() != factor_degree
        {
            return Err(ComplexRootDecimalError::InvalidCertificate(
                "factor multiplicity or disk count",
            ));
        }
        weighted_degree += factor_degree * factor.multiplicity;
        distinct_roots += factor_degree;
        if weighted_degree > degree {
            return Err(ComplexRootDecimalError::InvalidCertificate(
                "weighted factor degree",
            ));
        }
        for coefficient in &factor.coefficients {
            work.input(coefficient)?;
        }
        if !factor.coefficients[factor_degree].is_one() {
            return Err(ComplexRootDecimalError::InvalidCertificate(
                "factor must be monic",
            ));
        }
        for disk in &factor.disks {
            work.input(&disk.re)?;
            work.input(&disk.im)?;
            work.input(&disk.radius)?;
            if !disk.radius.is_positive() {
                return Err(ComplexRootDecimalError::InvalidDisks(
                    "radius must be positive",
                ));
            }
        }
    }
    if weighted_degree != degree {
        return Err(ComplexRootDecimalError::InvalidCertificate(
            "weighted factor degree",
        ));
    }

    let mut product = work.vector(1)?;
    product.push(work.copy(&coefficients[degree])?);
    for factor in factors {
        for _ in 0..factor.multiplicity {
            product = work.product(&product, &factor.coefficients)?;
        }
    }
    if product.len() != coefficients.len() {
        return Err(ComplexRootDecimalError::InvalidCertificate(
            "factor product degree",
        ));
    }
    for (actual, original) in product.iter().zip(coefficients) {
        if work.cmp(actual, original)? != Ordering::Equal {
            return Err(ComplexRootDecimalError::InvalidCertificate(
                "factor product differs from original source",
            ));
        }
    }

    for (index, factor) in factors.iter().enumerate() {
        let mut tolerance = &factor.disks[0].radius;
        for disk in &factor.disks[1..] {
            if work.cmp(&disk.radius, tolerance)? == Ordering::Greater {
                tolerance = &disk.radius;
            }
        }
        verify_complex_root_disks_with_meter(
            &factor.coefficients,
            &factor.disks,
            tolerance,
            &mut work,
        )
        .map_err(|error| work.disk_error(error))?;
        for previous in &factors[..index] {
            for a in &factor.disks {
                for b in &previous.disks {
                    work.disjoint(a, b)?;
                }
            }
        }
    }

    let mut rounded = work.vector(distinct_roots)?;
    for factor in factors {
        let parity_symmetric = work.parity_symmetric(&factor.coefficients)?;
        for disk in &factor.disks {
            // These flags are consequences of the admitted unique-root disk
            // and exact polynomial symmetry, never candidate assertions.
            let real_zero = disk.re.is_zero() && parity_symmetric;
            let imaginary_zero = disk.im.is_zero();
            let (real_decimal, real_key) =
                work.component(&disk.re, &disk.radius, real_zero, digits)?;
            let (imaginary_decimal, imaginary_key) =
                work.component(&disk.im, &disk.radius, imaginary_zero, digits)?;
            rounded.push(RoundedRoot {
                root: ComplexRootDecimal {
                    disk: ComplexRootDisk {
                        re: work.copy(&disk.re)?,
                        im: work.copy(&disk.im)?,
                        radius: work.copy(&disk.radius)?,
                    },
                    real_decimal,
                    imaginary_decimal,
                    multiplicity: factor.multiplicity,
                },
                real_key,
                imaginary_key,
            });
        }
    }
    // At most 32 rows: insertion sort is bounded, stable and permits a
    // cancellation/budget failure before every comparison and movement.
    for index in 1..rounded.len() {
        let mut current = index;
        while current != 0
            && work.compare_roots(&rounded[current], &rounded[current - 1])? == Ordering::Less
        {
            rounded.swap(current, current - 1);
            current -= 1;
        }
    }
    let mut roots = work.vector(distinct_roots)?;
    for row in rounded {
        work.reserve(1, 0, 0)?;
        roots.push(row.root);
    }
    let mut source = work.vector(coefficients.len())?;
    for coefficient in coefficients {
        source.push(work.copy(coefficient)?);
    }
    work.checkpoint().map_err(|error| work.meter_error(error))?;
    Ok(ComplexRootDecimalCertificate {
        coefficients: source,
        precision: digits,
        roots,
    })
}
