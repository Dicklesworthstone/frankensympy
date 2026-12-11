//! Rational endpoint enclosures of real integer roots.
//!
//! For x = a/b >= 0 and a binary grid 2^-s, let A = floor(a*2^(s*n)/b).
//! Then floor(2^s*x^(1/n)) = floor(A^(1/n)). The upper endpoint needs one
//! grid step unless both the integer root and the preceding division were
//! exact. This construction uses no transcendental or floating-point work.

use super::{BallError, BigInt, BigRational, MAX_REAL_BALL_WORK_BITS, RealBall};
use crate::arith::RationalArithmeticError;
use fsym_bigint::{
    MeteredShiftError, metered_add, metered_div_rem, metered_nth_root_floor, metered_shift_left,
};
use fsym_budget::{BudgetError, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded};
use num_traits::{Signed, Zero};
use thiserror::Error;

const MAX_STEPS: u64 = 512_000_000;
const MAX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ALLOCATIONS: u64 = 4_000_000;

/// A real integer-root enclosure stopped without publishing a result.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NthRootError {
    #[error("a real root must have a positive integer degree")]
    ZeroDegree,
    #[error("an even root is not real over the complete input ball")]
    OutsideRealDomain,
    #[error("real root ball operation failed: {0}")]
    Ball(#[from] BallError),
    #[error("real root evaluation stopped: {0}")]
    Meter(#[from] MeterError),
    #[error("real root exact arithmetic failed: {0}")]
    Arithmetic(RationalArithmeticError),
}

impl From<RationalArithmeticError> for NthRootError {
    fn from(error: RationalArithmeticError) -> Self {
        match error {
            RationalArithmeticError::Meter(error) => Self::Meter(error),
            other => Self::Arithmetic(other),
        }
    }
}

impl From<MeteredShiftError> for NthRootError {
    fn from(error: MeteredShiftError) -> Self {
        match error {
            MeteredShiftError::Meter(error) => Self::Meter(error),
            MeteredShiftError::SizeOverflow => {
                Self::Arithmetic(RationalArithmeticError::SizeOverflow)
            }
            MeteredShiftError::AllocationFailure => {
                Self::Arithmetic(RationalArithmeticError::AllocationFailure)
            }
        }
    }
}

impl RealBall {
    /// Enclose the real `degree`th root of every point of this ball.
    ///
    /// Odd degrees accept negative arguments; even degrees require the
    /// complete ball to be nonnegative. Degree zero is invalid. These are
    /// real roots, not principal complex powers of negative arguments.
    ///
    /// Exact rational endpoint roots remain exact, including nondyadic
    /// roots. Otherwise each endpoint enclosure has width at most
    /// 2^-precision_bits, and at most 2^-precision_bits times the magnitude
    /// of that endpoint's nonzero root. The image of a wide input retains
    /// its mathematical width. Precision zero is a valid coarse enclosure.
    /// Both endpoints share the bounded kernel's intrinsic work limits.
    pub fn nth_root(&self, degree: u32, precision_bits: u32) -> Result<Self, BallError> {
        self.metered_nth_root(degree, precision_bits, &mut Unbounded)
            .map_err(|error| match error {
                NthRootError::Ball(error) => error,
                other => BallError::ArgumentOutsideDeclaredEnvelope(other.to_string()),
            })
    }

    /// Cumulative, cancellation-aware real integer-root enclosure.
    ///
    /// Source endpoint construction, exact-root detection, scaling, integer
    /// division and floor roots, normalization and final publication share
    /// the supplied meter. No unsuccessful endpoint retries with a fresh
    /// allowance. The intrinsic ceilings are 512 million compute steps,
    /// 256 MiB cumulative allocation bytes and four million allocations.
    /// Arithmetic widths are preflighted against MAX_REAL_BALL_WORK_BITS.
    pub fn metered_nth_root<M: BudgetMeter>(
        &self,
        degree: u32,
        precision_bits: u32,
        meter: &mut M,
    ) -> Result<Self, NthRootError> {
        let mut work = Work::new(meter);
        let result = work
            .reserve(32, 256, 8)
            .and_then(|()| enclose(self, degree, precision_bits, &mut work));
        work.checkpoint()?;
        result
    }

    /// Conservative admission estimate for callers selecting between this
    /// algebraic kernel and an existing logarithm/exponential composition.
    /// Selection happens before root work; failure after selection is final.
    pub(crate) fn nth_root_work_bits(&self, degree: u32, precision_bits: u32) -> u64 {
        let endpoint = self
            .midpoint()
            .height()
            .max_bits()
            .saturating_add(self.radius().height().max_bits())
            .saturating_add(2);
        endpoint
            .saturating_mul(3)
            .saturating_add(u64::from(degree) * u64::from(precision_bits))
            .saturating_add(u64::from(degree))
            .saturating_add(8)
    }
}

fn enclose<M: BudgetMeter>(
    ball: &RealBall,
    degree: u32,
    precision_bits: u32,
    work: &mut Work<'_, M>,
) -> Result<RealBall, NthRootError> {
    work.checkpoint()?;
    if degree == 0 {
        return Err(NthRootError::ZeroDegree);
    }
    if degree == 1 {
        return Ok(RealBall {
            midpoint: work.copy(ball.midpoint())?,
            radius: work.copy(ball.radius())?,
        });
    }
    let low = work.sub(ball.midpoint(), ball.radius())?;
    if degree.is_multiple_of(2) && low.is_negative() {
        return Err(NthRootError::OutsideRealDomain);
    }
    let first = endpoint(&low, degree, precision_bits, work)?;
    let (low, high) = if ball.radius().is_zero() {
        first
    } else {
        let high = work.add(ball.midpoint(), ball.radius())?;
        let last = endpoint(&high, degree, precision_bits, work)?;
        // Every admitted real root is increasing over its complete domain.
        (first.0, last.1)
    };
    let sum = work.add(&low, &high)?;
    let width = work.sub(&high, &low)?;
    let two = BigRational::from_integer(BigInt::from(2));
    // Ordered endpoints prove radius >= 0; construction needs no additional
    // unmetered rational comparison or normalization.
    Ok(RealBall {
        midpoint: work.div(&sum, &two)?,
        radius: work.div(&width, &two)?,
    })
}

fn endpoint<M: BudgetMeter>(
    value: &BigRational,
    degree: u32,
    precision_bits: u32,
    work: &mut Work<'_, M>,
) -> Result<(BigRational, BigRational), NthRootError> {
    work.preflight(value.height().max_bits())?;
    if let Some(root) = value.metered_exact_nth_root(degree, work)? {
        return Ok((work.copy(&root)?, root));
    }
    if value.is_negative() {
        let magnitude = work.sub(&BigRational::zero(), value)?;
        let (low, high) = positive_endpoint(&magnitude, degree, precision_bits, work)?;
        return Ok((
            work.sub(&BigRational::zero(), &high)?,
            work.sub(&BigRational::zero(), &low)?,
        ));
    }
    positive_endpoint(value, degree, precision_bits, work)
}

fn positive_endpoint<M: BudgetMeter>(
    value: &BigRational,
    degree: u32,
    precision_bits: u32,
    work: &mut Work<'_, M>,
) -> Result<(BigRational, BigRational), NthRootError> {
    // For nonzero a/b, a/b >= 2^(bits(a)-1-bits(b)). Choosing these
    // extra grid bits therefore gives a relative as well as absolute bound,
    // and keeps a strictly positive root away from a spurious zero endpoint.
    let extra = value
        .denom()
        .bits()
        .saturating_add(1)
        .saturating_sub(value.numer().bits())
        .div_ceil(u64::from(degree));
    let grid_bits = u64::from(precision_bits)
        .checked_add(extra)
        .ok_or(RationalArithmeticError::SizeOverflow)?;
    let shift = grid_bits
        .checked_mul(u64::from(degree))
        .ok_or(RationalArithmeticError::SizeOverflow)?;
    work.preflight(
        value
            .numer()
            .bits()
            .saturating_add(shift)
            .saturating_add(value.denom().bits())
            .saturating_add(2),
    )?;
    let scaled = metered_shift_left(value.numer(), shift, work)?;
    let (integer, remainder) = metered_div_rem(&scaled, value.denom(), work)?.ok_or(
        RationalArithmeticError::InvariantViolation("positive root denominator"),
    )?;
    let (root, root_exact) = metered_nth_root_floor(&integer, degree, work)?.ok_or(
        RationalArithmeticError::InvariantViolation("positive integer root"),
    )?;
    work.preflight(grid_bits.saturating_add(root.bits()).saturating_add(4))?;
    let grid = metered_shift_left(&BigInt::one(), grid_bits, work)?;
    let low = BigRational::metered_new(&root, &grid, work)?;
    if root_exact && remainder.is_zero() {
        return Ok((work.copy(&low)?, low));
    }
    let next = metered_add(&root, &BigInt::one(), work)?;
    let high = BigRational::metered_new(&next, &grid, work)?;
    Ok((low, high))
}

/// Intrinsic limits are an adapter over the caller's ledger, not a second
/// allowance that can hide work from the caller or reset between endpoints.
struct Work<'a, M: BudgetMeter> {
    meter: &'a mut M,
    used: [u64; DIMENSION_COUNT],
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M) -> Self {
        Self {
            meter,
            used: [0; DIMENSION_COUNT],
        }
    }

    fn reserve(&mut self, steps: u64, bytes: u64, allocations: u64) -> Result<(), NthRootError> {
        self.charge_batch(&[
            (Dimension::ComputeSteps, steps),
            (Dimension::MemoryBytes, bytes),
            (Dimension::AllocationCount, allocations),
        ])?;
        Ok(())
    }

    fn preflight(&mut self, bits: u64) -> Result<(), NthRootError> {
        self.checkpoint()?;
        if bits > MAX_REAL_BALL_WORK_BITS {
            return Err(BallError::ResourceLimitExceeded {
                operation: "RealBall integer-root arithmetic",
                required_bits: bits,
                limit_bits: MAX_REAL_BALL_WORK_BITS,
            }
            .into());
        }
        Ok(())
    }

    fn binary(&mut self, a: &BigRational, b: &BigRational) -> Result<(), NthRootError> {
        self.preflight(
            a.height()
                .max_bits()
                .saturating_add(b.height().max_bits())
                .saturating_add(2),
        )
    }

    fn copy(&mut self, value: &BigRational) -> Result<BigRational, NthRootError> {
        self.preflight(value.height().max_bits())?;
        let limbs = value.height().total_limbs().max(1);
        self.reserve(8 * limbs, 16 * limbs, 2)?;
        Ok(value.clone())
    }

    fn add(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational, NthRootError> {
        self.binary(a, b)?;
        Ok(a.metered_add(b, self)?)
    }

    fn sub(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational, NthRootError> {
        self.binary(a, b)?;
        Ok(a.metered_sub(b, self)?)
    }

    fn div(&mut self, a: &BigRational, b: &BigRational) -> Result<BigRational, NthRootError> {
        self.binary(a, b)?;
        Ok(a.metered_div(b, self)?)
    }
}

impl<M: BudgetMeter> BudgetMeter for Work<'_, M> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        self.meter.checkpoint()?;
        let mut totals = [0_u64; DIMENSION_COUNT];
        for &(dimension, amount) in charges {
            if amount == 0 {
                return Err(BudgetError::ZeroCharge.into());
            }
            totals[dimension.index()] = totals[dimension.index()]
                .checked_add(amount)
                .ok_or(BudgetError::ChargeOverflow { dimension })?;
        }
        for dimension in Dimension::ALL {
            let limit = match dimension {
                Dimension::ComputeSteps => MAX_STEPS,
                Dimension::MemoryBytes => MAX_BYTES,
                Dimension::AllocationCount => MAX_ALLOCATIONS,
                _ => u64::MAX,
            };
            let remaining = limit - self.used[dimension.index()];
            if totals[dimension.index()] > remaining {
                return Err(BudgetError::Exhausted {
                    dimension,
                    requested: totals[dimension.index()],
                    remaining,
                }
                .into());
            }
        }
        self.meter.charge_batch(charges)?;
        for (used, total) in self.used.iter_mut().zip(totals) {
            *used += total;
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.meter.checkpoint()
    }
}
