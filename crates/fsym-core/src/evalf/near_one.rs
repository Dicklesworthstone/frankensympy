//! Recover small exact displacements before the approximate binary64 lane.
//!
//! Rounding `q` first can erase `q - 1`, or magnify its relative error when a
//! large power follows. This is bounded approximation, not an enclosure or a
//! correctly rounded transcendental-function contract.

use super::{Input, MAX_FOLD_BITS, RationalFold, recovery_limit};
use crate::{BigRational, Constant, CoreError, Expr};
use fsym_budget::BudgetMeter;
use num_traits::{One, Zero};
use std::cmp::Ordering;

/// Keep log1p's correction close to one; ordinary magnitudes use their existing
/// lane. The endpoint is a binary fraction, so admission does not itself lose
/// a small decimal displacement.
const NEAR_ONE_RADIUS: f64 = 0.125;
const QUADRATIC_DELTA_BOUND: f64 = 1.0 / 4_294_967_296.0; // 2^-32

fn candidate(input: &Input) -> bool {
    input.exact.as_ref().is_some_and(|exact| {
        exact.sign != Ordering::Equal
            && !exact.integer
            && (input.value.abs() - 1.0).abs() <= NEAR_ONE_RADIUS
    })
}

fn bounded(value: BigRational) -> Result<BigRational, CoreError> {
    if value.height().max_bits() > MAX_FOLD_BITS {
        Err(recovery_limit())
    } else {
        Ok(value)
    }
}

fn displacement(expression: &Expr, fold: &mut RationalFold) -> Result<BigRational, CoreError> {
    let source = fold.recovery_source(expression)?;
    // A negative integer power still needs the magnitude's displacement.
    // Normalize only after folding the original source, under the same meter.
    let source = if source.numer().is_negative() {
        BigRational::zero()
            .metered_sub(&source, &mut fold.meter)
            .map_err(|_| recovery_limit())?
    } else {
        source
    };
    bounded(
        source
            .metered_sub(&BigRational::one(), &mut fold.meter)
            .map_err(|_| recovery_limit())?,
    )
}

fn approximate(value: &BigRational, fold: &mut RationalFold) -> Result<f64, CoreError> {
    value
        .metered_to_f64(&mut fold.meter)
        .map_err(|_| recovery_limit())?
        .ok_or_else(recovery_limit)
}

pub(super) fn logarithm(expression: &Expr, input: &Input) -> Result<Option<f64>, CoreError> {
    if input.is_negative() || !candidate(input) {
        return Ok(None);
    }
    let mut fold = RationalFold::new();
    let delta = displacement(expression, &mut fold)?;
    let value = approximate(&delta, &mut fold)?.ln_1p();
    fold.meter.checkpoint().map_err(|_| recovery_limit())?;
    Ok(Some(value))
}

/// Return the nonnegative magnitude of a power. For negative bases the owner
/// must establish an exact integer exponent before calling, and then apply its
/// exact parity to this magnitude. This helper never chooses a complex branch.
pub(super) fn power(
    base_source: &Expr,
    exponent_source: &Expr,
    base: &Input,
    exponent: &Input,
) -> Result<Option<f64>, CoreError> {
    if !candidate(base) {
        return Ok(None);
    }
    let infinite_sign = match exponent_source {
        Expr::Const(Constant::Infinity) => Some(Ordering::Greater),
        Expr::Const(Constant::NegativeInfinity) => Some(Ordering::Less),
        _ => None,
    };
    // Both children have already passed the owning evaluator's source and
    // domain checks. Preserve its trivial-power and nonrational conventions;
    // there is no fresh-budget fallback after recovery has started.
    if infinite_sign.is_none() {
        let Some(exact) = &exponent.exact else {
            return Ok(None);
        };
        if exponent.value == 0.0 || (exact.integer && exponent.value == 1.0) {
            return Ok(None);
        }
    }
    let mut fold = RationalFold::new();
    let delta = displacement(base_source, &mut fold)?;
    if delta.is_zero() {
        fold.meter.checkpoint().map_err(|_| recovery_limit())?;
        return Ok(Some(1.0));
    }
    if let Some(sign) = infinite_sign {
        let grows = delta.numer().is_positive() == (sign == Ordering::Greater);
        fold.meter.checkpoint().map_err(|_| recovery_limit())?;
        return Ok(Some(if grows { f64::INFINITY } else { 0.0 }));
    }
    let rational_exponent = fold.recovery_source(exponent_source)?;
    // Multiply before either conversion. Even if delta rounds to signed zero
    // and the exponent to infinity, their exact product can be small and finite.
    let product = bounded(
        delta
            .metered_mul(&rational_exponent, &mut fold.meter)
            .map_err(|_| recovery_limit())?,
    )?;
    let rounded_delta = approximate(&delta, &mut fold)?;
    let quadratic_bits = product
        .height()
        .max_bits()
        .checked_mul(2)
        .and_then(|bits| bits.checked_add(delta.height().max_bits()))
        .and_then(|bits| bits.checked_add(2));
    let value = if rounded_delta != 0.0
        && rounded_delta.abs() <= QUADRATIC_DELTA_BOUND
        && quadratic_bits.is_some_and(|bits| bits <= MAX_FOLD_BITS)
    {
        // For a tiny displacement, form P - P*delta/2 exactly before conversion.
        // Its omitted logarithm tail is bounded by
        // |P|*delta^2 / (3*(1-|delta|)); this remains an approximation, not a
        // correctly rounded exp contract. Keeping the small correction exact
        // prevents its rounding from causing avoidable final overflow.
        // The conservative prebound includes even uncancelled subtraction
        // products. Once selected, this path cannot retry after a meter failure.
        let second_order = bounded(
            product
                .metered_mul(&delta, &mut fold.meter)
                .map_err(|_| recovery_limit())?,
        )?;
        let second_order = bounded(
            second_order
                .metered_div(&BigRational::from_integer(2.into()), &mut fold.meter)
                .map_err(|_| recovery_limit())?,
        )?;
        let argument = bounded(
            product
                .metered_sub(&second_order, &mut fold.meter)
                .map_err(|_| recovery_limit())?,
        )?;
        approximate(&argument, &mut fold)?.exp()
    } else {
        let product = approximate(&product, &mut fold)?;
        // On this neighborhood log1p(delta)/delta is positive and close to one.
        // If delta underflows, its correction is indistinguishable from one in
        // binary64, including when the exact product remains representable.
        let correction = if rounded_delta == 0.0 {
            1.0
        } else {
            rounded_delta.ln_1p() / rounded_delta
        };
        (product * correction).exp()
    };
    fold.meter.checkpoint().map_err(|_| recovery_limit())?;
    Ok(Some(value))
}
