//! Adaptive proper real quadrature with independently checked enclosures.
//!
//! This generator proposes only a rational partition. It cannot construct
//! accepted receipts. The lower-layer checker re-evaluates the original
//! source and proves complete coverage and the requested enclosure width.
//! No symbolic antiderivative, binary64 quadrature estimate or generated
//! derivative is trusted. Both phases have separate supplied meters and
//! fixed cumulative source/evaluation/work/storage bounds.

use fsym_budget::{BudgetMeter, Unbounded};
use fsym_core::{
    BallError, BigRational, Expr, IntegralEnclosureReceipt, IntegralEnclosureWorkspace,
    MAX_QUADRATURE_INTERVALS, QuadratureError, QuadratureWitness, RootBoxError, Symbol,
    validate_integral_request, verify_integral_enclosure,
};
use num_traits::{Signed, Zero};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Accuracy is the width of the final exact rational enclosure, not a
/// heuristic estimate or decimal display precision. Raising the interval
/// cap never weakens the independent whole-partition acceptance check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuadratureOptions {
    pub precision_digits: u32,
    pub max_intervals: usize,
}

impl Default for QuadratureOptions {
    fn default() -> Self {
        Self {
            precision_digits: 32,
            max_intervals: 512,
        }
    }
}

/// Certified enclosure of a proper integral on finite exact real bounds.
/// Reversed endpoints negate the accepted enclosure. At equal endpoints
/// the original expression must still be admitted and defined at that point.
/// Continuous Abs corners use independently checked Lipschitz slope bounds;
/// they do not assert pointwise derivatives or C2 regularity.
pub fn certified_integral(
    expression: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    absolute_tolerance: &BigRational,
    options: QuadratureOptions,
) -> Result<IntegralEnclosureReceipt, QuadratureError> {
    metered_certified_integral(
        expression,
        variable,
        lower,
        upper,
        absolute_tolerance,
        options,
        &mut Unbounded,
        &mut Unbounded,
    )
}

fn subdivision_can_resolve(error: &QuadratureError) -> bool {
    matches!(
        error,
        QuadratureError::Enclosure(
            RootBoxError::Domain(_)
                | RootBoxError::Ball(
                    BallError::DivisionByZero(_) | BallError::NonRealSquareRoot(_)
                )
        )
    )
}

/// Deterministic adaptive partitioning with independently intersected bounds.
/// Refine the largest contributors until the sum of the checked cell widths
/// fits the requested tolerance. Resolve possible domain failures before
/// admitting a partition. Unsupported syntax, cancellation and resource errors
/// propagate immediately with the original cumulative accounting.
#[allow(clippy::too_many_arguments)]
pub fn metered_certified_integral(
    expression: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    absolute_tolerance: &BigRational,
    options: QuadratureOptions,
    generator_meter: &mut impl BudgetMeter,
    verifier_meter: &mut impl BudgetMeter,
) -> Result<IntegralEnclosureReceipt, QuadratureError> {
    let witness = propose_integral_enclosure(
        expression,
        variable,
        lower,
        upper,
        absolute_tolerance,
        options,
        generator_meter,
    )?;
    let receipt = verify_integral_enclosure(
        expression,
        variable,
        lower,
        upper,
        absolute_tolerance,
        &witness,
        verifier_meter,
    )?;
    generator_meter.checkpoint().map_err(RootBoxError::from)?;
    Ok(receipt)
}

/// Propose a bounded adaptive partition without granting integral evidence.
///
/// Separating proposal from verification lets a coordinator use one cumulative
/// budget sequentially: ordinary work first, then the protected verifier pool.
/// The returned partition must pass [`verify_integral_enclosure`] against the
/// receiver's original source, ordered bounds and absolute tolerance.
#[allow(clippy::too_many_arguments)]
pub fn propose_integral_enclosure(
    expression: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    absolute_tolerance: &BigRational,
    options: QuadratureOptions,
    generator_meter: &mut impl BudgetMeter,
) -> Result<QuadratureWitness, QuadratureError> {
    generator_meter.checkpoint().map_err(RootBoxError::from)?;
    validate_integral_request(lower, upper, absolute_tolerance)?;
    if !(1..=MAX_QUADRATURE_INTERVALS).contains(&options.max_intervals) {
        return Err(QuadratureError::ResourceLimit(
            "requested interval count must be 1 through 1024",
        ));
    }
    let witness = {
        let mut enclosure = IntegralEnclosureWorkspace::new(
            expression,
            variable,
            options.precision_digits,
            generator_meter,
        )?;
        let (start, end) = if lower <= upper {
            (lower, upper)
        } else {
            (upper, lower)
        };
        // Immediate point checks catch true endpoint poles without spending
        // the subdivision budget on an impossible proper-integral claim.
        enclosure.enclose_cell(start, start)?;
        if start != end {
            enclosure.enclose_cell(end, end)?;
        }
        let partition = if start == end {
            vec![start.clone()]
        } else {
            adaptive_partition(
                &mut enclosure,
                start,
                end,
                absolute_tolerance,
                options.max_intervals,
            )?
        };
        QuadratureWitness {
            partition,
            precision_digits: options.precision_digits,
        }
    };
    generator_meter.checkpoint().map_err(RootBoxError::from)?;
    Ok(witness)
}

fn adaptive_partition(
    workspace: &mut IntegralEnclosureWorkspace<'_, impl BudgetMeter>,
    start: &BigRational,
    end: &BigRational,
    tolerance: &BigRational,
    max_intervals: usize,
) -> Result<Vec<BigRational>, QuadratureError> {
    const MAX_DEPTH: u32 = 64;
    // A bisection's location in the dyadic tree orders the final endpoints
    // without comparing large rational numbers. Keep each endpoint just once.
    let mut points = Vec::with_capacity(max_intervals + 1);
    points.push((0u128, start.clone()));
    points.push((1u128 << MAX_DEPTH, end.clone()));
    let mut pending = vec![(0usize, 1usize, 0u32)];
    let mut refinable = BinaryHeap::new();
    let mut remaining = tolerance.clone();

    loop {
        let (left, right, depth) = if let Some((left, right, depth)) = pending.pop() {
            match workspace.enclose_cell(&points[left].1, &points[right].1) {
                Ok(value) => {
                    let radius = value.radius();
                    if !radius.is_zero() {
                        remaining = workspace.adjust_remaining_tolerance(&remaining, radius)?;
                        if depth < MAX_DEPTH {
                            // Rank by binary order of magnitude. Left indices
                            // uniquely break ties without rational comparisons.
                            // Only the exact balance can terminate refinement.
                            let priority =
                                radius.numer().bits() as i64 - radius.denom().bits() as i64;
                            refinable.push((priority, Reverse(left), right, depth, radius.clone()));
                        }
                    }
                    continue;
                }
                Err(error) if subdivision_can_resolve(&error) => {
                    if depth == MAX_DEPTH || points.len() > max_intervals {
                        return Err(error);
                    }
                    (left, right, depth)
                }
                Err(error) => return Err(error),
            }
        } else {
            // Every current cell now has a source-bound enclosure.
            if !remaining.is_negative() {
                break;
            }
            if points.len() > max_intervals {
                return Err(QuadratureError::AccuracyNotReached);
            }
            let Some((_, Reverse(left), right, depth, radius)) = refinable.pop() else {
                return Err(QuadratureError::AccuracyNotReached);
            };
            remaining = workspace.adjust_remaining_tolerance(&remaining, &-radius)?;
            (left, right, depth)
        };
        let midpoint = workspace.midpoint(&points[left].1, &points[right].1)?;
        let midpoint_key = points[left].0.midpoint(points[right].0);
        let middle = points.len();
        points.push((midpoint_key, midpoint));
        pending.push((middle, right, depth + 1));
        pending.push((left, middle, depth + 1));
    }
    points.sort_unstable_by_key(|(position, _)| *position);
    Ok(points.into_iter().map(|(_, value)| value).collect())
}
