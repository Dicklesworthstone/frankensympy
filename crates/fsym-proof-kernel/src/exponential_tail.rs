//! Independent absolute bounds for rationally weighted exponential tails.
//!
//! Write a tail as `x = T + d*u`, `u >= 0`, `d = ±1`. A checked translation
//! gives `P/Q` and `G` in this coordinate. If all coefficients of `Q` have
//! the sign of its nonzero constant, then `|Q(u)| >= |Q(0)|`. If every
//! nonconstant coefficient of `G` is nonpositive and `G_1 = -lambda < 0`,
//! then `G(u) <= G(0) - lambda*u`. Consequently
//!
//! `integral |P/Q * exp(G)| <= exp(G(0))/|Q(0)| * sum |P_k| k!/lambda^(k+1)`.
//!
//! The exponential factor is bounded by `(3/8)^K` after checking `G(0) <= -K`.
//! This follows from `exp(1) > 1 + 1 + 1/2 + 1/6 = 8/3`; it requires no
//! floating estimate or unmetered transcendental kernel. Each tail converges
//! absolutely. No cancellation between opposite infinities is used.
//!
//! A separate structural check binds the complete held source to its rational
//! amplitude and exponential argument. Callers must also verify both rational
//! source certificates and discharge every original guard on the entire
//! integration domain. This module depends on neither polynomial nor calculus
//! generators and reconstructs translations with a bounded Horner recurrence.

use crate::rational_compactification::RationalTailDirection;
use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{BallError, BigRational, Expr, RealBall};
use num_traits::{One, Signed, Zero};
use std::mem::size_of;
use thiserror::Error;

pub const MAX_EXPONENTIAL_POLYNOMIAL_DEGREE: usize = 8;
pub const MAX_EXPONENTIAL_TAIL_ORDER: u32 = 4096;
const MAX_RATIONAL_DEGREE: usize = 32;
const MAX_INPUT_BITS: u64 = 4096;
const MAX_WORK_BITS: u64 = 32_768;
const MAX_SOURCE_NODES: usize = 4096;
const MAX_SOURCE_DEPTH: usize = 64;
const MAX_NAME_BYTES: usize = 65_536;
const MAX_REFERENCE_STEPS: u64 = 2_000_000;
const MAX_REFERENCE_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum ExponentialTailError {
    #[error("unsupported rational exponential source: {0}")]
    UnsupportedSource(&'static str),
    #[error("invalid rational exponential witness: {0}")]
    InvalidWitness(&'static str),
    #[error("this infinite direction has no supported polynomial exponential decay")]
    UnsupportedDecay,
    #[error("the proposed cutoff does not establish a separated decaying tail")]
    CutoffInsufficient,
    #[error("rational exponential tail resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("{0}")]
    Meter(#[from] MeterError),
    #[error("{0}")]
    Arithmetic(#[from] RationalArithmeticError),
    #[error("{0}")]
    Ball(#[from] BallError),
}

/// A bounded ordinary tail, with no public constructor or deserializer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExponentialTailVerification {
    enclosure: RealBall,
    decay_rate: BigRational,
    cutoff: BigRational,
    exponential_order: u32,
}

impl ExponentialTailVerification {
    pub fn enclosure(&self) -> &RealBall {
        &self.enclosure
    }
    pub fn decay_rate(&self) -> &BigRational {
        &self.decay_rate
    }
    pub fn cutoff(&self) -> &BigRational {
        &self.cutoff
    }
    pub fn exponential_order(&self) -> u32 {
        self.exponential_order
    }
}

type Result<T> = std::result::Result<T, ExponentialTailError>;

struct Reference<'a, M> {
    meter: &'a mut M,
    steps: u64,
    bytes: u64,
}

impl<'a, M: BudgetMeter> Reference<'a, M> {
    fn new(meter: &'a mut M) -> Self {
        Self {
            meter,
            steps: 0,
            bytes: 0,
        }
    }

    fn tick(&mut self, units: u64) -> Result<()> {
        self.checkpoint()?;
        self.charge(Dimension::ComputeSteps, units.max(1))?;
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

    fn scalar_copy(&mut self, value: &BigRational) -> Result<BigRational> {
        self.reserve(
            size_of::<BigRational>() as u64 + 2 * bits(value).div_ceil(8),
            2,
        )?;
        Ok(value.clone())
    }

    fn scalar_work(&mut self, left: &BigRational, right: &BigRational) -> Result<()> {
        self.tick(1)?;
        if bits(left).saturating_add(bits(right)).saturating_add(1) > MAX_WORK_BITS {
            return Err(ExponentialTailError::ResourceLimit(
                "scalar growth preflight",
            ));
        }
        Ok(())
    }

    fn add(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.scalar_work(left, right)?;
        let result = left.metered_add(right, self)?;
        valid_scalar(&result, MAX_WORK_BITS)?;
        Ok(result)
    }

    fn mul(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.scalar_work(left, right)?;
        let result = left.metered_mul(right, self)?;
        valid_scalar(&result, MAX_WORK_BITS)?;
        Ok(result)
    }

    fn div(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.scalar_work(left, right)?;
        let result = left.metered_div(right, self)?;
        valid_scalar(&result, MAX_WORK_BITS)?;
        Ok(result)
    }

    fn neg(&mut self, value: &BigRational) -> Result<BigRational> {
        self.scalar_work(&BigRational::zero(), value)?;
        Ok(BigRational::zero().metered_sub(value, self)?)
    }

    fn absolute(&mut self, value: &BigRational) -> Result<BigRational> {
        if value.is_negative() {
            self.neg(value)
        } else {
            self.scalar_copy(value)
        }
    }

    fn translate(
        &mut self,
        coefficients: &[BigRational],
        cutoff: &BigRational,
        direction: RationalTailDirection,
    ) -> Result<Vec<BigRational>> {
        self.reserve(size_of::<BigRational>() as u64, 1)?;
        let mut result =
            vec![self.scalar_copy(coefficients.last().expect("validated coefficients"))?];
        let sign = BigRational::from_integer(direction.sign().into());
        for coefficient in coefficients.iter().rev().skip(1) {
            self.tick(1)?;
            self.reserve(
                (result.len() + 1) as u64 * (size_of::<BigRational>() as u64 + 16),
                (2 * result.len() + 3) as u64,
            )?;
            let mut next = vec![BigRational::zero(); result.len() + 1];
            for (index, value) in result.iter().enumerate() {
                let constant = self.mul(value, cutoff)?;
                next[index] = self.add(&next[index], &constant)?;
                let linear = self.mul(value, &sign)?;
                next[index + 1] = self.add(&next[index + 1], &linear)?;
            }
            next[0] = self.add(&next[0], coefficient)?;
            result = next;
        }
        Ok(result)
    }
}

impl<M: BudgetMeter> BudgetMeter for Reference<'_, M> {
    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        self.meter.checkpoint()
    }
    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }
    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        let mut steps = self.steps;
        let mut bytes = self.bytes;
        for &(dimension, amount) in charges {
            let (counter, cap) = match dimension {
                Dimension::ComputeSteps => (&mut steps, MAX_REFERENCE_STEPS),
                Dimension::MemoryBytes => (&mut bytes, MAX_REFERENCE_BYTES),
                _ => continue,
            };
            let remaining = cap.saturating_sub(*counter);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            *counter += amount;
        }
        self.meter.charge_batch(charges)?;
        self.steps = steps;
        self.bytes = bytes;
        Ok(())
    }
}

fn bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn valid_scalar(value: &BigRational, maximum: u64) -> Result<()> {
    if bits(value) > maximum || !value.denom().is_positive() {
        return Err(ExponentialTailError::ResourceLimit(
            "rational coefficient height",
        ));
    }
    Ok(())
}

fn validate(
    coefficients: &[BigRational],
    degree: usize,
    work: &mut Reference<'_, impl BudgetMeter>,
) -> Result<()> {
    work.tick(1)?;
    if coefficients.is_empty() || coefficients.len() > degree + 1 {
        return Err(ExponentialTailError::ResourceLimit("polynomial degree"));
    }
    if coefficients.len() > 1 && coefficients.last().is_some_and(Zero::is_zero) {
        return Err(ExponentialTailError::InvalidWitness(
            "noncanonical trailing zero",
        ));
    }
    for coefficient in coefficients {
        valid_scalar(coefficient, MAX_INPUT_BITS)?;
        work.tick(bits(coefficient).div_ceil(64))?;
    }
    Ok(())
}

fn inspect_source(
    expression: &Expr,
    depth: usize,
    nodes: &mut usize,
    work: &mut Reference<'_, impl BudgetMeter>,
) -> Result<u64> {
    *nodes += 1;
    if *nodes > MAX_SOURCE_NODES || depth > MAX_SOURCE_DEPTH {
        return Err(ExponentialTailError::ResourceLimit("source traversal"));
    }
    work.tick(1)?;
    let mut units = 1;
    match expression {
        Expr::Integer(value) => {
            if value.bits() > MAX_INPUT_BITS {
                return Err(ExponentialTailError::ResourceLimit("source integer height"));
            }
            units += value.bits().div_ceil(64);
        }
        Expr::Rational(value) => {
            valid_scalar(value, MAX_INPUT_BITS)?;
            units += bits(value).div_ceil(64);
        }
        Expr::Sym(symbol) => {
            if symbol.name.len() > MAX_NAME_BYTES {
                return Err(ExponentialTailError::ResourceLimit("symbol name"));
            }
            units += symbol.name.len().div_ceil(8) as u64;
        }
        Expr::Const(_) => {}
        Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
            if children.len() > MAX_SOURCE_NODES.saturating_sub(*nodes) {
                return Err(ExponentialTailError::ResourceLimit("source arity"));
            }
            if let Expr::Function(name, _) = expression {
                if name.len() > MAX_NAME_BYTES {
                    return Err(ExponentialTailError::ResourceLimit("function name"));
                }
                units += name.len().div_ceil(8) as u64;
            }
            for child in children {
                units += inspect_source(child, depth + 1, nodes, work)?;
            }
        }
        Expr::Pow(base, exponent) => {
            units += inspect_source(base, depth + 1, nodes, work)?;
            units += inspect_source(exponent, depth + 1, nodes, work)?;
        }
    }
    work.tick(units)?;
    Ok(units)
}

/// Check multiplication associativity only; retain every other original
/// child, including held zeros, inverses, powers and the exact typed symbols.
pub fn verify_exponential_factorization(
    source: &Expr,
    amplitude: &Expr,
    exponent: &Expr,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    let mut work = Reference::new(meter);
    inspect_source(source, 0, &mut 0, &mut work)?;
    let amplitude_units = inspect_source(amplitude, 0, &mut 0, &mut work)?;
    let exponent_units = inspect_source(exponent, 0, &mut 0, &mut work)?;
    work.reserve(MAX_SOURCE_NODES as u64 * size_of::<&Expr>() as u64, 1)?;
    let mut factors = Vec::with_capacity(MAX_SOURCE_NODES);
    fn flatten<'a>(
        source: &'a Expr,
        factors: &mut Vec<&'a Expr>,
        work: &mut Reference<'_, impl BudgetMeter>,
    ) -> Result<()> {
        work.tick(1)?;
        if let Expr::Mul(children) = source {
            for child in children {
                flatten(child, factors, work)?;
            }
        } else {
            factors.push(source);
        }
        Ok(())
    }
    flatten(source, &mut factors, &mut work)?;
    let mut found = None;
    for (index, factor) in factors.iter().enumerate() {
        work.tick(1)?;
        if let Expr::Function(name, arguments) = factor {
            if name == "exp" {
                if arguments.len() != 1 || found.is_some() {
                    return Err(ExponentialTailError::UnsupportedSource(
                        "exactly one exponential factor is required",
                    ));
                }
                found = Some((index, &arguments[0]));
            }
        }
    }
    let (index, original_exponent) = found.ok_or(ExponentialTailError::UnsupportedSource(
        "missing exponential factor",
    ))?;
    work.tick(exponent_units)?;
    if exponent != original_exponent {
        return Err(ExponentialTailError::InvalidWitness(
            "exponent is not the original held argument",
        ));
    }
    factors.remove(index);
    work.tick(amplitude_units)?;
    let matches = match factors.len() {
        0 => matches!(amplitude, Expr::Integer(value) if value.to_i64() == Some(1)),
        1 => amplitude == factors[0],
        _ => {
            let Expr::Mul(children) = amplitude else {
                return Err(ExponentialTailError::InvalidWitness(
                    "missing complete rational factor product",
                ));
            };
            children.len() == factors.len()
                && children
                    .iter()
                    .zip(factors)
                    .all(|(left, right)| left == right)
        }
    };
    if !matches {
        return Err(ExponentialTailError::InvalidWitness(
            "rational factor source coverage mismatch",
        ));
    }
    work.checkpoint()?;
    Ok(())
}

/// Independently reconstruct and bound one ordinary infinite tail. These
/// coefficient inputs must separately be bound to the receiver's original
/// source; the numerical result is never an antiderivative or principal value.
#[allow(clippy::too_many_arguments)]
pub fn verify_exponential_tail(
    numerator: &[BigRational],
    denominator: &[BigRational],
    exponent: &[BigRational],
    cutoff: &BigRational,
    direction: RationalTailDirection,
    exponential_order: u32,
    meter: &mut impl BudgetMeter,
) -> Result<ExponentialTailVerification> {
    let mut work = Reference::new(meter);
    validate(numerator, MAX_RATIONAL_DEGREE, &mut work)?;
    validate(denominator, MAX_RATIONAL_DEGREE, &mut work)?;
    validate(exponent, MAX_EXPONENTIAL_POLYNOMIAL_DEGREE, &mut work)?;
    valid_scalar(cutoff, MAX_INPUT_BITS)?;
    if denominator.len() == 1 && denominator[0].is_zero() {
        return Err(ExponentialTailError::InvalidWitness(
            "zero rational denominator",
        ));
    }
    if exponential_order > MAX_EXPONENTIAL_TAIL_ORDER {
        return Err(ExponentialTailError::ResourceLimit(
            "exponential bound order",
        ));
    }
    if exponent.len() < 2 {
        return Err(ExponentialTailError::UnsupportedDecay);
    }
    let reflected = direction == RationalTailDirection::Left && (exponent.len() - 1) % 2 != 0;
    let leading_negative = exponent.last().expect("validated exponent").is_negative() != reflected;
    if !leading_negative {
        return Err(ExponentialTailError::UnsupportedDecay);
    }
    let p = work.translate(numerator, cutoff, direction)?;
    let q = work.translate(denominator, cutoff, direction)?;
    let g = work.translate(exponent, cutoff, direction)?;
    let denominator_negative = q[0].is_negative();
    if q[0].is_zero()
        || q.iter().any(|coefficient| {
            if denominator_negative {
                coefficient.is_positive()
            } else {
                coefficient.is_negative()
            }
        })
        || !g[1].is_negative()
        || g.iter().skip(1).any(Signed::is_positive)
    {
        return Err(ExponentialTailError::CutoffInsufficient);
    }
    let order = BigRational::from_integer(exponential_order.into());
    if work.add(&g[0], &order)?.is_positive() {
        return Err(ExponentialTailError::CutoffInsufficient);
    }
    let rate = work.neg(&g[1])?;
    let denominator_floor = work.absolute(&q[0])?;
    let mut moment = work.div(&BigRational::one(), &rate)?;
    let mut sum = BigRational::zero();
    for (index, coefficient) in p.iter().enumerate() {
        work.tick(1)?;
        if !coefficient.is_zero() {
            let magnitude = work.absolute(coefficient)?;
            let term = work.mul(&magnitude, &moment)?;
            sum = work.add(&sum, &term)?;
        }
        if index + 1 < p.len() {
            let next = work.mul(
                &moment,
                &BigRational::from_integer(((index + 1) as u64).into()),
            )?;
            moment = work.div(&next, &rate)?;
        }
    }
    let exponential_bound =
        BigRational::new(3.into(), 8.into()).metered_pow(exponential_order as i32, &mut work)?;
    valid_scalar(&exponential_bound, MAX_WORK_BITS)?;
    let weighted = work.mul(&exponential_bound, &sum)?;
    let bound = work.div(&weighted, &denominator_floor)?;
    let nonnegative = p.iter().all(|coefficient| !coefficient.is_negative());
    let nonpositive = p.iter().all(|coefficient| !coefficient.is_positive());
    let enclosure = if nonnegative || nonpositive {
        let radius = work.div(&bound, &BigRational::from_integer(2.into()))?;
        let midpoint = if nonpositive != denominator_negative {
            work.neg(&radius)?
        } else {
            work.scalar_copy(&radius)?
        };
        RealBall::new(midpoint, radius)?
    } else {
        RealBall::new(BigRational::zero(), bound)?
    };
    let cutoff = work.scalar_copy(cutoff)?;
    work.reserve(size_of::<ExponentialTailVerification>() as u64, 1)?;
    let accepted = ExponentialTailVerification {
        enclosure,
        decay_rate: rate,
        cutoff,
        exponential_order,
    };
    work.checkpoint()?;
    Ok(accepted)
}
