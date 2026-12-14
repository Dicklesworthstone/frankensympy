//! Independent change-of-variable checks for convergent rational tails.
//!
//! For a finite anchor `a` and direction `d = ±1`, set
//! `x = (d + (a-d)t)/t`, with `0 < t <= 1`. If `P/Q` has degree gap
//! at least two, its absolute-Jacobian transform is
//! `t^(deg Q-deg P-2) H_P(t)/H_Q(t)`. Here `H` is the homogeneous
//! polynomial evaluated at `(d+(a-d)t, t)`. The denominator at zero
//! is the original leading coefficient times `d^(deg Q)`, hence nonzero.
//!
//! This checker only establishes that exact transformation and continuous
//! extension at infinity. The caller must separately prove the complete
//! original source and all its guards are defined along the tail, then check
//! the proper integral of the transformed source. It never proves a principal
//! value, discharges a finite source pole, or trusts a proposed antiderivative.
//! No optimizing polynomial/calculus generator is a dependency of this module.

use fsym_budget::{BudgetMeter, Dimension, MeterError};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{BigRational, Expr, Symbol};
use num_traits::{One, Zero};
use thiserror::Error;

pub const MAX_COMPACTIFICATION_DEGREE: usize = 32;
pub const MAX_COMPACTIFICATION_INPUT_BITS: u64 = 4096;
const MAX_SYMBOL_BYTES: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RationalTailDirection {
    Left,
    Right,
}

impl RationalTailDirection {
    pub fn sign(self) -> i64 {
        match self {
            Self::Left => -1,
            Self::Right => 1,
        }
    }
}

#[derive(Debug, Error)]
pub enum RationalCompactificationError {
    #[error("invalid rational tail compactification: {0}")]
    Invalid(&'static str),
    #[error("rational tail does not decay at least quadratically")]
    InsufficientDecay,
    #[error("{0}")]
    Meter(#[from] MeterError),
    #[error("{0}")]
    Arithmetic(#[from] RationalArithmeticError),
}

/// Checked substitution identity, not by itself an integral receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RationalTailCompactificationVerification {
    infinity_power: usize,
}

impl RationalTailCompactificationVerification {
    pub fn infinity_power(&self) -> usize {
        self.infinity_power
    }
}

type Result<T> = std::result::Result<T, RationalCompactificationError>;

fn invalid(message: &'static str) -> RationalCompactificationError {
    RationalCompactificationError::Invalid(message)
}

fn scalar_bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn tick(meter: &mut impl BudgetMeter, count: u64) -> Result<()> {
    meter.checkpoint()?;
    meter.charge(Dimension::ComputeSteps, count.max(1))?;
    Ok(())
}

fn validate_coefficients(values: &[BigRational], meter: &mut impl BudgetMeter) -> Result<()> {
    tick(meter, 1)?;
    if values.is_empty() || values.len() > MAX_COMPACTIFICATION_DEGREE + 1 {
        return Err(invalid("coefficient count exceeds the degree-32 lane"));
    }
    if values.len() > 1 && values.last().is_some_and(Zero::is_zero) {
        return Err(invalid("noncanonical trailing zero coefficient"));
    }
    for value in values {
        tick(meter, scalar_bits(value).div_ceil(64))?;
        if scalar_bits(value) > MAX_COMPACTIFICATION_INPUT_BITS || !value.denom().is_positive() {
            return Err(invalid("invalid coefficient or coefficient height limit"));
        }
    }
    Ok(())
}

// Canonical scalar identity only compares bounded integer limbs. It does not
// invoke rational ordering or form an unmetered common denominator.
fn scalar(expression: &Expr, expected: &BigRational, meter: &mut impl BudgetMeter) -> Result<()> {
    tick(meter, scalar_bits(expected).div_ceil(64))?;
    match expression {
        Expr::Rational(value)
            if value.numer() == expected.numer() && value.denom() == expected.denom() =>
        {
            Ok(())
        }
        _ => Err(invalid(
            "homogeneous coefficient does not match the original",
        )),
    }
}

fn integer(expression: &Expr, expected: i64, meter: &mut impl BudgetMeter) -> Result<()> {
    tick(meter, 1)?;
    match expression {
        Expr::Integer(value) if value.to_i64() == Some(expected) => Ok(()),
        _ => Err(invalid("invalid compactification integer or exponent")),
    }
}

fn variable(expression: &Expr, expected: &Symbol, meter: &mut impl BudgetMeter) -> Result<()> {
    tick(meter, expected.name.len().div_ceil(8).max(1) as u64)?;
    match expression {
        Expr::Sym(value) if value == expected => Ok(()),
        _ => Err(invalid("compactification variable identity mismatch")),
    }
}

fn variable_power(
    expression: &Expr,
    exponent: usize,
    symbol: &Symbol,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    if exponent == 0 {
        return integer(expression, 1, meter);
    }
    if exponent == 1 {
        return variable(expression, symbol, meter);
    }
    tick(meter, 1)?;
    let Expr::Pow(base, power) = expression else {
        return Err(invalid("missing homogeneous variable power"));
    };
    variable(base, symbol, meter)?;
    integer(power, exponent as i64, meter)
}

fn affine_power(
    expression: &Expr,
    exponent: usize,
    slope: &BigRational,
    direction: RationalTailDirection,
    symbol: &Symbol,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    if exponent == 0 {
        return integer(expression, 1, meter);
    }
    tick(meter, 1)?;
    let base = if exponent == 1 {
        expression
    } else {
        let Expr::Pow(base, power) = expression else {
            return Err(invalid("missing homogeneous affine power"));
        };
        integer(power, exponent as i64, meter)?;
        base.as_ref()
    };
    if slope.is_zero() {
        return integer(base, direction.sign(), meter);
    }
    let Expr::Add(terms) = base else {
        return Err(invalid("invalid compactification affine numerator"));
    };
    if terms.len() != 2 {
        return Err(invalid("invalid compactification affine arity"));
    }
    integer(&terms[0], direction.sign(), meter)?;
    if slope.is_one() {
        return variable(&terms[1], symbol, meter);
    }
    let Expr::Mul(factors) = &terms[1] else {
        return Err(invalid("invalid compactification affine slope"));
    };
    if factors.len() != 2 {
        return Err(invalid("invalid compactification slope arity"));
    }
    scalar(&factors[0], slope, meter)?;
    variable(&factors[1], symbol, meter)
}

fn product_parts<'a>(
    expression: &'a Expr,
    count: usize,
    meter: &mut impl BudgetMeter,
) -> Result<&'a [Expr]> {
    tick(meter, 1)?;
    if count == 1 {
        return Ok(std::slice::from_ref(expression));
    }
    let Expr::Mul(factors) = expression else {
        return Err(invalid("missing nonunit homogeneous product"));
    };
    if factors.len() != count {
        return Err(invalid("nonunit factor coverage mismatch"));
    }
    Ok(factors)
}

fn homogeneous(
    expression: &Expr,
    coefficients: &[BigRational],
    slope: &BigRational,
    direction: RationalTailDirection,
    symbol: &Symbol,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    tick(meter, coefficients.len() as u64)?;
    if coefficients.len() == 1 && coefficients[0].is_zero() {
        return integer(expression, 0, meter);
    }
    let count = coefficients.iter().filter(|value| !value.is_zero()).count();
    let terms = if count == 1 {
        std::slice::from_ref(expression)
    } else {
        let Expr::Add(terms) = expression else {
            return Err(invalid("missing homogeneous polynomial sum"));
        };
        if terms.len() != count {
            return Err(invalid("homogeneous polynomial term coverage mismatch"));
        }
        terms.as_slice()
    };
    let degree = coefficients.len() - 1;
    let mut term_index = 0;
    for (index, coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        tick(meter, 1)?;
        let scalar_present = !coefficient.is_one();
        let variable_present = degree != index;
        let affine_present = index != 0;
        let factor_count = usize::from(scalar_present)
            + usize::from(variable_present)
            + usize::from(affine_present);
        if factor_count == 0 {
            integer(&terms[term_index], 1, meter)?;
            term_index += 1;
            continue;
        }
        let factors = product_parts(&terms[term_index], factor_count, meter)?;
        let mut position = 0;
        if scalar_present {
            scalar(&factors[position], coefficient, meter)?;
            position += 1;
        }
        if variable_present {
            variable_power(&factors[position], degree - index, symbol, meter)?;
            position += 1;
        }
        if affine_present {
            affine_power(&factors[position], index, slope, direction, symbol, meter)?;
        }
        term_index += 1;
    }
    Ok(())
}

/// Check the exact held homogeneous form independently of its producer.
/// Unknown syntax, altered coefficients, Jacobians, anchors, directions,
/// or same-printing distinct symbols cannot establish the substitution.
#[allow(clippy::too_many_arguments)]
pub fn verify_rational_tail_compactification(
    numerator: &[BigRational],
    denominator: &[BigRational],
    anchor: &BigRational,
    direction: RationalTailDirection,
    symbol: &Symbol,
    transformed: &Expr,
    meter: &mut impl BudgetMeter,
) -> Result<RationalTailCompactificationVerification> {
    validate_coefficients(numerator, meter)?;
    validate_coefficients(denominator, meter)?;
    if denominator.len() == 1 && denominator[0].is_zero() {
        return Err(invalid("zero original denominator"));
    }
    if scalar_bits(anchor) > MAX_COMPACTIFICATION_INPUT_BITS
        || !anchor.denom().is_positive()
        || symbol.name.len() > MAX_SYMBOL_BYTES
    {
        return Err(invalid("finite anchor or variable storage limit"));
    }
    let infinity_power = if numerator.len() == 1 && numerator[0].is_zero() {
        // A zero integrand still retains its full original denominator.
        0
    } else {
        denominator
            .len()
            .checked_sub(numerator.len() + 2)
            .ok_or(RationalCompactificationError::InsufficientDecay)?
    };
    let slope = anchor.metered_sub(&BigRational::from_integer(direction.sign().into()), meter)?;
    tick(meter, 1)?;
    let numerator_present = numerator.len() != 1 || !numerator[0].is_one();
    let factor_count = 1 + usize::from(infinity_power != 0) + usize::from(numerator_present);
    let factors = product_parts(transformed, factor_count, meter)?;
    let mut position = 0;
    if infinity_power != 0 {
        variable_power(&factors[position], infinity_power, symbol, meter)?;
        position += 1;
    }
    if numerator_present {
        homogeneous(
            &factors[position],
            numerator,
            &slope,
            direction,
            symbol,
            meter,
        )?;
        position += 1;
    }
    let Expr::Pow(base, power) = &factors[position] else {
        return Err(invalid("missing transformed denominator inverse"));
    };
    integer(power, -1, meter)?;
    homogeneous(base, denominator, &slope, direction, symbol, meter)?;
    meter.checkpoint()?;
    Ok(RationalTailCompactificationVerification { infinity_power })
}
