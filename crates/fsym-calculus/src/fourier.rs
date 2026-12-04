//! Bounded ordinary Fourier transforms in the cycles-per-unit convention.
//!
//! This catalog applies three closed real-line integral identities, with their
//! convergence premises checked using exact rational arithmetic:
//! P(x)*exp(-a*x^2+b*x+c), a > 0; exp(c-a*abs(b*x+d)), a > 0, b != 0;
//! and 1/(a*x^2+b*x+c), a > 0, 4*a*c-b^2 > 0.
//! The Gaussian weight P has rational coefficients and degree at most sixteen.
//! Its moment recurrence is checked separately against the exact finite
//! Gaussian pairing formula before constructing the transform.
//! Finite sums and rational multiples compose these absolutely integrable
//! functions. Nonzero constants and other distributions are deliberately not
//! ordinary integrals. The angular-frequency catalog in transforms retains
//! its separate API and convention.
//! Forward and inverse directions use exp(-2*pi*I*k*x) and
//! exp(+2*pi*I*k*x), respectively; the direction remains typed in the result.
//!
//! Original syntax is inspected before normalization, including every child
//! of zero products and powers. No numerical sampling or assumed sign admits
//! a rule. These direct catalog identities are not portable proof-kernel
//! certificates or a general transform/completeness claim.

#![forbid(unsafe_code)]

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::elementary::rational_expr;
use fsym_core::{BigRational, Constant, Expr, Symbol};
use num_traits::{One, Signed, Zero};
use std::sync::Arc;
use thiserror::Error;

mod half_line;
pub use half_line::{HalfLineKernel, OrdinaryHalfLineTransform, metered_half_line_transform};
mod hankel;
pub use hankel::{OrdinaryHankelTransform, metered_hankel_transform};

const MAX_NODES: usize = 4096;
const MAX_DEPTH: usize = 64;
const MAX_NAMES: usize = 65_536;
const MAX_INPUT_BITS: u64 = 4096;
const MAX_WORK_BITS: u64 = 65_536;
const MAX_POWER: u64 = 16;
const MAX_GAUSSIAN_WEIGHT_DEGREE: usize = 16;
const MAX_TERMS: usize = 64;
const MAX_OUTPUT_NODES: usize = 8192;
const MAX_COMPUTE: u64 = 20_000_000;
const MAX_MEMORY: u64 = 128 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum FourierError {
    #[error("ordinary Fourier catalog does not support {0}")]
    Unsupported(&'static str),
    #[error("ordinary Fourier transform refused: {0}")]
    Refused(&'static str),
    #[error(transparent)]
    Meter(#[from] MeterError),
    #[error(transparent)]
    Arithmetic(RationalArithmeticError),
}

impl From<RationalArithmeticError> for FourierError {
    fn from(error: RationalArithmeticError) -> Self {
        match error {
            RationalArithmeticError::Meter(error) => Self::Meter(error),
            error => Self::Arithmetic(error),
        }
    }
}

type Result<T> = std::result::Result<T, FourierError>;
type Polynomial = Vec<BigRational>;

/// The sign of the oscillatory kernel in the cycles-per-unit convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FourierDirection {
    Forward,
    Inverse,
}

struct Work<'a, M> {
    meter: &'a mut M,
    direction: FourierDirection,
    compute: u64,
    memory: u64,
    terms: usize,
    output_nodes: usize,
    used_bilateral_identity: bool,
    used_cauchy_identity: bool,
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M, direction: FourierDirection) -> Self {
        Self {
            meter,
            direction,
            compute: 0,
            memory: 0,
            terms: 0,
            output_nodes: 0,
            used_bilateral_identity: false,
            used_cauchy_identity: false,
        }
    }

    fn allocate(&mut self, count: usize, bytes: u64) -> Result<()> {
        self.checkpoint()?;
        self.charge_batch(&[
            (Dimension::ComputeSteps, count.max(1) as u64),
            (Dimension::AllocationCount, count.max(1) as u64),
            (Dimension::MemoryBytes, bytes.max(1)),
        ])?;
        Ok(())
    }

    fn copy(&mut self, value: &BigRational) -> Result<BigRational> {
        self.allocate(1, 64 + 2 * bits(value).div_ceil(8))?;
        Ok(value.clone())
    }

    fn preflight(&mut self, left: &BigRational, right: &BigRational) -> Result<()> {
        self.checkpoint()?;
        if bits(left).saturating_add(bits(right)).saturating_add(2) > MAX_WORK_BITS {
            return Err(FourierError::Refused("intermediate scalar growth bound"));
        }
        Ok(())
    }

    fn add(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        Ok(left.metered_add(right, self)?)
    }

    fn mul(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        Ok(left.metered_mul(right, self)?)
    }

    fn div(&mut self, left: &BigRational, right: &BigRational) -> Result<BigRational> {
        self.preflight(left, right)?;
        if right.is_zero() {
            return Err(FourierError::Refused("undefined rational division"));
        }
        Ok(left.metered_div(right, self)?)
    }

    fn pow(&mut self, base: &BigRational, power: i32) -> Result<BigRational> {
        self.checkpoint()?;
        if base.is_zero() && power <= 0 {
            return Err(FourierError::Refused("undefined zero power"));
        }
        if bits(base).saturating_mul(u64::from(power.unsigned_abs()).max(1)) > MAX_WORK_BITS / 2 {
            return Err(FourierError::Refused("rational power growth bound"));
        }
        Ok(base.metered_pow(power, self)?)
    }

    fn output(&mut self, children: usize) -> Result<()> {
        self.output_nodes += 1;
        if self.output_nodes > MAX_OUTPUT_NODES {
            return Err(FourierError::Refused("output node bound"));
        }
        self.allocate(children + 1, 128 * (children + 1) as u64)
    }

    fn scalar(&mut self, value: &BigRational) -> Result<Expr> {
        self.output(0)?;
        Ok(rational_expr(self.copy(value)?))
    }

    fn symbol(&mut self, symbol: &Symbol) -> Result<Expr> {
        self.output(0)?;
        self.allocate(1, symbol.name.len() as u64)?;
        Ok(Expr::Sym(symbol.clone()))
    }

    fn constant(&mut self, constant: Constant) -> Result<Expr> {
        self.output(0)?;
        Ok(Expr::Const(constant))
    }

    fn sum(&mut self, mut terms: Vec<Expr>) -> Result<Expr> {
        terms.retain(|term| !term.is_zero());
        match terms.len() {
            0 => self.scalar(&BigRational::zero()),
            1 => Ok(terms.pop().expect("one term")),
            count => {
                self.output(count)?;
                Ok(Expr::Add(terms))
            }
        }
    }

    fn product(&mut self, mut factors: Vec<Expr>) -> Result<Expr> {
        // Only generated, finite-on-the-real-axis factors enter this helper.
        if factors.iter().any(Expr::is_zero) {
            return self.scalar(&BigRational::zero());
        }
        factors.retain(|factor| !factor.is_one());
        match factors.len() {
            0 => self.scalar(&BigRational::one()),
            1 => Ok(factors.pop().expect("one factor")),
            count => {
                self.output(count)?;
                Ok(Expr::Mul(factors))
            }
        }
    }

    fn power(&mut self, base: Expr, exponent: BigRational) -> Result<Expr> {
        let exponent = self.scalar(&exponent)?;
        self.output(2)?;
        Ok(Expr::Pow(Arc::new(base), Arc::new(exponent)))
    }

    fn exp(&mut self, argument: Expr) -> Result<Expr> {
        if argument.is_zero() {
            return self.scalar(&BigRational::one());
        }
        self.output(1)?;
        Ok(Expr::Function("exp".into(), vec![argument]))
    }

    fn absolute(&mut self, argument: Expr) -> Result<Expr> {
        self.output(1)?;
        Ok(Expr::Function("Abs".into(), vec![argument]))
    }

    fn catalog_term(&mut self) -> Result<()> {
        self.terms += 1;
        if self.terms > MAX_TERMS {
            return Err(FourierError::Refused("more than sixty-four catalog terms"));
        }
        Ok(())
    }
}

impl<M: BudgetMeter> BudgetMeter for Work<'_, M> {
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
        let (mut compute, mut memory) = (self.compute, self.memory);
        for &(dimension, amount) in charges {
            let (used, limit) = match dimension {
                Dimension::ComputeSteps => (&mut compute, MAX_COMPUTE),
                Dimension::MemoryBytes => (&mut memory, MAX_MEMORY),
                _ => continue,
            };
            let remaining = limit.saturating_sub(*used);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            *used += amount;
        }
        self.meter.charge_batch(charges)?;
        (self.compute, self.memory) = (compute, memory);
        Ok(())
    }
}

fn bits(value: &BigRational) -> u64 {
    value.numer().bits().max(value.denom().bits()).max(1)
}

fn preflight<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<()> {
    preflight_with_power_bound(source, variable, frequency, MAX_POWER, work)
}

fn preflight_with_power_bound<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    max_power: u64,
    work: &mut Work<'_, M>,
) -> Result<()> {
    let mut names = variable.name.len().saturating_add(frequency.name.len());
    if names > MAX_NAMES {
        return Err(FourierError::Refused("variable names exceed their bound"));
    }
    if variable == frequency {
        return Err(FourierError::Refused(
            "integration and frequency variables must be distinct",
        ));
    }
    work.allocate(MAX_NODES, MAX_NODES as u64 * 32)?;
    let mut pending = Vec::with_capacity(MAX_NODES);
    pending.push((source, 0));
    let mut visited = 0;
    while let Some((node, depth)) = pending.pop() {
        work.charge(Dimension::ComputeSteps, 1)?;
        visited += 1;
        if depth > MAX_DEPTH || visited > MAX_NODES {
            return Err(FourierError::Refused("original source node/depth bound"));
        }
        match node {
            Expr::Integer(value) if value.bits() > MAX_INPUT_BITS => {
                return Err(FourierError::Refused("input coefficient exceeds 4096 bits"));
            }
            Expr::Rational(value) if bits(value) > MAX_INPUT_BITS => {
                return Err(FourierError::Refused("input coefficient exceeds 4096 bits"));
            }
            Expr::Sym(symbol) => {
                names = names.saturating_add(symbol.name.len());
                if names > MAX_NAMES {
                    return Err(FourierError::Refused("source name bound"));
                }
                work.charge(
                    Dimension::ComputeSteps,
                    symbol.name.len().div_ceil(64).max(1) as u64,
                )?;
                if symbol == frequency {
                    return Err(FourierError::Refused(
                        "source depends on the frequency variable",
                    ));
                }
            }
            Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
                if let Expr::Function(name, _) = node {
                    names = names.saturating_add(name.len());
                    if names > MAX_NAMES {
                        return Err(FourierError::Refused("source name bound"));
                    }
                }
                if children.len() > MAX_NODES.saturating_sub(visited + pending.len()) {
                    return Err(FourierError::Refused("original source node bound"));
                }
                pending.extend(children.iter().map(|child| (child, depth + 1)));
            }
            Expr::Pow(base, exponent) => {
                if let Expr::Integer(power) = exponent.as_ref() {
                    if power
                        .to_i64()
                        .is_none_or(|power| power.unsigned_abs() > max_power)
                    {
                        return Err(FourierError::Refused("original integer power bound"));
                    }
                    if base.is_zero() && !power.is_positive() {
                        return Err(FourierError::Refused("undefined original zero power"));
                    }
                }
                if 2 > MAX_NODES.saturating_sub(visited + pending.len()) {
                    return Err(FourierError::Refused("original source node bound"));
                }
                pending.push((base.as_ref(), depth + 1));
                pending.push((exponent.as_ref(), depth + 1));
            }
            Expr::Const(
                Constant::NaN
                | Constant::Infinity
                | Constant::NegativeInfinity
                | Constant::ComplexInfinity,
            ) => {
                return Err(FourierError::Refused("nonfinite original source"));
            }
            _ => {}
        }
    }
    Ok(())
}

fn number<M: BudgetMeter>(source: &Expr, work: &mut Work<'_, M>) -> Result<Option<BigRational>> {
    work.charge(Dimension::ComputeSteps, 1)?;
    match source {
        Expr::Integer(value) => {
            work.allocate(1, 64 + value.bits().div_ceil(8))?;
            Ok(Some(BigRational::from_integer(value.clone())))
        }
        Expr::Rational(value) => Ok(Some(work.copy(value)?)),
        Expr::Add(children) | Expr::Mul(children) => {
            let addition = matches!(source, Expr::Add(_));
            let mut value = if addition {
                BigRational::zero()
            } else {
                BigRational::one()
            };
            let mut supported = true;
            for child in children {
                match number(child, work)? {
                    Some(coefficient) => {
                        value = if addition {
                            work.add(&value, &coefficient)?
                        } else {
                            work.mul(&value, &coefficient)?
                        };
                    }
                    None => supported = false,
                }
            }
            Ok(supported.then_some(value))
        }
        Expr::Pow(base, exponent) => {
            let value = number(base, work)?;
            let Expr::Integer(power) = exponent.as_ref() else {
                return Ok(None);
            };
            let power = power
                .to_i64()
                .ok_or(FourierError::Refused("integer power bound"))?;
            match value {
                Some(value) => Ok(Some(work.pow(&value, power as i32)?)),
                None => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

fn trim(mut polynomial: Polynomial) -> Polynomial {
    while polynomial.len() > 1 && polynomial.last().is_some_and(Zero::is_zero) {
        polynomial.pop();
    }
    polynomial
}

fn polynomial_product<M: BudgetMeter>(
    left: &[BigRational],
    right: &[BigRational],
    work: &mut Work<'_, M>,
) -> Result<Polynomial> {
    polynomial_product_bounded(left, right, 2, work)
}

fn polynomial_product_bounded<M: BudgetMeter>(
    left: &[BigRational],
    right: &[BigRational],
    max_degree: usize,
    work: &mut Work<'_, M>,
) -> Result<Polynomial> {
    let degree = left.len() + right.len() - 2;
    if degree > max_degree {
        return Err(FourierError::Unsupported("polynomial degree bound"));
    }
    work.allocate(degree + 1, 64 * (degree + 1) as u64)?;
    let mut result = vec![BigRational::zero(); degree + 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            let product = work.mul(a, b)?;
            result[i + j] = work.add(&result[i + j], &product)?;
        }
    }
    Ok(trim(result))
}

fn polynomial<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Polynomial> {
    polynomial_bounded(source, variable, 2, work)
}

fn polynomial_bounded<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    max_degree: usize,
    work: &mut Work<'_, M>,
) -> Result<Polynomial> {
    work.charge(Dimension::ComputeSteps, 1)?;
    if let Some(value) = number(source, work)? {
        return Ok(vec![value]);
    }
    match source {
        Expr::Sym(symbol) if symbol == variable => {
            Ok(vec![BigRational::zero(), BigRational::one()])
        }
        Expr::Add(children) => {
            let mut result = vec![BigRational::zero()];
            for child in children {
                let child = polynomial_bounded(child, variable, max_degree, work)?;
                if result.len() < child.len() {
                    work.allocate(child.len(), 64 * child.len() as u64)?;
                    result.resize(child.len(), BigRational::zero());
                }
                for (value, term) in result.iter_mut().zip(child) {
                    *value = work.add(value, &term)?;
                }
            }
            Ok(trim(result))
        }
        Expr::Mul(children) => {
            let mut result = vec![BigRational::one()];
            for child in children {
                let child = polynomial_bounded(child, variable, max_degree, work)?;
                result = polynomial_product_bounded(&result, &child, max_degree, work)?;
            }
            Ok(result)
        }
        Expr::Pow(base, exponent) => {
            // Parse the original base even when the outer exponent is zero.
            let base = polynomial_bounded(base, variable, max_degree, work)?;
            let Expr::Integer(power) = exponent.as_ref() else {
                return Err(FourierError::Unsupported("noninteger polynomial powers"));
            };
            let power = power
                .to_i64()
                .ok_or(FourierError::Refused("integer power bound"))?;
            if power < 0 {
                return Err(FourierError::Unsupported(
                    "nonconstant reciprocal exponents",
                ));
            }
            if power == 0 && base.iter().all(Zero::is_zero) {
                return Err(FourierError::Refused(
                    "undefined original zero polynomial power",
                ));
            }
            let mut result = vec![BigRational::one()];
            for _ in 0..power {
                result = polynomial_product_bounded(&result, &base, max_degree, work)?;
            }
            Ok(result)
        }
        _ => Err(FourierError::Unsupported("nonrational polynomial source")),
    }
}

struct AbsoluteExponent {
    constant: BigRational,
    // coefficient * abs(x - center), with an exact rational center.
    term: Option<(BigRational, BigRational)>,
}

fn absolute_exponent<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<AbsoluteExponent> {
    work.charge(Dimension::ComputeSteps, 1)?;
    if let Some(constant) = number(source, work)? {
        return Ok(AbsoluteExponent {
            constant,
            term: None,
        });
    }
    match source {
        Expr::Function(name, arguments)
            if (name == "Abs" || name == "abs") && arguments.len() == 1 =>
        {
            let affine = polynomial(&arguments[0], variable, work)?;
            if affine.len() == 1 {
                return Ok(AbsoluteExponent {
                    constant: affine[0].abs(),
                    term: None,
                });
            }
            if affine.len() != 2 {
                return Err(FourierError::Unsupported(
                    "absolute value of a nonlinear argument",
                ));
            }
            let center = work.div(&(-&affine[0]), &affine[1])?;
            Ok(AbsoluteExponent {
                constant: BigRational::zero(),
                term: Some((affine[1].abs(), center)),
            })
        }
        Expr::Add(children) => {
            let mut result = AbsoluteExponent {
                constant: BigRational::zero(),
                term: None,
            };
            for child in children {
                let child = absolute_exponent(child, variable, work)?;
                result.constant = work.add(&result.constant, &child.constant)?;
                if let Some((coefficient, center)) = child.term {
                    match &mut result.term {
                        None => result.term = Some((coefficient, center)),
                        Some((old_coefficient, old_center)) => {
                            if old_center.metered_cmp(&center, work)?.is_ne() {
                                return Err(FourierError::Unsupported(
                                    "multiple absolute-value centers",
                                ));
                            }
                            *old_coefficient = work.add(old_coefficient, &coefficient)?;
                        }
                    }
                }
            }
            Ok(result)
        }
        Expr::Mul(children) => {
            let mut constant = BigRational::one();
            let mut dependent = None;
            for child in children {
                let child = absolute_exponent(child, variable, work)?;
                if child.term.is_none() {
                    constant = work.mul(&constant, &child.constant)?;
                } else if dependent.is_none() {
                    dependent = Some(child);
                } else {
                    return Err(FourierError::Unsupported(
                        "products of absolute-value factors",
                    ));
                }
            }
            if let Some(mut dependent) = dependent {
                dependent.constant = work.mul(&constant, &dependent.constant)?;
                if let Some((coefficient, _)) = &mut dependent.term {
                    *coefficient = work.mul(&constant, coefficient)?;
                }
                Ok(dependent)
            } else {
                Ok(AbsoluteExponent {
                    constant,
                    term: None,
                })
            }
        }
        _ => Err(FourierError::Unsupported(
            "nonaffine absolute-value exponent",
        )),
    }
}

fn phase<M: BudgetMeter>(
    center: &BigRational,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    let sign = match work.direction {
        FourierDirection::Forward => -2,
        FourierDirection::Inverse => 2,
    };
    let scale = work.mul(&BigRational::from(sign), center)?;
    let scale = work.scalar(&scale)?;
    let pi = work.constant(Constant::Pi)?;
    let imaginary = work.constant(Constant::I)?;
    let k = work.symbol(frequency)?;
    let argument = work.product(vec![scale, pi, imaginary, k])?;
    work.exp(argument)
}

fn gaussian<M: BudgetMeter>(
    coefficients: &[BigRational],
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    if coefficients.len() != 3 || !coefficients[2].is_negative() {
        return Err(FourierError::Unsupported(
            "a Gaussian without strictly positive exact decay",
        ));
    }
    // Completing the square gives center=b/(2a), height=c+b^2/(4a).
    let a = -&coefficients[2];
    let inverse_a = work.div(&BigRational::one(), &a)?;
    let twice_a = work.mul(&BigRational::from(2), &a)?;
    let center = work.div(&coefficients[1], &twice_a)?;
    let square = work.mul(&coefficients[1], &coefficients[1])?;
    let four_a = work.mul(&BigRational::from(4), &a)?;
    let offset = work.div(&square, &four_a)?;
    let height = work.add(&coefficients[0], &offset)?;

    let scale = work.scalar(&inverse_a)?;
    let pi = work.constant(Constant::Pi)?;
    let scale_pi = work.product(vec![scale, pi])?;
    let amplitude = work.power(scale_pi, BigRational::new(1.into(), 2.into()))?;
    let pi = work.constant(Constant::Pi)?;
    let pi_squared = work.power(pi, BigRational::from(2))?;
    let k = work.symbol(frequency)?;
    let k_squared = work.power(k, BigRational::from(2))?;
    let negative_scale = work.scalar(&(-inverse_a))?;
    let decay = work.product(vec![negative_scale, pi_squared, k_squared])?;
    let height = work.scalar(&height)?;
    let argument = work.sum(vec![height, decay])?;
    let envelope = work.exp(argument)?;
    let shift = phase(&center, frequency, work)?;
    work.product(vec![amplitude, envelope, shift])
}

/// Generate the normalized Gaussian moments as polynomials in
/// d = b +/- 2*pi*I*k. Integration by parts, with vanishing Gaussian tails,
/// gives M_0=1, M_1=q*d and M_(n+1)=q*(d*M_n+n*M_(n-1)), q=1/(2*a).
fn gaussian_weight_candidate<M: BudgetMeter>(
    weight: &[BigRational],
    q: &BigRational,
    work: &mut Work<'_, M>,
) -> Result<Polynomial> {
    work.allocate(weight.len(), 64 * weight.len() as u64)?;
    let mut result = vec![BigRational::zero(); weight.len()];
    let mut previous = vec![BigRational::zero()];
    let mut moment = vec![BigRational::one()];
    for (degree, coefficient) in weight.iter().enumerate() {
        for (value, term) in result.iter_mut().zip(&moment) {
            let term = work.mul(coefficient, term)?;
            *value = work.add(value, &term)?;
        }
        if degree + 1 == weight.len() {
            break;
        }
        work.allocate(moment.len() + 1, 64 * (moment.len() + 1) as u64)?;
        let mut next = vec![BigRational::zero(); moment.len() + 1];
        for (index, coefficient) in moment.iter().enumerate() {
            next[index + 1] = work.mul(q, coefficient)?;
        }
        if degree > 0 {
            let multiplier = work.mul(q, &BigRational::from(degree as i64))?;
            for (value, term) in next.iter_mut().zip(&previous) {
                let term = work.mul(&multiplier, term)?;
                *value = work.add(value, &term)?;
            }
        }
        previous = moment;
        moment = next;
    }
    Ok(trim(result))
}

/// Reference coefficient check using the finite Gaussian pairing formula,
/// independently of the moment recurrence used by the generator:
/// [d^r] M_n = n!/(r!*2^j*j!) * q^(n-j), n=r+2*j.
///
/// This checks the whole polynomial, not sampled frequencies. Together with
/// the original rational polynomial grammar and strictly negative quadratic
/// coefficient, every source is entire and has integrable Gaussian tails.
/// It is a direct catalog identity check, not a portable proof certificate.
fn check_gaussian_weight<M: BudgetMeter>(
    weight: &[BigRational],
    q: &BigRational,
    candidate: &[BigRational],
    work: &mut Work<'_, M>,
) -> Result<()> {
    if weight.is_empty()
        || weight.len() > MAX_GAUSSIAN_WEIGHT_DEGREE + 1
        || candidate.is_empty()
        || candidate.len() > weight.len()
        || (candidate.len() > 1 && candidate.last().is_some_and(Zero::is_zero))
        || !q.is_positive()
    {
        return Err(FourierError::Refused("invalid Gaussian weight proposal"));
    }
    for power in 0..weight.len() {
        let mut expected = BigRational::zero();
        for degree in (power..weight.len()).step_by(2) {
            let pairs = (degree - power) / 2;
            let mut factor = work.pow(q, (degree - pairs) as i32)?;
            for index in power + 1..=degree {
                factor = work.mul(&factor, &BigRational::from(index as i64))?;
            }
            for index in 1..=pairs {
                factor = work.div(&factor, &BigRational::from((2 * index) as i64))?;
            }
            let term = work.mul(&weight[degree], &factor)?;
            expected = work.add(&expected, &term)?;
        }
        let zero = BigRational::zero();
        let actual = candidate.get(power).unwrap_or(&zero);
        if actual.metered_cmp(&expected, work)?.is_ne() {
            return Err(FourierError::Refused(
                "Gaussian weight differs from its complete moment identity",
            ));
        }
    }
    Ok(())
}

fn gaussian_product_factors<'a, M: BudgetMeter>(
    source: &'a Expr,
    factors: &mut Vec<&'a Expr>,
    work: &mut Work<'_, M>,
) -> Result<()> {
    work.charge(Dimension::ComputeSteps, 1)?;
    if let Expr::Mul(children) = source {
        for child in children {
            gaussian_product_factors(child, factors, work)?;
        }
    } else {
        work.allocate(1, std::mem::size_of::<&Expr>() as u64)?;
        factors
            .try_reserve(1)
            .map_err(|_| FourierError::Refused("Gaussian source factor allocation"))?;
        factors.push(source);
    }
    Ok(())
}

/// Construct a centered moment as ordinary frequency monomials. Integer
/// powers distribute over the phase product without any branch assumption;
/// reducing I^n here avoids leaving held powers of a complex product for
/// downstream general-purpose expansion to recognize.
fn centered_gaussian_term<M: BudgetMeter>(
    coefficient: &BigRational,
    power: usize,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    let sign = match work.direction {
        FourierDirection::Forward => -2,
        FourierDirection::Inverse => 2,
    };
    let mut scale = work.pow(&BigRational::from(sign), power as i32)?;
    if power % 4 >= 2 {
        scale = work.mul(&scale, &BigRational::from(-1))?;
    }
    let coefficient = work.mul(coefficient, &scale)?;
    let coefficient = work.scalar(&coefficient)?;
    let pi = work.constant(Constant::Pi)?;
    let frequency = work.symbol(frequency)?;
    let (pi, frequency) = if power == 1 {
        (pi, frequency)
    } else {
        (
            work.power(pi, BigRational::from(power as i64))?,
            work.power(frequency, BigRational::from(power as i64))?,
        )
    };
    let mut factors = vec![coefficient, pi, frequency];
    if !power.is_multiple_of(2) {
        factors.push(work.constant(Constant::I)?);
    }
    work.product(factors)
}

/// Select only products with a genuine polynomial weight. Scalar-only
/// products continue through the existing Gaussian/bilateral/Cauchy catalog.
/// All original factors are parsed before zero coefficients may disappear.
fn weighted_gaussian<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Option<Expr>> {
    let mut factors = Vec::new();
    gaussian_product_factors(source, &mut factors, work)?;
    let mut exponential = None;
    let mut has_weight = false;
    for (index, factor) in factors.iter().enumerate() {
        if let Expr::Function(name, arguments) = factor
            && name == "exp"
            && arguments.len() == 1
        {
            if exponential.replace((index, &arguments[0])).is_some() {
                return Ok(None);
            }
        } else if number(factor, work)?.is_none() {
            has_weight = true;
        }
    }
    let Some((exponential_index, exponent)) = exponential.filter(|_| has_weight) else {
        return Ok(None);
    };
    let coefficients = polynomial(exponent, variable, work)?;
    if coefficients.len() != 3 || !coefficients[2].is_negative() {
        return Err(FourierError::Unsupported(
            "a weighted Gaussian without strictly positive exact decay",
        ));
    }
    let mut weight = vec![BigRational::one()];
    for (index, factor) in factors.iter().enumerate() {
        if index != exponential_index {
            let factor = polynomial_bounded(factor, variable, MAX_GAUSSIAN_WEIGHT_DEGREE, work)?;
            weight =
                polynomial_product_bounded(&weight, &factor, MAX_GAUSSIAN_WEIGHT_DEGREE, work)?;
        }
    }
    work.catalog_term()?;
    let twice_decay = work.mul(&BigRational::from(-2), &coefficients[2])?;
    let q = work.div(&BigRational::one(), &twice_decay)?;
    let candidate = gaussian_weight_candidate(&weight, &q, work)?;
    check_gaussian_weight(&weight, &q, &candidate, work)?;

    // Evaluate the checked polynomial at the exact complex linear form.
    // The sign is fixed by the requested kernel, never by source formatting.
    let mut terms = Vec::new();
    work.allocate(candidate.len(), 128 * candidate.len() as u64)?;
    terms
        .try_reserve_exact(candidate.len())
        .map_err(|_| FourierError::Refused("Gaussian output term allocation"))?;
    for (power, coefficient) in candidate.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        if power > 0 && coefficients[1].is_zero() {
            terms.push(centered_gaussian_term(coefficient, power, frequency, work)?);
            continue;
        }
        let coefficient = work.scalar(coefficient)?;
        if power == 0 {
            terms.push(coefficient);
            continue;
        }
        let sign = match work.direction {
            FourierDirection::Forward => -2,
            FourierDirection::Inverse => 2,
        };
        let sign = work.scalar(&BigRational::from(sign))?;
        let pi = work.constant(Constant::Pi)?;
        let imaginary = work.constant(Constant::I)?;
        let frequency = work.symbol(frequency)?;
        let phase = work.product(vec![sign, pi, imaginary, frequency])?;
        let linear = work.scalar(&coefficients[1])?;
        let argument = work.sum(vec![linear, phase])?;
        let monomial = if power == 1 {
            argument
        } else {
            work.power(argument, BigRational::from(power as i64))?
        };
        terms.push(work.product(vec![coefficient, monomial])?);
    }
    let weight = work.sum(terms)?;
    let gaussian = gaussian(&coefficients, frequency, work)?;
    Ok(Some(work.product(vec![weight, gaussian])?))
}

fn bilateral_exponential<M: BudgetMeter>(
    exponent: AbsoluteExponent,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    let Some((coefficient, center)) = exponent.term else {
        return Err(FourierError::Unsupported("a nonzero constant integrand"));
    };
    if !coefficient.is_negative() {
        return Err(FourierError::Unsupported(
            "a bilateral exponential without strictly positive exact decay",
        ));
    }
    work.used_bilateral_identity = true;
    let rate = -coefficient;
    let twice_rate = work.mul(&BigRational::from(2), &rate)?;
    let rate_squared = work.mul(&rate, &rate)?;
    let numerator = work.scalar(&twice_rate)?;
    let rate_squared = work.scalar(&rate_squared)?;
    let four = work.scalar(&BigRational::from(4))?;
    let pi = work.constant(Constant::Pi)?;
    let pi_squared = work.power(pi, BigRational::from(2))?;
    let k = work.symbol(frequency)?;
    let k_squared = work.power(k, BigRational::from(2))?;
    let frequency_squared = work.product(vec![four, pi_squared, k_squared])?;
    let denominator = work.sum(vec![rate_squared, frequency_squared])?;
    let reciprocal = work.power(denominator, BigRational::from(-1))?;
    let constant = work.scalar(&exponent.constant)?;
    let amplitude = work.exp(constant)?;
    let shift = phase(&center, frequency, work)?;
    work.product(vec![numerator, reciprocal, amplitude, shift])
}

/// Check a completed-square proposal by reconstructing every original
/// coefficient. Positivity establishes both absence of real poles and the
/// integrable quadratic tail. This is a direct exact catalog check, not a
/// portable transform certificate or a numerical pole test.
fn check_cauchy_parameters<M: BudgetMeter>(
    coefficients: &[BigRational],
    center: &BigRational,
    radius_squared: &BigRational,
    work: &mut Work<'_, M>,
) -> Result<()> {
    if coefficients.len() != 3 || !coefficients[2].is_positive() || !radius_squared.is_positive() {
        return Err(FourierError::Refused("invalid Cauchy convergence proposal"));
    }
    let leading = &coefficients[2];
    let twice_leading = work.mul(&BigRational::from(-2), leading)?;
    let linear = work.mul(&twice_leading, center)?;
    let center_squared = work.mul(center, center)?;
    let constant = work.add(&center_squared, radius_squared)?;
    let constant = work.mul(leading, &constant)?;
    if linear.metered_cmp(&coefficients[1], work)?.is_ne()
        || constant.metered_cmp(&coefficients[0], work)?.is_ne()
    {
        return Err(FourierError::Refused(
            "Cauchy proposal differs from its original quadratic",
        ));
    }
    Ok(())
}

fn cauchy<M: BudgetMeter>(
    coefficients: &[BigRational],
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    if coefficients.len() != 3 || !coefficients[2].is_positive() {
        return Err(FourierError::Unsupported(
            "a Cauchy denominator without positive quadratic growth",
        ));
    }
    let leading = &coefficients[2];
    let twice_leading = work.mul(&BigRational::from(2), leading)?;
    let center = -work.div(&coefficients[1], &twice_leading)?;
    let leading_squared = work.mul(leading, leading)?;
    let four_leading_squared = work.mul(&BigRational::from(4), &leading_squared)?;
    let product = work.mul(leading, &coefficients[0])?;
    let four_product = work.mul(&BigRational::from(4), &product)?;
    let linear_squared = work.mul(&coefficients[1], &coefficients[1])?;
    let discriminant = work.add(&four_product, &(-linear_squared))?;
    if !discriminant.is_positive() {
        return Err(FourierError::Unsupported(
            "a Cauchy denominator with a real pole",
        ));
    }
    let radius_squared = work.div(&discriminant, &four_leading_squared)?;
    check_cauchy_parameters(coefficients, &center, &radius_squared, work)?;
    work.used_cauchy_identity = true;

    // The positive real square root fixes the branch. The ordinary integral
    // is pi/(a*r) * exp(-2*pi*r*abs(k)) * exp(sign*2*pi*I*k*center).
    let radius_squared_expr = work.scalar(&radius_squared)?;
    let radius = work.power(radius_squared_expr, BigRational::new(1.into(), 2.into()))?;
    let negative_two = work.scalar(&BigRational::from(-2))?;
    let pi = work.constant(Constant::Pi)?;
    let k = work.symbol(frequency)?;
    let absolute_k = work.absolute(k)?;
    let argument = work.product(vec![negative_two, pi, radius, absolute_k])?;
    let decay = work.exp(argument)?;
    let amplitude_squared_inverse = work.mul(&leading_squared, &radius_squared)?;
    let amplitude_squared_inverse = work.scalar(&amplitude_squared_inverse)?;
    let amplitude = work.power(
        amplitude_squared_inverse,
        BigRational::new((-1).into(), 2.into()),
    )?;
    let pi = work.constant(Constant::Pi)?;
    let shift = phase(&center, frequency, work)?;
    work.product(vec![pi, amplitude, decay, shift])
}

fn transform<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    work.checkpoint()?;
    if let Some(value) = number(source, work)? {
        return if value.is_zero() {
            work.scalar(&value)
        } else {
            Err(FourierError::Unsupported("a nonzero constant integrand"))
        };
    }
    match source {
        Expr::Add(children) => {
            work.allocate(children.len(), 128 * children.len() as u64)?;
            let mut values = Vec::with_capacity(children.len());
            for child in children {
                values.push(transform(child, variable, frequency, work)?);
            }
            work.sum(values)
        }
        Expr::Mul(children) => {
            if let Some(value) = weighted_gaussian(source, variable, frequency, work)? {
                return Ok(value);
            }
            let mut coefficient = BigRational::one();
            let mut dependent = None;
            for child in children {
                if let Some(value) = number(child, work)? {
                    coefficient = work.mul(&coefficient, &value)?;
                } else if dependent.is_none() {
                    dependent = Some(child);
                } else {
                    return Err(FourierError::Unsupported(
                        "products outside rational scalar multiplication",
                    ));
                }
            }
            let dependent =
                dependent.ok_or(FourierError::Unsupported("a nonzero constant integrand"))?;
            // Do not erase an unsupported or undefined factor through zero.
            let value = transform(dependent, variable, frequency, work)?;
            let coefficient = work.scalar(&coefficient)?;
            work.product(vec![coefficient, value])
        }
        Expr::Function(name, arguments) if name == "exp" && arguments.len() == 1 => {
            work.catalog_term()?;
            match polynomial(&arguments[0], variable, work) {
                Ok(coefficients) => gaussian(&coefficients, frequency, work),
                Err(FourierError::Unsupported(_)) => {
                    let exponent = absolute_exponent(&arguments[0], variable, work)?;
                    bilateral_exponential(exponent, frequency, work)
                }
                Err(error) => Err(error),
            }
        }
        Expr::Pow(base, exponent) if matches!(exponent.as_ref(), Expr::Integer(power) if power.to_i64() == Some(-1)) =>
        {
            work.catalog_term()?;
            let coefficients = polynomial(base, variable, work)?;
            cauchy(&coefficients, frequency, work)
        }
        _ => Err(FourierError::Unsupported("this original source grammar")),
    }
}

/// A direct catalog evaluation, without a portable proof/certification claim.
#[derive(Debug)]
pub struct OrdinaryFourierTransform {
    pub value: Expr,
    /// The actual kernel direction used to construct this result.
    pub direction: FourierDirection,
    /// Which closed integral identity was used, not a convergence condition.
    /// Public compatibility layers may retain a more restrictive oracle
    /// condition than this catalog's exact real-frequency theorem requires.
    pub used_bilateral_identity: bool,
    /// A positive quadratic reciprocal was integrated on the real line.
    /// Its result is asserted only for real output coordinates.
    pub used_cauchy_identity: bool,
}

/// Ordinary real-line Fourier transform with kernel exp(-2*pi*I*k*x).
///
/// The frequency is a formal real scalar. Gaussian outputs additionally
/// continue to every complex frequency; bilateral outputs need a separate
/// convergence strip off the real axis. The native Symbol identity is not an
/// assumptions context, and does not itself discharge a complex-domain claim.
///
/// The caller's meter and fixed whole-request limits are cumulative across
/// source admission, exact coefficient arithmetic and construction. Exhaustion
/// and cancellation are terminal, never returned as unsupported input.
pub fn metered_fourier_transform_l1<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    meter: &mut M,
) -> Result<OrdinaryFourierTransform> {
    metered_transform_l1(
        source,
        variable,
        frequency,
        FourierDirection::Forward,
        meter,
    )
}

fn metered_transform_l1<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    direction: FourierDirection,
    meter: &mut M,
) -> Result<OrdinaryFourierTransform> {
    let mut work = Work::new(meter, direction);
    preflight(source, variable, frequency, &mut work)?;
    let value = transform(source, variable, frequency, &mut work)?;
    work.checkpoint()?;
    Ok(OrdinaryFourierTransform {
        value,
        direction,
        used_bilateral_identity: work.used_bilateral_identity,
        used_cauchy_identity: work.used_cauchy_identity,
    })
}

pub fn fourier_transform_l1(source: &Expr, variable: &Symbol, frequency: &Symbol) -> Result<Expr> {
    Ok(metered_fourier_transform_l1(source, variable, frequency, &mut Unbounded)?.value)
}

/// Ordinary inverse Fourier integral with kernel exp(+2*pi*I*k*x).
///
/// The input is integrated over the real line using the same exact L1
/// premises as the forward catalog. The result is not a distribution, and
/// neither direction asserts inversion of an unrelated transform receipt.
/// Bilateral-exponential and Cauchy outputs require a real output coordinate.
pub fn metered_inverse_fourier_transform_l1<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    coordinate: &Symbol,
    meter: &mut M,
) -> Result<OrdinaryFourierTransform> {
    metered_transform_l1(
        source,
        variable,
        coordinate,
        FourierDirection::Inverse,
        meter,
    )
}

pub fn inverse_fourier_transform_l1(
    source: &Expr,
    variable: &Symbol,
    coordinate: &Symbol,
) -> Result<Expr> {
    Ok(metered_inverse_fourier_transform_l1(source, variable, coordinate, &mut Unbounded)?.value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_core::BigInt;

    #[test]
    fn gaussian_weight_reference_rejects_incomplete_and_changed_moments() {
        // P=3-2*x+x^2+4*x^3, a=2. Independently evaluated first moments
        // give 13/4+d/4+d^2/16+d^3/16, d=b+/-2*pi*I*k.
        let weight: Vec<_> = [3, -2, 1, 4].map(BigRational::from).into();
        let q = BigRational::new(1.into(), 4.into());
        let candidate = vec![
            BigRational::new(13.into(), 4.into()),
            BigRational::new(1.into(), 4.into()),
            BigRational::new(1.into(), 16.into()),
            BigRational::new(1.into(), 16.into()),
        ];
        let mut meter = Unbounded;
        let mut work = Work::new(&mut meter, FourierDirection::Forward);
        check_gaussian_weight(&weight, &q, &candidate, &mut work).unwrap();
        for index in 0..candidate.len() {
            let mut changed = candidate.clone();
            changed[index] += BigRational::new(1.into(), BigInt::from(1) << 200u32);
            assert!(matches!(
                check_gaussian_weight(&weight, &q, &changed, &mut work),
                Err(FourierError::Refused(_)),
            ));
        }
        for shortened in [&candidate[..0], &candidate[..2], &candidate[..3]] {
            assert!(matches!(
                check_gaussian_weight(&weight, &q, shortened, &mut work),
                Err(FourierError::Refused(_)),
            ));
        }
        let mut wrong_weight = weight.clone();
        wrong_weight[1] = BigRational::from(2);
        assert!(check_gaussian_weight(&wrong_weight, &q, &candidate, &mut work).is_err());
        for wrong_q in [
            BigRational::zero(),
            -q,
            BigRational::new(1.into(), 5.into()),
        ] {
            assert!(check_gaussian_weight(&weight, &wrong_q, &candidate, &mut work).is_err());
        }
    }

    #[test]
    fn cauchy_reconstruction_rejects_wrong_center_width_and_original_source() {
        let source = [
            BigRational::from(3),
            BigRational::from(4),
            BigRational::from(2),
        ];
        let center = BigRational::from(-1);
        let radius_squared = BigRational::new(1.into(), 2.into());
        let mut meter = Unbounded;
        let mut work = Work::new(&mut meter, FourierDirection::Inverse);
        check_cauchy_parameters(&source, &center, &radius_squared, &mut work).unwrap();
        for (changed_center, changed_radius) in [
            (BigRational::from(1), radius_squared.clone()),
            (center.clone(), BigRational::from(1)),
            (center.clone(), BigRational::zero()),
            (center.clone(), -radius_squared.clone()),
        ] {
            assert!(matches!(
                check_cauchy_parameters(&source, &changed_center, &changed_radius, &mut work),
                Err(FourierError::Refused(_)),
            ));
        }
        let changed_source = [
            BigRational::from(4),
            BigRational::from(4),
            BigRational::from(2),
        ];
        assert!(matches!(
            check_cauchy_parameters(&changed_source, &center, &radius_squared, &mut work),
            Err(FourierError::Refused(_)),
        ));
    }
}
