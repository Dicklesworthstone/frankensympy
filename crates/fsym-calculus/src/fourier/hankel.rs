//! Exact radial Gaussian Hankel integrals with the kernel r*J_n(k*r).
//!
//! DLMF 10.22.51 gives the base Gaussian integral. For integer n>=0,
//! differentiating m times in its positive decay parameter gives every
//! r^(n+2m) moment. Generation uses the closed Laguerre coefficients; the
//! independent checker instead differentiates coefficient arrays, re-reading
//! the original source. Gaussian decay justifies differentiation under the
//! integral and convergence for every finite complex output coordinate.
//! Forward and inverse Hankel transforms use this same kernel. This bounded
//! direct integral catalog is not a portable proof-kernel certificate.

use super::{
    FourierDirection, FourierError, Polynomial, Result, Work, bits, number, polynomial,
    preflight_with_power_bound, trim,
};
use fsym_budget::{BudgetMeter, Dimension};
use fsym_core::{BigRational, Expr, Symbol};
use num_traits::{One, Signed, Zero};

const MAX_ORDER: u32 = 16;
const MAX_MOMENT: usize = 16;
const MAX_DEGREE: usize = MAX_ORDER as usize + 2 * MAX_MOMENT;
const MAX_GAUSSIANS: usize = 64;

/// An evaluated direct integral in the specified nonnegative integer order.
#[derive(Debug)]
pub struct OrdinaryHankelTransform {
    pub value: Expr,
    pub order: u32,
}

struct Gaussian {
    decay: BigRational,
    coefficients: Polynomial,
}

struct Candidate {
    order: u32,
    terms: Vec<Gaussian>,
}

/// Integrate source(r)*J_order(k*r)*r on [0,infinity).
///
/// Admits finite rational sums/products of Gaussian polynomials, after exact
/// expansion into r^(order+2*m)*exp(-a*r^2), with 0<=order,m<=16 and a>0
/// rational. Every original child is admitted before cancellation. A single
/// cumulative ledger covers source reads, generation, independent checking,
/// and output construction; unsupported mathematics and operational failures
/// remain distinct.
pub fn metered_hankel_transform<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    order: u32,
    meter: &mut M,
) -> Result<OrdinaryHankelTransform> {
    let mut work = Work::new(meter, FourierDirection::Forward);
    work.checkpoint()?;
    if order > MAX_ORDER {
        return Err(FourierError::Unsupported(
            "Hankel order outside zero through sixteen",
        ));
    }
    preflight_with_power_bound(source, variable, frequency, MAX_DEGREE as u64, &mut work)?;
    let input = read_source(source, variable, &mut work)?;
    admit_profile(&input, order, &mut work)?;
    let candidate = generate(&input, order, &mut work)?;
    verify(source, variable, frequency, order, &candidate, &mut work)?;
    let value = expression(&candidate.terms, frequency, &mut work)?;
    work.checkpoint()?;
    Ok(OrdinaryHankelTransform { value, order })
}

fn same_number<M: BudgetMeter>(
    left: &BigRational,
    right: &BigRational,
    work: &mut Work<'_, M>,
) -> Result<bool> {
    work.charge(
        Dimension::ComputeSteps,
        (bits(left) + bits(right)).div_ceil(64),
    )?;
    Ok(left == right)
}

fn zero_polynomial<M: BudgetMeter>(size: usize, work: &mut Work<'_, M>) -> Result<Polynomial> {
    if size > MAX_DEGREE + 1 {
        return Err(FourierError::Unsupported(
            "Hankel polynomial degree above forty-eight",
        ));
    }
    work.allocate(size, 64 * size as u64)?;
    Ok(vec![BigRational::zero(); size])
}

fn add_term<M: BudgetMeter>(
    terms: &mut Vec<Gaussian>,
    decay: BigRational,
    coefficients: Polynomial,
    work: &mut Work<'_, M>,
) -> Result<()> {
    let coefficients = trim(coefficients);
    if coefficients.iter().all(Zero::is_zero) {
        return Ok(());
    }
    for term in terms.iter_mut() {
        if same_number(&term.decay, &decay, work)? {
            if term.coefficients.len() < coefficients.len() {
                work.allocate(coefficients.len(), 64 * coefficients.len() as u64)?;
                term.coefficients
                    .resize(coefficients.len(), BigRational::zero());
            }
            for (target, value) in term.coefficients.iter_mut().zip(coefficients) {
                *target = work.add(target, &value)?;
            }
            while term.coefficients.len() > 1 && term.coefficients.last().is_some_and(Zero::is_zero)
            {
                term.coefficients.pop();
            }
            return Ok(());
        }
    }
    if terms.len() >= MAX_GAUSSIANS {
        return Err(FourierError::Refused("Hankel Gaussian term bound"));
    }
    work.allocate(1, 128)?;
    terms.push(Gaussian {
        decay,
        coefficients,
    });
    Ok(())
}

fn product<M: BudgetMeter>(
    left: &[Gaussian],
    right: &[Gaussian],
    work: &mut Work<'_, M>,
) -> Result<Vec<Gaussian>> {
    let mut result = Vec::new();
    for first in left {
        for second in right {
            let size = first.coefficients.len() + second.coefficients.len() - 1;
            let mut coefficients = zero_polynomial(size, work)?;
            for (i, a) in first.coefficients.iter().enumerate() {
                for (j, b) in second.coefficients.iter().enumerate() {
                    let value = work.mul(a, b)?;
                    coefficients[i + j] = work.add(&coefficients[i + j], &value)?;
                }
            }
            let decay = work.add(&first.decay, &second.decay)?;
            add_term(&mut result, decay, coefficients, work)?;
        }
    }
    Ok(result)
}

fn constant<M: BudgetMeter>(value: BigRational, work: &mut Work<'_, M>) -> Result<Vec<Gaussian>> {
    let mut result = Vec::new();
    work.allocate(1, 64)?;
    add_term(&mut result, BigRational::zero(), vec![value], work)?;
    Ok(result)
}

fn read_source<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Vec<Gaussian>> {
    work.charge(Dimension::ComputeSteps, 1)?;
    if let Some(value) = number(source, work)? {
        return constant(value, work);
    }
    match source {
        Expr::Sym(symbol) if symbol == variable => {
            let mut coefficients = zero_polynomial(2, work)?;
            coefficients[1] = BigRational::one();
            work.allocate(1, 128)?;
            Ok(vec![Gaussian {
                decay: BigRational::zero(),
                coefficients,
            }])
        }
        Expr::Add(children) => {
            let mut result = Vec::new();
            for child in children {
                for term in read_source(child, variable, work)? {
                    add_term(&mut result, term.decay, term.coefficients, work)?;
                }
            }
            Ok(result)
        }
        Expr::Mul(children) => {
            let mut result = constant(BigRational::one(), work)?;
            for child in children {
                // Even a zero product must admit every original factor.
                let factor = read_source(child, variable, work)?;
                result = product(&result, &factor, work)?;
            }
            Ok(result)
        }
        Expr::Pow(base, exponent) => {
            let base = read_source(base, variable, work)?;
            let Expr::Integer(power) = exponent.as_ref() else {
                return Err(FourierError::Unsupported("noninteger Hankel source powers"));
            };
            let power = power
                .to_i64()
                .ok_or(FourierError::Refused("Hankel power bound"))?;
            if power < 0 {
                return Err(FourierError::Unsupported(
                    "nonconstant Hankel source reciprocals",
                ));
            }
            if power == 0
                && base
                    .iter()
                    .all(|term| term.coefficients.iter().all(Zero::is_zero))
            {
                return Err(FourierError::Refused(
                    "undefined original zero polynomial power",
                ));
            }
            let mut result = constant(BigRational::one(), work)?;
            for _ in 0..power {
                result = product(&result, &base, work)?;
            }
            Ok(result)
        }
        Expr::Function(name, arguments) if name == "exp" && arguments.len() == 1 => {
            let exponent = polynomial(&arguments[0], variable, work)?;
            if !exponent[0].is_zero() || exponent.get(1).is_some_and(|value| !value.is_zero()) {
                return Err(FourierError::Unsupported(
                    "Hankel Gaussian must be centered with unit height",
                ));
            }
            let decay = match exponent.get(2) {
                Some(value) => -work.copy(value)?,
                None => BigRational::zero(),
            };
            work.allocate(2, 192)?;
            Ok(vec![Gaussian {
                decay,
                coefficients: vec![BigRational::one()],
            }])
        }
        _ => Err(FourierError::Unsupported("this Hankel source grammar")),
    }
}

fn admit_profile<M: BudgetMeter>(
    terms: &[Gaussian],
    order: u32,
    work: &mut Work<'_, M>,
) -> Result<()> {
    for term in terms {
        work.charge(Dimension::ComputeSteps, term.coefficients.len() as u64)?;
        if term.coefficients.iter().all(Zero::is_zero) {
            continue;
        }
        if !term.decay.is_positive() {
            return Err(FourierError::Unsupported(
                "Hankel Gaussian requires positive rational decay",
            ));
        }
        for (degree, coefficient) in term.coefficients.iter().enumerate() {
            if !coefficient.is_zero()
                && (degree < order as usize
                    || (degree - order as usize) % 2 != 0
                    || (degree - order as usize) / 2 > MAX_MOMENT)
            {
                return Err(FourierError::Unsupported(
                    "Hankel weight is outside the admitted radial moments",
                ));
            }
        }
    }
    Ok(())
}

fn factorial<M: BudgetMeter>(n: usize, work: &mut Work<'_, M>) -> Result<BigRational> {
    let mut value = BigRational::one();
    for k in 2..=n {
        value = work.mul(&value, &BigRational::from(k as i64))?;
    }
    Ok(value)
}

fn generate<M: BudgetMeter>(
    input: &[Gaussian],
    order: u32,
    work: &mut Work<'_, M>,
) -> Result<Candidate> {
    let mut terms = Vec::new();
    for term in input {
        if term.coefficients.iter().all(Zero::is_zero) {
            continue;
        }
        let mut output = zero_polynomial(term.coefficients.len(), work)?;
        for (degree, coefficient) in term.coefficients.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let m = (degree - order as usize) / 2;
            let factorial_m = factorial(m, work)?;
            let factorial_sum = factorial(m + order as usize, work)?;
            for j in 0..=m {
                // m!/j! * binomial(m+n,m-j), with alternating sign.
                let numerator = work.mul(&factorial_m, &factorial_sum)?;
                let left = factorial(j, work)?;
                let middle = factorial(m - j, work)?;
                let right = factorial(order as usize + j, work)?;
                let denominator = work.mul(&left, &middle)?;
                let denominator = work.mul(&denominator, &right)?;
                let value = work.div(&numerator, &denominator)?;
                let two_power = work.pow(&BigRational::from(2), order as i32 + 1 + 2 * j as i32)?;
                let decay_power = work.pow(&term.decay, order as i32 + m as i32 + 1 + j as i32)?;
                let denominator = work.mul(&two_power, &decay_power)?;
                let value = work.div(&value, &denominator)?;
                let value = work.mul(coefficient, &value)?;
                let index = order as usize + 2 * j;
                let value = if j % 2 == 0 { value } else { -value };
                output[index] = work.add(&output[index], &value)?;
            }
        }
        let four_a = work.mul(&BigRational::from(4), &term.decay)?;
        let decay = work.div(&BigRational::one(), &four_a)?;
        add_term(&mut terms, decay, output, work)?;
    }
    Ok(Candidate { order, terms })
}

fn verify<M: BudgetMeter>(
    source: &Expr,
    variable: &Symbol,
    frequency: &Symbol,
    order: u32,
    candidate: &Candidate,
    work: &mut Work<'_, M>,
) -> Result<()> {
    if candidate.order != order || order > MAX_ORDER || candidate.terms.len() > MAX_GAUSSIANS {
        return Err(FourierError::Refused(
            "Hankel coefficient verification failed",
        ));
    }
    preflight_with_power_bound(source, variable, frequency, MAX_DEGREE as u64, work)?;
    let source = read_source(source, variable, work)?;
    admit_profile(&source, order, work)?;
    let mut expected = Vec::new();
    for term in source {
        if term.coefficients.iter().all(Zero::is_zero) {
            continue;
        }
        let mut output = zero_polynomial(term.coefficients.len(), work)?;
        // The base identity is exp(-k^2/(4a))*k^n/(2a)^(n+1).
        // Differentiate -d/da, with all powers of a kept explicit. No
        // factorial, binomial, Laguerre generator, or candidate history enters.
        let two_power = work.pow(&BigRational::from(2), order as i32 + 1)?;
        let base = work.div(&BigRational::one(), &two_power)?;
        work.allocate(1, 64)?;
        let mut derivative = vec![base];
        for m in 0..=MAX_MOMENT {
            let degree = order as usize + 2 * m;
            if degree >= term.coefficients.len() {
                break;
            }
            let weight = &term.coefficients[degree];
            for (j, value) in derivative.iter().enumerate() {
                let denominator = work.pow(&term.decay, order as i32 + m as i32 + 1 + j as i32)?;
                let value = work.div(value, &denominator)?;
                let value = work.mul(weight, &value)?;
                let index = order as usize + 2 * j;
                output[index] = work.add(&output[index], &value)?;
            }
            if m == MAX_MOMENT {
                break;
            }
            let mut next = zero_polynomial(derivative.len() + 1, work)?;
            for (j, value) in derivative.iter().enumerate() {
                let multiple = work.mul(
                    value,
                    &BigRational::from(order as i64 + m as i64 + 1 + j as i64),
                )?;
                next[j] = work.add(&next[j], &multiple)?;
                let negative_quarter = work.div(value, &BigRational::from(-4))?;
                next[j + 1] = work.add(&next[j + 1], &negative_quarter)?;
            }
            derivative = next;
        }
        let denominator = work.mul(&BigRational::from(4), &term.decay)?;
        let decay = work.div(&BigRational::one(), &denominator)?;
        add_term(&mut expected, decay, output, work)?;
    }
    if expected.len() != candidate.terms.len() {
        return Err(FourierError::Refused(
            "Hankel coefficient verification failed",
        ));
    }
    // Distinct source decays have distinct reciprocal output decays. Check
    // every coefficient, including zeros; agreement only at k=0 is insufficient.
    for (index, actual) in candidate.terms.iter().enumerate() {
        if actual.coefficients.len() > MAX_DEGREE + 1 {
            return Err(FourierError::Refused(
                "Hankel coefficient verification failed",
            ));
        }
        for previous in &candidate.terms[..index] {
            if same_number(&actual.decay, &previous.decay, work)? {
                return Err(FourierError::Refused("Hankel duplicate output Gaussian"));
            }
        }
        let mut matched = false;
        for target in &expected {
            if !same_number(&actual.decay, &target.decay, work)? {
                continue;
            }
            if actual.coefficients.len() != target.coefficients.len() {
                return Err(FourierError::Refused(
                    "Hankel coefficient verification failed",
                ));
            }
            for (left, right) in actual.coefficients.iter().zip(&target.coefficients) {
                if !same_number(left, right, work)? {
                    return Err(FourierError::Refused(
                        "Hankel coefficient verification failed",
                    ));
                }
            }
            matched = true;
            break;
        }
        if !matched {
            return Err(FourierError::Refused(
                "Hankel coefficient verification failed",
            ));
        }
    }
    work.checkpoint()?;
    Ok(())
}

fn expression<M: BudgetMeter>(
    input: &[Gaussian],
    frequency: &Symbol,
    work: &mut Work<'_, M>,
) -> Result<Expr> {
    work.allocate(input.len(), 128 * input.len() as u64)?;
    let mut terms = Vec::with_capacity(input.len());
    for term in input {
        work.allocate(
            term.coefficients.len(),
            128 * term.coefficients.len() as u64,
        )?;
        let mut polynomial = Vec::with_capacity(term.coefficients.len());
        for (degree, coefficient) in term.coefficients.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let scalar = work.scalar(coefficient)?;
            if degree == 0 {
                polynomial.push(scalar);
            } else {
                let variable = work.symbol(frequency)?;
                let power = work.power(variable, BigRational::from(degree as i64))?;
                polynomial.push(work.product(vec![scalar, power])?);
            }
        }
        let polynomial = work.sum(polynomial)?;
        let variable = work.symbol(frequency)?;
        let square = work.power(variable, BigRational::from(2))?;
        let negative_decay = -work.copy(&term.decay)?;
        let decay = work.scalar(&negative_decay)?;
        let exponent = work.product(vec![decay, square])?;
        let gaussian = work.exp(exponent)?;
        terms.push(work.product(vec![polynomial, gaussian])?);
    }
    work.sum(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_budget::Unbounded;
    use std::sync::Arc;

    fn fixture() -> (Expr, Symbol, Symbol) {
        let r = Symbol::new("hankel_verify_r");
        let k = Symbol::new("hankel_verify_k");
        let square = Expr::Pow(
            Arc::new(Expr::Sym(r.clone())),
            Arc::new(Expr::Integer(2.into())),
        );
        let gaussian = Expr::Function(
            "exp".into(),
            vec![Expr::Mul(vec![Expr::Integer((-2).into()), square.clone()])],
        );
        (Expr::Mul(vec![square, gaussian]), r, k)
    }

    fn candidate(source: &Expr, r: &Symbol) -> Candidate {
        let mut meter = Unbounded;
        let mut work = Work::new(&mut meter, FourierDirection::Forward);
        let profile = read_source(source, r, &mut work).unwrap();
        generate(&profile, 0, &mut work).unwrap()
    }

    #[test]
    fn verifier_rejects_coefficient_error_invisible_at_zero() {
        let (source, r, k) = fixture();
        let mut candidate = candidate(&source, &r);
        let original_constant = candidate.terms[0].coefficients[0].clone();
        candidate.terms[0].coefficients[2] = BigRational::from(7);
        assert_eq!(candidate.terms[0].coefficients[0], original_constant);
        let mut meter = Unbounded;
        let mut work = Work::new(&mut meter, FourierDirection::Forward);
        assert!(verify(&source, &r, &k, 0, &candidate, &mut work).is_err());
    }

    #[test]
    fn verifier_binds_order_decay_and_every_output_term() {
        let (source, r, k) = fixture();
        for mutation in 0..4 {
            let mut value = candidate(&source, &r);
            match mutation {
                0 => value.order = 2,
                1 => value.terms[0].decay = BigRational::from(3),
                2 => value.terms.clear(),
                _ => value.terms[0].coefficients.pop().map(|_| ()).unwrap(),
            }
            let mut meter = Unbounded;
            let mut work = Work::new(&mut meter, FourierDirection::Forward);
            assert!(verify(&source, &r, &k, 0, &value, &mut work).is_err());
        }
    }

    #[test]
    fn verifier_rereads_the_original_source() {
        let (source, r, k) = fixture();
        let value = candidate(&source, &r);
        let changed = Expr::Mul(vec![Expr::Integer(2.into()), source.clone()]);
        let mut meter = Unbounded;
        let mut work = Work::new(&mut meter, FourierDirection::Forward);
        verify(&source, &r, &k, 0, &value, &mut work).unwrap();
        assert!(verify(&changed, &r, &k, 0, &value, &mut work).is_err());
    }
}
