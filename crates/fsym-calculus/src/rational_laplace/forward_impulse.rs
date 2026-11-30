//! Unilateral Laplace transforms of polynomial-weighted affine point impulses.
//! The lower limit is 0-, so impulses at zero contribute in full. Compact
//! support adds no convergence restriction to an ordinary time-domain tail.

use super::{
    BigRational, BudgetMeter, Capped, Coefficients, Expr, MAX_DEGREE, RationalLaplaceError, Result,
    Symbol, Work, admit_time_source, bit_size, integer_power, is_zero, metered_laplace,
    parse_source, product_expression, q, rational_expr, sum_expression, time_polynomial, trim,
};
use num_traits::{One, Signed, Zero};

fn polynomial(source: &Expr, work: &mut Work<'_, impl BudgetMeter>) -> Result<Coefficients> {
    let fraction = parse_source(source, work)?;
    if fraction.excluded_abscissa.is_some() || fraction.denominator.len() != 1 {
        return Err(RationalLaplaceError::Unsupported(
            "an impulse requires a polynomial with no original domain exclusions",
        ));
    }
    let scale = work.div_number(&q(1), &fraction.denominator[0])?;
    work.scale(&fraction.numerator, &scale)
}

// Multiplying by t applies -d/ds to exp(-delay*s)*P(s).
fn weight_transform(
    weight: &[BigRational],
    delay: &BigRational,
    order: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Coefficients> {
    let mut basis = work.zeros(order + 1)?;
    basis[order] = BigRational::one();
    let mut result = work.zeros(1)?;
    for (degree, coefficient) in weight.iter().enumerate() {
        if degree != 0 {
            let shifted = work.scale(&basis, delay)?;
            let derivative = work.derivative(&basis)?;
            basis = work.sub(&shifted, &derivative)?;
        }
        let term = work.scale(&basis, coefficient)?;
        result = work.add(&result, &term)?;
    }
    Ok(result)
}

// Independent distribution pairing: apply (-1)^n d^n/dt^n directly to
// weight(t)*exp(-s*t) at the support. Horner evaluation is exact over Q.
fn check_weight(
    weight: &[BigRational],
    delay: &BigRational,
    order: usize,
    candidate: &[BigRational],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let mut derivative = work.copy(weight)?;
    let mut expected = work.zeros(order + 1)?;
    let mut signed_binomial = q(1);
    for k in 0..=order {
        let mut at_delay = q(0);
        for coefficient in derivative.iter().rev() {
            let product = work.mul_number(&at_delay, delay)?;
            at_delay = work.add_number(&product, coefficient)?;
        }
        expected[order - k] = work.mul_number(&at_delay, &signed_binomial)?;
        if k != order {
            derivative = work.derivative(&derivative)?;
            let product = work.mul_number(&signed_binomial, &q(-((order - k) as i64)))?;
            signed_binomial = work.div_number(&product, &q((k + 1) as i64))?;
        }
    }
    trim(&mut expected);
    if expected != candidate {
        return Err(RationalLaplaceError::Verification(
            "impulse test-function pairing",
        ));
    }
    Ok(())
}

fn impulse_term(
    term: &Expr,
    variable: &Symbol,
    work: &mut Work<'_, impl BudgetMeter>,
    verifier: &mut Work<'_, impl BudgetMeter>,
) -> Result<Option<Expr>> {
    let factors = match term {
        Expr::Mul(factors) => factors.as_slice(),
        other => std::slice::from_ref(other),
    };
    let mut impulses = factors.iter().filter_map(|factor| match factor {
        Expr::Function(name, args) if name == "DiracDelta" => Some(args),
        _ => None,
    });
    let Some(args) = impulses.next() else {
        return Ok(None);
    };
    if impulses.next().is_some() {
        return Err(RationalLaplaceError::Unsupported(
            "products of point distributions",
        ));
    }
    let order = match args.as_slice() {
        [_] => 0,
        [_, n] => integer_power(n)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(RationalLaplaceError::InvalidSource(
                "impulse order must be a nonnegative integer",
            ))?,
        _ => return Err(RationalLaplaceError::Unsupported("impulse arity")),
    };
    if order > MAX_DEGREE {
        return Err(RationalLaplaceError::ResourceLimit(
            "impulse derivative order",
        ));
    }
    let affine = polynomial(&args[0], work)?;
    let [intercept, slope] = affine.as_slice() else {
        return Err(RationalLaplaceError::Unsupported(
            "nonconstant affine impulse argument required",
        ));
    };
    let neg_intercept = work.sub_number(&q(0), intercept)?;
    let delay = work.div_number(&neg_intercept, slope)?;
    let mut weight = work.copy(&[q(1)])?;
    for factor in factors {
        if matches!(factor, Expr::Function(name, _) if name == "DiracDelta") {
            continue;
        }
        let coefficients = polynomial(factor, work)?;
        weight = work.mul(&weight, &coefficients)?;
        if weight.len() > MAX_DEGREE + 1 {
            return Err(RationalLaplaceError::ResourceLimit(
                "impulse multiplier degree",
            ));
        }
    }
    // Check all multiplier domains before discarding negative support.
    if delay.is_negative() {
        return Ok(Some(Expr::from_i64(0)));
    }
    let projected = weight_transform(&weight, &delay, order, work)?;
    check_weight(&weight, &delay, order, &projected, verifier)?;
    if is_zero(&projected) {
        return Ok(Some(Expr::from_i64(0)));
    }
    // delta^(n)(a*(t-b)) = delta^(n)(t-b) / (abs(a)*a^n).
    let slope_power = work.pow(std::slice::from_ref(slope), order)?;
    let divisor = work.mul_number(&slope.abs(), &slope_power[0])?;
    let scale = work.div_number(&q(1), &divisor)?;
    let result = work.scale(&projected, &scale)?;
    let bytes = result
        .iter()
        .map(|v| 256 + 2 * bit_size(v).div_ceil(8) as usize + variable.name.len())
        .sum();
    work.charge(result.len(), bytes)?;
    let polynomial = time_polynomial(&result, variable);
    if delay.is_zero() {
        return Ok(Some(polynomial));
    }
    let rate = work.sub_number(&q(0), &delay)?;
    work.charge(4, 256 + variable.name.len())?;
    let exponent = product_expression(vec![rational_expr(rate), Expr::Sym(variable.clone())]);
    Ok(Some(product_expression(vec![
        Expr::Function("exp".into(), vec![exponent]),
        polynomial,
    ])))
}

/// Evaluate an additive combination of impulses and the admitted ordinary
/// Laplace catalog. All ordinary terms are transformed together so cancellation
/// among equal growth rates is reflected in the returned exact abscissa.
/// A missing abscissa denotes convergence for every finite s.
pub fn metered_impulse_laplace(
    source: &Expr,
    time: &Symbol,
    variable: &Symbol,
    generator: &mut impl BudgetMeter,
    verification: &mut impl BudgetMeter,
) -> Result<(Expr, Option<BigRational>)> {
    let mut generation = Capped {
        inner: generator,
        used: [0; 3],
        stopped: None,
    };
    let mut checking = Capped {
        inner: verification,
        used: [0; 3],
        stopped: None,
    };
    let mut work = Work {
        meter: &mut generation,
    };
    let mut verifier = Work {
        meter: &mut checking,
    };
    let nodes = admit_time_source(source, time, variable, true, &mut work)?;
    work.charge(nodes, nodes * 32)?;
    let mut pending = vec![source];
    let mut ordinary = Vec::new();
    let mut transforms = Vec::new();
    while let Some(term) = pending.pop() {
        work.charge(1, 64)?;
        if let Expr::Add(children) = term {
            pending.extend(children.iter().rev());
        } else if let Some(value) = impulse_term(term, variable, &mut work, &mut verifier)? {
            if !value.is_zero() {
                transforms.push(value);
            }
        } else {
            ordinary.push(term);
        }
    }
    let mut abscissa = None;
    if !ordinary.is_empty() {
        work.charge(nodes, nodes * 2048 + super::MAX_TEXT)?;
        let tail = sum_expression(ordinary.into_iter().cloned().collect());
        let regular = metered_laplace(&tail, time, variable, work.meter, verifier.meter)?;
        let (transform, boundary) = regular.into_parts();
        abscissa = boundary;
        if !transform.is_zero() {
            transforms.push(transform);
        }
    }
    work.charge(
        transforms.len(),
        transforms.len() * std::mem::size_of::<Expr>(),
    )?;
    verifier.meter.checkpoint()?;
    Ok((sum_expression(transforms), abscissa))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_budget::{Budget, BudgetLimits, Unbounded};

    #[test]
    fn wrong_weight_sign_or_missing_derivative_is_rejected() {
        // At t=2, t^2 delta''(t-2) transforms to (4s^2-8s+2)e^(-2s).
        let weight = [q(0), q(0), q(1)];
        let mut work = Work {
            meter: &mut Unbounded,
        };
        let good = [q(2), q(-8), q(4)];
        check_weight(&weight, &q(2), 2, &good, &mut work).unwrap();
        for bad in [[q(2), q(8), q(4)], [q(0), q(-8), q(4)]] {
            assert!(matches!(
                check_weight(&weight, &q(2), 2, &bad, &mut work),
                Err(RationalLaplaceError::Verification(_))
            ));
        }
    }

    #[test]
    fn both_budgets_can_refuse_publication() {
        let t = Symbol::new("t");
        let s = Symbol::new("s");
        let delta = Expr::Function("DiracDelta".into(), vec![Expr::Sym(t.clone())]);
        let mut empty = Budget::new(BudgetLimits::uniform(0, 0));
        assert!(matches!(
            metered_impulse_laplace(&delta, &t, &s, &mut empty, &mut Unbounded),
            Err(RationalLaplaceError::Meter(_))
        ));
        assert!(matches!(
            metered_impulse_laplace(&delta, &t, &s, &mut Unbounded, &mut empty),
            Err(RationalLaplaceError::Meter(_))
        ));
    }
}
