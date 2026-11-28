//! Exact radial Gaussian identities, inversion, source domains and work limits.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::fourier::{FourierError, metered_hankel_transform};
use fsym_core::{BigInt, BigRational, Constant, Expr, Symbol, SymbolIdentity, parse};
use fsym_simplify::{expand, simplify};
use std::collections::HashMap;
use std::sync::Arc;

fn checked(source: &Expr, order: u32) -> Result<Expr, FourierError> {
    Ok(metered_hankel_transform(
        source,
        &Symbol::new("r"),
        &Symbol::new("k"),
        order,
        &mut Unbounded,
    )?
    .value)
}

fn transform(source: &str, order: u32) -> Expr {
    checked(&parse(source).unwrap(), order).unwrap()
}

fn equal(left: Expr, right: Expr) {
    let difference = (left - right).subs(&HashMap::new());
    assert_eq!(simplify(&expand(&difference)), Expr::from_i64(0));
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(Expr::from_i64(exponent)))
}

#[test]
fn base_integrals_have_the_angular_kernel_and_radial_measure() {
    for order in [0, 1, 2, 3, 8, 16] {
        for decay in ["1", "2", "1/3"] {
            let source = format!("r^{order}*exp(-({decay})*r^2)");
            let expected = format!("k^{order}*exp(-k^2/(4*({decay})))/(2*({decay}))^({order}+1)");
            equal(transform(&source, order), parse(&expected).unwrap());
        }
    }
    equal(transform("0", 16), Expr::from_i64(0));
}

#[test]
fn low_radial_moments_have_independent_closed_coefficients() {
    for (source, order, expected) in [
        ("r^2*exp(-2*r^2)", 0, "(8-k^2)*exp(-k^2/8)/64"),
        ("r^4*exp(-2*r^2)", 0, "(128-32*k^2+k^4)*exp(-k^2/8)/1024"),
        ("r^3*exp(-2*r^2)", 1, "k*(16-k^2)*exp(-k^2/8)/256"),
        ("r^4*exp(-2*r^2)", 2, "k^2*(24-k^2)*exp(-k^2/8)/1024"),
    ] {
        equal(transform(source, order), parse(expected).unwrap());
    }
}

#[test]
fn forward_and_inverse_are_exact_involutions_through_both_maximum_bounds() {
    for (order, moment, decay) in [
        (0, 0, "1"),
        (0, 4, "2"),
        (1, 3, "1/3"),
        (3, 5, "3/2"),
        (8, 8, "1"),
        (16, 0, "2"),
        (0, 16, "1"),
        (16, 16, "1"),
    ] {
        let source = parse(&format!("r^{}*exp(-({decay})*r^2)", order + 2 * moment)).unwrap();
        let forward = checked(&source, order).unwrap();
        let inverse = metered_hankel_transform(
            &forward,
            &Symbol::new("k"),
            &Symbol::new("r"),
            order,
            &mut Unbounded,
        )
        .unwrap();
        assert_eq!(inverse.order, order);
        equal(inverse.value, source);
    }
}

#[test]
fn finite_linearity_and_factored_gaussian_products_are_exact() {
    let source = parse("(2*r^2-3*r^4+5*r^10/7)*exp(-3*r^2/2)+r^2*exp(-r^2/3)").unwrap();
    let forward = checked(&source, 2).unwrap();
    let inverse = metered_hankel_transform(
        &forward,
        &Symbol::new("k"),
        &Symbol::new("r"),
        2,
        &mut Unbounded,
    )
    .unwrap();
    equal(inverse.value, source);
    let factored = Expr::Mul(vec![
        parse("(1+r^2)*(1-2*r^2)").unwrap(),
        parse("r^3").unwrap(),
        parse("exp(-r^2)").unwrap(),
        parse("exp(-2*r^2)").unwrap(),
    ]);
    equal(
        checked(&factored, 3).unwrap(),
        transform("(r^3-r^5-2*r^7)*exp(-3*r^2)", 3),
    );
}

#[test]
fn unsupported_moments_orders_and_domains_remain_explicit() {
    for (source, order) in [
        ("1", 0),
        ("exp(r^2)", 0),
        ("exp(-a*r^2)", 0),
        ("exp(-r^2+r)", 0),
        ("r*exp(-r^2)", 0),
        ("exp(-r^2)", 1),
        ("r^34*exp(-r^2)", 0),
        ("r^17*exp(-r^2)", 17),
        ("exp(-r^2)+sin(r)", 0),
        ("exp(-r^2)*sin(r)", 0),
        ("exp(-r)", 0),
    ] {
        assert!(
            matches!(
                checked(&parse(source).unwrap(), order),
                Err(FourierError::Unsupported(_)),
            ),
            "source {source}, order {order}"
        );
    }
}

#[test]
fn original_poles_cannot_be_erased_by_zero_or_a_zeroth_power() {
    for exponent in [-1, 0] {
        let source = Expr::Mul(vec![
            Expr::from_i64(0),
            power(Expr::from_i64(0), exponent),
            parse("exp(-r^2)").unwrap(),
        ]);
        assert!(matches!(checked(&source, 0), Err(FourierError::Refused(_))));
    }
    let zero = Expr::Mul(vec![Expr::from_i64(0), Expr::symbol("r")]);
    let source = Expr::Mul(vec![power(zero, 0), parse("exp(-r^2)").unwrap()]);
    assert!(matches!(checked(&source, 0), Err(FourierError::Refused(_))));
    let source = Expr::Mul(vec![
        Expr::from_i64(0),
        power(Expr::symbol("r"), -1),
        parse("exp(-r^2)").unwrap(),
    ]);
    assert!(matches!(
        checked(&source, 0),
        Err(FourierError::Unsupported(_))
    ));
}

#[test]
fn typed_coordinates_and_original_frequency_contamination_are_checked() {
    let r = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([1; 32]));
    let k = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([2; 32]));
    let source = Expr::Function(
        "exp".into(),
        vec![Expr::Mul(vec![
            Expr::from_i64(-1),
            power(Expr::Sym(r.clone()), 2),
        ])],
    );
    let result = metered_hankel_transform(&source, &r, &k, 0, &mut Unbounded).unwrap();
    assert_eq!(result.order, 0);
    assert_eq!(result.value.free_symbols(), vec![k.clone()]);
    assert!(matches!(
        metered_hankel_transform(&source, &r, &r, 0, &mut Unbounded),
        Err(FourierError::Refused(_)),
    ));
    let contaminated = Expr::Add(vec![
        source,
        Expr::Mul(vec![Expr::from_i64(0), Expr::Sym(k.clone())]),
    ]);
    assert!(matches!(
        metered_hankel_transform(&contaminated, &r, &k, 0, &mut Unbounded),
        Err(FourierError::Refused(_)),
    ));
}

#[test]
fn tiny_exact_positive_decay_is_not_rounded_to_zero() {
    let denominator = BigInt::from(1) << 200u32;
    let source = Expr::Function(
        "exp".into(),
        vec![Expr::Mul(vec![
            Expr::Rational(BigRational::new((-1).into(), denominator.clone())),
            power(Expr::symbol("r"), 2),
        ])],
    );
    let value = checked(&source, 0).unwrap();
    let mass = value.subs(&HashMap::from([(Symbol::new("k"), Expr::from_i64(0))]));
    equal(
        mass,
        Expr::Rational(BigRational::new(denominator, 2.into())),
    );
}

#[derive(Default)]
struct Count {
    steps: u64,
    checkpoints: usize,
}

impl BudgetMeter for Count {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        if dimension == Dimension::ComputeSteps {
            self.steps += amount;
        }
        Ok(())
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        for &(dimension, amount) in charges {
            self.charge(dimension, amount)?;
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.checkpoints += 1;
        Ok(())
    }
}

struct CancelAfter(usize);

impl BudgetMeter for CancelAfter {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        if self.0 == 0 {
            return Err(MeterError::Cancelled);
        }
        self.0 -= 1;
        Ok(())
    }
}

#[test]
fn generation_verification_and_publication_share_the_cumulative_ledger() {
    let source = parse("(1+r^2+r^4)*exp(-2*r^2)").unwrap();
    let r = Symbol::new("r");
    let k = Symbol::new("k");
    let mut count = Count::default();
    metered_hankel_transform(&source, &r, &k, 0, &mut count).unwrap();
    assert!(count.steps > 0 && count.checkpoints > 10);
    let mut limits = BudgetLimits::uniform(128 * 1024 * 1024, 0);
    limits.dimensions[Dimension::ComputeSteps.index()] = count.steps - 1;
    let mut budget = Budget::new(limits);
    assert!(matches!(
        metered_hankel_transform(&source, &r, &k, 0, &mut budget),
        Err(FourierError::Meter(_)),
    ));
    for checkpoints in [0, 1, count.checkpoints / 2, count.checkpoints - 1] {
        assert!(matches!(
            metered_hankel_transform(&source, &r, &k, 0, &mut CancelAfter(checkpoints)),
            Err(FourierError::Meter(MeterError::Cancelled)),
        ));
    }
}

#[test]
fn original_source_work_and_scalar_limits_are_explicit() {
    let many_decays = Expr::Add(
        (1..=65)
            .map(|decay| parse(&format!("exp(-{decay}*r^2)")).unwrap())
            .collect(),
    );
    for source in [
        many_decays,
        Expr::Add(vec![Expr::from_i64(0); 4097]),
        Expr::Integer(BigInt::from(1) << 4097u32),
        Expr::Const(Constant::NaN),
        power(Expr::symbol("r"), 49),
    ] {
        assert!(matches!(checked(&source, 0), Err(FourierError::Refused(_))));
    }
}
