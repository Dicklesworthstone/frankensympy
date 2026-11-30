//! Direct ordinary improper integrals, with independent endpoint obligations.
use fsym_calculus::integrate_definite;
use fsym_core::{Constant, Expr, Symbol, parse};

fn check(source: &str, expected: &str) {
    let x = Symbol::new("x");
    let f = parse(source).unwrap();
    let value = parse(expected).unwrap().subs(&Default::default());
    let zero = Expr::from_i64(0);
    let infinity = Expr::Const(Constant::Infinity);
    for (a, b, target) in [
        (&zero, &infinity, value.clone()),
        (&infinity, &zero, -value),
    ] {
        let got = integrate_definite(&f, &x, a, b).unwrap();
        assert!(
            fsym_simplify::simplify(&(got.clone() - target.clone())).is_zero(),
            "{source}: {got} != {target}"
        );
    }
}

#[test]
fn gamma_moments_on_the_positive_half_line() {
    // Substituting t=x^3 gives dx = t^(-2/3) dt / 3.
    check("exp(-x^3)", "gamma(1/3)/3");
    check("x^(1/2)*exp(-x^3)", "sqrt(pi)/3");
    check("6*x^5*exp(-2*x^3)", "1/2");
    check("x^(-2)*exp(-x^(-3))", "gamma(1/3)/3");
}

#[test]
fn beta_moments_handle_noninteger_weights_and_two_endpoint_conditions() {
    // t=x^3 gives B(1/2,3/2)/3; t=1/x gives B(1/2,3/2).
    check("x^(1/2)*(1+x^3)^(-2)", "pi/6");
    check("x^(-3/2)*(1+x^(-1))^(-2)", "pi/2");
}

#[test]
fn excluded_strip_edges_and_beyond_give_signed_divergence() {
    let x = Symbol::new("x");
    let inf = Expr::Const(Constant::Infinity);
    let ninf = Expr::Const(Constant::NegativeInfinity);
    let zero = Expr::from_i64(0);
    for (source, negative) in [
        ("x^(-1)*exp(-x^3)", false),
        ("-x^(-3/2)*exp(-x^3)", true),
        ("x^(-1)*exp(-x^(-3))", false),
        ("-x^(1/2)*(1+x^3)^(-1/2)", true),
    ] {
        let f = parse(source).unwrap();
        let (ordinary, reverse) = if negative {
            (&ninf, &inf)
        } else {
            (&inf, &ninf)
        };
        assert_eq!(
            integrate_definite(&f, &x, &zero, &inf).as_ref().ok(),
            Some(ordinary),
            "{source}"
        );
        assert_eq!(
            integrate_definite(&f, &x, &inf, &zero).as_ref().ok(),
            Some(reverse),
            "{source}"
        );
    }
}

#[test]
fn original_pole_cannot_be_cancelled_to_gain_a_mass() {
    let x = Symbol::new("x");
    let pole = parse("x-1").unwrap();
    let source = Expr::Mul(vec![
        parse("exp(-x^3)").unwrap(),
        pole.clone(),
        pole.pow(Expr::from_i64(-1)),
    ]);
    assert!(
        integrate_definite(
            &source,
            &x,
            &Expr::from_i64(0),
            &Expr::Const(Constant::Infinity)
        )
        .is_err()
    );
}

#[test]
fn verified_beta_scale_normalization_stays_compact() {
    use fsym_calculus::forward_mellin::mellin_transform;
    use fsym_core::BigRational;
    use fsym_core::elementary::eval_pow;

    // At s=1 the two scale factors are 3^(-t) and 4^(-t). Combining
    // them gives 12^(-t). Rationalizing that would materialize 12^100002.
    let x = Symbol::new("x");
    let t = BigRational::new(100002.into(), 200003.into());
    let base = Expr::Rational(BigRational::new(1.into(), 12.into()));
    let exponent = Expr::Rational(t.clone());
    assert_eq!(
        eval_pow(base.clone(), exponent.clone()),
        base.clone().pow(exponent.clone())
    );
    // The positive exponent on 12 would build 3^100002 during extraction.
    assert_eq!(
        eval_pow(Expr::from_i64(12), exponent.clone()),
        Expr::from_i64(12).pow(exponent.clone())
    );
    let ratio = Expr::Rational(BigRational::new(12.into(), 5.into()));
    for power in [Expr::Rational(t.clone()), Expr::Rational(-t.clone())] {
        assert_eq!(
            eval_pow(ratio.clone(), power.clone()),
            ratio.clone().pow(power)
        );
    }
    let f = parse("x^(-100001/200003)*(3+4*x)^(-200004/200003)").unwrap();
    let checked = mellin_transform(&f, &x, &Symbol::new("s")).unwrap();
    assert!(checked.transform().to_string().len() < 512);
    let zero = Expr::from_i64(0);
    let infinity = Expr::Const(Constant::Infinity);
    let value = integrate_definite(&f, &x, &zero, &infinity).unwrap();
    let gamma = |q| Expr::Function("gamma".into(), vec![Expr::Rational(q)]);
    let expected = base.pow(exponent)
        * gamma(t.clone()).pow(Expr::from_i64(2))
        * gamma(t * BigRational::from(2)).pow(Expr::from_i64(-1));
    assert_eq!(value, expected);
}
