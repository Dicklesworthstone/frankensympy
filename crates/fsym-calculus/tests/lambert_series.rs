//! Principal Lambert W germs at zero and their original-source boundaries.

use fsym_calculus::gruntz::Direction;
use fsym_calculus::{SeriesTerms, limit_dir, series_expansion_dir};
use fsym_core::assume::{Facts, with_symbol_facts};
use fsym_core::{BigRational, Expr, Symbol, SymbolIdentity, parse};
use std::collections::HashMap;
use std::sync::Arc;

fn e(source: &str) -> Expr {
    parse(source).unwrap()
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn equal(actual: &Expr, expected: &Expr) {
    let expected = expected.subs(&HashMap::new());
    let residual = fsym_simplify::try_simplify(
        &fsym_simplify::try_expand(&(actual.clone() - expected.clone())).unwrap(),
    )
    .unwrap();
    assert!(residual.is_zero(), "{actual} != {expected}: {residual}");
}

fn coefficient(series: &SeriesTerms, numerator: i64, denominator: i64) -> Expr {
    series
        .0
        .iter()
        .find(|(_, exponent)| *exponent == q(numerator, denominator))
        .map(|(value, _)| value.clone())
        .unwrap_or_else(|| e("0"))
}

fn expand(source: &str, point: &str, order: i64, direction: Direction) -> SeriesTerms {
    series_expansion_dir(&e(source), &Symbol::new("x"), &e(point), order, direction)
        .unwrap_or_else(|error| panic!("{source} at {point} {direction:?}: {error:?}"))
}

fn polynomial(series: &SeriesTerms, local: &Expr) -> Expr {
    series.0.iter().fold(e("0"), |sum, (value, exponent)| {
        sum + value.clone()
            * Expr::Pow(
                Arc::new(local.clone()),
                Arc::new(fsym_core::elementary::rational_expr(exponent.clone())),
            )
    })
}

#[test]
fn zero_germ_has_exact_lagrange_coefficients_and_satisfies_the_implicit_equation() {
    let series = expand("LambertW(x)", "0", 9, Direction::Plus);
    for (power, expected) in [
        (0, "0"),
        (1, "1"),
        (2, "-1"),
        (3, "3/2"),
        (4, "-8/3"),
        (5, "125/24"),
        (6, "-54/5"),
        (7, "16807/720"),
        (8, "-16384/315"),
    ] {
        equal(&coefficient(&series, power, 1), &e(expected));
    }
    assert_eq!(series.1, Some(q(9, 1)));
    // Independent coefficient check: insert the candidate into w*exp(w)=x.
    // This uses exponential convolution, not the Lambert coefficient formula.
    let p = polynomial(&series, &e("x"));
    let residual = p.clone() * Expr::Function("exp".into(), vec![p]) - e("x");
    let checked =
        series_expansion_dir(&residual, &Symbol::new("x"), &e("0"), 9, Direction::Plus).unwrap();
    assert!(checked.0.is_empty(), "implicit residual: {checked:?}");
    assert_eq!(checked.1, Some(q(9, 1)));
}

#[test]
fn nonlinear_and_shifted_arguments_use_the_complete_composition() {
    for (source, point, expected) in [
        ("LambertW(x+x**2)", "0", "x-x**3/2+5*x**4/6-23*x**5/24"),
        (
            "LambertW(exp(x)-1)",
            "0",
            "x-x**2/2+2*x**3/3-23*x**4/24+181*x**5/120",
        ),
        (
            "LambertW(x-3/2)",
            "3/2",
            "x-x**2+3*x**3/2-8*x**4/3+125*x**5/24",
        ),
    ] {
        let series = expand(source, point, 6, Direction::Plus);
        equal(&polynomial(&series, &e("x")), &e(expected));
        assert_eq!(series.1, Some(q(6, 1)));
    }
    let left = expand("LambertW(x-3/2)", "3/2", 5, Direction::Minus);
    equal(&polynomial(&left, &e("x")), &e("-x-x**2-3*x**3/2-8*x**4/3"));
    let infinity = expand("LambertW(1/x)", "oo", 5, Direction::Minus);
    equal(
        &polynomial(&infinity, &e("x")),
        &e("x-x**2+3*x**3/2-8*x**4/3"),
    );
}

#[test]
fn fractional_valuations_and_complex_slopes_keep_their_principal_phases() {
    let root = expand("LambertW(x**(1/2))", "0", 4, Direction::Plus);
    for (numerator, expected) in [
        (1, "1"),
        (2, "-1"),
        (3, "3/2"),
        (4, "-8/3"),
        (5, "125/24"),
        (6, "-54/5"),
        (7, "16807/720"),
    ] {
        equal(&coefficient(&root, numerator, 2), &e(expected));
    }
    assert_eq!(root.1, Some(q(4, 1)));
    for (source, expected) in [
        ("LambertW(I*x)", "I*x+x**2-3*I*x**3/2-8*x**4/3"),
        ("LambertW(-I*x)", "-I*x+x**2+3*I*x**3/2-8*x**4/3"),
    ] {
        let series = expand(source, "0", 5, Direction::Plus);
        equal(&polynomial(&series, &e("x")), &e(expected));
        assert_eq!(series.1, Some(q(5, 1)));
    }
    let left = expand("LambertW(x**(1/2))", "0", 2, Direction::Minus);
    equal(&coefficient(&left, 1, 2), &e("I"));
    equal(&coefficient(&left, 1, 1), &e("1"));
    equal(&coefficient(&left, 3, 2), &e("-3*I/2"));
}

#[test]
fn products_reciprocals_and_logarithms_raise_internal_precision() {
    for (source, order, expected) in [
        ("exp(LambertW(x))", 5, "1+x-x**2/2+2*x**3/3-9*x**4/8"),
        ("1/LambertW(x)", 5, "1/x+1-x/2+2*x**2/3-9*x**3/8+32*x**4/15"),
        ("log(LambertW(x))", 5, "log(x)-x+x**2-3*x**3/2+8*x**4/3"),
        ("(LambertW(x)-x+x**2)/x**3", 3, "3/2-8*x/3+125*x**2/24"),
        ("LambertW(x)**2/x**3", 2, "1/x-2+4*x"),
    ] {
        let series = expand(source, "0", order, Direction::Plus);
        equal(&polynomial(&series, &e("x")), &e(expected));
        assert_eq!(series.1, Some(q(order, 1)));
    }
}

#[test]
fn normalized_limits_reach_the_native_series_lane() {
    for (source, point, direction, expected) in [
        ("LambertW(x)/x", "0", Direction::Plus, "1"),
        ("LambertW(x)/x", "0", Direction::Minus, "1"),
        ("(LambertW(x)-x)/x**2", "0", Direction::Plus, "-1"),
        ("(LambertW(x)-x+x**2)/x**3", "0", Direction::Minus, "3/2"),
        ("(LambertW(x+x**2)-x)/x**3", "0", Direction::Plus, "-1/2"),
        ("x*LambertW(1/x)", "oo", Direction::Plus, "1"),
    ] {
        let result = limit_dir(&e(source), &Symbol::new("x"), &e(point), direction)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        equal(&result, &e(expected));
    }
}

#[test]
fn literal_principal_branch_is_supported_without_admitting_other_sheets() {
    let x = Symbol::new("x");
    let unary = expand("LambertW(x)", "0", 5, Direction::Plus);
    let explicit = Expr::Function("LambertW".into(), vec![Expr::Sym(x.clone()), e("0")]);
    assert_eq!(
        series_expansion_dir(&explicit, &x, &e("0"), 5, Direction::Plus).unwrap(),
        unary
    );
    for args in [
        vec![Expr::Sym(x.clone()), e("-1")],
        vec![Expr::Sym(x.clone()), e("1")],
        vec![Expr::Sym(x.clone()), e("k")],
        vec![Expr::Sym(x.clone()), Expr::Add(vec![e("0"), e("0")])],
        vec![Expr::Sym(x.clone()), e("0"), e("0")],
    ] {
        let source = Expr::Function("LambertW".into(), args);
        assert!(series_expansion_dir(&source, &x, &e("0"), 1, Direction::Plus).is_err());
        let normalized = source * Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(e("-1")));
        assert!(limit_dir(&normalized, &x, &e("0"), Direction::Plus).is_err());
    }
}

#[test]
fn typed_real_slopes_remain_valid_at_zero_parameter_values() {
    let x = Symbol::new("x");
    let a = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([83; 32]));
    let other = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([84; 32]));
    let source = Expr::Function(
        "LambertW".into(),
        vec![Expr::Sym(a.clone()) * Expr::Sym(x.clone())],
    );
    with_symbol_facts(
        HashMap::from([(a.clone(), Facts::from_names(&["real"]))]),
        || {
            let series = series_expansion_dir(&source, &x, &e("0"), 5, Direction::Plus).unwrap();
            let result = polynomial(&series, &Expr::Sym(x.clone()));
            for slope in [-2, 0, 3] {
                let actual = result.subs(&HashMap::from([(a.clone(), Expr::from_i64(slope))]));
                let z = Expr::from_i64(slope) * Expr::Sym(x.clone());
                let expected =
                    e("z-z**2+3*z**3/2-8*z**4/3").subs(&HashMap::from([(Symbol::new("z"), z)]));
                equal(&actual, &expected);
            }
            assert!(result.free_symbols().contains(&a));
            assert!(!result.free_symbols().contains(&other));
        },
    );
    with_symbol_facts(
        HashMap::from([(other, Facts::from_names(&["real"]))]),
        || {
            assert!(series_expansion_dir(&source, &x, &e("0"), 5, Direction::Plus).is_err());
        },
    );
    let constant_log = expand("LambertW(log(2)*x)", "0", 3, Direction::Plus);
    equal(&coefficient(&constant_log, 1, 1), &e("log(2)"));
    equal(&coefficient(&constant_log, 2, 1), &e("-log(2)**2"));
}

#[test]
fn held_undefined_children_are_checked_before_zero_products_disappear() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    for hidden in [
        Expr::Pow(Arc::new(Expr::Sym(a.clone())), Arc::new(e("-1"))),
        Expr::Function("tan".into(), vec![e("pi/2")]),
    ] {
        let source = Expr::Function(
            "LambertW".into(),
            vec![Expr::Add(vec![
                Expr::Sym(x.clone()),
                Expr::Mul(vec![e("0"), hidden]),
            ])],
        );
        with_symbol_facts(
            HashMap::from([(a.clone(), Facts::from_names(&["real"]))]),
            || {
                for order in [0, 1, 4] {
                    assert!(
                        series_expansion_dir(&source, &x, &e("0"), order, Direction::Plus).is_err()
                    );
                }
                let normalized =
                    source.clone() * Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(e("-1")));
                assert!(limit_dir(&normalized, &x, &e("0"), Direction::Plus).is_err());
                assert!(limit_dir(&source, &x, &e("0"), Direction::Plus).is_err());
            },
        );
    }
    let defined = Expr::Function(
        "LambertW".into(),
        vec![Expr::Add(vec![
            Expr::Sym(x.clone()),
            Expr::Mul(vec![
                e("0"),
                Expr::Pow(Arc::new(Expr::Sym(a.clone())), Arc::new(e("-1"))),
            ]),
        ])],
    );
    with_symbol_facts(
        HashMap::from([(a, Facts::from_names(&["real", "nonzero"]))]),
        || {
            let result = series_expansion_dir(&defined, &x, &e("0"), 3, Direction::Plus).unwrap();
            equal(&polynomial(&result, &Expr::Sym(x.clone())), &e("x-x**2"));
        },
    );
    let zero = Expr::Function(
        "LambertW".into(),
        vec![Expr::Mul(vec![e("0"), Expr::Sym(x.clone())])],
    );
    let result = series_expansion_dir(&zero, &x, &e("0"), 3, Direction::Plus).unwrap();
    assert_eq!(result, (vec![], None));
}

#[test]
fn low_orders_cannot_hide_unsupported_branches_centers_or_asymptotic_scales() {
    for source in [
        "LambertW(1+x)",
        "LambertW(1/x)",
        "LambertW(x**100*exp(1/x))",
        "LambertW(x+x**100*LambertW(x,-1))",
        "LambertW(x+x**100*LambertW(x))",
        "LambertW(x+x**100*log(x))",
        "LambertW(x*atanh(1-x))",
        "LambertW(x+x**100*x**x)",
    ] {
        for order in [0, 1, 3] {
            assert!(
                series_expansion_dir(
                    &e(source),
                    &Symbol::new("x"),
                    &e("0"),
                    order,
                    Direction::Plus
                )
                .is_err(),
                "unexpected admission of {source} at order {order}"
            );
        }
    }
    // A truly high positive valuation is admissible after the bounded probe.
    let high = expand("LambertW(x**100)", "0", 1, Direction::Plus);
    assert!(high.0.is_empty());
    assert_eq!(high.1, Some(q(1, 1)));
}

#[test]
fn coefficient_budget_is_an_honest_remainder_not_a_false_exact_result() {
    let series = expand("LambertW(x**(1/100))", "0", 1, Direction::Plus);
    assert_eq!(series.0.len(), 64);
    assert_eq!(series.1, Some(q(65, 100)));
    equal(&coefficient(&series, 1, 100), &e("1"));
    equal(&coefficient(&series, 2, 100), &e("-1"));
    assert!(series.0.iter().all(|(_, power)| power < &q(65, 100)));
}
