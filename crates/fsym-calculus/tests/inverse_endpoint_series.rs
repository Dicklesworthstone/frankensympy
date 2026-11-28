//! Fractional-power germs at finite inverse-function branch points.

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

fn equal(actual: &Expr, expected: &str) {
    let expected = e(expected).subs(&HashMap::new());
    let residual = fsym_simplify::try_simplify(
        &fsym_simplify::try_expand(&(actual.clone() - expected.clone())).unwrap(),
    )
    .unwrap();
    assert!(residual.is_zero(), "{actual} != {expected}: {residual}");
}

fn coefficient(series: &SeriesTerms, power: BigRational) -> Expr {
    series
        .0
        .iter()
        .find(|(_, exponent)| *exponent == power)
        .map(|(value, _)| value.clone())
        .unwrap_or_else(|| e("0"))
}

fn expand(source: &str, point: &str, order: i64, direction: Direction) -> SeriesTerms {
    series_expansion_dir(&e(source), &Symbol::new("x"), &e(point), order, direction)
        .unwrap_or_else(|error| panic!("{source} at {point} {direction:?}: {error:?}"))
}

#[test]
fn asin_acos_and_acosh_endpoints_keep_both_principal_real_approaches() {
    // These coefficients follow the binomial series for the exact derivative:
    // (2t-t^2)^(-1/2) or (2t+t^2)^(-1/2), integrated term by term.
    for (source, point, direction, constant, first, third, fifth) in [
        (
            "asin(x)",
            "1",
            Direction::Minus,
            "pi/2",
            "-sqrt(2)",
            "-sqrt(2)/12",
            "-3*sqrt(2)/160",
        ),
        (
            "asin(x)",
            "1",
            Direction::Plus,
            "pi/2",
            "-I*sqrt(2)",
            "I*sqrt(2)/12",
            "-3*I*sqrt(2)/160",
        ),
        (
            "asin(x)",
            "-1",
            Direction::Plus,
            "-pi/2",
            "sqrt(2)",
            "sqrt(2)/12",
            "3*sqrt(2)/160",
        ),
        (
            "asin(x)",
            "-1",
            Direction::Minus,
            "-pi/2",
            "I*sqrt(2)",
            "-I*sqrt(2)/12",
            "3*I*sqrt(2)/160",
        ),
        (
            "acos(x)",
            "1",
            Direction::Minus,
            "0",
            "sqrt(2)",
            "sqrt(2)/12",
            "3*sqrt(2)/160",
        ),
        (
            "acos(x)",
            "1",
            Direction::Plus,
            "0",
            "I*sqrt(2)",
            "-I*sqrt(2)/12",
            "3*I*sqrt(2)/160",
        ),
        (
            "acos(x)",
            "-1",
            Direction::Plus,
            "pi",
            "-sqrt(2)",
            "-sqrt(2)/12",
            "-3*sqrt(2)/160",
        ),
        (
            "acos(x)",
            "-1",
            Direction::Minus,
            "pi",
            "-I*sqrt(2)",
            "I*sqrt(2)/12",
            "-3*I*sqrt(2)/160",
        ),
        (
            "acosh(x)",
            "1",
            Direction::Plus,
            "0",
            "sqrt(2)",
            "-sqrt(2)/12",
            "3*sqrt(2)/160",
        ),
        (
            "acosh(x)",
            "1",
            Direction::Minus,
            "0",
            "I*sqrt(2)",
            "I*sqrt(2)/12",
            "3*I*sqrt(2)/160",
        ),
    ] {
        let series = expand(source, point, 3, direction);
        for (power, expected) in [
            (q(0, 1), constant),
            (q(1, 2), first),
            (q(3, 2), third),
            (q(5, 2), fifth),
            (q(1, 1), "0"),
            (q(2, 1), "0"),
        ] {
            equal(&coefficient(&series, power), expected);
        }
        assert_eq!(series.1, Some(q(3, 1)));
    }
}

#[test]
fn tangential_paths_keep_the_absolute_value_of_the_local_coordinate() {
    for direction in [Direction::Plus, Direction::Minus] {
        for (source, point, cubic) in [
            ("acos(1-2*x**2)", "0", "1/3"),
            ("acos(1-2*(x-2)**2)", "2", "1/3"),
            ("acosh(1+2*x**2)", "0", "-1/3"),
        ] {
            let series = expand(source, point, 6, direction);
            equal(&coefficient(&series, q(1, 1)), "2");
            equal(&coefficient(&series, q(3, 1)), cubic);
            equal(&coefficient(&series, q(5, 1)), "3/20");
        }
        let cosine = expand("acos(cos(x))", "0", 4, direction);
        equal(&coefficient(&cosine, q(1, 1)), "1");
        equal(&coefficient(&cosine, q(3, 1)), "0");
    }
}

#[test]
fn nested_series_and_nonconstant_endpoint_displacements_compose() {
    let squared = expand("acos(1-x)**2", "0", 4, Direction::Plus);
    equal(&coefficient(&squared, q(1, 1)), "2");
    equal(&coefficient(&squared, q(2, 1)), "1/3");
    equal(&coefficient(&squared, q(3, 1)), "4/45");

    let curved = expand("acos(1-x-x**2)", "0", 3, Direction::Plus);
    equal(&coefficient(&curved, q(1, 2)), "sqrt(2)");
    equal(&coefficient(&curved, q(3, 2)), "7*sqrt(2)/12");
    equal(&coefficient(&curved, q(5, 2)), "3*sqrt(2)/160");

    let nested = expand("exp(acos(1-x))", "0", 2, Direction::Plus);
    equal(&coefficient(&nested, q(0, 1)), "1");
    equal(&coefficient(&nested, q(1, 2)), "sqrt(2)");
    equal(&coefficient(&nested, q(1, 1)), "1");
    equal(&coefficient(&nested, q(3, 2)), "5*sqrt(2)/12");
}

#[test]
fn normalized_limits_and_endpoint_corrections_use_fractional_leading_orders() {
    let x = Symbol::new("x");
    for (source, direction, expected) in [
        ("acos(1-x)/sqrt(x)", Direction::Plus, "sqrt(2)"),
        ("(asin(1-x)-pi/2)/sqrt(x)", Direction::Plus, "-sqrt(2)"),
        ("acosh(1+x)/sqrt(x)", Direction::Plus, "sqrt(2)"),
        ("acosh(1+x)/sqrt(-x)", Direction::Minus, "I*sqrt(2)"),
        (
            "(acos(1-x)-sqrt(2*x))/x**(3/2)",
            Direction::Plus,
            "sqrt(2)/12",
        ),
        (
            "(acosh(1+x)-sqrt(2*x))/x**(3/2)",
            Direction::Plus,
            "-sqrt(2)/12",
        ),
        ("acos(1-x**2)/x", Direction::Plus, "sqrt(2)"),
        ("acos(1-x**2)/x", Direction::Minus, "-sqrt(2)"),
    ] {
        let result = limit_dir(&e(source), &x, &e("0"), direction)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        equal(&result, expected);
    }
    assert!(limit_dir(&e("acos(1-x**2)/x"), &x, &e("0"), Direction::Both).is_err());
}

#[test]
fn late_approaches_remain_bounded_and_complex_terms_are_not_erased() {
    let series = expand("acos(1-x**100)", "0", 2, Direction::Plus);
    assert!(series.0.is_empty());
    assert_eq!(series.1, Some(q(2, 1)));
    let x = Symbol::new("x");
    for source in [
        "acos(1-x+I*x**100)",
        "asin(-1+x+I*x**100)",
        "acosh(1+x+I*x**100)",
        "acosh(-1+x)",
        "asinh(I+x)",
    ] {
        assert!(
            series_expansion_dir(&e(source), &x, &e("0"), 2, Direction::Plus).is_err(),
            "{source}"
        );
    }
}

#[test]
fn parameter_signs_need_the_correct_typed_nonzero_assumption() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    let source = e("acos(1-a*x)");
    for (fact, value, expected) in [("positive", "2", "2"), ("negative", "-2", "2*I")] {
        with_symbol_facts(
            HashMap::from([(a.clone(), Facts::from_names(&[fact]))]),
            || {
                let series =
                    series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).unwrap();
                let first = coefficient(&series, q(1, 2));
                equal(
                    &first.subs(&HashMap::from([(a.clone(), e(value))])),
                    expected,
                );
            },
        );
    }
    for fact in ["real", "nonnegative"] {
        with_symbol_facts(
            HashMap::from([(a.clone(), Facts::from_names(&[fact]))]),
            || {
                assert!(series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).is_err());
            },
        );
    }
    let first = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([91; 32]));
    let other = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([92; 32]));
    let source = Expr::Function(
        "acos".into(),
        vec![e("1") - Expr::Sym(other) * Expr::Sym(x.clone())],
    );
    with_symbol_facts(
        HashMap::from([(first, Facts::from_names(&["positive"]))]),
        || {
            assert!(series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).is_err());
        },
    );
    equal(
        &limit_dir(&e("acos(1)"), &x, &e("0"), Direction::Plus).unwrap(),
        "0",
    );
}

#[test]
fn undefined_held_operands_cannot_disappear_in_the_half_angle_rewrite() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    for hidden in [
        Expr::Pow(Arc::new(Expr::Sym(a.clone())), Arc::new(e("-1"))),
        Expr::Function("tan".into(), vec![e("pi/2")]),
    ] {
        for name in ["asin", "acos", "acosh"] {
            let source = Expr::Function(
                name.into(),
                vec![Expr::Add(vec![
                    e("1"),
                    Expr::Sym(x.clone()),
                    Expr::Mul(vec![e("0"), hidden.clone()]),
                ])],
            );
            with_symbol_facts(
                HashMap::from([(a.clone(), Facts::from_names(&["real"]))]),
                || {
                    assert!(
                        series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).is_err()
                    );
                },
            );
        }
    }
}
