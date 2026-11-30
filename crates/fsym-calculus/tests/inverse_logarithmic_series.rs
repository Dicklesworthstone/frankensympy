//! Exact logarithmic germs at the +/-1 endpoints of atanh and acoth.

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

fn coefficient(series: &SeriesTerms, power: i64) -> Expr {
    series
        .0
        .iter()
        .find(|(_, exponent)| *exponent == q(power, 1))
        .map(|(value, _)| value.clone())
        .unwrap_or_else(|| e("0"))
}

fn expand(source: &str, point: &str, order: i64, direction: Direction) -> SeriesTerms {
    series_expansion_dir(&e(source), &Symbol::new("x"), &e(point), order, direction)
        .unwrap_or_else(|error| panic!("{source} at {point} {direction:?}: {error:?}"))
}

#[test]
fn real_endpoint_sides_keep_logarithms_and_principal_phases() {
    // The nonconstant coefficients follow by integrating
    // d/dx atanh(x) = d/dx acoth(x) = 1/(1-x^2).
    for (source, point, direction, constant, first, second, third) in [
        (
            "atanh(x)",
            "1",
            Direction::Plus,
            "-log(x-1)/2+log(2)/2-I*pi/2",
            "1/4",
            "-1/16",
            "1/48",
        ),
        (
            "atanh(x)",
            "1",
            Direction::Minus,
            "-log(1-x)/2+log(2)/2",
            "-1/4",
            "-1/16",
            "-1/48",
        ),
        (
            "atanh(x)",
            "-1",
            Direction::Plus,
            "log(x+1)/2-log(2)/2",
            "1/4",
            "1/16",
            "1/48",
        ),
        (
            "atanh(x)",
            "-1",
            Direction::Minus,
            "log(-1-x)/2-log(2)/2+I*pi/2",
            "-1/4",
            "1/16",
            "-1/48",
        ),
        (
            "acoth(x)",
            "1",
            Direction::Plus,
            "-log(x-1)/2+log(2)/2",
            "1/4",
            "-1/16",
            "1/48",
        ),
        (
            "acoth(x)",
            "1",
            Direction::Minus,
            "-log(1-x)/2+log(2)/2-I*pi/2",
            "-1/4",
            "-1/16",
            "-1/48",
        ),
        (
            "acoth(x)",
            "-1",
            Direction::Plus,
            "log(x+1)/2-log(2)/2+I*pi/2",
            "1/4",
            "1/16",
            "1/48",
        ),
        (
            "acoth(x)",
            "-1",
            Direction::Minus,
            "log(-1-x)/2-log(2)/2",
            "-1/4",
            "1/16",
            "-1/48",
        ),
    ] {
        let series = expand(source, point, 4, direction);
        for (power, expected) in [(0, constant), (1, first), (2, second), (3, third)] {
            equal(&coefficient(&series, power), expected);
        }
        assert_eq!(series.1, Some(q(4, 1)));
    }
}

#[test]
fn imaginary_approaches_retain_the_correct_quarter_turns() {
    // Independently pinned with isolated SymPy 1.14.0. Atanh and acoth
    // approach opposite sides of the same logarithmic boundary.
    for (source, constant, first, second) in [
        ("atanh(1+I*x)", "-log(x)/2+log(2)/2+I*pi/4", "I/4", "1/16"),
        ("atanh(1-I*x)", "-log(x)/2+log(2)/2-I*pi/4", "-I/4", "1/16"),
        ("atanh(-1+I*x)", "log(x)/2-log(2)/2+I*pi/4", "I/4", "-1/16"),
        ("atanh(-1-I*x)", "log(x)/2-log(2)/2-I*pi/4", "-I/4", "-1/16"),
        ("acoth(1+I*x)", "-log(x)/2+log(2)/2-I*pi/4", "I/4", "1/16"),
        ("acoth(1-I*x)", "-log(x)/2+log(2)/2+I*pi/4", "-I/4", "1/16"),
        ("acoth(-1+I*x)", "log(x)/2-log(2)/2-I*pi/4", "I/4", "-1/16"),
        ("acoth(-1-I*x)", "log(x)/2-log(2)/2+I*pi/4", "-I/4", "-1/16"),
    ] {
        let series = expand(source, "0", 3, Direction::Plus);
        for (power, expected) in [(0, constant), (1, first), (2, second)] {
            equal(&coefficient(&series, power), expected);
        }
        assert_eq!(series.1, Some(q(3, 1)));
    }
}

#[test]
fn cut_side_uses_imaginary_terms_beyond_the_truncation_order() {
    for (source, constant) in [
        ("atanh(1+x+I*x**9)", "-log(x)/2+log(2)/2+I*pi/2"),
        ("atanh(1+x-I*x**9)", "-log(x)/2+log(2)/2-I*pi/2"),
        ("atanh(-1-x+I*x**9)", "log(x)/2-log(2)/2+I*pi/2"),
        ("atanh(-1-x-I*x**9)", "log(x)/2-log(2)/2-I*pi/2"),
        ("acoth(1-x+I*x**9)", "-log(x)/2+log(2)/2-I*pi/2"),
        ("acoth(1-x-I*x**9)", "-log(x)/2+log(2)/2+I*pi/2"),
        ("acoth(-1+x+I*x**9)", "log(x)/2-log(2)/2-I*pi/2"),
        ("acoth(-1+x-I*x**9)", "log(x)/2-log(2)/2+I*pi/2"),
    ] {
        let series = expand(source, "0", 2, Direction::Plus);
        equal(&coefficient(&series, 0), constant);
        assert_eq!(series.1, Some(q(2, 1)));
    }
}

#[test]
fn nonlinear_displacements_keep_logarithmic_multiplicity_and_corrections() {
    let quadratic = expand("atanh(1-x**2)", "0", 6, Direction::Plus);
    equal(&coefficient(&quadratic, 0), "log(2)/2-log(x)");
    equal(&coefficient(&quadratic, 2), "-1/4");
    equal(&coefficient(&quadratic, 4), "-1/16");
    let curved = expand("atanh(1-x**2-x**3)", "0", 5, Direction::Plus);
    equal(&coefficient(&curved, 0), "log(2)/2-log(x)");
    equal(&coefficient(&curved, 1), "-1/2");
    equal(&coefficient(&curved, 2), "0");
    equal(&coefficient(&curved, 3), "-5/12");
    equal(&coefficient(&curved, 4), "1/16");
    let cubic = expand("acoth(1+x**3)", "0", 7, Direction::Plus);
    equal(&coefficient(&cubic, 0), "log(2)/2-3*log(x)/2");
    equal(&coefficient(&cubic, 3), "1/4");
    equal(&coefficient(&cubic, 6), "-1/16");
}

#[test]
fn products_and_exponentials_retain_absolute_order_after_log_cancellation() {
    let quotient = expand("(atanh(1-x)+log(x)/2-log(2)/2)/x", "0", 3, Direction::Plus);
    equal(&coefficient(&quotient, 0), "-1/4");
    equal(&coefficient(&quotient, 1), "-1/16");
    equal(&coefficient(&quotient, 2), "-1/48");
    assert_eq!(quotient.1, Some(q(3, 1)));
    // exp(2*atanh(1-x))=(2-x)/x on this real punctured path.
    let exponential = expand("exp(2*atanh(1-x))", "0", 3, Direction::Plus);
    equal(&coefficient(&exponential, -1), "2");
    equal(&coefficient(&exponential, 0), "-1");
    equal(&coefficient(&exponential, 1), "0");
    equal(&coefficient(&exponential, 2), "0");
}

#[test]
fn logarithmic_endpoint_limits_reach_the_series_lane() {
    let x = Symbol::new("x");
    for (source, point, direction, expected) in [
        ("atanh(x)", "1", Direction::Minus, "oo"),
        ("atanh(x)", "-1", Direction::Plus, "-oo"),
        ("acoth(x)", "1", Direction::Plus, "oo"),
        ("acoth(x)", "-1", Direction::Minus, "-oo"),
        ("atanh(1-x)+log(x)/2", "0", Direction::Plus, "log(2)/2"),
        ("acoth(1+x)+log(x)/2", "0", Direction::Plus, "log(2)/2"),
        (
            "atanh(1+x)+log(x)/2",
            "0",
            Direction::Plus,
            "log(2)/2-I*pi/2",
        ),
        (
            "acoth(1-x)+log(x)/2",
            "0",
            Direction::Plus,
            "log(2)/2-I*pi/2",
        ),
        (
            "(atanh(1-x)+log(x)/2-log(2)/2)/x",
            "0",
            Direction::Plus,
            "-1/4",
        ),
    ] {
        let result = limit_dir(&e(source), &x, &e(point), direction)
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        if expected == "oo" || expected == "-oo" {
            assert_eq!(result, e(expected));
        } else {
            equal(&result, expected);
        }
    }
}

#[test]
fn parameter_slopes_require_matching_typed_nonzero_facts() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    let source = e("atanh(1-a*x)");
    for (fact, value, constant, first) in [
        ("positive", "2", "-log(x)/2", "-1/2"),
        ("negative", "-2", "-log(x)/2-I*pi/2", "1/2"),
    ] {
        with_symbol_facts(
            HashMap::from([(a.clone(), Facts::from_names(&[fact]))]),
            || {
                let series =
                    series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).unwrap();
                let values = HashMap::from([(a.clone(), e(value))]);
                equal(&coefficient(&series, 0).subs(&values), constant);
                equal(&coefficient(&series, 1).subs(&values), first);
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
    let first = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([81; 32]));
    let other = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([82; 32]));
    let source = Expr::Function(
        "atanh".into(),
        vec![e("1") - Expr::Sym(other) * Expr::Sym(x.clone())],
    );
    with_symbol_facts(
        HashMap::from([(first, Facts::from_names(&["positive"]))]),
        || {
            assert!(series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).is_err());
        },
    );
}

#[test]
fn original_undefined_children_and_identically_singular_paths_stay_refused() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    for hidden in [
        Expr::Pow(Arc::new(Expr::Sym(a.clone())), Arc::new(e("-1"))),
        Expr::Function("tan".into(), vec![e("pi/2")]),
    ] {
        for name in ["atanh", "acoth"] {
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
                    assert!(limit_dir(&source, &x, &e("0"), Direction::Plus).is_err());
                },
            );
        }
    }
    for name in ["atanh", "acoth"] {
        for endpoint in [-1, 1] {
            let source = Expr::Function(
                name.into(),
                vec![Expr::Add(vec![
                    Expr::from_i64(endpoint),
                    Expr::Mul(vec![e("0"), Expr::Sym(x.clone())]),
                ])],
            );
            assert!(series_expansion_dir(&source, &x, &e("0"), 2, Direction::Plus).is_err());
            assert!(limit_dir(&source, &x, &e("0"), Direction::Plus).is_err());
        }
    }
}
