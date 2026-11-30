//! Laurent germs retain poles, source domains, and the required precision.

use fsym_calculus::gruntz::Direction;
use fsym_calculus::series::series_in;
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
    let residual = fsym_simplify::try_simplify(
        &fsym_simplify::try_expand(&(actual.clone() - expected.clone())).unwrap(),
    )
    .unwrap();
    assert!(residual.is_zero(), "{actual} != {expected}: {residual}");
}

fn expand(source: &str, point: &str, order: i64, direction: Direction) -> SeriesTerms {
    series_expansion_dir(&e(source), &Symbol::new("x"), &e(point), order, direction)
        .unwrap_or_else(|error| panic!("{source} at {point} {direction:?}: {error:?}"))
}

fn assert_terms(actual: &SeriesTerms, expected: &[(i64, &str)]) {
    assert_eq!(actual.0.len(), expected.len(), "{actual:?}");
    for ((coefficient, exponent), (power, value)) in actual.0.iter().zip(expected) {
        assert_eq!(*exponent, q(*power, 1));
        equal(coefficient, &e(value));
    }
}

#[test]
fn reciprocal_circular_and_hyperbolic_functions_expand_at_zero_poles() {
    // These rational coefficients are independently fixed by multiplication
    // with the factorial series of sin/sinh, yielding cos/cosh or one.
    for (name, linear, cubic, quintic) in [
        ("cot", "-1/3", "-1/45", "-2/945"),
        ("csc", "1/6", "7/360", "31/15120"),
        ("coth", "1/3", "-1/45", "2/945"),
        ("csch", "-1/6", "7/360", "-31/15120"),
    ] {
        let source = format!("{name}(x)");
        let right = expand(&source, "0", 6, Direction::Plus);
        assert_terms(&right, &[(-1, "1"), (1, linear), (3, cubic), (5, quintic)]);
        assert_eq!(right.1, Some(q(6, 1)));

        // The native left-hand coordinate is t=-x>0. Every displayed
        // exponent is odd, including the pole, so all coefficients change.
        let left = expand(&source, "0", 6, Direction::Minus);
        assert_eq!(left.0.len(), right.0.len());
        for ((left_coefficient, left_power), (right_coefficient, right_power)) in
            left.0.iter().zip(&right.0)
        {
            assert_eq!(left_power, right_power);
            equal(left_coefficient, &-right_coefficient.clone());
        }
        assert_eq!(left.1, right.1);
    }
}

#[test]
fn shifted_circular_poles_keep_the_approach_direction() {
    for (name, linear, cubic) in [("tan", "1/3", "1/45"), ("sec", "-1/6", "-7/360")] {
        let source = format!("{name}(x)");
        let right = expand(&source, "pi/2", 4, Direction::Plus);
        assert_terms(&right, &[(-1, "-1"), (1, linear), (3, cubic)]);
        assert_eq!(right.1, Some(q(4, 1)));
        let left = expand(&source, "pi/2", 4, Direction::Minus);
        assert_eq!(left.0.len(), right.0.len());
        for ((left_coefficient, left_power), (right_coefficient, right_power)) in
            left.0.iter().zip(&right.0)
        {
            assert_eq!(left_power, right_power);
            equal(left_coefficient, &-right_coefficient.clone());
        }
    }
}

#[test]
fn principal_parts_keep_shifted_centers_and_the_first_nonlinear_terms() {
    let right = expand("sec(x)", "pi/2", 0, Direction::Plus);
    let left = expand("sec(x)", "pi/2", 0, Direction::Minus);
    assert_terms(&right, &[(-1, "-1")]);
    assert_terms(&left, &[(-1, "1")]);
    for name in ["csc", "coth"] {
        let source = format!("{name}(x**2+x**3)");
        let principal = expand(&source, "0", 0, Direction::Plus);
        assert_terms(&principal, &[(-2, "1"), (-1, "-1")]);
    }
    let curved = "sec(pi/2+x**2+x**3)";
    let principal = expand(curved, "0", 0, Direction::Plus);
    let leading = expand(curved, "0", -1, Direction::Plus);
    assert_terms(&principal, &[(-2, "-1"), (-1, "1")]);
    assert_terms(&leading, &[(-2, "-1")]);
}

#[test]
fn complex_centers_retain_exact_meromorphic_phases() {
    assert_terms(
        &expand("tanh(x)", "I*pi/2", 4, Direction::Plus),
        &[(-1, "1"), (1, "1/3"), (3, "-1/45")],
    );
    assert_terms(
        &expand("sech(x)", "I*pi/2", 4, Direction::Plus),
        &[(-1, "-I"), (1, "I/6"), (3, "-7*I/360")],
    );
    assert_terms(
        &expand("csch(x)", "I*pi", 4, Direction::Plus),
        &[(-1, "-1"), (1, "1/6"), (3, "-7/360")],
    );
}

#[test]
fn curved_arguments_and_higher_order_poles_keep_absolute_precision() {
    let curved = expand("cot(x+x**2)", "0", 4, Direction::Plus);
    assert_terms(
        &curved,
        &[(-1, "1"), (0, "-1"), (1, "2/3"), (2, "-4/3"), (3, "44/45")],
    );
    assert_eq!(curved.1, Some(q(4, 1)));
    let quadratic = expand("csc(x**2)", "0", 7, Direction::Plus);
    assert_terms(&quadratic, &[(-2, "1"), (2, "1/6"), (6, "7/360")]);
    assert_eq!(quadratic.1, Some(q(7, 1)));
}

#[test]
fn products_and_cancelled_poles_reexpand_far_enough() {
    for (source, constant) in [
        ("csc(x)**2", "1/3"),
        ("cot(x)**2", "-2/3"),
        ("csch(x)**2", "-1/3"),
        ("coth(x)**2", "2/3"),
    ] {
        let squared = expand(source, "0", 4, Direction::Plus);
        assert_terms(&squared, &[(-2, "1"), (0, constant), (2, "1/15")]);
        assert_eq!(squared.1, Some(q(4, 1)));
    }
    let cancelled = expand("(cot(x)-1/x+x/3+x**3/45)/x**4", "0", 2, Direction::Plus);
    assert_terms(&cancelled, &[(1, "-2/945")]);
    assert_eq!(cancelled.1, Some(q(2, 1)));
}

#[test]
fn cancelled_circular_poles_produce_exact_finite_limits() {
    let x = Symbol::new("x");
    for (source, expected) in [
        ("x*cot(x)", "1"),
        ("x*csc(x)", "1"),
        ("(cot(x)-1/x)/x", "-1/3"),
        ("(csc(x)-1/x)/x", "1/6"),
        ("csc(x)**2-1/x**2", "1/3"),
    ] {
        for direction in [Direction::Plus, Direction::Minus, Direction::Both] {
            let value = limit_dir(&e(source), &x, &e("0"), direction).unwrap();
            equal(&value, &e(expected));
        }
    }
}

#[test]
fn actual_poles_keep_incompatible_one_sided_limits() {
    let x = Symbol::new("x");
    for (source, point, right, left) in [
        ("cot(x)", "0", "oo", "-oo"),
        ("csc(x)", "0", "oo", "-oo"),
        ("tan(x)", "pi/2", "-oo", "oo"),
        ("sec(x)", "pi/2", "-oo", "oo"),
    ] {
        assert_eq!(
            limit_dir(&e(source), &x, &e(point), Direction::Plus).unwrap(),
            e(right)
        );
        assert_eq!(
            limit_dir(&e(source), &x, &e(point), Direction::Minus).unwrap(),
            e(left)
        );
        assert!(limit_dir(&e(source), &x, &e(point), Direction::Both).is_err());
    }
}

#[test]
fn regular_centers_keep_the_existing_analytic_coefficients() {
    for (source, expected) in [
        ("tan(x)", vec![(1, "1"), (3, "1/3")]),
        ("tanh(x)", vec![(1, "1"), (3, "-1/3")]),
        ("sec(x)", vec![(0, "1"), (2, "1/2"), (4, "5/24")]),
        ("sech(x)", vec![(0, "1"), (2, "-1/2"), (4, "5/24")]),
    ] {
        assert_terms(&expand(source, "0", 5, Direction::Plus), &expected);
    }
    // An unknown symbolic center stays in the pre-existing analytic lane;
    // pole-specific real-domain admission must not restrict this case.
    assert_terms(
        &expand("tan(a+x)", "0", 2, Direction::Plus),
        &[(0, "tan(a)"), (1, "1+tan(a)**2")],
    );
    assert_terms(
        &expand("tanh(a+x)", "0", 2, Direction::Plus),
        &[(0, "tanh(a)"), (1, "1-tanh(a)**2")],
    );
}

#[test]
fn leading_parameter_coefficients_need_an_actual_nonzero_premise() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    let source = e("cot(a*x)");
    for facts in [
        Facts::from_names(&["real"]),
        Facts::from_names(&["nonnegative"]),
    ] {
        with_symbol_facts(HashMap::from([(a.clone(), facts)]), || {
            assert!(series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus).is_err());
        });
    }
    with_symbol_facts(
        HashMap::from([(a, Facts::from_names(&["positive"]))]),
        || {
            let actual = series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus).unwrap();
            assert_terms(&actual, &[(-1, "1/a"), (1, "-a/3"), (3, "-a**3/45")]);
        },
    );
    assert!(series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus).is_err());
}

#[test]
fn parameter_facts_are_typed_and_contradictions_are_not_nonzero_proofs() {
    let x = Symbol::new("x");
    let supplied = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([111; 32]));
    let unknown = Symbol::with_identity("a", SymbolIdentity::from_assumptions_digest([112; 32]));
    let source = Expr::Function(
        "csc".into(),
        vec![Expr::Mul(vec![
            Expr::Sym(unknown.clone()),
            Expr::Sym(x.clone()),
        ])],
    );
    for (symbol, facts) in [
        (supplied, Facts::from_names(&["positive"])),
        (unknown, Facts::from_names(&["positive", "negative"])),
    ] {
        with_symbol_facts(HashMap::from([(symbol, facts)]), || {
            assert!(series_expansion_dir(&source, &x, &e("0"), 3, Direction::Plus).is_err());
        });
    }
}

#[test]
fn held_undefined_argument_children_do_not_disappear_in_quotient_rewrites() {
    let x = Symbol::new("x");
    let a = Symbol::new("a");
    let reciprocal = Expr::Pow(Arc::new(Expr::Sym(a.clone())), Arc::new(e("-1")));
    let fixed_pole = Expr::Function("tan".into(), vec![e("pi/2")]);
    with_symbol_facts(
        HashMap::from([(a.clone(), Facts::from_names(&["real"]))]),
        || {
            for hidden in [reciprocal.clone(), fixed_pole] {
                let source = Expr::Function(
                    "cot".into(),
                    vec![Expr::Add(vec![
                        Expr::Sym(x.clone()),
                        Expr::Mul(vec![e("0"), hidden]),
                    ])],
                );
                let actual = series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus);
                assert!(
                    actual.is_err(),
                    "accepted original source {source}: {actual:?}"
                );
                assert!(series_in(&source, &x, &q(4, 1), &e("log(x)")).is_err());
            }
        },
    );
    let source = Expr::Function(
        "cot".into(),
        vec![Expr::Add(vec![
            Expr::Sym(x.clone()),
            Expr::Mul(vec![e("0"), reciprocal]),
        ])],
    );
    with_symbol_facts(
        HashMap::from([(a, Facts::from_names(&["positive"]))]),
        || {
            let actual = series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus).unwrap();
            assert_terms(&actual, &[(-1, "1"), (1, "-1/3"), (3, "-1/45")]);
        },
    );
}

#[test]
fn essential_singularities_and_identically_undefined_arguments_stay_refused() {
    let x = Symbol::new("x");
    for source in [
        "cot(1/x)",
        "csc(1/x)",
        "coth(1/x)",
        "csch(1/x)",
        "tan(1/x)",
        "sec(1/x)",
        "tanh(1/x)",
        "sech(1/x)",
        "cot(exp(-1/x))",
    ] {
        for direction in [Direction::Plus, Direction::Minus] {
            assert!(
                series_expansion_dir(&e(source), &x, &e("0"), 4, direction).is_err(),
                "{source}"
            );
        }
    }
    let source = Expr::Function(
        "cot".into(),
        vec![Expr::Add(vec![
            Expr::Sym(x.clone()),
            Expr::Mul(vec![e("0"), Expr::Pow(Arc::new(e("0")), Arc::new(e("-1")))]),
        ])],
    );
    assert!(series_expansion_dir(&source, &x, &e("0"), 4, Direction::Plus).is_err());
    assert!(series_in(&source, &x, &q(4, 1), &e("log(x)")).is_err());
}
