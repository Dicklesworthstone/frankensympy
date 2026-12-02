//! Exact sign-cell integration across rational and irrational corners.

use fsym_calculus::integrate_definite;
use fsym_core::{Expr, Symbol, parse};
use std::collections::HashMap;

fn e(source: &str) -> Expr {
    parse(source).unwrap().subs(&HashMap::new())
}

fn check(source: &str, lo: &str, hi: &str, expected: &str) {
    let x = Symbol::new("x");
    let expected = e(expected);
    for (a, b, sign) in [(lo, hi, 1), (hi, lo, -1)] {
        let actual = integrate_definite(&e(source), &x, &e(a), &e(b)).unwrap();
        let residual =
            fsym_simplify::expand(&(actual.clone() - Expr::from_i64(sign) * expected.clone()));
        assert!(
            fsym_simplify::simplify(&residual).is_zero(),
            "{source} on {a}..{b}: {actual}, residual {residual}"
        );
    }
}

#[test]
fn linear_corners_and_polynomial_weights() {
    check("Abs(2*x-1)", "-1", "3", "17/2");
    check("x*Abs(1-2*x)", "0", "1", "1/4");
    check("Abs(x+1)*Abs(x-1)", "-2", "2", "4");
    check("x^8*Abs(x)", "-1", "1", "1/5");
    check("x^2+Abs(x-1)+Abs(2*x+1)", "-1", "1", "31/6");
}

#[test]
fn irrational_corners_clip_against_each_rational_endpoint_exactly() {
    check("Abs(x^2-2)", "-2", "2", "(16*sqrt(2)-8)/3");
    check("Abs(2-x^2)", "-1", "2", "(1+8*sqrt(2))/3");
    check("Abs(x^2-2)", "-1", "1", "10/3");
    check("Abs(x^2-2)", "2", "3", "13/3");
    check("Abs(x^2-2)", "-3", "-2", "13/3");
    check("x*Abs(x^2-2)", "0", "2", "2");
}

#[test]
fn double_imaginary_and_endpoint_roots() {
    check("Abs(-x^2+2*x-1)", "0", "3", "3");
    check("Abs(-x^2-1)", "-1", "1", "8/3");
    check("Abs(2*x^2-3*x+1)", "1/2", "1", "1/24");
    check("(x-1)^6*Abs((x-1)^2-2)", "-1", "3", "(2560+128*sqrt(2))/63");
}

#[test]
fn held_hole_in_weight_is_not_erased_to_admit_a_polynomial() {
    let x = Symbol::new("x");
    let f = Expr::Mul(vec![e("Abs(x)"), e("x-1"), e("(x-1)^(-1)")]);
    assert!(integrate_definite(&f, &x, &e("-2"), &e("2")).is_err());
}

#[test]
fn held_zero_modulus_requires_an_everywhere_defined_weight() {
    let x = Symbol::new("x");
    let zero = Expr::Function("Abs".into(), vec![Expr::from_i64(0)]);
    let lo = Expr::from_i64(-2);
    let hi = Expr::from_i64(2);
    let polynomial = Expr::Mul(vec![zero.clone(), e("x^2+1")]);
    assert!(
        integrate_definite(&polynomial, &x, &lo, &hi)
            .unwrap()
            .is_zero()
    );
    let singular = Expr::Mul(vec![zero, e("(x-1)^(-2)")]);
    assert!(integrate_definite(&singular, &x, &lo, &hi).is_err());
}

#[test]
fn higher_degree_moduli_split_at_exact_rational_and_quadratic_roots() {
    check("Abs(x^3-x)", "-2", "2", "5");
    check("Abs(x-1)*Abs(x)*Abs(x+1)", "-2", "2", "5");
    check("Abs((x-1)*(x^2-2))", "0", "2", "31/6-8*sqrt(2)/3");
    check("Abs(x^4+x+2)", "-1", "1", "22/5");
    check("Abs(x^3-2)", "2", "3", "57/4");
}

#[test]
fn even_multiplicity_irrational_roots_do_not_change_sign() {
    check("Abs(x*(x^2-2)^2)", "-2", "2", "16/3");
    check("Abs((x-1)^3)", "1", "3", "4");
    check("Abs(-x^4-1)", "-1", "1", "12/5");
}

#[test]
fn interior_unresolved_cubic_root_cannot_be_treated_as_constant_sign() {
    let x = Symbol::new("x");
    assert!(integrate_definite(&e("Abs(x^3-2)"), &x, &e("0"), &e("2")).is_err());
}
