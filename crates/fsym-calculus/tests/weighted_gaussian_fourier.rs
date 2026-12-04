//! Exact weighted-Gaussian Fourier values, source admission and operational limits.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::fourier::{
    FourierDirection, FourierError, fourier_transform_l1, inverse_fourier_transform_l1,
    metered_fourier_transform_l1, metered_inverse_fourier_transform_l1,
};
use fsym_core::{BigInt, BigRational, Constant, Expr, Symbol, SymbolIdentity, parse};
use fsym_simplify::{expand, simplify};
use std::collections::HashMap;
use std::sync::Arc;

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(Expr::from_i64(exponent)))
}

fn transform(source: &str, inverse: bool) -> Expr {
    let source = parse(source).unwrap();
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    if inverse {
        inverse_fourier_transform_l1(&source, &x, &k).unwrap()
    } else {
        fourier_transform_l1(&source, &x, &k).unwrap()
    }
}

fn equal(left: Expr, right: Expr) {
    assert_eq!(simplify(&expand(&(left - right))), Expr::from_i64(0));
}

fn at_zero(value: &Expr) -> Expr {
    simplify(&value.subs(&HashMap::from([(Symbol::new("k"), Expr::from_i64(0))])))
}

#[test]
fn first_four_moments_have_exact_cycles_normalization_and_kernel_sign() {
    // These are independent closed Hermite moments, not outputs regenerated
    // from the transform implementation.
    for (degree, coefficient) in [
        (1, "-I*pi*k"),
        (2, "1/2-pi^2*k^2"),
        (3, "I*pi^3*k^3-3*I*pi*k/2"),
        (4, "pi^4*k^4-3*pi^2*k^2+3/4"),
    ] {
        let expected = parse(coefficient).unwrap() * parse("pi^(1/2)*exp(-pi^2*k^2)").unwrap();
        equal(
            transform(&format!("x^{degree}*exp(-x^2)"), false),
            expected.clone(),
        );
        equal(
            transform(&format!("x^{degree}*exp(-x^2)"), true),
            expected.subs(&HashMap::from([(Symbol::new("k"), parse("-k").unwrap())])),
        );
    }
}

#[test]
fn every_admitted_degree_has_the_exact_centered_gaussian_mass() {
    // Variance 1/4 gives E[X^(2m)] = (2m-1)!!/4^m, while odd moments vanish.
    // Both positive square roots are real, so this is exactly sqrt(pi/2).
    // Use its separated radical form because at_zero has already simplified
    // the returned mass, while expansion intentionally keeps fractional
    // powers of products held.
    let mass = parse("2^(1/2)*pi^(1/2)/2").unwrap();
    for degree in 0..=16 {
        let coefficient = if degree % 2 == 1 {
            BigRational::from(0)
        } else {
            let numerator: i64 = (1..degree).step_by(2).product();
            BigRational::new(
                BigInt::from(numerator),
                BigInt::from(4).pow((degree / 2) as u32),
            )
        };
        for inverse in [false, true] {
            let actual = transform(&format!("x^{degree}*exp(-2*x^2)"), inverse);
            equal(
                at_zero(&actual),
                Expr::Rational(coefficient.clone()) * mass.clone(),
            );
        }
    }
}

#[test]
fn translated_mixed_polynomial_preserves_all_cross_moments() {
    let source = "(x^2+2*x-1)*exp(-2*x^2+3*x+1)";
    for inverse in [false, true] {
        let coefficient = if inverse {
            "21/16+7*I*pi*k/4-pi^2*k^2/4"
        } else {
            "21/16-7*I*pi*k/4-pi^2*k^2/4"
        };
        let phase = if inverse {
            "exp(3*I*pi*k/2)"
        } else {
            "exp(-3*I*pi*k/2)"
        };
        let expected = parse(coefficient).unwrap()
            * parse("(pi/2)^(1/2)*exp(17/8-pi^2*k^2/2)").unwrap()
            * parse(phase).unwrap();
        equal(transform(source, inverse), expected);
    }
}

#[test]
fn translated_polynomial_germ_has_the_same_translation_phase() {
    for inverse in [false, true] {
        let shifted = transform("(x-2)^5*exp(-3*(x-2)^2)", inverse);
        let centered = transform("x^5*exp(-3*x^2)", inverse);
        let phase = if inverse {
            "exp(4*pi*I*k)"
        } else {
            "exp(-4*pi*I*k)"
        };
        equal(shifted, parse(phase).unwrap() * centered);
    }
}

#[test]
fn frequency_derivative_agrees_with_multiplication_by_the_original_coordinate() {
    let k = Symbol::new("k");
    for inverse in [false, true] {
        let scale = parse(if inverse { "2*pi*I" } else { "-2*pi*I" }).unwrap();
        for degree in 0..4 {
            let value = transform(&format!("x^{degree}*exp(-2*x^2+3*x+1)"), inverse);
            let next = transform(&format!("x^{}*exp(-2*x^2+3*x+1)", degree + 1), inverse);
            equal(fsym_calculus::diff(&value, &k), scale.clone() * next);
        }
    }
}

#[test]
fn nested_held_polynomial_factors_are_admitted_without_source_expansion() {
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    let nested = Expr::Mul(vec![
        Expr::from_i64(2),
        Expr::Mul(vec![
            parse("x+1").unwrap(),
            Expr::Mul(vec![parse("3*x-2").unwrap(), parse("exp(-x^2)").unwrap()]),
        ]),
    ]);
    for operation in [fourier_transform_l1, inverse_fourier_transform_l1] {
        let actual = operation(&nested, &x, &k).unwrap();
        let expected = operation(&parse("(6*x^2+2*x-4)*exp(-x^2)").unwrap(), &x, &k).unwrap();
        equal(actual, expected);
    }
}

#[test]
fn finite_sums_mix_weighted_and_existing_catalog_terms() {
    for inverse in [false, true] {
        let whole = transform("x^2*exp(-x^2)-2*x*exp(-2*x^2)+3*exp(-abs(x))", inverse);
        let pieces = transform("x^2*exp(-x^2)", inverse)
            - Expr::from_i64(2) * transform("x*exp(-2*x^2)", inverse)
            + Expr::from_i64(3) * transform("exp(-abs(x))", inverse);
        equal(whole, pieces);
    }
}

#[test]
fn nonpolynomial_weights_and_nondecaying_sources_remain_unsupported() {
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    for source in [
        "x*exp(x^2)",
        "x*exp(x)",
        "x*exp(-x^4)",
        "x*exp(-a*x^2)",
        "(x+a)*exp(-x^2)",
        "abs(x)*exp(-x^2)",
        "sin(x)*exp(-x^2)",
        "x^(-1)*exp(-x^2)",
        "I*x*exp(-x^2)",
        "x*exp(-abs(x))",
    ] {
        for operation in [fourier_transform_l1, inverse_fourier_transform_l1] {
            assert!(
                matches!(
                    operation(&parse(source).unwrap(), &x, &k),
                    Err(FourierError::Unsupported(_))
                ),
                "source {source}"
            );
        }
    }
}

#[test]
fn held_poles_cannot_disappear_inside_zero_weights_or_zero_exponents() {
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    let gaussian = parse("exp(-x^2)").unwrap();
    let pole = power(Expr::Sym(x.clone()), -1);
    let weights = [
        Expr::Mul(vec![Expr::from_i64(0), pole.clone()]),
        Expr::Mul(vec![Expr::Sym(x.clone()), pole.clone()]),
        power(pole, 0),
        Expr::Mul(vec![Expr::from_i64(0), Expr::Const(Constant::NaN)]),
        Expr::Mul(vec![Expr::from_i64(0), power(Expr::from_i64(0), -1)]),
    ];
    for weight in weights {
        let source = Expr::Mul(vec![weight, gaussian.clone()]);
        for operation in [fourier_transform_l1, inverse_fourier_transform_l1] {
            assert!(operation(&source, &x, &k).is_err());
        }
    }
    // A defined polynomial zero may vanish after every original factor and
    // the decay premise have been checked.
    let zero = Expr::Mul(vec![Expr::from_i64(0), Expr::Sym(x.clone()), gaussian]);
    assert_eq!(
        fourier_transform_l1(&zero, &x, &k).unwrap(),
        Expr::from_i64(0)
    );
    let growing = Expr::Mul(vec![
        Expr::from_i64(0),
        Expr::Sym(x.clone()),
        parse("exp(x^2)").unwrap(),
    ]);
    assert!(fourier_transform_l1(&growing, &x, &k).is_err());
}

#[test]
fn polynomial_weights_preserve_complete_typed_variable_identity() {
    let x = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([9; 32]));
    let k = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([10; 32]));
    let foreign = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([11; 32]));
    let gaussian = Expr::Function(
        "exp".into(),
        vec![Expr::Mul(vec![
            Expr::from_i64(-1),
            power(Expr::Sym(x.clone()), 2),
        ])],
    );
    let source = Expr::Mul(vec![Expr::Sym(x.clone()), gaussian.clone()]);
    for operation in [fourier_transform_l1, inverse_fourier_transform_l1] {
        let actual = operation(&source, &x, &k).unwrap();
        assert_eq!(actual.free_symbols().len(), 1);
        assert!(actual.free_symbols().contains(&k));
        let wrong_weight = Expr::Mul(vec![Expr::Sym(foreign.clone()), gaussian.clone()]);
        assert!(matches!(
            operation(&wrong_weight, &x, &k),
            Err(FourierError::Unsupported(_))
        ));
        let frequency_weight = Expr::Mul(vec![Expr::Sym(k.clone()), gaussian.clone()]);
        assert!(matches!(
            operation(&frequency_weight, &x, &k),
            Err(FourierError::Refused(_))
        ));
    }
}

#[test]
fn weight_degree_and_existing_source_caps_are_enforced_before_large_work() {
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    for source in [
        "x^17*exp(-x^2)",
        "x^16*x*exp(-x^2)",
        "(x+1)^9*(x-1)^8*exp(-x^2)",
        "x*exp(-x^16*x)",
    ] {
        for operation in [fourier_transform_l1, inverse_fourier_transform_l1] {
            assert!(matches!(
                operation(&parse(source).unwrap(), &x, &k),
                Err(FourierError::Unsupported(_) | FourierError::Refused(_))
            ));
        }
    }
}

#[derive(Default)]
struct Trace {
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Trace {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        if self.cancel_at == Some(self.checkpoints) {
            return Err(MeterError::Cancelled);
        }
        self.checkpoints += 1;
        Ok(())
    }
}

#[test]
fn cancellation_and_caller_exhaustion_remain_terminal_through_verification_and_output() {
    let source = parse("(x^8-3*x+1)*exp(-2*x^2+3*x+1)").unwrap();
    let x = Symbol::new("x");
    let k = Symbol::new("k");
    let mut trace = Trace::default();
    let forward = metered_fourier_transform_l1(&source, &x, &k, &mut trace).unwrap();
    assert_eq!(forward.direction, FourierDirection::Forward);
    assert!(trace.checkpoints > 100);
    for cancel_at in [0, 1, 100, trace.checkpoints / 2, trace.checkpoints - 1] {
        let mut cancelled = Trace {
            cancel_at: Some(cancel_at),
            ..Trace::default()
        };
        assert!(matches!(
            metered_fourier_transform_l1(&source, &x, &k, &mut cancelled),
            Err(FourierError::Meter(MeterError::Cancelled))
        ));
    }
    let mut budget = Budget::new(BudgetLimits::uniform(1, 0));
    assert!(matches!(
        metered_fourier_transform_l1(&source, &x, &k, &mut budget),
        Err(FourierError::Meter(MeterError::Budget(_)))
    ));
    let inverse = metered_inverse_fourier_transform_l1(&source, &x, &k, &mut Unbounded).unwrap();
    assert_eq!(inverse.direction, FourierDirection::Inverse);
    assert!(!inverse.used_bilateral_identity);
    assert!(!inverse.used_cauchy_identity);
}
