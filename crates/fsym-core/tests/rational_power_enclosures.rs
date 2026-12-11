//! Precision evaluation of rational powers retains exact witnesses, original
//! source obligations, and the existing principal complex branch policy.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{BigInt, BigRational, Constant, Expr, MeteredComplexDecimalError, RealBall};
use num_traits::Zero;
use std::sync::Arc;

fn q(numerator: i64, denominator: i64) -> Expr {
    Expr::Rational(BigRational::new(numerator.into(), denominator.into()))
}

fn power(base: Expr, exponent: Expr) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(exponent))
}

fn function(name: &str, argument: Expr) -> Expr {
    Expr::Function(name.into(), vec![argument])
}

#[test]
fn rational_powers_preserve_exact_roots_and_signed_integer_numerators() {
    for (source, expected) in [
        (
            power(q(8, 27), q(1, 3)),
            BigRational::new(2.into(), 3.into()),
        ),
        (
            power(q(8, 27), q(2, 3)),
            BigRational::new(4.into(), 9.into()),
        ),
        (
            power(q(8, 27), q(-2, 3)),
            BigRational::new(9.into(), 4.into()),
        ),
        (
            power(q(1, 32), q(1, 5)),
            BigRational::new(1.into(), 2.into()),
        ),
        (
            power(q(64, 1), q(1, 6)),
            BigRational::from_integer(2.into()),
        ),
        (power(q(0, 1), q(4, 7)), BigRational::zero()),
    ] {
        assert_eq!(
            source.evalf_ball(60).unwrap(),
            RealBall::exact(expected.clone())
        );
        let complex = source.eval_complex_ball(60).unwrap();
        assert_eq!(complex.real(), &RealBall::exact(expected.clone()));
        assert_eq!(complex.imag(), &RealBall::from_i64(0));
        let literal = Expr::Rational(expected);
        assert_eq!(
            source.evalf_decimal(60).unwrap(),
            literal.evalf_decimal(60).unwrap()
        );
        assert_eq!(
            source
                .evalf_complex_decimal_metered(60, &mut Unbounded)
                .unwrap(),
            literal.evalf_complex_decimal(60).unwrap()
        );
    }
}

#[test]
fn exact_composite_exponents_are_admitted_after_all_their_children() {
    let third = Expr::Add(vec![q(1, 6), q(1, 6)]);
    let source = power(q(8, 1), third);
    assert_eq!(source.evalf_ball(40).unwrap(), RealBall::from_i64(2));
    assert_eq!(
        source
            .evalf_complex_decimal_metered(40, &mut Unbounded)
            .unwrap(),
        (format!("2.{}e0", "0".repeat(39)), "0".into())
    );
}

#[test]
fn exact_root_recognition_resolves_decimal_half_even_ties() {
    for (source, expected) in [
        (power(q(125, 64), q(1, 3)), "1.2e0"),
        (power(q(19_683, 8_000), q(1, 3)), "1.4e0"),
        (power(q(64, 125), q(-1, 3)), "1.2e0"),
    ] {
        // (5/4)^3=125/64 and (27/20)^3=19683/8000. A nonzero
        // ln/exp enclosure around either tie cannot select its rounding bin.
        assert_eq!(source.evalf_decimal(2).unwrap(), expected);
        assert_eq!(
            source
                .evalf_complex_decimal_metered(2, &mut Unbounded)
                .unwrap(),
            (expected.into(), "0".into())
        );
    }
}

fn decimal_rational(value: &str) -> BigRational {
    let (mantissa, exponent) = value.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let (whole, fraction) = mantissa.split_once('.').unwrap();
    let coefficient: BigInt = format!("{whole}{fraction}").parse().unwrap();
    let scale = fraction.len() as i32 - exponent;
    if scale >= 0 {
        BigRational::new(coefficient, BigInt::from(10).pow(scale as u32))
    } else {
        BigRational::from_integer(coefficient * BigInt::from(10).pow((-scale) as u32))
    }
}

#[test]
fn a_thousand_digit_cube_root_is_separated_by_exact_decimal_bin_inequalities() {
    let source = power(q(2, 1), q(1, 3));
    let expected = source.evalf_decimal(1000).unwrap();
    let actual = source
        .evalf_complex_decimal_metered(1000, &mut Unbounded)
        .unwrap();
    assert_eq!(actual, (expected.clone(), "0".into()));
    let rounded = decimal_rational(&expected);
    let half_unit = BigRational::new(5.into(), BigInt::from(10).pow(1000));
    let target = BigRational::from_integer(2.into());
    // A strict bin proof is independent of both numerical evaluators. The
    // irrational cube root cannot be a decimal half-even tie.
    assert!((&rounded - &half_unit).pow(3).unwrap() < target);
    assert!((&rounded + &half_unit).pow(3).unwrap() > target);
    assert_eq!(expected.split_once('e').unwrap().0.len(), 1001);
}

#[test]
fn tiny_positive_bases_keep_nonzero_roots_and_reciprocal_power_enclosures() {
    let denominator = BigInt::from(10).pow(600);
    let base = BigRational::new(2.into(), denominator);
    let source = power(Expr::Rational(base.clone()), q(-1, 3));
    let result = source.eval_complex_ball(40).unwrap();
    assert!(result.real().lower() > BigRational::zero());
    assert!(result.real().lower().pow(3).unwrap() <= base.recip());
    assert!(result.real().upper().pow(3).unwrap() >= base.recip());
    assert_eq!(result.imag(), &RealBall::from_i64(0));
    let pair = source
        .evalf_complex_decimal_metered(40, &mut Unbounded)
        .unwrap();
    assert!(pair.0.ends_with("e199"));
    assert_eq!(pair.1, "0");
}

#[test]
fn negative_bases_keep_the_principal_complex_branch_even_for_odd_degrees() {
    let source = power(q(-8, 1), q(1, 3));
    assert!(source.evalf_ball(20).is_err());
    // The real-root primitive intentionally has a different domain policy.
    assert_eq!(
        RealBall::from_i64(-8).nth_root(3, 80).unwrap(),
        RealBall::from_i64(-2)
    );
    let result = source.eval_complex_ball(20).unwrap();
    assert!(result.real().contains(&BigRational::from_integer(1.into())));
    assert!(result.imag().lower() > BigRational::from_integer(1.into()));
    assert!(result.imag().upper() < BigRational::from_integer(2.into()));
    let cubed = result.pow(3).unwrap();
    assert!(
        cubed
            .real()
            .contains(&BigRational::from_integer((-8).into()))
    );
    assert!(cubed.imag().contains_zero());
    assert_eq!(
        power(q(-4, 1), q(1, 2)).evalf_complex_decimal(20).unwrap(),
        ("0".into(), "2.0000000000000000000e0".into())
    );
}

#[test]
fn large_root_degrees_keep_the_existing_logarithmic_fallback() {
    let exponent = Expr::Rational(BigRational::new(1.into(), BigInt::one() << 40_u32));
    let source = power(q(2, 1), exponent);
    let real = source.evalf_ball(20).unwrap();
    assert!(real.lower() > BigRational::from_integer(1.into()));
    assert!(real.upper() < BigRational::new(1001.into(), 1000.into()));
    assert_eq!(
        source
            .evalf_complex_decimal_metered(20, &mut Unbounded)
            .unwrap(),
        source.evalf_complex_decimal(20).unwrap()
    );
}

#[test]
fn roots_never_erase_undefined_or_nonreal_original_children() {
    let bad_zero = Expr::Mul(vec![q(0, 1), function("log", q(0, 1))]);
    for source in [
        power(bad_zero.clone(), q(1, 3)),
        power(q(1, 1), Expr::Add(vec![q(1, 3), bad_zero.clone()])),
        power(q(0, 1), Expr::Add(vec![q(1, 3), bad_zero])),
        power(q(0, 1), q(-1, 3)),
    ] {
        assert!(source.evalf_ball(30).is_err());
        assert!(source.eval_complex_ball(30).is_err());
        assert!(
            source
                .evalf_complex_decimal_metered(30, &mut Unbounded)
                .is_err()
        );
    }
    let complex_zero = Expr::Mul(vec![q(0, 1), Expr::Const(Constant::I)]);
    let source = function("erf", power(complex_zero, q(1, 3)));
    assert!(source.evalf_ball(30).is_err());
    assert!(
        source
            .evalf_complex_decimal_metered(30, &mut Unbounded)
            .is_err()
    );
}

struct Checkpoints {
    count: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Checkpoints {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.count += 1;
        if self.cancel_at.is_some_and(|stop| self.count >= stop) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn selected_root_failures_stay_on_the_same_complex_evaluation_ledger() {
    let source = power(q(2, 1), q(1, 3));
    let mut baseline = Checkpoints {
        count: 0,
        cancel_at: None,
    };
    source
        .evalf_complex_decimal_metered(30, &mut baseline)
        .unwrap();
    for stop in [1, baseline.count / 2, baseline.count - 1, baseline.count] {
        let mut meter = Checkpoints {
            count: 0,
            cancel_at: Some(stop),
        };
        assert_eq!(
            source.evalf_complex_decimal_metered(30, &mut meter),
            Err(MeteredComplexDecimalError::Meter(MeterError::Cancelled))
        );
    }
    let mut budget = Budget::new(BudgetLimits::uniform(256, 0));
    assert!(matches!(
        source.evalf_complex_decimal_metered(30, &mut budget),
        Err(MeteredComplexDecimalError::Meter(MeterError::Budget(_)))
    ));
    let remaining = budget.remaining(Dimension::ComputeSteps);
    assert!(remaining < 256);
    assert!(
        source
            .evalf_complex_decimal_metered(30, &mut budget)
            .is_err()
    );
    assert!(budget.remaining(Dimension::ComputeSteps) <= remaining);
}
