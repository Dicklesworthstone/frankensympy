//! Exact displacements from one survive logarithms and amplified powers.

use fsym_core::{BigInt, BigRational, Constant, CoreError, Expr};
use std::sync::Arc;

fn rational(numerator: BigInt, denominator: BigInt) -> Expr {
    Expr::Rational(BigRational::new(numerator, denominator))
}

fn near_one(digits: u32, sign: i32) -> Expr {
    let scale = BigInt::from(10).pow(digits);
    rational(&scale + BigInt::from(sign), scale)
}

fn power(base: Expr, exponent: Expr) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(exponent))
}

fn function(name: &str, argument: Expr) -> Expr {
    Expr::Function(name.into(), vec![argument])
}

fn close(expression: Expr, expected: f64, relative_tolerance: f64) {
    let actual = expression.evalf().unwrap();
    assert!(actual.is_finite(), "{expression}: got {actual}");
    assert!(
        (actual - expected).abs() <= relative_tolerance * expected.abs(),
        "{expression}: expected {expected:.17e}, got {actual:.17e}"
    );
}

#[test]
fn logarithms_keep_exact_displacements_that_round_away_at_one() {
    for name in ["log", "ln"] {
        for (digits, expected) in [(100, 1.0e-100), (300, 1.0e-300)] {
            for sign in [-1, 1] {
                let source = near_one(digits, sign);
                assert_eq!(source.evalf(), Ok(1.0));
                close(
                    function(name, source),
                    f64::from(sign) * expected,
                    4.0 * f64::EPSILON,
                );
            }
        }
    }
}

#[test]
fn logarithms_avoid_cancellation_even_when_the_base_does_not_round_to_one() {
    // Independent 120-digit decimal ln calculations, rounded to binary64.
    for (digits, sign, expected) in [
        (6, -1, -1.0000005000003334e-6),
        (6, 1, 9.999995000003334e-7),
        (15, -1, -1.0000000000000005e-15),
        (15, 1, 9.999999999999995e-16),
        (16, -1, -1.0000000000000001e-16),
        (16, 1, 1.0e-16),
    ] {
        close(
            function("log", near_one(digits, sign)),
            expected,
            4.0 * f64::EPSILON,
        );
    }
}

#[test]
fn logarithm_underflow_keeps_the_side_of_one() {
    for sign in [-1, 1] {
        let actual = function("ln", near_one(1000, sign)).evalf().unwrap();
        assert_eq!(actual, 0.0);
        assert_eq!(actual.is_sign_negative(), sign < 0);
    }
    assert_eq!(
        function("ln", near_one(310, -1)).evalf().unwrap().to_bits(),
        (-1.0e-310_f64).to_bits()
    );
}

#[test]
fn powers_multiply_exact_displacement_and_exponent_before_rounding() {
    for digits in [100, 1000] {
        let scale = BigInt::from(10).pow(digits);
        if digits == 1000 {
            assert_eq!(Expr::Integer(scale.clone()).evalf(), Ok(f64::INFINITY));
            assert_eq!(rational(BigInt::from(1), scale.clone()).evalf(), Ok(0.0));
        }
        for base_sign in [-1, 1] {
            for exponent_sign in [-1, 1] {
                let expected = if base_sign == exponent_sign {
                    std::f64::consts::E
                } else {
                    1.0 / std::f64::consts::E
                };
                close(
                    power(
                        near_one(digits, base_sign),
                        Expr::Integer(&scale * BigInt::from(exponent_sign)),
                    ),
                    expected,
                    8.0 * f64::EPSILON,
                );
            }
        }
    }
}

#[test]
fn negative_integer_powers_recover_magnitude_then_apply_exact_parity() {
    for digits in [100, 1000] {
        let scale = BigInt::from(10).pow(digits);
        for side in [-1, 1] {
            for offset in [0, 1] {
                for exponent_sign in [-1, 1] {
                    let magnitude = if side == exponent_sign {
                        std::f64::consts::E
                    } else {
                        1.0 / std::f64::consts::E
                    };
                    let base = Expr::Mul(vec![Expr::from_i64(-1), near_one(digits, side)]);
                    let exponent = (&scale + BigInt::from(offset)) * BigInt::from(exponent_sign);
                    close(
                        power(base, Expr::Integer(exponent)),
                        if offset == 0 { magnitude } else { -magnitude },
                        8.0 * f64::EPSILON,
                    );
                }
            }
        }
    }
}

#[test]
fn powers_do_not_amplify_the_rounded_base_error() {
    // Independent 120-digit decimal exp(y * ln(q)) calculations. At 10^-15,
    // rounding q first changes its small displacement by about eleven percent.
    for (digits, sign, expected) in [
        (6, -1, 0.3678792572316451),
        (6, 1, 2.7182804693193767),
        (15, -1, 0.3678794411714421),
        (15, 1, 2.7182818284590438),
        (16, -1, 0.3678794411714423),
        (16, 1, std::f64::consts::E),
    ] {
        close(
            power(
                near_one(digits, sign),
                Expr::Integer(BigInt::from(10).pow(digits)),
            ),
            expected,
            8.0 * f64::EPSILON,
        );
    }
}

#[test]
fn recovery_handles_composite_sources_and_fractional_exponents() {
    let scale = BigInt::from(10).pow(100);
    let base = Expr::Add(vec![
        Expr::from_i64(1),
        rational(BigInt::from(1), scale.clone()),
    ]);
    let exponent = Expr::Add(vec![
        rational(scale + BigInt::from(1), BigInt::from(2)),
        Expr::from_i64(1),
        Expr::from_i64(-1),
    ]);
    close(
        power(base, exponent),
        std::f64::consts::E.sqrt(),
        8.0 * f64::EPSILON,
    );
}

#[test]
fn finite_recovered_results_can_approach_both_binary64_extremes() {
    // Values independently computed with 120 decimal digits. The log argument
    // is about +/-700, where a binary64 ulp is itself about 1.1e-13.
    for (sign, expected) in [(1, 1.0138771358668849e304), (-1, 9.856226258504405e-305)] {
        close(
            power(near_one(6, sign), Expr::from_i64(700_000_000)),
            expected,
            1024.0 * f64::EPSILON,
        );
    }
    for base_sign in [-1, 1] {
        for exponent_sign in [-1, 1] {
            let actual = power(
                near_one(100, base_sign),
                Expr::Integer(BigInt::from(10).pow(105) * BigInt::from(exponent_sign)),
            )
            .evalf()
            .unwrap();
            assert_eq!(
                actual,
                if base_sign == exponent_sign {
                    f64::INFINITY
                } else {
                    0.0
                }
            );
            let negative = Expr::Mul(vec![Expr::from_i64(-1), near_one(100, base_sign)]);
            let odd = (BigInt::from(10).pow(105) + BigInt::from(1)) * BigInt::from(exponent_sign);
            let signed = power(negative, Expr::Integer(odd)).evalf().unwrap();
            assert_eq!(signed.abs(), actual);
            assert!(
                signed.is_sign_negative(),
                "odd powers retain signed saturation"
            );
        }
    }
}

#[test]
fn tiny_displacement_corrections_do_not_spuriously_overflow_finite_results() {
    // Independently executed Decimal ln/exp calculations at 180 digits give
    // 0x1.ffffffffffff7p+1023 and 0x1.fffffffffffffp+1023, respectively.
    // A final binary64 logarithm/exp still has ordinary approximation error;
    // 512 epsilon is an explicit relative tolerance, not a rounding claim.
    for (digits, side, exponent, expected, overflowing_exponent) in [
        (
            15,
            -1,
            -709_782_712_893_383_641_i64,
            f64::from_bits(f64::MAX.to_bits() - 8),
            -709_782_712_893_387_737_i64,
        ),
        (
            16,
            1,
            7_097_827_128_933_840_322_i64,
            f64::MAX,
            7_097_827_128_933_844_418_i64,
        ),
    ] {
        close(
            power(near_one(digits, side), Expr::from_i64(exponent)),
            expected,
            512.0 * f64::EPSILON,
        );
        // The same independent calculation puts these log arguments above
        // ln(MAX) by 4.10e-12 and 4.10e-13, beyond final binary64 uncertainty.
        assert_eq!(
            power(near_one(digits, side), Expr::from_i64(overflowing_exponent)).evalf(),
            Ok(f64::INFINITY)
        );
    }
}

#[test]
fn explicit_infinite_exponents_use_the_exact_side_of_one() {
    for sign in [-1, 1] {
        for negative_exponent in [false, true] {
            let exponent = Expr::Const(if negative_exponent {
                Constant::NegativeInfinity
            } else {
                Constant::Infinity
            });
            let grows = (sign > 0) != negative_exponent;
            assert_eq!(
                power(near_one(1000, sign), exponent).evalf(),
                Ok(if grows { f64::INFINITY } else { 0.0 })
            );
        }
    }
}

#[test]
fn original_children_and_negative_base_domains_remain_obligations() {
    for invalid in [
        Expr::symbol("unknown"),
        function("unsupported", Expr::from_i64(0)),
        power(Expr::from_i64(-1), Expr::rational(1, 2).unwrap()),
    ] {
        let hidden = Expr::Mul(vec![Expr::from_i64(0), invalid]);
        let base = Expr::Add(vec![near_one(100, 1), hidden.clone()]);
        assert!(function("log", base.clone()).evalf().is_err());
        assert!(power(base, Expr::from_i64(0)).evalf().is_err());
        assert!(power(near_one(100, 1), hidden).evalf().is_err());
    }
    for denominator in [2, 3] {
        let negative = Expr::Mul(vec![Expr::from_i64(-1), near_one(100, 1)]);
        assert!(matches!(
            power(negative, Expr::rational(1, denominator).unwrap()).evalf(),
            Err(CoreError::InvalidOperation(message)) if message.contains("not real-valued")
        ));
    }
    let large_odd = BigInt::from(2).pow(4097) + BigInt::from(1);
    assert_eq!(
        power(Expr::from_i64(-1), Expr::Integer(large_odd)).evalf(),
        Ok(-1.0)
    );
}

#[test]
fn recovery_keeps_existing_trivial_and_ordinary_conventions() {
    let oversized = near_one(1300, 1);
    for source in [Expr::from_i64(1), oversized] {
        for exponent in [Expr::from_i64(0), Expr::from_i64(1)] {
            assert_eq!(power(source.clone(), exponent).evalf(), Ok(1.0));
        }
    }
    for exponent in [
        Expr::Integer(BigInt::from(2).pow(5000)),
        Expr::Const(Constant::Infinity),
        Expr::Const(Constant::NegativeInfinity),
    ] {
        assert_eq!(power(Expr::from_i64(1), exponent).evalf(), Ok(1.0));
    }
    let ordinary = Expr::rational(3, 2).unwrap();
    assert_eq!(power(ordinary, Expr::from_i64(2)).evalf(), Ok(2.25));
    assert_eq!(function("log", Expr::from_i64(1)).evalf(), Ok(0.0));
    assert_eq!(
        function("log", Expr::from_i64(0)).evalf(),
        Ok(f64::NEG_INFINITY)
    );
    assert!(
        power(near_one(6, 1), Expr::Const(Constant::NaN))
            .evalf()
            .unwrap()
            .is_nan()
    );
}

#[test]
fn bounded_recovery_failures_never_retry_the_rounded_value() {
    for expression in [
        function("log", near_one(1300, 1)),
        power(near_one(1300, 1), Expr::from_i64(2)),
        power(near_one(100, 1), Expr::Integer(BigInt::from(2).pow(5000))),
    ] {
        assert!(matches!(
            expression.evalf(),
            Err(CoreError::InvalidOperation(message)) if message.contains("limits")
        ));
    }
    let scale = BigInt::from(2).pow(3000);
    let source = rational(&scale + BigInt::from(1), scale);
    assert!(matches!(
        power(source.clone(), source).evalf(),
        Err(CoreError::InvalidOperation(message)) if message.contains("limits")
    ));
    // Each operand independently fits the node/depth and allocation envelopes.
    // Identity chains add nodes without using up the arithmetic allowance first;
    // their combined recovery must still share the single 1024-node envelope.
    let mut zero = Expr::from_i64(0);
    for _ in 0..29 {
        zero = function("log", function("cos", zero));
    }
    let mut base = vec![zero.clone(); 10];
    base.push(near_one(6, 1));
    let mut exponent = vec![zero; 10];
    exponent.push(Expr::from_i64(1_000_000));
    assert!(matches!(
        power(Expr::Add(base), Expr::Add(exponent)).evalf(),
        Err(CoreError::InvalidOperation(message))
            if message.contains("recovery") && message.contains("limits")
    ));
}
