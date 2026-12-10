//! Perfect rational powers must retain exact domain and parity information through evaluation.

use fsym_core::{BigInt, BigRational, CoreError, Expr};

fn power(base: Expr, numerator: i64, denominator: i64) -> Expr {
    base.pow(Expr::rational(numerator, denominator).unwrap())
}

fn negative_power(exponent: Expr) -> Result<f64, CoreError> {
    Expr::from_i64(-2).pow(exponent).evalf()
}

#[test]
fn exact_positive_fractional_powers_classify_outer_integer_exponents() {
    for (radicand, numerator, denominator, expected) in [
        (4, 1, 2, 4.0),
        (8, 1, 3, 4.0),
        (27, 1, 3, -8.0),
        (81, 1, 4, -8.0),
        (64, 2, 3, 65_536.0),
        (729, 1, 6, -8.0),
    ] {
        assert_eq!(
            negative_power(power(Expr::from_i64(radicand), numerator, denominator)),
            Ok(expected)
        );
    }
}

#[test]
fn exact_rational_roots_and_reciprocal_powers_compose_without_float_recognition() {
    let fraction = power(Expr::rational(81, 16).unwrap(), 1, 4);
    assert_eq!(
        negative_power(Expr::Mul(vec![Expr::from_i64(2), fraction])),
        Ok(-8.0)
    );
    let fraction = power(Expr::rational(64, 729).unwrap(), 1, 3);
    assert_eq!(
        negative_power(Expr::Mul(vec![Expr::from_i64(9), fraction])),
        Ok(16.0)
    );
    let reciprocal = power(Expr::from_i64(64), -2, 3);
    assert_eq!(
        negative_power(Expr::Mul(vec![Expr::from_i64(16), reciprocal])),
        Ok(-2.0)
    );
    let nested = power(power(Expr::from_i64(729), 1, 3), 1, 2);
    assert_eq!(negative_power(nested), Ok(-8.0));
}

#[test]
fn roots_retain_odd_integer_parity_after_binary64_would_round_it_away() {
    for degree in [2_u32, 3, 4, 5] {
        let integer = BigInt::from(2).pow(54) + 1_i64;
        let source = power(Expr::Integer(integer.pow(degree)), 1, i64::from(degree));
        assert_eq!(Expr::from_i64(-1).pow(source).evalf(), Ok(-1.0));
    }
}

#[test]
fn large_square_roots_use_governed_work_inside_the_existing_limits() {
    let root = BigInt::from(2).pow(511) + 1_i64;
    let square = Expr::Integer(&root * &root);
    for exponent in [
        power(square.clone(), 1, 2),
        Expr::Function("sqrt".into(), vec![square]),
    ] {
        assert_eq!(Expr::from_i64(-1).pow(exponent).evalf(), Ok(-1.0));
    }
}

#[test]
fn inexact_roots_cannot_become_integer_exponents_by_rounding() {
    for degree in [2_u32, 3, 4] {
        let integer = BigInt::from(2).pow(54);
        let source = power(
            Expr::Integer(integer.pow(degree) + 1_i64),
            1,
            i64::from(degree),
        );
        assert!(matches!(
            negative_power(source),
            Err(CoreError::InvalidOperation(_))
        ));
    }
    // The numerator alone has an exact square root; the full rational does not.
    let fraction = Expr::Rational(BigRational::new(BigInt::from(4), BigInt::from(3)));
    assert!(negative_power(power(fraction, 1, 2)).is_err());
}

#[test]
fn real_odd_roots_do_not_override_principal_complex_power_semantics() {
    for (base, degree) in [(-8, 3), (-27, 3), (-32, 5), (-16, 4)] {
        let source = power(Expr::from_i64(base), 1, degree);
        assert!(
            matches!(source.evalf(), Err(CoreError::InvalidOperation(message))
            if message.contains("not real-valued"))
        );
        assert!(negative_power(source).is_err());
    }
    // An exact but nonintegral root is still a nonreal exponent for a negative base.
    assert!(matches!(
        negative_power(power(Expr::rational(81, 16).unwrap(), 1, 4)),
        Err(CoreError::InvalidOperation(message)) if message.contains("not real-valued")
    ));
}

#[test]
fn exact_root_shortcuts_preserve_undefined_sources_and_resource_refusals() {
    for bad in [
        Expr::symbol("unbound"),
        Expr::Function("unknown".into(), vec![]),
        power(Expr::from_i64(0), -1, 1),
        power(Expr::from_i64(-1), 1, 2),
    ] {
        let source = Expr::Mul(vec![Expr::from_i64(0), bad]);
        let observed = negative_power(power(source, 1, 3));
        assert!(observed.is_err() || observed.is_ok_and(f64::is_nan));
    }
    let mut wide = vec![Expr::from_i64(0); 1024];
    wide.push(Expr::from_i64(9));
    let source = power(Expr::Add(wide), 1, 2);
    assert!(
        matches!(negative_power(source), Err(CoreError::InvalidOperation(message))
        if message.contains("classification") && message.contains("limits"))
    );
    let source = power(Expr::Integer(BigInt::from(2).pow(4097)), 1, 2);
    assert!(negative_power(source).is_err());
}

#[test]
fn zero_and_one_admit_bounded_rational_exponents_without_degree_conversion() {
    for degree_bits in [32, 100, 4095] {
        let denominator = BigInt::from(2).pow(degree_bits);
        for numerator in [BigInt::from(1), BigInt::from(2).pow(128) + 1_i64] {
            for sign in [-1, 1] {
                let exponent = Expr::Rational(BigRational::new(
                    &numerator * BigInt::from(sign),
                    denominator.clone(),
                ));
                let unit = Expr::from_i64(1).pow(exponent.clone());
                assert_eq!(negative_power(unit), Ok(-2.0));
                let zero = Expr::from_i64(0).pow(exponent);
                if sign > 0 {
                    assert_eq!(negative_power(zero), Ok(1.0));
                } else {
                    // Retain the convenience evaluator's infinity, without classifying
                    // a pole as an exact rational exponent for a negative outer base.
                    assert_eq!(zero.evalf(), Ok(f64::INFINITY));
                    assert_eq!(
                        Expr::Function("sqrt".into(), vec![zero.clone()]).evalf(),
                        Ok(f64::INFINITY)
                    );
                    assert!(negative_power(zero).is_err());
                }
            }
        }
    }
    assert_eq!(
        negative_power(Expr::from_i64(0).pow(Expr::from_i64(0))),
        Ok(-2.0)
    );
}

#[test]
fn impossible_large_root_degrees_remain_nonrational_instead_of_exhausted() {
    for degree in [
        BigInt::from(u32::MAX),
        BigInt::from(2).pow(32),
        BigInt::from(2).pow(100),
    ] {
        for base in [
            Expr::from_i64(2),
            Expr::rational(1, 2).unwrap(),
            Expr::rational(2, 3).unwrap(),
        ] {
            let exponent = Expr::Rational(BigRational::new(BigInt::from(1), degree.clone()));
            let source = base.pow(exponent);
            let ordinary = Expr::Function("sqrt".into(), vec![source.clone()])
                .evalf()
                .expect("a nonrational root can continue ordinary approximate evaluation");
            assert!(ordinary.is_finite() && ordinary > 0.0);
            assert!(matches!(
                negative_power(source),
                Err(CoreError::InvalidOperation(message)) if message.contains("exact exponent")
            ));
        }
    }
}

#[test]
fn large_degree_shortcuts_keep_principal_branches_and_original_obligations() {
    for offset in [0_i64, 1] {
        let degree = BigInt::from(2).pow(100) + offset;
        let exponent = Expr::Rational(BigRational::new(BigInt::from(1), degree));
        for base in [-1, -8] {
            let source = Expr::from_i64(base).pow(exponent.clone());
            assert!(matches!(
                source.evalf(),
                Err(CoreError::InvalidOperation(message)) if message.contains("not real-valued")
            ));
        }
    }
    for invalid in [
        Expr::symbol("unbound"),
        Expr::Function("unsupported".into(), vec![Expr::from_i64(0)]),
    ] {
        for base in [0, 1] {
            let exponent = Expr::Add(vec![
                Expr::from_i64(1),
                Expr::Mul(vec![Expr::from_i64(0), invalid.clone()]),
            ]);
            assert!(negative_power(Expr::from_i64(base).pow(exponent)).is_err());
        }
    }
    for base in [0, 1] {
        let exponent = Expr::Integer(BigInt::from(2).pow(4097));
        assert!(matches!(
            negative_power(Expr::from_i64(base).pow(exponent)),
            Err(CoreError::InvalidOperation(message))
                if message.contains("classification") && message.contains("limits")
        ));
    }
}
