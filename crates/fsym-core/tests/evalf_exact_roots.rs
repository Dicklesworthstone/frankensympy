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

#[test]
fn standalone_perfect_integer_roots_round_the_exact_result() {
    for (base, numerator, denominator, expected) in [
        (64, 1, 3, 4.0_f64),
        (125, 1, 3, 5.0),
        (125, 2, 3, 25.0),
        (64, -2, 3, 0.0625),
        (729, 1, 6, 3.0),
    ] {
        let actual = power(Expr::from_i64(base), numerator, denominator)
            .evalf()
            .unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn standalone_perfect_rational_roots_match_their_known_exact_values() {
    for (numerator, denominator, degree, root_numerator, root_denominator) in [
        (64, 729, 3, 4, 9),
        (125, 64, 3, 5, 4),
        (81, 16, 4, 3, 2),
        (128, 2187, 7, 2, 3),
    ] {
        let source = power(Expr::rational(numerator, denominator).unwrap(), 1, degree);
        let expected = Expr::rational(root_numerator, root_denominator)
            .unwrap()
            .evalf()
            .unwrap();
        assert_eq!(source.evalf().unwrap().to_bits(), expected.to_bits());
    }
    let root = BigInt::from(2).pow(54) + 1_i64;
    let source = power(Expr::Integer(root.pow(3)), 1, 3);
    assert_eq!(
        source.evalf().unwrap().to_bits(),
        2.0_f64.powi(54).to_bits()
    );
}

#[test]
fn exact_fractional_powers_preserve_compound_bases_and_exponents() {
    let large = BigInt::from(10).pow(100);
    let base = Expr::Add(vec![
        Expr::Integer(large.clone()),
        Expr::from_i64(64),
        Expr::Integer(-large),
    ]);
    let exponent = Expr::Add(vec![
        Expr::rational(1, 6).unwrap(),
        Expr::rational(1, 6).unwrap(),
    ]);
    assert_eq!(base.pow(exponent).evalf(), Ok(4.0));
    assert_eq!(
        power(power(Expr::from_i64(15625), 1, 3), 1, 2).evalf(),
        Ok(5.0)
    );
}

#[test]
fn exact_fractional_power_rounding_handles_root_midpoints_near_one() {
    let denominator = BigInt::from(2).pow(200);
    for odd in [1_i64, 3] {
        for offset in [-1_i64, 0, 1] {
            let numerator = &denominator + BigInt::from(odd) * BigInt::from(2).pow(147) + offset;
            let base = Expr::Rational(BigRational::new(numerator.pow(3), denominator.pow(3)));
            let source = power(base, 1, 3);
            // The exact root is 1 + odd*2^-53 + offset*2^-200. At the
            // midpoint, an even last significand bit selects the adjacent float.
            let next = match (odd, offset) {
                (1, -1 | 0) => 0,
                (1, 1) | (3, -1) => 1,
                (3, 0 | 1) => 2,
                _ => unreachable!(),
            };
            assert_eq!(source.evalf().unwrap().to_bits(), 1.0_f64.to_bits() + next);
        }
    }
}

#[test]
fn exact_power_selection_preserves_oversized_and_integer_exponent_paths() {
    for bits in [54, 4097] {
        let even = BigInt::from(2).pow(bits);
        for offset in [0_i64, 1] {
            for sign in [-1_i64, 1] {
                let exponent = Expr::Integer((&even + offset) * BigInt::from(sign));
                assert_eq!(
                    Expr::from_i64(-1).pow(exponent).evalf(),
                    Ok(if offset == 0 { 1.0 } else { -1.0 })
                );
            }
        }
    }
    let large_numerator = BigInt::from(2).pow(100) + 1_i64;
    for sign in [-1_i64, 1] {
        let exponent = Expr::Rational(BigRational::new(
            &large_numerator * BigInt::from(sign),
            BigInt::from(3),
        ));
        assert_eq!(
            Expr::from_i64(64).pow(exponent).evalf(),
            Ok(if sign > 0 { f64::INFINITY } else { 0.0 })
        );
        // The exact result would need more than 4096 coefficient bits. This
        // metadata-only nonselection must preserve the ordinary saturation.
        assert_eq!(
            power(Expr::from_i64(4), 4097 * sign, 2).evalf(),
            Ok(if sign > 0 { f64::INFINITY } else { 0.0 })
        );
    }
    let exponent = Expr::Rational(BigRational::new(BigInt::from(1), BigInt::from(2).pow(100)));
    assert_eq!(Expr::from_i64(64).pow(exponent).evalf(), Ok(1.0));
    let scale = BigInt::from(10).pow(100);
    let base = Expr::Rational(BigRational::new(&scale + 1_i64, scale.clone()));
    let exponent = Expr::Rational(BigRational::new(scale, BigInt::from(3)));
    let actual = base.pow(exponent).evalf().unwrap();
    assert!((actual / (1.0_f64 / 3.0).exp() - 1.0).abs() < 4.0e-15);
}

#[test]
fn inexact_and_negative_fractional_powers_keep_existing_branch_behavior() {
    for base in [Expr::from_i64(2), Expr::rational(4, 3).unwrap()] {
        let expected = base.evalf().unwrap().powf(1.0 / 3.0);
        assert_eq!(
            power(base, 1, 3).evalf().unwrap().to_bits(),
            expected.to_bits()
        );
    }
    for base in [-8, -27, -64] {
        assert!(matches!(
            power(Expr::from_i64(base), 1, 3).evalf(),
            Err(CoreError::InvalidOperation(message)) if message.contains("not real-valued")
        ));
    }
    for invalid in [Expr::symbol("unbound"), power(Expr::from_i64(-1), 1, 2)] {
        let base = Expr::Add(vec![
            Expr::from_i64(64),
            Expr::Mul(vec![Expr::from_i64(0), invalid]),
        ]);
        assert!(power(base, 1, 3).evalf().is_err());
    }
}

#[test]
fn selected_exact_power_work_cannot_retry_with_fresh_source_limits() {
    let mut zero = Expr::from_i64(0);
    for _ in 0..5 {
        zero = Expr::Function("log".into(), vec![Expr::Function("exp".into(), vec![zero])]);
    }
    let mut base_terms = vec![zero.clone(); 90];
    base_terms.push(Expr::from_i64(64));
    let base = Expr::Add(base_terms);
    let mut exponent_terms = vec![zero; 4];
    exponent_terms.push(Expr::rational(1, 3).unwrap());
    let exponent = Expr::Add(exponent_terms);
    // The sources have 992 and 46 nodes respectively. Both fit separately,
    // but their complete Pow has 1039 nodes and exceeds the same 1024-node cap.
    assert_eq!(base.evalf(), Ok(64.0));
    assert_eq!(exponent.evalf(), Ok(1.0 / 3.0));
    assert!(matches!(
        base.pow(exponent).evalf(),
        Err(CoreError::InvalidOperation(message)) if message.contains("exact power") && message.contains("limits")
    ));
}
