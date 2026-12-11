//! Exact sums and products round only after their original children are inspected.

use fsym_core::{BigInt, BigRational, Constant, CoreError, Expr};
use std::sync::Arc;

fn fraction(numerator: BigInt, denominator: BigInt) -> Expr {
    Expr::Rational(BigRational::new(numerator, denominator))
}

fn dyadic(numerator: i64, denominator_bits: u32) -> Expr {
    fraction(
        BigInt::from(numerator),
        BigInt::from(2).pow(denominator_bits),
    )
}

fn power(base: Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::Pow(
        Arc::new(base),
        Arc::new(Expr::rational(numerator, denominator).unwrap()),
    )
}

fn same_bits(expression: &Expr, expected: f64) {
    assert_eq!(expression.evalf().unwrap().to_bits(), expected.to_bits());
}

fn limited(expression: Expr) {
    assert!(matches!(
        expression.evalf(),
        Err(CoreError::InvalidOperation(message))
            if message.contains("aggregate") && message.contains("limits")
    ));
}

#[test]
fn finite_cancellation_preserves_small_terms_in_every_order() {
    for decimal_power in [20, 100, 500] {
        let large = BigInt::from(10).pow(decimal_power);
        let terms = [
            Expr::Integer(large.clone()),
            Expr::from_i64(1),
            Expr::Integer(-large),
        ];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let source = Expr::Add(order.into_iter().map(|i| terms[i].clone()).collect());
            same_bits(&source, 1.0);
        }
    }
}

#[test]
fn extreme_finite_factors_do_not_become_zero_times_infinity() {
    let large = BigInt::from(10).pow(500);
    for sign in [-1, 1] {
        let factors = [
            Expr::Integer(&large * BigInt::from(sign)),
            fraction(BigInt::from(1), large.clone()),
        ];
        for order in [[0, 1], [1, 0]] {
            let source = Expr::Mul(order.into_iter().map(|i| factors[i].clone()).collect());
            same_bits(&source, f64::from(sign));
        }
    }
    for order in [false, true] {
        let mut factors = vec![Expr::from_i64(0), Expr::Integer(large.clone())];
        if order {
            factors.reverse();
        }
        same_bits(&Expr::Mul(factors), 0.0);
    }
}

#[test]
fn nested_exact_aggregates_and_root_children_stay_exact_until_the_result() {
    let large = BigInt::from(2).pow(100);
    let sum = Expr::Add(vec![
        Expr::Integer(large.clone()),
        Expr::rational(3, 7).unwrap(),
        Expr::Integer(-large),
    ]);
    same_bits(&Expr::Mul(vec![sum, Expr::from_i64(7)]), 3.0);
    same_bits(
        &Expr::Add(vec![power(Expr::from_i64(64), 1, 3), Expr::from_i64(-3)]),
        1.0,
    );
    same_bits(
        &Expr::Mul(vec![
            power(Expr::rational(64, 729).unwrap(), 1, 3),
            Expr::from_i64(9),
        ]),
        4.0,
    );
    same_bits(
        &Expr::Add(vec![
            Expr::Function("sin".into(), vec![Expr::Const(Constant::Pi)]),
            Expr::from_i64(1),
        ]),
        1.0,
    );
}

#[test]
fn sums_and_products_round_once_at_normal_binary64_midpoints() {
    let one = 1.0_f64.to_bits();
    same_bits(&Expr::Add(vec![Expr::from_i64(1), dyadic(1, 53)]), 1.0);
    same_bits(
        &Expr::Add(vec![Expr::from_i64(1), dyadic(1, 52), dyadic(1, 53)]),
        f64::from_bits(one + 2),
    );
    for sign in [-1, 1] {
        let source = Expr::Add(vec![Expr::from_i64(1), dyadic(1, 53), dyadic(sign, 200)]);
        same_bits(&source, f64::from_bits(one + u64::from(sign > 0)));
    }
    let halfway = fraction(BigInt::from(2).pow(53) + 1_i64, BigInt::from(2).pow(53));
    // (1 + 2^-53)^2 = 1 + 2^-52 + 2^-106, strictly above the next float.
    same_bits(
        &Expr::Mul(vec![halfway.clone(), halfway]),
        f64::from_bits(one + 1),
    );
}

#[test]
fn subnormal_aggregation_preserves_ties_and_nonzero_signs() {
    same_bits(&Expr::Add(vec![dyadic(1, 1076), dyadic(1, 1076)]), 0.0);
    same_bits(
        &Expr::Add(vec![dyadic(1, 1076), dyadic(1, 1076), dyadic(1, 1076)]),
        f64::from_bits(1),
    );
    same_bits(
        &Expr::Add(vec![dyadic(-1, 1076), dyadic(-1, 1076), dyadic(-1, 1076)]),
        -f64::from_bits(1),
    );
    same_bits(&Expr::Mul(vec![dyadic(-1, 1076), Expr::from_i64(1)]), -0.0);
    same_bits(&Expr::Mul(vec![dyadic(1, 600), dyadic(1, 600)]), 0.0);
    same_bits(&Expr::Mul(vec![dyadic(-1, 600), dyadic(1, 600)]), -0.0);
}

#[test]
fn overflow_is_decided_from_the_final_exact_value() {
    let maximum = (BigInt::from(2).pow(53) - 1_i64) * BigInt::from(2).pow(971);
    let half_spacing = BigInt::from(2).pow(970);
    for sign in [-1, 1] {
        for offset in [-1, 0, 1] {
            let source = Expr::Add(vec![
                Expr::Integer(&maximum * BigInt::from(sign)),
                Expr::Integer(&half_spacing * BigInt::from(sign)),
                Expr::from_i64(offset * sign),
            ]);
            let magnitude = if offset < 0 { f64::MAX } else { f64::INFINITY };
            same_bits(&source, magnitude * sign as f64);
        }
    }
    same_bits(
        &Expr::Mul(vec![
            Expr::Integer(BigInt::from(2).pow(600)),
            Expr::Integer(BigInt::from(2).pow(600)),
        ]),
        f64::INFINITY,
    );
}

#[test]
fn nonrational_children_keep_the_ordinary_approximate_path() {
    same_bits(
        &Expr::Add(vec![
            Expr::Function("sin".into(), vec![Expr::from_i64(1)]),
            Expr::rational(1, 3).unwrap(),
        ]),
        1.0_f64.sin() + 1.0 / 3.0,
    );
    same_bits(
        &Expr::Mul(vec![
            Expr::Function("cos".into(), vec![Expr::from_i64(1)]),
            Expr::Function("sqrt".into(), vec![Expr::from_i64(2)]),
        ]),
        1.0_f64.cos() * 2.0_f64.sqrt(),
    );
}

#[test]
fn explicit_infinities_nan_and_empty_aggregates_keep_their_conventions() {
    for expression in [
        Expr::Add(vec![
            Expr::Const(Constant::Infinity),
            Expr::Const(Constant::NegativeInfinity),
        ]),
        Expr::Mul(vec![Expr::from_i64(0), Expr::Const(Constant::Infinity)]),
        Expr::Add(vec![Expr::Const(Constant::NaN), Expr::from_i64(1)]),
        Expr::Mul(vec![Expr::Const(Constant::NaN), Expr::from_i64(0)]),
    ] {
        assert!(expression.evalf().unwrap().is_nan());
    }
    same_bits(
        &Expr::Mul(vec![Expr::from_i64(-1), Expr::Const(Constant::Infinity)]),
        f64::NEG_INFINITY,
    );
    same_bits(&Expr::Add(vec![]), 0.0);
    same_bits(&Expr::Mul(vec![]), 1.0);
    same_bits(&Expr::Add(vec![power(Expr::from_i64(0), 0, 1)]), 1.0);
}

#[test]
fn exact_aggregate_candidates_cannot_erase_original_child_obligations() {
    for invalid in [
        Expr::symbol("unbound"),
        Expr::Function("unsupported".into(), vec![Expr::from_i64(0)]),
        Expr::Function("log".into(), vec![Expr::from_i64(-1)]),
        power(Expr::from_i64(-8), 1, 3),
        Expr::Const(Constant::I),
    ] {
        for expression in [
            Expr::Mul(vec![Expr::from_i64(0), invalid.clone()]),
            Expr::Mul(vec![invalid.clone(), Expr::from_i64(0)]),
            Expr::Add(vec![Expr::Const(Constant::NaN), invalid]),
        ] {
            assert!(expression.evalf().is_err());
        }
    }
    for undefined in [
        power(Expr::from_i64(0), -1, 1),
        Expr::Function("log".into(), vec![Expr::from_i64(0)]),
    ] {
        assert!(
            Expr::Mul(vec![Expr::from_i64(0), undefined])
                .evalf()
                .unwrap()
                .is_nan()
        );
    }
}

#[test]
fn exact_aggregate_width_depth_and_node_limits_remain_terminal() {
    same_bits(
        &Expr::Add(vec![Expr::Integer(BigInt::from(2).pow(4095))]),
        f64::INFINITY,
    );
    limited(Expr::Add(vec![Expr::Integer(BigInt::from(2).pow(4096))]));
    limited(Expr::Mul(vec![
        Expr::from_i64(0),
        Expr::Integer(BigInt::from(2).pow(4096)),
    ]));
    limited(Expr::Add(vec![Expr::from_i64(0); 1024]));
    let mut source = Expr::from_i64(1);
    for _ in 0..64 {
        source = Expr::Add(vec![source]);
    }
    same_bits(&source, 1.0);
    limited(Expr::Add(vec![source]));
    limited(Expr::Mul(vec![
        Expr::Integer(BigInt::from(2).pow(3000)),
        Expr::Integer(BigInt::from(2).pow(3000)),
    ]));
}

#[test]
fn arithmetic_exhaustion_does_not_retry_underflowed_children() {
    // Consecutive Fibonacci denominators force a long Euclidean GCD. Their
    // product still fits the existing 4096-bit coefficient envelope.
    let (mut left, mut right) = (BigInt::from(1), BigInt::from(1));
    for _ in 0..2500 {
        let next = &left + &right;
        left = right;
        right = next;
    }
    assert!(left.bits() + right.bits() < 4096);
    let left = fraction(BigInt::from(1), left);
    let right = fraction(BigInt::from(1), right);
    same_bits(&left, 0.0);
    same_bits(&right, 0.0);
    limited(Expr::Add(vec![left, right]));
}
