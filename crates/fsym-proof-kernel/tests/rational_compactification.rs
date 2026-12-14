use fsym_budget::{BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{BigRational, Expr, Symbol, SymbolIdentity};
use fsym_proof_kernel::rational_compactification::{
    RationalCompactificationError, RationalTailDirection, verify_rational_tail_compactification,
};
use std::sync::Arc;

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
fn power(source: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(source), Arc::new(Expr::from_i64(exponent)))
}

// Explicit homogeneous identity for x^-2, anchored at 1 in the right tail.
// H_1=1 and H_(x^2)=(1+0*t)^2. This test does not depend on the calculus
// transform generator or its polynomial source conversion.
fn unit_tail(variable: &Symbol) -> Expr {
    Expr::Mul(vec![
        Expr::from_i64(1),
        Expr::Add(vec![Expr::Mul(vec![
            Expr::Rational(q(1)),
            Expr::from_i64(1),
            Expr::from_i64(1),
        ])]),
        power(
            Expr::Add(vec![Expr::Mul(vec![
                Expr::Rational(q(1)),
                Expr::from_i64(1),
                power(
                    Expr::Add(vec![
                        Expr::from_i64(1),
                        Expr::Mul(vec![Expr::Rational(q(0)), Expr::Sym(variable.clone())]),
                    ]),
                    2,
                ),
            ])]),
            -1,
        ),
    ])
}

#[test]
fn homogeneous_identity_is_checked_without_the_optimizing_generator() {
    let x = Symbol::new("compactification_t");
    let source = unit_tail(&x);
    let accepted = verify_rational_tail_compactification(
        &[q(1)],
        &[q(0), q(0), q(1)],
        &q(1),
        RationalTailDirection::Right,
        &x,
        &source,
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(accepted.infinity_power(), 0);
    for (numerator, denominator, anchor, direction) in [
        (
            vec![q(2)],
            vec![q(0), q(0), q(1)],
            q(1),
            RationalTailDirection::Right,
        ),
        (
            vec![q(1)],
            vec![q(1), q(0), q(1)],
            q(1),
            RationalTailDirection::Right,
        ),
        (
            vec![q(1)],
            vec![q(0), q(0), q(2)],
            q(1),
            RationalTailDirection::Right,
        ),
        (
            vec![q(1)],
            vec![q(0), q(0), q(1)],
            q(2),
            RationalTailDirection::Right,
        ),
        (
            vec![q(1)],
            vec![q(0), q(0), q(1)],
            q(1),
            RationalTailDirection::Left,
        ),
    ] {
        assert!(
            verify_rational_tail_compactification(
                &numerator,
                &denominator,
                &anchor,
                direction,
                &x,
                &source,
                &mut Unbounded
            )
            .is_err()
        );
    }
    let typed = Symbol::with_identity(
        "compactification_t",
        SymbolIdentity::from_assumptions_digest([9; 32]),
    );
    assert!(
        verify_rational_tail_compactification(
            &[q(1)],
            &[q(0), q(0), q(1)],
            &q(1),
            RationalTailDirection::Right,
            &typed,
            &source,
            &mut Unbounded
        )
        .is_err()
    );
}

#[test]
fn forged_jacobians_omitted_terms_and_unchecked_constants_are_rejected() {
    let x = Symbol::new("mutation_t");
    let original = unit_tail(&x);
    let check = |source: &Expr| {
        verify_rational_tail_compactification(
            &[q(1)],
            &[q(0), q(0), q(1)],
            &q(1),
            RationalTailDirection::Right,
            &x,
            source,
            &mut Unbounded,
        )
    };
    let mut changed = original.clone();
    let Expr::Mul(factors) = &mut changed else {
        unreachable!()
    };
    factors[0] = power(Expr::Sym(x.clone()), 1);
    assert!(check(&changed).is_err());
    let mut changed = original.clone();
    let Expr::Mul(factors) = &mut changed else {
        unreachable!()
    };
    factors[1] = Expr::Add(vec![]);
    assert!(check(&changed).is_err());
    let mut changed = original.clone();
    let Expr::Mul(factors) = &mut changed else {
        unreachable!()
    };
    factors[2] = power(Expr::from_i64(1), -1);
    assert!(check(&changed).is_err());
    let mut changed = original.clone();
    let Expr::Mul(factors) = &mut changed else {
        unreachable!()
    };
    factors.swap(0, 1);
    assert!(check(&changed).is_err());
    let mut changed = original;
    let Expr::Mul(factors) = &mut changed else {
        unreachable!()
    };
    factors.push(Expr::from_i64(0));
    assert!(check(&changed).is_err());
    assert!(check(&Expr::from_i64(1)).is_err());
}

#[test]
fn decay_and_coefficient_bounds_are_obligations_not_witness_assertions() {
    let x = Symbol::new("bounded_t");
    let source = unit_tail(&x);
    for denominator in [vec![q(1)], vec![q(0), q(1)]] {
        assert!(matches!(
            verify_rational_tail_compactification(
                &[q(1)],
                &denominator,
                &q(1),
                RationalTailDirection::Right,
                &x,
                &source,
                &mut Unbounded
            ),
            Err(RationalCompactificationError::InsufficientDecay)
        ));
    }
    for denominator in [vec![], vec![q(0)], vec![q(1), q(0)], vec![q(1); 34]] {
        assert!(
            verify_rational_tail_compactification(
                &[q(1)],
                &denominator,
                &q(1),
                RationalTailDirection::Right,
                &x,
                &source,
                &mut Unbounded
            )
            .is_err()
        );
    }
    let mut zero_source = source.clone();
    let Expr::Mul(factors) = &mut zero_source else {
        unreachable!()
    };
    factors[1] = Expr::from_i64(0);
    verify_rational_tail_compactification(
        &[q(0)],
        &[q(0), q(0), q(1)],
        &q(1),
        RationalTailDirection::Right,
        &x,
        &zero_source,
        &mut Unbounded,
    )
    .unwrap();
    let Expr::Mul(factors) = &mut zero_source else {
        unreachable!()
    };
    factors[2] = Expr::from_i64(1);
    assert!(
        verify_rational_tail_compactification(
            &[q(0)],
            &[q(0), q(0), q(1)],
            &q(1),
            RationalTailDirection::Right,
            &x,
            &zero_source,
            &mut Unbounded
        )
        .is_err()
    );
}

#[derive(Default)]
struct Meter {
    checkpoints: usize,
    stop: Option<usize>,
}
impl BudgetMeter for Meter {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }
    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.checkpoints += 1;
        if self.stop == Some(self.checkpoints) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn every_kernel_safe_point_including_acceptance_honors_cancellation() {
    let x = Symbol::new("cancel_t");
    let source = unit_tail(&x);
    let check = |meter: &mut Meter| {
        verify_rational_tail_compactification(
            &[q(1)],
            &[q(0), q(0), q(1)],
            &q(1),
            RationalTailDirection::Right,
            &x,
            &source,
            meter,
        )
    };
    let mut baseline = Meter::default();
    check(&mut baseline).unwrap();
    for stop in 1..=baseline.checkpoints {
        let mut meter = Meter {
            stop: Some(stop),
            ..Meter::default()
        };
        assert!(
            check(&mut meter).is_err(),
            "cancellation lost at safe point {stop}"
        );
    }
}
