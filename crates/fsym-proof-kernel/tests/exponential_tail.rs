use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{BigInt, BigRational, Expr, Symbol, SymbolIdentity};
use fsym_proof_kernel::exponential_tail::{
    ExponentialTailError, ExponentialTailVerification, verify_exponential_factorization,
    verify_exponential_tail,
};
use fsym_proof_kernel::rational_compactification::RationalTailDirection::{self, Left, Right};
use std::error::Error;
use std::sync::Arc;

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn coefficients(values: &[i64]) -> Vec<BigRational> {
    values.iter().map(|&value| q(value, 1)).collect()
}

fn power(source: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(source), Arc::new(Expr::from_i64(exponent)))
}

fn exp(exponent: Expr) -> Expr {
    Expr::Function("exp".into(), vec![exponent])
}

#[test]
fn independently_derived_factorial_moments_bound_signed_and_reflected_tails() {
    // These expected bounds use integral u^k exp(-lambda*u) = k!/lambda^(k+1)
    // and exp(-K) < (3/8)^K. No calculus or polynomial generator is involved.
    struct Case {
        p: &'static [i64],
        q: &'static [i64],
        g: &'static [i64],
        cutoff: i64,
        direction: RationalTailDirection,
        order: u32,
        rate: i64,
        lower: BigRational,
        upper: BigRational,
    }
    let cases = [
        Case {
            p: &[1],
            q: &[1],
            g: &[0, -1],
            cutoff: 4,
            direction: Right,
            order: 4,
            rate: 1,
            lower: q(0, 1),
            upper: q(81, 4096),
        },
        Case {
            p: &[1],
            q: &[1],
            g: &[0, 1],
            cutoff: -4,
            direction: Left,
            order: 4,
            rate: 1,
            lower: q(0, 1),
            upper: q(81, 4096),
        },
        Case {
            p: &[-1],
            q: &[1],
            g: &[0, -1],
            cutoff: 4,
            direction: Right,
            order: 4,
            rate: 1,
            lower: q(-81, 4096),
            upper: q(0, 1),
        },
        Case {
            p: &[1],
            q: &[-2],
            g: &[0, -1],
            cutoff: 4,
            direction: Right,
            order: 4,
            rate: 1,
            lower: q(-81, 8192),
            upper: q(0, 1),
        },
        Case {
            p: &[1],
            q: &[1],
            g: &[0, -2],
            cutoff: 2,
            direction: Right,
            order: 4,
            rate: 2,
            lower: q(0, 1),
            upper: q(81, 8192),
        },
        Case {
            p: &[1],
            q: &[1],
            g: &[0, 0, -1],
            cutoff: 2,
            direction: Right,
            order: 4,
            rate: 4,
            lower: q(0, 1),
            upper: q(81, 16384),
        },
        Case {
            p: &[1],
            q: &[1],
            g: &[0, 0, -1],
            cutoff: -2,
            direction: Left,
            order: 4,
            rate: 4,
            lower: q(0, 1),
            upper: q(81, 16384),
        },
        Case {
            p: &[1],
            q: &[1, 0, 1],
            g: &[0, -1],
            cutoff: 2,
            direction: Right,
            order: 2,
            rate: 1,
            lower: q(0, 1),
            upper: q(9, 320),
        },
        Case {
            p: &[0, 0, 1],
            q: &[1],
            g: &[0, -1],
            cutoff: 2,
            direction: Right,
            order: 2,
            rate: 1,
            lower: q(0, 1),
            upper: q(45, 32),
        },
        Case {
            p: &[0, 0, 1],
            q: &[1],
            g: &[0, 0, -1],
            cutoff: 2,
            direction: Right,
            order: 4,
            rate: 4,
            lower: q(0, 1),
            upper: q(3321, 131072),
        },
        // The translated numerator u-1 has unknown sign, so absolute
        // convergence gives a symmetric enclosure instead of a positive tail.
        Case {
            p: &[-3, 1],
            q: &[1],
            g: &[0, -1],
            cutoff: 2,
            direction: Right,
            order: 2,
            rate: 1,
            lower: q(-9, 32),
            upper: q(9, 32),
        },
        Case {
            p: &[0],
            q: &[1],
            g: &[0, -1],
            cutoff: 1,
            direction: Right,
            order: 1,
            rate: 1,
            lower: q(0, 1),
            upper: q(0, 1),
        },
        // Even degree eight exercises the admitted exponent boundary.
        Case {
            p: &[1],
            q: &[1],
            g: &[0, 0, 0, 0, 0, 0, 0, 0, -1],
            cutoff: 1,
            direction: Right,
            order: 1,
            rate: 8,
            lower: q(0, 1),
            upper: q(3, 64),
        },
    ];
    for (index, case) in cases.iter().enumerate() {
        let accepted = verify_exponential_tail(
            &coefficients(case.p),
            &coefficients(case.q),
            &coefficients(case.g),
            &q(case.cutoff, 1),
            case.direction,
            case.order,
            &mut Unbounded,
        )
        .unwrap_or_else(|error| panic!("case {index}: {error:?}"));
        assert_eq!(accepted.enclosure().lower(), case.lower, "case {index}");
        assert_eq!(accepted.enclosure().upper(), case.upper, "case {index}");
        assert_eq!(accepted.decay_rate(), &q(case.rate, 1));
        assert_eq!(accepted.cutoff(), &q(case.cutoff, 1));
        assert_eq!(accepted.exponential_order(), case.order);
    }
}

#[test]
fn separation_decay_and_exponential_order_are_checked_obligations() {
    for (g, direction) in [
        (vec![-1], Right),
        (vec![0, 1], Right),
        (vec![0, -1], Left),
        (vec![0, 0, 1], Right),
        (vec![0, 0, 0, -1], Left),
    ] {
        assert!(matches!(
            verify_exponential_tail(
                &[q(1, 1)],
                &[q(1, 1)],
                &coefficients(&g),
                &q(1, 1),
                direction,
                0,
                &mut Unbounded
            ),
            Err(ExponentialTailError::UnsupportedDecay)
        ));
    }
    for (denominator, exponent, cutoff, order) in [
        (vec![1], vec![0, 1, -1], 0, 0),
        (vec![1], vec![0, 0, 1, -1], 0, 0),
        (vec![1, -1, 1], vec![0, -1], 0, 0),
        (vec![0, 1], vec![0, -1], 0, 0),
        (vec![1], vec![0, -1], 2, 3),
    ] {
        assert!(matches!(
            verify_exponential_tail(
                &[q(1, 1)],
                &coefficients(&denominator),
                &coefficients(&exponent),
                &q(cutoff, 1),
                Right,
                order,
                &mut Unbounded
            ),
            Err(ExponentialTailError::CutoffInsufficient)
        ));
    }
    // Moving beyond the turning point or coefficient sign change can prove
    // the same polynomial tail, without declaring the original input divergent.
    for (denominator, exponent) in [
        (vec![1], vec![0, 1, -1]),
        (vec![1], vec![0, 0, 1, -1]),
        (vec![1, -1, 1], vec![0, -1]),
    ] {
        verify_exponential_tail(
            &[q(1, 1)],
            &coefficients(&denominator),
            &coefficients(&exponent),
            &q(1, 1),
            Right,
            0,
            &mut Unbounded,
        )
        .unwrap();
    }
}

#[test]
fn malformed_and_oversized_coefficient_claims_refuse_before_acceptance() {
    let huge = BigRational::from_integer(BigInt::from(1) << 4096u32);
    for (p, denominator, g, cutoff, order) in [
        (vec![], vec![q(1, 1)], coefficients(&[0, -1]), q(1, 1), 1),
        (vec![q(1, 1)], vec![], coefficients(&[0, -1]), q(1, 1), 1),
        (
            vec![q(1, 1)],
            vec![q(0, 1)],
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (
            coefficients(&[1, 0]),
            vec![q(1, 1)],
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (
            vec![q(1, 1)],
            coefficients(&[1, 0]),
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (
            vec![q(1, 1)],
            vec![q(1, 1)],
            coefficients(&[0, -1, 0]),
            q(1, 1),
            1,
        ),
        (
            vec![q(1, 1); 34],
            vec![q(1, 1)],
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (
            vec![q(1, 1)],
            vec![q(1, 1); 34],
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (vec![q(1, 1)], vec![q(1, 1)], vec![q(-1, 1); 10], q(1, 1), 1),
        (
            vec![q(1, 1)],
            vec![q(1, 1)],
            coefficients(&[0, -1]),
            q(1, 1),
            4097,
        ),
        (
            vec![huge.clone()],
            vec![q(1, 1)],
            coefficients(&[0, -1]),
            q(1, 1),
            1,
        ),
        (
            vec![q(1, 1)],
            vec![q(1, 1)],
            coefficients(&[0, -1]),
            huge,
            1,
        ),
    ] {
        assert!(
            verify_exponential_tail(&p, &denominator, &g, &cutoff, Right, order, &mut Unbounded)
                .is_err()
        );
    }
}

#[test]
fn complete_held_factorization_is_bound_to_order_and_typed_source_identity() {
    let x = Symbol::new("exponential_source_x");
    let sx = Expr::Sym(x.clone());
    let inverse = power(Expr::Add(vec![sx.clone(), Expr::from_i64(1)]), -1);
    let g = Expr::Mul(vec![Expr::from_i64(-1), power(sx.clone(), 2)]);
    let source = Expr::Mul(vec![
        Expr::from_i64(2),
        Expr::Mul(vec![inverse.clone(), exp(g.clone())]),
        sx.clone(),
    ]);
    let amplitude = Expr::Mul(vec![Expr::from_i64(2), inverse.clone(), sx.clone()]);
    verify_exponential_factorization(&source, &amplitude, &g, &mut Unbounded).unwrap();
    verify_exponential_factorization(&exp(g.clone()), &Expr::from_i64(1), &g, &mut Unbounded)
        .unwrap();
    for changed in [
        Expr::Mul(vec![inverse.clone(), sx.clone()]),
        Expr::Mul(vec![sx.clone(), inverse.clone(), Expr::from_i64(2)]),
        Expr::Mul(vec![
            Expr::from_i64(2),
            inverse.clone(),
            sx.clone(),
            Expr::from_i64(1),
        ]),
        Expr::from_i64(0),
    ] {
        assert!(verify_exponential_factorization(&source, &changed, &g, &mut Unbounded).is_err());
    }
    let other = Symbol::with_identity(
        "exponential_source_x",
        SymbolIdentity::from_assumptions_digest([9; 32]),
    );
    let changed_g = Expr::Mul(vec![Expr::from_i64(-1), power(Expr::Sym(other), 2)]);
    assert!(
        verify_exponential_factorization(&source, &amplitude, &changed_g, &mut Unbounded).is_err()
    );
    let held_zero = Expr::Mul(vec![Expr::from_i64(0), inverse.clone(), exp(g.clone())]);
    assert!(
        verify_exponential_factorization(&held_zero, &Expr::from_i64(0), &g, &mut Unbounded)
            .is_err()
    );
    let held_g = Expr::Add(vec![g.clone(), Expr::Mul(vec![Expr::from_i64(0), inverse])]);
    assert!(
        verify_exponential_factorization(&exp(held_g), &Expr::from_i64(1), &g, &mut Unbounded)
            .is_err()
    );
    for malformed in [
        sx,
        Expr::Mul(vec![exp(g.clone()), exp(g.clone())]),
        Expr::Function("exp".into(), vec![]),
        Expr::Function("exp".into(), vec![g.clone(), g.clone()]),
    ] {
        assert!(
            verify_exponential_factorization(&malformed, &Expr::from_i64(1), &g, &mut Unbounded)
                .is_err()
        );
    }
    let oversized = Expr::Mul(vec![Expr::from_i64(1); 4097]);
    assert!(matches!(
        verify_exponential_factorization(&oversized, &amplitude, &g, &mut Unbounded),
        Err(ExponentialTailError::ResourceLimit(_))
    ));
}

#[derive(Default)]
struct CountingMeter {
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for CountingMeter {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }
    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.checkpoints += 1;
        if self.cancel_at == Some(self.checkpoints) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

fn has_meter_error(error: &(dyn Error + 'static)) -> bool {
    if error.is::<MeterError>() {
        return true;
    }
    if matches!(
        error.downcast_ref::<RationalArithmeticError>(),
        Some(RationalArithmeticError::Meter(_))
    ) {
        return true;
    }
    error.source().is_some_and(has_meter_error)
}

fn simple_tail(
    meter: &mut impl BudgetMeter,
) -> Result<ExponentialTailVerification, ExponentialTailError> {
    verify_exponential_tail(
        &[q(1, 1)],
        &[q(1, 1)],
        &coefficients(&[0, -1]),
        &q(1, 1),
        Right,
        1,
        meter,
    )
}

#[test]
fn cancellation_and_resource_exhaustion_never_publish_a_tail_or_factorization() {
    let mut total = CountingMeter::default();
    simple_tail(&mut total).unwrap();
    for boundary in 1..=total.checkpoints {
        let mut cancelled = CountingMeter {
            cancel_at: Some(boundary),
            ..CountingMeter::default()
        };
        let error = simple_tail(&mut cancelled).unwrap_err();
        assert!(has_meter_error(&error), "boundary {boundary}: {error:?}");
    }
    let g = Expr::Mul(vec![Expr::from_i64(-1), Expr::symbol("metered_exp_x")]);
    let source = exp(g.clone());
    let mut total = CountingMeter::default();
    verify_exponential_factorization(&source, &Expr::from_i64(1), &g, &mut total).unwrap();
    for boundary in 1..=total.checkpoints {
        let mut cancelled = CountingMeter {
            cancel_at: Some(boundary),
            ..CountingMeter::default()
        };
        let error =
            verify_exponential_factorization(&source, &Expr::from_i64(1), &g, &mut cancelled)
                .unwrap_err();
        assert!(
            has_meter_error(&error),
            "factor boundary {boundary}: {error:?}"
        );
    }
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let mut limits = BudgetLimits::uniform(512 * 1024 * 1024, 0);
        limits.dimensions[dimension.index()] = 0;
        let error = simple_tail(&mut Budget::new(limits)).unwrap_err();
        assert!(has_meter_error(&error), "{dimension:?}: {error:?}");
    }
}
