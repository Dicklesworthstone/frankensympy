use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::improper_quadrature::{
    ExponentialQuadratureWitness, ImproperIntegralEndpoint,
    ImproperIntegralEndpoint::{Finite, NegativeInfinity, PositiveInfinity},
    ImproperQuadratureError, ImproperQuadratureWitness, certified_improper_integral,
    metered_certified_improper_integral, propose_improper_integral_enclosure,
    verify_improper_integral_enclosure,
};
use fsym_calculus::quadrature::QuadratureOptions;
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{BigRational, Expr, RealBall, Symbol, SymbolIdentity};
use fsym_proof_kernel::exponential_tail::ExponentialTailError;
use std::error::Error;
use std::sync::Arc;

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn power(source: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(source), Arc::new(Expr::from_i64(exponent)))
}

fn exp(exponent: Expr) -> Expr {
    Expr::Function("exp".into(), vec![exponent])
}

fn neg(source: Expr) -> Expr {
    Expr::Mul(vec![Expr::from_i64(-1), source])
}

fn options() -> QuadratureOptions {
    QuadratureOptions {
        precision_digits: 16,
        max_intervals: 512,
    }
}

fn exponential(witness: &ImproperQuadratureWitness) -> &ExponentialQuadratureWitness {
    let ImproperQuadratureWitness::Exponential(witness) = witness else {
        panic!("exponential sources must retain the exponential proof family");
    };
    witness
}

fn exponential_mut(witness: &mut ImproperQuadratureWitness) -> &mut ExponentialQuadratureWitness {
    let ImproperQuadratureWitness::Exponential(witness) = witness else {
        panic!("exponential sources must retain the exponential proof family");
    };
    witness
}

#[test]
fn factorial_moments_finite_anchors_and_reversal_retain_the_original_claim() {
    let x = Symbol::with_identity("moment_x", SymbolIdentity::from_assumptions_digest([4; 32]));
    let sx = Expr::Sym(x.clone());
    let tolerance = q(1, 1000);
    let mut failures = Vec::new();
    for (source, lower, upper, expected) in [
        (
            exp(neg(sx.clone())),
            Finite(q(0, 1)),
            PositiveInfinity,
            q(1, 1),
        ),
        (
            Expr::Mul(vec![power(sx.clone(), 2), exp(neg(sx.clone()))]),
            Finite(q(0, 1)),
            PositiveInfinity,
            q(2, 1),
        ),
        (
            Expr::Mul(vec![
                sx.clone(),
                exp(Expr::Mul(vec![Expr::from_i64(-2), sx.clone()])),
            ]),
            Finite(q(0, 1)),
            PositiveInfinity,
            q(1, 4),
        ),
        (
            Expr::Mul(vec![
                power(sx.clone(), 4),
                exp(Expr::Mul(vec![Expr::from_i64(-2), sx.clone()])),
            ]),
            Finite(q(0, 1)),
            PositiveInfinity,
            q(3, 4),
        ),
        (
            Expr::Mul(vec![
                Expr::from_i64(-2),
                exp(Expr::Mul(vec![Expr::from_i64(-2), sx.clone()])),
            ]),
            Finite(q(0, 1)),
            PositiveInfinity,
            q(-1, 1),
        ),
        (exp(sx.clone()), NegativeInfinity, Finite(q(0, 1)), q(1, 1)),
        (
            Expr::Mul(vec![power(sx.clone(), 2), exp(sx.clone())]),
            NegativeInfinity,
            Finite(q(0, 1)),
            q(2, 1),
        ),
        (
            exp(Expr::Add(vec![Expr::from_i64(3), neg(sx.clone())])),
            Finite(q(3, 1)),
            PositiveInfinity,
            q(1, 1),
        ),
    ] {
        let accepted =
            match certified_improper_integral(&source, &x, &lower, &upper, &tolerance, options()) {
                Ok(accepted) => accepted,
                Err(error) => {
                    failures.push(format!("{source:?}: {error:?}"));
                    continue;
                }
            };
        assert!(accepted.enclosure().contains(&expected));
        assert!(accepted.enclosure().width() <= tolerance);
        assert_eq!(accepted.integrand(), &source);
        assert_eq!(accepted.variable(), &x);
        assert_eq!(accepted.lower(), &lower);
        assert_eq!(accepted.upper(), &upper);
        assert_eq!(accepted.absolute_tolerance(), &tolerance);
        assert_eq!(accepted.piece_count(), 1);
        assert_eq!(accepted.precision_digits(), 16);
        assert_eq!(
            accepted.interval_count(),
            exponential(accepted.witness())
                .pieces
                .iter()
                .map(|piece| piece.quadrature.partition.len() - 1)
                .sum::<usize>()
        );
        let reversed = verify_improper_integral_enclosure(
            &source,
            &x,
            &upper,
            &lower,
            &tolerance,
            accepted.witness(),
            &mut Unbounded,
        )
        .unwrap();
        assert_eq!(reversed.enclosure(), &accepted.enclosure().neg());
        assert_eq!(reversed.witness(), accepted.witness());
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn gaussian_and_rational_weights_have_independent_analytic_reference_values() {
    let x = Symbol::new("gaussian_x");
    let sx = Expr::Sym(x.clone());
    let tolerance = q(1, 1000);
    let sqrt_pi = RealBall::pi(24).unwrap().sqrt(96).unwrap();
    let gaussian = exp(neg(power(sx.clone(), 2)));
    let full = certified_improper_integral(
        &gaussian,
        &x,
        &NegativeInfinity,
        &PositiveInfinity,
        &tolerance,
        options(),
    )
    .unwrap();
    assert!(full.enclosure().contains(&sqrt_pi.lower()));
    assert!(full.enclosure().contains(&sqrt_pi.upper()));
    assert!(full.enclosure().width() <= tolerance);
    assert_eq!(full.piece_count(), 2);
    assert!(exponential(full.witness()).pieces[0].cutoff < q(0, 1));
    assert!(exponential(full.witness()).pieces[1].cutoff > q(0, 1));
    let weighted = Expr::Mul(vec![power(sx.clone(), 2), gaussian]);
    let half = certified_improper_integral(
        &weighted,
        &x,
        &Finite(q(0, 1)),
        &PositiveInfinity,
        &tolerance,
        options(),
    )
    .unwrap();
    assert!(half.enclosure().contains(&(&sqrt_pi.lower() / q(4, 1))));
    assert!(half.enclosure().contains(&(&sqrt_pi.upper() / q(4, 1))));

    // These are negative derivatives of exp(-x)/(x+1), exp(-x*x)/(1+x*x),
    // and exp(-x^4). Their endpoint differences are independently one.
    for source in [
        Expr::Mul(vec![
            Expr::Add(vec![sx.clone(), Expr::from_i64(2)]),
            power(Expr::Add(vec![sx.clone(), Expr::from_i64(1)]), -2),
            exp(neg(sx.clone())),
        ]),
        Expr::Mul(vec![
            Expr::from_i64(2),
            sx.clone(),
            Expr::Add(vec![power(sx.clone(), 2), Expr::from_i64(2)]),
            power(Expr::Add(vec![Expr::from_i64(1), power(sx.clone(), 2)]), -2),
            exp(neg(power(sx.clone(), 2))),
        ]),
        Expr::Mul(vec![
            Expr::from_i64(4),
            power(sx.clone(), 3),
            exp(neg(power(sx, 4))),
        ]),
    ] {
        let accepted = certified_improper_integral(
            &source,
            &x,
            &Finite(q(0, 1)),
            &PositiveInfinity,
            &tolerance,
            options(),
        )
        .unwrap_or_else(|error| panic!("{source:?}: {error:?}"));
        assert!(accepted.enclosure().contains(&q(1, 1)));
        assert!(accepted.enclosure().width() <= tolerance);
    }
}

#[test]
fn whole_original_domain_includes_far_poles_cancelled_factors_and_exponent_guards() {
    let x = Symbol::new("held_exp_x");
    let sx = Expr::Sym(x.clone());
    let pole = Expr::Add(vec![sx.clone(), Expr::from_i64(-1000)]);
    let decay = exp(neg(sx.clone()));
    let hidden_guard = power(power(pole.clone(), -1), 0);
    for source in [
        Expr::Mul(vec![power(pole.clone(), -1), decay.clone()]),
        Expr::Mul(vec![
            Expr::from_i64(0),
            power(pole.clone(), -1),
            decay.clone(),
        ]),
        Expr::Mul(vec![pole.clone(), power(pole.clone(), -1), decay.clone()]),
        Expr::Mul(vec![power(power(pole, -1), -1), decay.clone()]),
        Expr::Mul(vec![hidden_guard.clone(), decay]),
        // The exponent reduces to the polynomial -x with denominator one,
        // but its original inverse still has a pole beyond any finite prefix.
        exp(Expr::Add(vec![
            neg(sx.clone()),
            Expr::Mul(vec![Expr::from_i64(0), hidden_guard]),
        ])),
        Expr::Mul(vec![power(sx, -1), exp(neg(Expr::Sym(x.clone())))]),
    ] {
        assert!(
            certified_improper_integral(
                &source,
                &x,
                &Finite(q(0, 1)),
                &PositiveInfinity,
                &q(1, 1000),
                options()
            )
            .is_err(),
            "held domain accepted: {source:?}"
        );
    }
}

#[test]
fn unsupported_growth_and_nonpolynomial_exponents_never_become_tail_proofs() {
    let x = Symbol::new("unsupported_exp_x");
    let sx = Expr::Sym(x.clone());
    for (source, lower, upper) in [
        (exp(power(sx.clone(), 2)), Finite(q(0, 1)), PositiveInfinity),
        (exp(neg(sx.clone())), NegativeInfinity, Finite(q(0, 1))),
        (
            exp(neg(power(sx.clone(), 3))),
            NegativeInfinity,
            PositiveInfinity,
        ),
        (
            exp(neg(power(sx.clone(), -1))),
            Finite(q(1, 1)),
            PositiveInfinity,
        ),
        (
            exp(neg(power(sx.clone(), 9))),
            Finite(q(0, 1)),
            PositiveInfinity,
        ),
        (
            Expr::Mul(vec![exp(neg(sx.clone())), exp(neg(sx))]),
            Finite(q(0, 1)),
            PositiveInfinity,
        ),
    ] {
        assert!(
            certified_improper_integral(&source, &x, &lower, &upper, &q(1, 1000), options())
                .is_err()
        );
    }
    assert!(matches!(
        ImproperQuadratureError::from(ExponentialTailError::ResourceLimit("test bound")),
        ImproperQuadratureError::ResourceLimit("test bound")
    ));
    assert!(matches!(
        ImproperQuadratureError::from(ExponentialTailError::UnsupportedDecay),
        ImproperQuadratureError::Exponential(ExponentialTailError::UnsupportedDecay)
    ));
}

#[test]
fn mutations_cannot_forge_factorization_cutoffs_guard_coverage_or_finite_prefixes() {
    let x = Symbol::new("witness_exp_x");
    let source = exp(neg(Expr::Sym(x.clone())));
    let lower = Finite(q(0, 1));
    let tolerance = q(1, 100);
    let witness = propose_improper_integral_enclosure(
        &source,
        &x,
        &lower,
        &PositiveInfinity,
        &tolerance,
        options(),
        &mut Unbounded,
    )
    .unwrap();
    let check = |candidate: &_| {
        verify_improper_integral_enclosure(
            &source,
            &x,
            &lower,
            &PositiveInfinity,
            &tolerance,
            candidate,
            &mut Unbounded,
        )
    };
    check(&witness).unwrap();
    let mut changed = witness.clone();
    exponential_mut(&mut changed).amplitude = Expr::from_i64(2);
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    exponential_mut(&mut changed).exponent = Expr::from_i64(-1);
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    exponential_mut(&mut changed)
        .amplitude_source
        .fraction
        .numerator = exponential(&witness)
        .exponent_source
        .fraction
        .numerator
        .clone();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    exponential_mut(&mut changed)
        .exponent_source
        .fraction
        .numerator = exponential(&witness)
        .amplitude_source
        .fraction
        .numerator
        .clone();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    exponential_mut(&mut changed).pieces.clear();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    let extra = exponential(&changed).pieces[0].clone();
    exponential_mut(&mut changed).pieces.push(extra);
    assert!(check(&changed).is_err());
    for cutoff in [q(-1, 1), q(0, 1), q(1, 1)] {
        let mut changed = witness.clone();
        exponential_mut(&mut changed).pieces[0].cutoff = cutoff;
        assert!(check(&changed).is_err());
    }
    let mut changed = witness.clone();
    exponential_mut(&mut changed).pieces[0].exponential_order = 4097;
    assert!(matches!(
        check(&changed),
        Err(ImproperQuadratureError::ResourceLimit(_))
    ));
    let mut changed = witness.clone();
    exponential_mut(&mut changed).pieces[0].exponential_order = 0;
    assert!(check(&changed).is_err());
    let endpoint = exponential(&witness).pieces[0].cutoff.clone();
    for partition in [
        vec![q(0, 1)],
        vec![q(0, 1), &endpoint / q(2, 1)],
        vec![q(0, 1), endpoint.clone(), endpoint.clone()],
        vec![endpoint, q(0, 1)],
    ] {
        let mut changed = witness.clone();
        exponential_mut(&mut changed).pieces[0].quadrature.partition = partition;
        assert!(check(&changed).is_err());
    }
    let mut changed = witness.clone();
    exponential_mut(&mut changed).pieces[0]
        .quadrature
        .precision_digits = u32::MAX;
    assert!(check(&changed).is_err());
    for (expected_source, variable, expected_lower, expected_upper) in [
        (
            exp(Expr::Mul(vec![Expr::from_i64(-2), Expr::Sym(x.clone())])),
            x.clone(),
            lower.clone(),
            PositiveInfinity,
        ),
        (source.clone(), x.clone(), Finite(q(1, 1)), PositiveInfinity),
        (source.clone(), x.clone(), NegativeInfinity, Finite(q(0, 1))),
    ] {
        assert!(
            verify_improper_integral_enclosure(
                &expected_source,
                &variable,
                &expected_lower,
                &expected_upper,
                &tolerance,
                &witness,
                &mut Unbounded
            )
            .is_err()
        );
    }
    let other = Symbol::with_identity(
        "witness_exp_x",
        SymbolIdentity::from_assumptions_digest([9; 32]),
    );
    assert!(
        verify_improper_integral_enclosure(
            &exp(neg(Expr::Sym(other.clone()))),
            &other,
            &lower,
            &PositiveInfinity,
            &tolerance,
            &witness,
            &mut Unbounded
        )
        .is_err()
    );

    // A held guard outside this interval is allowed, but its witness coverage
    // is still mandatory even though the rational amplitude is exactly one.
    let safe_inverse = power(Expr::Add(vec![Expr::Sym(x.clone()), Expr::from_i64(1)]), -1);
    let guarded = Expr::Mul(vec![power(safe_inverse, 0), source.clone()]);
    let mut changed = propose_improper_integral_enclosure(
        &guarded,
        &x,
        &lower,
        &PositiveInfinity,
        &q(1, 10),
        options(),
        &mut Unbounded,
    )
    .unwrap();
    assert!(!exponential(&changed).amplitude_source.guards.is_empty());
    exponential_mut(&mut changed)
        .amplitude_source
        .guards
        .clear();
    assert!(
        verify_improper_integral_enclosure(
            &guarded,
            &x,
            &lower,
            &PositiveInfinity,
            &q(1, 10),
            &changed,
            &mut Unbounded
        )
        .is_err()
    );

    // Distinct proof-family proposals cannot be replayed against one another.
    let rational_source = power(Expr::Sym(x.clone()), -2);
    let rational = propose_improper_integral_enclosure(
        &rational_source,
        &x,
        &Finite(q(1, 1)),
        &PositiveInfinity,
        &tolerance,
        options(),
        &mut Unbounded,
    )
    .unwrap();
    assert!(check(&rational).is_err());
    assert!(
        verify_improper_integral_enclosure(
            &rational_source,
            &x,
            &Finite(q(1, 1)),
            &PositiveInfinity,
            &tolerance,
            &witness,
            &mut Unbounded
        )
        .is_err()
    );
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
    if matches!(
        error.downcast_ref::<fsym_core::RootBoxError>(),
        Some(fsym_core::RootBoxError::Meter(_))
    ) {
        return true;
    }
    error.source().is_some_and(has_meter_error)
}

#[test]
fn cumulative_phase_budgets_and_late_cancellation_prevent_receipt_publication() {
    let x = Symbol::new("metered_exp_x");
    let source = exp(neg(Expr::Sym(x.clone())));
    let lower: ImproperIntegralEndpoint = Finite(q(0, 1));
    let tolerance = q(1, 10);
    let mut generator = CountingMeter::default();
    let witness = propose_improper_integral_enclosure(
        &source,
        &x,
        &lower,
        &PositiveInfinity,
        &tolerance,
        options(),
        &mut generator,
    )
    .unwrap();
    let mut verifier = CountingMeter::default();
    verify_improper_integral_enclosure(
        &source,
        &x,
        &lower,
        &PositiveInfinity,
        &tolerance,
        &witness,
        &mut verifier,
    )
    .unwrap();
    for (generating, total) in [(true, generator.checkpoints), (false, verifier.checkpoints)] {
        for boundary in [1, 2, 8, total / 2, total - 1, total] {
            let mut cancelled = CountingMeter {
                cancel_at: Some(boundary),
                ..CountingMeter::default()
            };
            let error = if generating {
                propose_improper_integral_enclosure(
                    &source,
                    &x,
                    &lower,
                    &PositiveInfinity,
                    &tolerance,
                    options(),
                    &mut cancelled,
                )
                .unwrap_err()
            } else {
                verify_improper_integral_enclosure(
                    &source,
                    &x,
                    &lower,
                    &PositiveInfinity,
                    &tolerance,
                    &witness,
                    &mut cancelled,
                )
                .unwrap_err()
            };
            assert!(has_meter_error(&error), "boundary {boundary}: {error:?}");
        }
    }
    let mut cancelled = CountingMeter {
        cancel_at: Some(generator.checkpoints + 1),
        ..CountingMeter::default()
    };
    let error = metered_certified_improper_integral(
        &source,
        &x,
        &lower,
        &PositiveInfinity,
        &tolerance,
        options(),
        &mut cancelled,
        &mut Unbounded,
    )
    .unwrap_err();
    assert!(has_meter_error(&error));

    let mut generator = Budget::new(BudgetLimits::uniform(512 * 1024 * 1024, 0));
    let mut verifier = Budget::new(BudgetLimits::uniform(512 * 1024 * 1024, 0));
    metered_certified_improper_integral(
        &source,
        &x,
        &lower,
        &PositiveInfinity,
        &tolerance,
        options(),
        &mut generator,
        &mut verifier,
    )
    .unwrap();
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        assert!(generator.remaining(dimension) < 512 * 1024 * 1024);
        assert!(verifier.remaining(dimension) < 512 * 1024 * 1024);
        for generating in [true, false] {
            let mut limits = BudgetLimits::uniform(512 * 1024 * 1024, 0);
            limits.dimensions[dimension.index()] = 0;
            let mut exhausted = Budget::new(limits);
            let error = if generating {
                metered_certified_improper_integral(
                    &source,
                    &x,
                    &lower,
                    &PositiveInfinity,
                    &tolerance,
                    options(),
                    &mut exhausted,
                    &mut Unbounded,
                )
                .unwrap_err()
            } else {
                verify_improper_integral_enclosure(
                    &source,
                    &x,
                    &lower,
                    &PositiveInfinity,
                    &tolerance,
                    &witness,
                    &mut exhausted,
                )
                .unwrap_err()
            };
            assert!(has_meter_error(&error), "{dimension:?}: {error:?}");
        }
    }
}
