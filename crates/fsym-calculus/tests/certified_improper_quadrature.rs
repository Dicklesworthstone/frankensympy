use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::improper_quadrature::{
    ImproperIntegralEndpoint::{Finite, NegativeInfinity, PositiveInfinity},
    ImproperQuadratureError, ImproperQuadratureWitness, RationalImproperQuadratureWitness,
    certified_improper_integral, metered_certified_improper_integral,
    propose_improper_integral_enclosure, verify_improper_integral_enclosure,
};
use fsym_calculus::quadrature::QuadratureOptions;
use fsym_core::{BigInt, BigRational, Expr, RealBall, Symbol, SymbolIdentity};
use fsym_proof_kernel::rational_compactification::RationalCompactificationError;
use std::error::Error;
use std::sync::Arc;

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn power(source: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(source), Arc::new(Expr::from_i64(exponent)))
}

fn options() -> QuadratureOptions {
    QuadratureOptions {
        precision_digits: 16,
        max_intervals: 512,
    }
}

fn rational_witness(witness: &ImproperQuadratureWitness) -> &RationalImproperQuadratureWitness {
    let ImproperQuadratureWitness::Rational(witness) = witness else {
        panic!("rational source must retain the rational proof family");
    };
    witness
}

fn rational_witness_mut(
    witness: &mut ImproperQuadratureWitness,
) -> &mut RationalImproperQuadratureWitness {
    let ImproperQuadratureWitness::Rational(witness) = witness else {
        panic!("rational source must retain the rational proof family");
    };
    witness
}

#[test]
fn exact_power_tails_cover_both_infinities_finite_anchors_and_orientation() {
    let x = Symbol::new("tail_x");
    let tolerance = q(1, 10_000);
    for (exponent, lower, upper, expected) in [
        (-2, Finite(q(1, 1)), PositiveInfinity, q(1, 1)),
        (-3, Finite(q(1, 1)), PositiveInfinity, q(1, 2)),
        (-4, Finite(q(1, 1)), PositiveInfinity, q(1, 3)),
        (-2, Finite(q(2, 1)), PositiveInfinity, q(1, 2)),
        (-2, NegativeInfinity, Finite(q(-1, 1)), q(1, 1)),
        (-3, NegativeInfinity, Finite(q(-1, 1)), q(-1, 2)),
        (-2, NegativeInfinity, Finite(q(-2, 1)), q(1, 2)),
    ] {
        let source = power(Expr::Sym(x.clone()), exponent);
        let accepted =
            certified_improper_integral(&source, &x, &lower, &upper, &tolerance, options())
                .unwrap();
        assert!(accepted.enclosure().contains(&expected));
        assert!(accepted.enclosure().width() <= tolerance);
        assert_eq!(accepted.integrand(), &source);
        assert_eq!(accepted.variable(), &x);
        assert_eq!(accepted.lower(), &lower);
        assert_eq!(accepted.upper(), &upper);
        assert_eq!(accepted.absolute_tolerance(), &tolerance);
        assert_eq!(accepted.piece_count(), 1);
        assert_eq!(accepted.precision_digits(), 16);
        let reversed =
            certified_improper_integral(&source, &x, &upper, &lower, &tolerance, options())
                .unwrap();
        assert_eq!(reversed.enclosure(), &accepted.enclosure().neg());
        assert_eq!(reversed.witness(), accepted.witness());
    }
}

#[test]
fn higher_degree_non_elementary_tails_and_whole_line_enclose_independent_pi_values() {
    let x = Symbol::new("higher_degree_tail_x");
    let pi = RealBall::pi(24).unwrap();
    let tolerance = q(1, 1000);
    // The degree-six denominator does not need factoring or an elementary
    // primitive. Reciprocal compactification retains (1-t)^6 + t^6.
    for degree in [2, 6] {
        let source = power(
            Expr::Add(vec![Expr::from_i64(1), power(Expr::Sym(x.clone()), degree)]),
            -1,
        );
        let divisor = if degree == 2 { q(2, 1) } else { q(3, 1) };
        let half = certified_improper_integral(
            &source,
            &x,
            &Finite(q(0, 1)),
            &PositiveInfinity,
            &tolerance,
            options(),
        )
        .unwrap_or_else(|error| panic!("degree {degree} half line: {error:?}"));
        assert!(half.enclosure().contains(&(&pi.lower() / &divisor)));
        assert!(half.enclosure().contains(&(&pi.upper() / &divisor)));
        let full = certified_improper_integral(
            &source,
            &x,
            &NegativeInfinity,
            &PositiveInfinity,
            &tolerance,
            options(),
        )
        .unwrap_or_else(|error| panic!("degree {degree} whole line: {error:?}"));
        assert!(
            full.enclosure()
                .contains(&(&pi.lower() * q(2, 1) / &divisor))
        );
        assert!(
            full.enclosure()
                .contains(&(&pi.upper() * q(2, 1) / &divisor))
        );
        assert!(full.enclosure().width() <= tolerance);
        assert_eq!(full.piece_count(), 2);
        assert_eq!(
            full.interval_count(),
            rational_witness(full.witness())
                .pieces
                .iter()
                .map(|piece| piece.quadrature.partition.len() - 1)
                .sum::<usize>()
        );
        let reverse = certified_improper_integral(
            &source,
            &x,
            &PositiveInfinity,
            &NegativeInfinity,
            &tolerance,
            options(),
        )
        .unwrap();
        assert_eq!(reverse.enclosure(), &full.enclosure().neg());
    }
}

#[test]
fn every_original_held_pole_survives_cancellation_zero_products_and_outer_powers() {
    let x = Symbol::new("original_pole_x");
    let sx = Expr::Sym(x.clone());
    let pole = Expr::Add(vec![sx.clone(), Expr::from_i64(-2)]);
    let regular = power(sx.clone(), -2);
    let held_hole = Expr::Mul(vec![pole.clone(), power(pole.clone(), -1)]);
    for source in [
        Expr::Mul(vec![regular.clone(), held_hole]),
        Expr::Mul(vec![Expr::from_i64(0), power(pole.clone(), -1)]),
        Expr::Mul(vec![regular, power(power(pole, -1), 0)]),
        power(Expr::Add(vec![sx.clone(), Expr::from_i64(-1)]), -2),
    ] {
        assert!(
            certified_improper_integral(
                &source,
                &x,
                &Finite(q(1, 1)),
                &PositiveInfinity,
                &q(1, 100),
                options()
            )
            .is_err()
        );
    }
    // An ordinary improper integral cannot silently become a principal value
    // at an interior pole, even when its far tails converge separately.
    assert!(
        certified_improper_integral(
            &power(sx, -2),
            &x,
            &NegativeInfinity,
            &PositiveInfinity,
            &q(1, 100),
            options()
        )
        .is_err()
    );
    let zero = Expr::Mul(vec![
        Expr::from_i64(0),
        power(
            Expr::Add(vec![Expr::from_i64(1), power(Expr::Sym(x.clone()), 2)]),
            -1,
        ),
    ]);
    let accepted = certified_improper_integral(
        &zero,
        &x,
        &NegativeInfinity,
        &PositiveInfinity,
        &q(1, 1000),
        options(),
    )
    .unwrap();
    assert_eq!(accepted.enclosure(), &RealBall::from_i64(0));
}

#[test]
fn slow_decay_invalid_endpoints_and_unsupported_sources_refuse() {
    let x = Symbol::new("refused_tail_x");
    for source in [Expr::from_i64(1), power(Expr::Sym(x.clone()), -1)] {
        assert!(matches!(
            certified_improper_integral(
                &source,
                &x,
                &Finite(q(1, 1)),
                &PositiveInfinity,
                &q(1, 100),
                options()
            ),
            Err(ImproperQuadratureError::Compactification(
                RationalCompactificationError::InsufficientDecay
            ))
        ));
    }
    let source = power(Expr::Sym(x.clone()), -2);
    for (lower, upper) in [
        (Finite(q(1, 1)), Finite(q(2, 1))),
        (NegativeInfinity, NegativeInfinity),
        (PositiveInfinity, PositiveInfinity),
    ] {
        assert!(matches!(
            certified_improper_integral(&source, &x, &lower, &upper, &q(1, 100), options()),
            Err(ImproperQuadratureError::InvalidRequest(_))
        ));
    }
    let nonrational = Expr::Function("sin".into(), vec![Expr::Sym(x.clone())]);
    assert!(
        certified_improper_integral(
            &nonrational,
            &x,
            &Finite(q(1, 1)),
            &PositiveInfinity,
            &q(1, 100),
            options()
        )
        .is_err()
    );
    let huge = BigRational::from_integer(BigInt::from(1) << 4096u32);
    assert!(matches!(
        certified_improper_integral(
            &source,
            &x,
            &Finite(huge),
            &PositiveInfinity,
            &q(1, 100),
            options()
        ),
        Err(ImproperQuadratureError::ResourceLimit(_))
    ));
    assert!(
        certified_improper_integral(
            &power(Expr::Sym(x.clone()), -33),
            &x,
            &Finite(q(1, 1)),
            &PositiveInfinity,
            &q(1, 100),
            options()
        )
        .is_err()
    );
}

#[test]
fn witness_mutations_cannot_change_source_domain_transform_or_tail_coverage() {
    let x = Symbol::new("checked_tail_x");
    let source = power(Expr::Sym(x.clone()), -2);
    let lower = Finite(q(1, 1));
    let tolerance = q(1, 1000);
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
    assert!(check(&witness).is_ok());
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed)
        .rational_source
        .guards
        .clear();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed)
        .rational_source
        .fraction
        .numerator = rational_witness(&witness)
        .rational_source
        .fraction
        .denominator
        .clone();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed).pieces.clear();
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    let extra = rational_witness(&changed).pieces[0].clone();
    rational_witness_mut(&mut changed).pieces.push(extra);
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed).pieces[0].compactified_source = Expr::from_i64(0);
    assert!(check(&changed).is_err());
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed).pieces[0].compactified_source = Expr::Mul(vec![
        power(Expr::Sym(x.clone()), 1),
        rational_witness(&witness).pieces[0]
            .compactified_source
            .clone(),
    ]);
    assert!(check(&changed).is_err());
    for partition in [
        vec![q(0, 1)],
        vec![q(0, 1), q(1, 2)],
        vec![q(0, 1), q(1, 1), q(1, 1)],
        vec![q(1, 1), q(0, 1)],
    ] {
        let mut changed = witness.clone();
        rational_witness_mut(&mut changed).pieces[0]
            .quadrature
            .partition = partition;
        assert!(check(&changed).is_err());
    }
    let mut changed = witness.clone();
    rational_witness_mut(&mut changed).pieces[0]
        .quadrature
        .precision_digits = u32::MAX;
    assert!(check(&changed).is_err());
    assert!(
        verify_improper_integral_enclosure(
            &source,
            &x,
            &Finite(q(2, 1)),
            &PositiveInfinity,
            &tolerance,
            &witness,
            &mut Unbounded
        )
        .is_err()
    );
    assert!(
        verify_improper_integral_enclosure(
            &source,
            &x,
            &NegativeInfinity,
            &Finite(q(-1, 1)),
            &tolerance,
            &witness,
            &mut Unbounded
        )
        .is_err()
    );
    let other = Symbol::with_identity(
        "checked_tail_x",
        SymbolIdentity::from_assumptions_digest([7; 32]),
    );
    assert!(
        verify_improper_integral_enclosure(
            &power(Expr::Sym(other.clone()), -2),
            &other,
            &lower,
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

fn has_meter_error(error: &(dyn Error + 'static), expected: MeterError) -> bool {
    if error.downcast_ref::<MeterError>() == Some(&expected) {
        return true;
    }
    if let Some(fsym_core::arith::RationalArithmeticError::Meter(value)) =
        error.downcast_ref::<fsym_core::arith::RationalArithmeticError>()
    {
        if *value == expected {
            return true;
        }
    }
    if let Some(error) = error.downcast_ref::<fsym_core::RootBoxError>() {
        if matches!(error, fsym_core::RootBoxError::Meter(value) if *value == expected) {
            return true;
        }
    }
    error
        .source()
        .is_some_and(|source| has_meter_error(source, expected))
}

#[test]
fn separate_cumulative_budgets_and_cancellation_survive_every_publication_boundary() {
    let x = Symbol::new("metered_tail_x");
    let source = power(Expr::Sym(x.clone()), -2);
    let lower = Finite(q(1, 1));
    let tolerance = q(1, 100);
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
    for (is_generator, total) in [(true, generator.checkpoints), (false, verifier.checkpoints)] {
        for boundary in [1, 2, 8, total / 2, total - 1, total] {
            let mut cancelled = CountingMeter {
                cancel_at: Some(boundary),
                ..CountingMeter::default()
            };
            let error = if is_generator {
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
            assert!(has_meter_error(&error, MeterError::Cancelled), "{error:?}");
        }
    }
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
        for generator_exhausted in [true, false] {
            let mut limits = BudgetLimits::uniform(512 * 1024 * 1024, 0);
            limits.dimensions[dimension.index()] = 0;
            let mut exhausted = Budget::new(limits);
            let result = if generator_exhausted {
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
            } else {
                metered_certified_improper_integral(
                    &source,
                    &x,
                    &lower,
                    &PositiveInfinity,
                    &tolerance,
                    options(),
                    &mut Unbounded,
                    &mut exhausted,
                )
            };
            assert!(result.is_err());
        }
    }
    // Convenience composition rechecks generator cancellation after the
    // independently accepted receipt exists, before publishing it.
    let mut cancelled = CountingMeter {
        cancel_at: Some(generator_checkpoints(&source, &x, &lower, &tolerance) + 1),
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
    assert!(has_meter_error(&error, MeterError::Cancelled));
}

fn generator_checkpoints(
    source: &Expr,
    variable: &Symbol,
    lower: &fsym_calculus::improper_quadrature::ImproperIntegralEndpoint,
    tolerance: &BigRational,
) -> usize {
    let mut meter = CountingMeter::default();
    propose_improper_integral_enclosure(
        source,
        variable,
        lower,
        &PositiveInfinity,
        tolerance,
        options(),
        &mut meter,
    )
    .unwrap();
    meter.checkpoints
}
