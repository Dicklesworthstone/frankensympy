//! Independent interpolation fixtures, uniqueness mutants and resource checks.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BigInt, BigRational};
use fsym_polys::interpolation::{
    InterpolationCertificate as Certificate, InterpolationError,
    generate_interpolation_certificate as generate, interpolate, metered_interpolate,
    verify_interpolation_certificate as verify,
};

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn certificate(coefficients: &[BigRational]) -> Certificate {
    Certificate {
        coefficients: coefficients.to_vec(),
    }
}

// Fixtures use an independent monomial sum, not either production recurrence.
fn evaluate_fixture(coefficients: &[BigRational], x: &BigRational) -> BigRational {
    let mut value = q(0, 1);
    let mut power = q(1, 1);
    for coefficient in coefficients {
        value += coefficient * &power;
        power *= x;
    }
    value
}

fn points_for(
    coefficients: &[BigRational],
    abscissas: &[BigRational],
) -> Vec<(BigRational, BigRational)> {
    abscissas
        .iter()
        .map(|x| (x.clone(), evaluate_fixture(coefficients, x)))
        .collect()
}

#[test]
fn unsorted_rational_points_recover_hand_computed_coefficients() {
    // P(x) = x^2/2 + 2*x - 1/3.
    let points = vec![
        (q(3, 2), q(91, 24)),
        (q(-2, 1), q(-7, 3)),
        (q(0, 1), q(-1, 3)),
    ];
    let expected = vec![q(-1, 3), q(2, 1), q(1, 2)];
    let accepted = interpolate(&points).unwrap();
    assert_eq!(accepted.coefficients(), expected);
    assert_eq!(accepted.points(), points);
    assert!(accepted.has_unique_interpolant());
    assert_eq!(
        verify(&points, certificate(&expected), &mut Unbounded).unwrap(),
        accepted
    );
    assert_eq!(accepted.into_coefficients(), expected);
}

#[test]
fn empty_input_is_conventional_zero_without_a_uniqueness_claim() {
    let accepted = interpolate(&[]).unwrap();
    assert_eq!(accepted.coefficients(), [q(0, 1)]);
    assert!(accepted.points().is_empty());
    assert!(!accepted.has_unique_interpolant());
    for forged in [vec![], vec![q(1, 1)], vec![q(0, 1), q(0, 1)]] {
        assert!(matches!(
            verify(
                &[],
                Certificate {
                    coefficients: forged
                },
                &mut Unbounded
            ),
            Err(InterpolationError::Verification(_))
        ));
    }
}

#[test]
fn a_single_observation_and_nonempty_zero_data_are_unique() {
    for ordinate in [q(0, 1), q(5, 7), q(-11, 3)] {
        let points = [(q(-9, 4), ordinate.clone())];
        let accepted = interpolate(&points).unwrap();
        assert_eq!(accepted.coefficients(), [ordinate]);
        assert!(accepted.has_unique_interpolant());
    }
    let points = vec![(q(1, 2), q(0, 1)), (q(-7, 5), q(0, 1)), (q(9, 1), q(0, 1))];
    let accepted = interpolate(&points).unwrap();
    assert_eq!(accepted.coefficients(), [q(0, 1)]);
    assert!(accepted.has_unique_interpolant());
}

#[test]
fn sixty_four_distinct_observations_are_admitted_and_keep_the_original_order() {
    let points: Vec<_> = (0..64).rev().map(|i| (q(i, 1), q(3, 7))).collect();
    let accepted = interpolate(&points).unwrap();
    assert_eq!(accepted.points(), points);
    assert_eq!(accepted.coefficients(), [q(3, 7)]);
    assert!(accepted.has_unique_interpolant());
    let mut too_many = points;
    too_many.push((q(64, 1), q(3, 7)));
    assert!(matches!(
        generate(&too_many, &mut Unbounded),
        Err(InterpolationError::ResourceLimit(_))
    ));
    assert!(matches!(
        verify(&too_many, certificate(&[q(3, 7)]), &mut Unbounded),
        Err(InterpolationError::ResourceLimit(_))
    ));
}

#[test]
fn degree_sixteen_data_preserve_all_coefficients_and_negative_nodes() {
    let mut expected = vec![q(0, 1); 17];
    expected[0] = q(-7, 3);
    expected[3] = q(5, 2);
    expected[16] = q(1, 1);
    let abscissas: Vec<_> = (-8..=8).map(|i| q(i, 1)).collect();
    let points = points_for(&expected, &abscissas);
    assert_eq!(interpolate(&points).unwrap().coefficients(), expected);
}

#[test]
fn every_ordering_of_four_points_has_the_same_polynomial() {
    let expected = vec![q(-2, 3), q(5, 7), q(-1, 2), q(3, 1)];
    let nodes = [q(-3, 2), q(0, 1), q(1, 3), q(4, 1)];
    let original = points_for(&expected, &nodes);
    let mut count = 0;
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    let indices = [a, b, c, d];
                    if indices
                        .iter()
                        .enumerate()
                        .any(|(index, value)| indices[..index].contains(value))
                    {
                        continue;
                    }
                    let points: Vec<_> = indices.iter().map(|&i| original[i].clone()).collect();
                    let accepted = interpolate(&points).unwrap();
                    assert_eq!(accepted.coefficients(), expected);
                    assert_eq!(accepted.points(), points);
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 24);
}

#[test]
fn an_independent_monomial_corpus_covers_zero_and_reduced_degree_outputs() {
    let nodes = [q(-3, 2), q(-1, 1), q(0, 1), q(7, 3)];
    let mut cases = 0;
    for a in -2..=2 {
        for b in -2..=2 {
            for c in -2..=2 {
                let mut expected = vec![q(a, 3), q(b, 2), q(c, 5)];
                let points = points_for(&expected, &nodes);
                while expected.len() > 1 && expected.last() == Some(&q(0, 1)) {
                    expected.pop();
                }
                assert_eq!(interpolate(&points).unwrap().coefficients(), expected);
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 125);
}

#[test]
fn duplicate_canonical_nodes_refuse_even_when_the_ordinates_agree() {
    for other_ordinate in [q(3, 1), q(7, 1)] {
        let points = [
            (q(1, 2), q(3, 1)),
            (q(-1, 1), q(2, 1)),
            (q(2, 4), other_ordinate),
        ];
        assert!(matches!(
            generate(&points, &mut Unbounded),
            Err(InterpolationError::InvalidSource(
                "duplicate interpolation abscissa"
            ))
        ));
        assert!(matches!(
            verify(&points, certificate(&[q(3, 1)]), &mut Unbounded),
            Err(InterpolationError::InvalidSource(
                "duplicate interpolation abscissa"
            ))
        ));
    }
}

#[test]
fn a_degree_n_polynomial_matching_every_node_is_still_rejected() {
    // x and x^2 agree at both nodes, but only x has degree below n=2.
    let points = [(q(0, 1), q(0, 1)), (q(1, 1), q(1, 1))];
    let forged = vec![q(0, 1), q(0, 1), q(1, 1)];
    for (x, y) in &points {
        assert_eq!(evaluate_fixture(&forged, x), *y);
    }
    assert!(matches!(
        verify(&points, certificate(&forged), &mut Unbounded),
        Err(InterpolationError::Verification(
            "interpolant degree must be below the number of points"
        ))
    ));
    assert_eq!(
        verify(&points, certificate(&[q(0, 1), q(1, 1)]), &mut Unbounded)
            .unwrap()
            .coefficients(),
        [q(0, 1), q(1, 1)]
    );
}

#[test]
fn dropped_changed_tiny_and_noncanonical_coefficients_are_rejected() {
    let expected = vec![q(2, 3), q(-3, 5), q(7, 2)];
    let points = points_for(&expected, &[q(-2, 1), q(1, 3), q(5, 1), q(7, 1)]);
    let tiny = BigRational::new(BigInt::from(1), BigInt::from(1) << 200u32);
    let mut perturbed = expected.clone();
    perturbed[0] += tiny;
    let mut noncanonical = expected.clone();
    noncanonical.push(q(0, 1));
    for forged in [
        vec![],
        vec![q(0, 1)],
        vec![q(2, 3), q(-3, 5)],
        vec![q(2, 3), q(3, 5), q(7, 2)],
        perturbed,
        noncanonical,
    ] {
        assert!(matches!(
            verify(
                &points,
                Certificate {
                    coefficients: forged
                },
                &mut Unbounded
            ),
            Err(InterpolationError::Verification(_))
        ));
    }
}

#[test]
fn changed_original_values_and_nodes_cannot_reuse_an_old_candidate() {
    let expected = vec![q(1, 1), q(0, 1), q(1, 1)];
    let original = points_for(&expected, &[q(0, 1), q(1, 1), q(3, 1)]);
    let accepted = interpolate(&original).unwrap();
    let mut changed_value = original.clone();
    changed_value[1].1 += q(1, 100);
    let mut changed_node = original.clone();
    changed_node[0].0 = q(2, 1);
    for points in [&changed_value, &changed_node] {
        assert!(matches!(
            verify(points, certificate(&expected), &mut Unbounded),
            Err(InterpolationError::Verification(_))
        ));
    }
    assert_eq!(accepted.points(), original);
    assert_eq!(accepted.coefficients(), expected);
}

#[test]
fn source_and_candidate_height_envelopes_precede_polynomial_work() {
    let boundary = BigRational::from_integer(BigInt::from(1) << 4095u32);
    let accepted = interpolate(&[(boundary.clone(), boundary.clone())]).unwrap();
    assert_eq!(accepted.coefficients(), [boundary]);
    let excessive = BigRational::from_integer(BigInt::from(1) << 4096u32);
    for points in [
        vec![(excessive.clone(), q(0, 1))],
        vec![(q(0, 1), excessive)],
    ] {
        assert!(matches!(
            generate(&points, &mut Unbounded),
            Err(InterpolationError::ResourceLimit("coefficient height"))
        ));
        assert!(matches!(
            verify(&points, certificate(&[q(0, 1)]), &mut Unbounded),
            Err(InterpolationError::ResourceLimit("coefficient height"))
        ));
    }
    let huge_candidate = BigRational::from_integer(BigInt::from(1) << 16_384u32);
    assert!(matches!(
        verify(
            &[(q(0, 1), q(0, 1))],
            certificate(&[huge_candidate]),
            &mut Unbounded
        ),
        Err(InterpolationError::ResourceLimit("coefficient height"))
    ));
}

#[test]
fn tiny_separations_cannot_force_unbounded_coefficient_growth() {
    // Five zero observations and one unit value at i/N have leading
    // coefficient N^5/120. All source components fit 4096 bits, but the
    // required coefficient exceeds the intrinsic 16384-bit envelope.
    let denominator = BigInt::from(1) << 4095u32;
    let points: Vec<_> = (0..6)
        .map(|i| {
            (
                BigRational::new(BigInt::from(i), denominator.clone()),
                q(if i == 5 { 1 } else { 0 }, 1),
            )
        })
        .collect();
    assert!(matches!(
        generate(&points, &mut Unbounded),
        Err(InterpolationError::ResourceLimit(_))
            | Err(InterpolationError::Meter(MeterError::Budget(_)))
    ));
}

#[derive(Default)]
struct Count {
    dimensions: [u64; DIMENSION_COUNT],
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Count {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.dimensions[dimension.index()] = self.dimensions[dimension.index()]
            .checked_add(amount)
            .expect("test charge is bounded");
        Ok(())
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        for &(dimension, amount) in charges {
            self.charge(dimension, amount)?;
        }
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

fn limits(count: &Count) -> BudgetLimits {
    BudgetLimits {
        dimensions: count.dimensions,
        verifier_pool: 0,
    }
}

#[test]
fn exact_and_one_short_phase_budgets_cover_work_storage_and_publication() {
    let points = vec![(q(-2, 1), q(5, 1)), (q(0, 1), q(1, 1)), (q(3, 1), q(10, 1))];
    let (mut generated, mut verified) = (Count::default(), Count::default());
    let expected = metered_interpolate(&points, &mut generated, &mut verified).unwrap();
    let generation_limits = limits(&generated);
    let verification_limits = limits(&verified);
    let mut generation = Budget::new(generation_limits);
    let mut verification = Budget::new(verification_limits);
    assert_eq!(
        metered_interpolate(&points, &mut generation, &mut verification).unwrap(),
        expected
    );
    for dimension in Dimension::ALL {
        assert_eq!(generation.remaining(dimension), 0);
        assert_eq!(verification.remaining(dimension), 0);
    }
    assert!(matches!(
        metered_interpolate(&points, &mut generation, &mut verification),
        Err(InterpolationError::Meter(MeterError::Budget(_)))
    ));
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        assert!(generated.dimensions[dimension.index()] > 0);
        assert!(verified.dimensions[dimension.index()] > 0);
        let mut short_generation = generation_limits;
        short_generation.dimensions[dimension.index()] -= 1;
        let mut untouched_verifier = Count::default();
        assert!(matches!(
            metered_interpolate(
                &points,
                &mut Budget::new(short_generation),
                &mut untouched_verifier
            ),
            Err(InterpolationError::Meter(MeterError::Budget(_)))
        ));
        assert_eq!(untouched_verifier.dimensions, [0; DIMENSION_COUNT]);

        let mut short_verification = verification_limits;
        short_verification.dimensions[dimension.index()] -= 1;
        assert!(matches!(
            metered_interpolate(
                &points,
                &mut Unbounded,
                &mut Budget::new(short_verification)
            ),
            Err(InterpolationError::Meter(MeterError::Budget(_)))
        ));
    }
}

#[test]
fn cancellation_is_terminal_during_each_phase_and_before_accepted_publication() {
    let points = [(q(-1, 1), q(3, 1)), (q(2, 1), q(7, 1))];
    let (mut generated, mut verified) = (Count::default(), Count::default());
    metered_interpolate(&points, &mut generated, &mut verified).unwrap();
    for (generation, count) in [(true, generated), (false, verified)] {
        for checkpoint in [1, count.checkpoints / 2, count.checkpoints] {
            let mut stopped = Count {
                cancel_at: Some(checkpoint),
                ..Count::default()
            };
            let mut completed_other_phase = Count::default();
            let result = if generation {
                metered_interpolate(&points, &mut stopped, &mut completed_other_phase)
            } else {
                metered_interpolate(&points, &mut completed_other_phase, &mut stopped)
            };
            assert!(matches!(
                result,
                Err(InterpolationError::Meter(MeterError::Cancelled))
            ));
            if checkpoint > 1 {
                assert!(stopped.dimensions[Dimension::ComputeSteps.index()] > 0);
            }
            if generation && checkpoint == count.checkpoints {
                // Cancellation on the generator's final admission checkpoint
                // still refuses after the verifier has completed all its work.
                assert!(completed_other_phase.dimensions[Dimension::ComputeSteps.index()] > 0);
            }
        }
    }
}

#[test]
fn every_single_point_generator_checkpoint_can_cancel_without_a_candidate() {
    let points = [(q(1, 2), q(7, 3))];
    let mut count = Count::default();
    generate(&points, &mut count).unwrap();
    for checkpoint in 1..=count.checkpoints {
        let mut stopped = Count {
            cancel_at: Some(checkpoint),
            ..Count::default()
        };
        assert!(matches!(
            generate(&points, &mut stopped),
            Err(InterpolationError::Meter(MeterError::Cancelled))
        ));
    }
}

#[test]
fn verifier_can_check_a_hand_written_candidate_without_running_the_generator() {
    let points = [(q(-1, 1), q(3, 1)), (q(0, 1), q(2, 1)), (q(2, 1), q(6, 1))];
    let mut counted = Count::default();
    let accepted = verify(
        &points,
        certificate(&[q(2, 1), q(0, 1), q(1, 1)]),
        &mut counted,
    )
    .unwrap();
    assert_eq!(accepted.coefficients(), [q(2, 1), q(0, 1), q(1, 1)]);
    assert!(counted.dimensions[Dimension::ComputeSteps.index()] > 0);
    let mut stopped = Count {
        cancel_at: Some(counted.checkpoints),
        ..Count::default()
    };
    assert!(matches!(
        verify(
            &points,
            certificate(&[q(2, 1), q(0, 1), q(1, 1)]),
            &mut stopped
        ),
        Err(InterpolationError::Meter(MeterError::Cancelled))
    ));
}
