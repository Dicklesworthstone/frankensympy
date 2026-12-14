//! Independent complete-root disk checks against exact sources and hostile witnesses.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::complex_root_disks::{
    ComplexRootDisk, ComplexRootDiskError, MAX_COMPLEX_ROOT_DEGREE,
    MAX_COMPLEX_ROOT_INPUT_BITS, verify_complex_root_disks_with_meter,
};
use fsym_core::{BigInt, BigRational};
use num_traits::{One, Zero};

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn disk(re: i64, im: i64, scale: i64, radius_denominator: i64) -> ComplexRootDisk {
    ComplexRootDisk {
        re: q(re, scale),
        im: q(im, scale),
        radius: q(1, radius_denominator),
    }
}

fn quintic() -> (Vec<BigRational>, Vec<ComplexRootDisk>) {
    // (z-3)(z^2+1)(z^2+4), with five distinct explicitly known roots.
    let coefficients = [-12, 4, -15, 5, -3, 1].map(|n| q(n, 1)).to_vec();
    let disks = [(3, 0), (0, 1), (0, -1), (0, 2), (0, -2)]
        .map(|(re, im)| disk(re, im, 1, 1000))
        .to_vec();
    (coefficients, disks)
}

#[test]
fn degree_five_complete_root_set_binds_original_source_and_tolerance() {
    let (coefficients, disks) = quintic();
    let tolerance = q(1, 1000);
    let receipt = verify_complex_root_disks_with_meter(
        &coefficients,
        &disks,
        &tolerance,
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(receipt.coefficients(), coefficients);
    assert_eq!(receipt.disks(), disks);
    assert_eq!(receipt.tolerance(), &tolerance);
    assert_eq!(receipt.disks().len(), receipt.coefficients().len() - 1);
}

#[test]
fn irreducible_quintic_accepts_rational_centers_without_exact_root_recognition() {
    // The centers are only coarse decimal candidates for the five roots of z^5-2.
    // Acceptance depends entirely on the original-source rational Taylor check.
    let coefficients = [-2, 0, 0, 0, 0, 1].map(|n| q(n, 1));
    let disks = [
        (1_148_698, 0),
        (354_967, 1_092_477),
        (-929_316, 675_188),
        (-929_316, -675_188),
        (354_967, -1_092_477),
    ]
    .map(|(re, im)| disk(re, im, 1_000_000, 100_000));
    let receipt = verify_complex_root_disks_with_meter(
        &coefficients,
        &disks,
        &q(1, 100_000),
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(receipt.disks().len(), 5);
}

#[test]
fn degree_eight_nonaxis_roots_require_full_complex_taylor_arithmetic() {
    let coefficients = [-1, 0, 0, 0, 0, 0, 0, 0, 1].map(|n| q(n, 1));
    let disks = [
        (10_000, 0),
        (7071, 7071),
        (0, 10_000),
        (-7071, 7071),
        (-10_000, 0),
        (-7071, -7071),
        (0, -10_000),
        (7071, -7071),
    ]
    .map(|(re, im)| disk(re, im, 10_000, 10_000));
    let receipt = verify_complex_root_disks_with_meter(
        &coefficients,
        &disks,
        &q(1, 10_000),
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(receipt.disks().len(), 8);
}

#[test]
fn witness_permutation_and_rational_rescaling_preserve_only_the_scoped_claim() {
    let (coefficients, mut disks) = quintic();
    disks.reverse();
    let scaled: Vec<_> = coefficients
        .iter()
        .map(|coefficient| coefficient * q(-2, 7))
        .collect();
    let receipt = verify_complex_root_disks_with_meter(
        &scaled,
        &disks,
        &q(1, 1000),
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(receipt.coefficients(), scaled);
    assert_eq!(receipt.disks(), disks);
}

#[test]
fn changed_original_coefficients_cannot_reuse_an_accepted_root_list() {
    let (mut coefficients, disks) = quintic();
    coefficients[0] = q(-11, 1);
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &coefficients,
            &disks,
            &q(1, 1000),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(_)),
    ));
}

#[test]
fn missing_extra_duplicated_or_shifted_roots_are_refused() {
    let (coefficients, disks) = quintic();
    let mut extra = disks.clone();
    extra.push(disks[0].clone());
    let mut duplicate = disks.clone();
    duplicate[1] = disks[0].clone();
    let mut shifted = disks.clone();
    shifted[2].im = q(-3, 1);
    for forged in [disks[..4].to_vec(), extra, duplicate, shifted] {
        assert!(matches!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &forged,
                &q(1, 1000),
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::InvalidCertificate(_)),
        ));
    }
}

#[test]
fn radius_and_tolerance_are_exact_request_obligations() {
    let (coefficients, disks) = quintic();
    for radius in [q(0, 1), q(-1, 1000), q(1, 999)] {
        let mut forged = disks.clone();
        forged[0].radius = radius;
        assert!(matches!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &forged,
                &q(1, 1000),
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::InvalidCertificate(_)),
        ));
    }
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &coefficients,
            &disks,
            &q(1, 1001),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(_)),
    ));
    for tolerance in [q(0, 1), q(-1, 1)] {
        assert_eq!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &disks,
                &tolerance,
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::InvalidTolerance),
        );
    }
}

#[test]
fn tangent_or_overlapping_disks_cannot_prove_distinct_roots() {
    let coefficients = [q(1, 1), q(0, 1), q(1, 1)];
    // Each radius-1 disk separately satisfies the one-root bound for z^2+1,
    // but their closed boundaries meet at zero and fail strict disjointness.
    let tangent = [disk(0, 1, 1, 1), disk(0, -1, 1, 1)];
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &coefficients,
            &tangent,
            &q(1, 1),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(
            "root disks are not strictly disjoint"
        )),
    ));
    let overlapping = [disk(0, 1, 1, 1), disk(0, 1, 1, 1)];
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &coefficients,
            &overlapping,
            &q(1, 1),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(_)),
    ));
}

#[test]
fn boundary_equality_and_repeated_roots_do_not_get_simple_root_receipts() {
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &[q(-1, 1), q(1, 1)],
            &[disk(0, 0, 1, 1)],
            &q(1, 1),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(_)),
    ));
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &[q(1, 1), q(-2, 1), q(1, 1)],
            &[disk(1, 0, 1, 100), disk(2, 0, 1, 100)],
            &q(1, 100),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::InvalidCertificate(_)),
    ));
}

#[test]
fn degree_and_rational_height_are_preflighted_before_exact_expansion() {
    let huge = BigRational::from_integer(BigInt::one() << MAX_COMPLEX_ROOT_INPUT_BITS as u32);
    let bounded = [q(-1, 1), q(1, 1)];
    for coefficients in [
        vec![huge.clone(), q(1, 1)],
        vec![q(1, 1); MAX_COMPLEX_ROOT_DEGREE + 2],
    ] {
        assert!(matches!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &[disk(1, 0, 1, 100)],
                &q(1, 100),
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::ResourceLimit(_)),
        ));
    }
    let mut oversized_center = disk(1, 0, 1, 100);
    oversized_center.re = huge.clone();
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &bounded,
            &[oversized_center],
            &q(1, 100),
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::ResourceLimit(_)),
    ));
    let too_precise = q(1, 1) / huge;
    assert!(matches!(
        verify_complex_root_disks_with_meter(
            &bounded,
            &[disk(1, 0, 1, 100)],
            &too_precise,
            &mut Unbounded,
        ),
        Err(ComplexRootDiskError::ResourceLimit(_)),
    ));
}

#[test]
fn zero_constant_and_noncanonical_polynomial_requests_are_explicit() {
    for coefficients in [
        vec![],
        vec![BigRational::zero()],
        vec![q(0, 1), q(0, 1)],
    ] {
        assert_eq!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &[],
                &q(1, 100),
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::ZeroPolynomial),
        );
    }
    for coefficients in [vec![q(1, 1)], vec![q(1, 1), q(0, 1)]] {
        assert!(matches!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &[],
                &q(1, 100),
                &mut Unbounded,
            ),
            Err(ComplexRootDiskError::InvalidPolynomial(_)),
        ));
    }
}

#[derive(Default)]
struct Cancellation {
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Cancellation {
    fn charge(&mut self, _dimension: Dimension, _amount: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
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

#[test]
fn every_linear_verification_safe_point_including_final_publication_can_cancel() {
    let coefficients = [q(-1, 1), q(1, 1)];
    let disks = [disk(1, 0, 1, 100)];
    let tolerance = q(1, 100);
    let run = |meter: &mut Cancellation| {
        verify_complex_root_disks_with_meter(&coefficients, &disks, &tolerance, meter)
    };
    let mut baseline = Cancellation::default();
    run(&mut baseline).unwrap();
    assert!(baseline.checkpoints > 10);
    for cancel_at in 1..=baseline.checkpoints {
        assert_eq!(
            run(&mut Cancellation {
                checkpoints: 0,
                cancel_at: Some(cancel_at),
            }),
            Err(ComplexRootDiskError::Meter(MeterError::Cancelled)),
            "cancellation at safe point {cancel_at}",
        );
    }
}

#[test]
fn higher_degree_arithmetic_and_pairwise_checks_observe_cancellation() {
    let (coefficients, disks) = quintic();
    let mut baseline = Cancellation::default();
    verify_complex_root_disks_with_meter(
        &coefficients,
        &disks,
        &q(1, 1000),
        &mut baseline,
    )
    .unwrap();
    for cancel_at in [
        baseline.checkpoints / 4,
        baseline.checkpoints / 2,
        baseline.checkpoints - 1,
        baseline.checkpoints,
    ] {
        assert_eq!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &disks,
                &q(1, 1000),
                &mut Cancellation {
                    checkpoints: 0,
                    cancel_at: Some(cancel_at),
                },
            ),
            Err(ComplexRootDiskError::Meter(MeterError::Cancelled)),
        );
    }
}

#[test]
fn compute_memory_and_allocation_limits_refuse_without_publishing_a_receipt() {
    let coefficients = [q(-1, 1), q(1, 1)];
    let disks = [disk(1, 0, 1, 100)];
    let tolerance = q(1, 100);
    let allowance = 1_000_000;
    let mut baseline = Budget::new(BudgetLimits::uniform(allowance, 0));
    verify_complex_root_disks_with_meter(&coefficients, &disks, &tolerance, &mut baseline)
        .unwrap();
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let consumed = allowance - baseline.remaining(dimension);
        assert!(consumed > 0);
        let mut limits = BudgetLimits::uniform(allowance, 0);
        limits.dimensions[dimension.index()] = consumed - 1;
        let mut meter = Budget::new(limits);
        assert!(matches!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &disks,
                &tolerance,
                &mut meter,
            ),
            Err(ComplexRootDiskError::Meter(MeterError::Budget(_))),
        ));
        // The caller retains its spent ledger; another invocation receives no fresh fuel.
        let after_refusal = meter.remaining(dimension);
        assert!(
            verify_complex_root_disks_with_meter(
                &coefficients,
                &disks,
                &tolerance,
                &mut meter,
            )
            .is_err()
        );
        assert!(meter.remaining(dimension) <= after_refusal);
    }
}

#[test]
fn protected_verifier_meter_works_after_generator_compute_is_exhausted() {
    let mut limits = BudgetLimits::uniform(1_000_000, 1_000_000);
    limits.dimensions[Dimension::ComputeSteps.index()] = 1;
    let mut budget = Budget::new(limits);
    let lease = budget.verifier_lease().unwrap();
    budget.charge(Dimension::ComputeSteps, 1).unwrap();
    let mut verifier = budget.verifier_meter(&lease).unwrap();
    let receipt = verify_complex_root_disks_with_meter(
        &[q(-1, 1), q(1, 1)],
        &[disk(1, 0, 1, 100)],
        &q(1, 100),
        &mut verifier,
    )
    .unwrap();
    assert_eq!(receipt.disks().len(), 1);
    assert_eq!(budget.remaining(Dimension::ComputeSteps), 0);
}
