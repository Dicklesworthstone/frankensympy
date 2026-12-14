//! Complete simple-root disks beyond the degree-four algebraic-root lane.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::complex_root_disks::{
    ComplexRootDiskCertificate, ComplexRootDiskError, verify_complex_root_disks_with_meter,
};
use fsym_core::{BigInt, BigRational};
use fsym_solvers::complex_root_isolation::{
    ComplexRootIsolationError, DEFAULT_COMPLEX_ROOT_ITERATIONS, MAX_COMPLEX_ROOT_ISOLATION_DEGREE,
    MAX_COMPLEX_ROOT_ITERATIONS, metered_isolate_complex_root_disks,
    propose_complex_root_disks_with_meter,
};
use num_traits::Zero;

fn q(value: i64) -> BigRational {
    BigRational::from(value)
}

fn polynomial(values: &[i64]) -> Vec<BigRational> {
    values.iter().map(|&value| q(value)).collect()
}

fn tolerance(digits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::from(10).pow(digits))
}

fn solve(coefficients: &[BigRational], digits: u32) -> ComplexRootDiskCertificate {
    metered_isolate_complex_root_disks(
        coefficients,
        &tolerance(digits),
        DEFAULT_COMPLEX_ROOT_ITERATIONS,
        &mut Unbounded,
        &mut Unbounded,
    )
    .expect("independently certified complete simple-root disks")
}

fn assert_receipt(
    certificate: &ComplexRootDiskCertificate,
    coefficients: &[BigRational],
    digits: u32,
) {
    assert_eq!(certificate.coefficients(), coefficients);
    assert_eq!(certificate.disks().len(), coefficients.len() - 1);
    assert_eq!(certificate.tolerance(), &tolerance(digits));
    for disk in certificate.disks() {
        assert!(disk.radius > q(0));
        assert!(disk.radius <= tolerance(digits));
    }
    assert!(certificate.disks().windows(2).all(|pair| {
        pair[0].re < pair[1].re || (pair[0].re == pair[1].re && pair[0].im < pair[1].im)
    }));
    let replay = verify_complex_root_disks_with_meter(
        coefficients,
        certificate.disks(),
        certificate.tolerance(),
        &mut Unbounded,
    )
    .expect("the receipt replays without the generator");
    assert_eq!(replay.disks(), certificate.disks());
}

#[test]
fn quintic_and_septic_roots_have_complete_exact_high_precision_disks() {
    // The first source does not reduce to rational factors of degree <= 4.
    // Exact rational refinement must improve binary64 proposals substantially.
    for source in [
        polynomial(&[1, -1, 0, 0, 0, 1]),
        polynomial(&[-2, 0, 0, 0, 0, 0, 0, 1]),
    ] {
        let certificate = solve(&source, 35);
        assert_receipt(&certificate, &source, 35);
        assert!(certificate.disks().iter().any(|disk| disk.im > disk.radius));
        assert!(
            certificate
                .disks()
                .iter()
                .any(|disk| disk.im < -&disk.radius)
        );
    }
}

#[test]
fn cyclotomic_and_degree_sixteen_sources_do_not_need_a_real_rur() {
    for degree in [5, 16] {
        let mut source = vec![q(0); degree + 1];
        source[0] = q(1);
        source[degree] = q(1);
        let certificate = solve(&source, 10);
        assert_receipt(&certificate, &source, 10);
    }
}

#[test]
fn decimal_tolerance_does_not_expand_binary_seed_noise_or_mixed_denominators() {
    let source = polynomial(&[1, 0, 0, 0, 0, 1]);
    let certificate = solve(&source, 10);
    assert_receipt(&certificate, &source, 10);
    for disk in certificate.disks() {
        for coordinate in [&disk.re, &disk.im, &disk.radius] {
            let denominator = coordinate.denom();
            assert!(denominator.bits() <= 64);
            assert_eq!(
                denominator,
                &(BigInt::one() << (denominator.bits() - 1) as u32)
            );
        }
    }
    // The real root -1 must not preserve meaningless floating imaginary
    // residue as a high-denominator exact witness coordinate.
    assert!(certificate.disks().iter().any(|disk| {
        disk.im.is_zero() && &disk.re - &disk.radius <= q(-1) && &disk.re + &disk.radius >= q(-1)
    }));
}

#[test]
fn seed_rounding_uses_root_separation_and_keeps_very_small_nonzero_roots() {
    let magnitude = BigRational::new(BigInt::one(), BigInt::one() << 200u32);
    let source = vec![&magnitude * &magnitude, q(0), q(1)];
    let certificate = solve(&source, 12);
    assert_receipt(&certificate, &source, 12);
    for imaginary in [-&magnitude, magnitude.clone()] {
        assert!(certificate.disks().iter().any(|disk| {
            let dr = &disk.re * &disk.re;
            let di = &disk.im - &imaginary;
            dr + &di * &di < &disk.radius * &disk.radius
        }));
    }
}

#[test]
fn rational_scale_and_original_coefficients_survive_certification() {
    let source: Vec<_> = polynomial(&[1, -1, 0, 0, 0, 1])
        .into_iter()
        .map(|value| value / q(-7))
        .collect();
    assert_receipt(&solve(&source, 22), &source, 22);
}

#[test]
fn linear_roots_and_a_simple_zero_remain_exact_proposals() {
    let source = polynomial(&[-2, 3]);
    let certificate = solve(&source, 50);
    assert_receipt(&certificate, &source, 50);
    assert_eq!(
        certificate.disks()[0].re,
        BigRational::new(2.into(), 3.into())
    );
    assert!(certificate.disks()[0].im.is_zero());

    let source = polynomial(&[0, 1, 0, 0, 0, 0, 1]);
    let certificate = solve(&source, 18);
    assert_receipt(&certificate, &source, 18);
    assert!(
        certificate
            .disks()
            .iter()
            .any(|disk| disk.re.is_zero() && disk.im.is_zero())
    );
}

#[test]
fn proposals_are_deterministic_and_replay_is_separate() {
    let source = polynomial(&[1, 0, 0, 0, 0, 1]);
    let generate = || {
        propose_complex_root_disks_with_meter(
            &source,
            &tolerance(18),
            DEFAULT_COMPLEX_ROOT_ITERATIONS,
            &mut Unbounded,
        )
        .unwrap()
    };
    let first = generate();
    assert_eq!(first, generate());
    let certificate =
        verify_complex_root_disks_with_meter(&source, &first, &tolerance(18), &mut Unbounded)
            .unwrap();
    assert_receipt(&certificate, &source, 18);
}

#[test]
fn malformed_and_out_of_envelope_requests_are_explicit() {
    let propose = |source: &[BigRational], radius: &BigRational, iterations| {
        propose_complex_root_disks_with_meter(source, radius, iterations, &mut Unbounded)
    };
    for source in [vec![], polynomial(&[1]), polynomial(&[1, 1, 0])] {
        assert!(matches!(
            propose(&source, &tolerance(10), 128),
            Err(ComplexRootIsolationError::Certificate(
                ComplexRootDiskError::InvalidPolynomial(_)
            ))
        ));
    }
    assert!(matches!(
        propose(&polynomial(&[0]), &tolerance(10), 128),
        Err(ComplexRootIsolationError::Certificate(
            ComplexRootDiskError::ZeroPolynomial
        ))
    ));
    for radius in [q(0), q(-1)] {
        assert!(matches!(
            propose(&polynomial(&[1, 0, 1]), &radius, 128),
            Err(ComplexRootIsolationError::Certificate(
                ComplexRootDiskError::InvalidTolerance
            ))
        ));
    }
    for iterations in [0, MAX_COMPLEX_ROOT_ITERATIONS + 1, usize::MAX] {
        assert!(matches!(
            propose(&polynomial(&[1, 0, 1]), &tolerance(10), iterations),
            Err(ComplexRootIsolationError::InvalidIterations)
        ));
    }
    assert!(matches!(
        propose(
            &vec![q(1); MAX_COMPLEX_ROOT_ISOLATION_DEGREE + 2],
            &tolerance(10),
            128
        ),
        Err(ComplexRootIsolationError::ResourceLimit(_))
    ));
    let huge = BigRational::from_integer(BigInt::one() << 4096u32);
    assert!(matches!(
        propose(&[huge, q(1)], &tolerance(10), 128),
        Err(ComplexRootIsolationError::ResourceLimit(_))
    ));
}

#[test]
fn repeated_roots_and_insufficient_iterations_never_return_partial_sets() {
    for source in [polynomial(&[0, 0, 1]), polynomial(&[1, -2, 1])] {
        assert!(matches!(
            propose_complex_root_disks_with_meter(&source, &tolerance(20), 12, &mut Unbounded),
            Err(ComplexRootIsolationError::Inconclusive(_))
        ));
    }
    assert!(matches!(
        propose_complex_root_disks_with_meter(
            &polynomial(&[1, -1, 0, 0, 0, 1]),
            &tolerance(40),
            1,
            &mut Unbounded,
        ),
        Err(ComplexRootIsolationError::Inconclusive(_))
    ));
    let tiny = BigRational::new(BigInt::one(), BigInt::one() << 2048u32);
    assert!(matches!(
        propose_complex_root_disks_with_meter(
            &[tiny, q(0), q(1)],
            &tolerance(10),
            128,
            &mut Unbounded
        ),
        Err(ComplexRootIsolationError::Inconclusive(_))
    ));
}

struct StopAt {
    checkpoints: usize,
    stop: usize,
}

impl BudgetMeter for StopAt {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.checkpoints += 1;
        if self.checkpoints >= self.stop {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn cancellation_in_either_phase_never_publishes_a_receipt() {
    let source = polynomial(&[1, 0, 1]);
    let tol = tolerance(20);
    let mut generation = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    let mut verification = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    metered_isolate_complex_root_disks(&source, &tol, 128, &mut generation, &mut verification)
        .unwrap();
    for (generator_phase, total) in [
        (true, generation.checkpoints),
        (false, verification.checkpoints),
    ] {
        for stop in [1, total / 2, total - 1, total] {
            let mut meter = StopAt {
                checkpoints: 0,
                stop,
            };
            let result = if generator_phase {
                metered_isolate_complex_root_disks(&source, &tol, 128, &mut meter, &mut Unbounded)
            } else {
                metered_isolate_complex_root_disks(&source, &tol, 128, &mut Unbounded, &mut meter)
            };
            assert!(result.is_err());
            assert!(result.unwrap_err().to_string().contains("cancelled"));
            assert_eq!(meter.checkpoints, stop);
        }
    }
}

#[test]
fn adaptive_work_uses_cumulative_budgets_and_both_phases_are_required() {
    let source = polynomial(&[1, 0, 1]);
    let tol = tolerance(30);
    let unlimited = || Budget::new(BudgetLimits::uniform(u64::MAX, 0));
    let mut generation = unlimited();
    let mut verification = unlimited();
    metered_isolate_complex_root_disks(&source, &tol, 128, &mut generation, &mut verification)
        .unwrap();
    let mut generation_limits = BudgetLimits::uniform(u64::MAX, 0);
    let mut verification_limits = BudgetLimits::uniform(u64::MAX, 0);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        generation_limits.dimensions[dimension.index()] =
            u64::MAX - generation.remaining(dimension);
        verification_limits.dimensions[dimension.index()] =
            u64::MAX - verification.remaining(dimension);
    }
    metered_isolate_complex_root_disks(
        &source,
        &tol,
        128,
        &mut Budget::new(generation_limits),
        &mut Budget::new(verification_limits),
    )
    .expect("the measured cumulative allowances are sufficient");
    for generator_phase in [true, false] {
        for dimension in [
            Dimension::ComputeSteps,
            Dimension::MemoryBytes,
            Dimension::AllocationCount,
        ] {
            let mut limits_g = generation_limits;
            let mut limits_v = verification_limits;
            let target = if generator_phase {
                &mut limits_g
            } else {
                &mut limits_v
            };
            target.dimensions[dimension.index()] -= 1;
            assert!(
                metered_isolate_complex_root_disks(
                    &source,
                    &tol,
                    128,
                    &mut Budget::new(limits_g),
                    &mut Budget::new(limits_v),
                )
                .is_err()
            );
        }
    }
}
