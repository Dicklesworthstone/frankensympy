//! Complete higher-degree numerical roots, exact multiplicities, and replay.

use std::error::Error;

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::complex_root_decimals::{
    ComplexRootDecimalCertificate, ComplexRootDecimalError, verify_complex_root_decimals_with_meter,
};
use fsym_core::real_roots::metered_round_rational;
use fsym_core::{BigInt, BigRational};
use fsym_solvers::complex_root_disk_decimals::{
    ComplexRootDiskDecimalError, metered_complex_root_disk_decimals,
    propose_complex_root_decimal_disks_with_meter,
};
use fsym_solvers::complex_root_isolation::DEFAULT_COMPLEX_ROOT_ITERATIONS;
use fsym_solvers::complex_roots::{ComplexRootError, metered_complex_root_decimals};
use num_traits::{Signed, Zero};

fn q(value: i64) -> BigRational {
    BigRational::from(value)
}

fn polynomial(values: &[i64]) -> Vec<BigRational> {
    values.iter().copied().map(q).collect()
}

fn product(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    let mut result = vec![q(0); left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            result[i + j] = &result[i + j] + a * b;
        }
    }
    result
}

fn power(source: &[BigRational], exponent: usize) -> Vec<BigRational> {
    let mut result = vec![q(1)];
    for _ in 0..exponent {
        result = product(&result, source);
    }
    result
}

fn decimal(text: &str) -> BigRational {
    if text == "0" {
        return q(0);
    }
    let (mantissa, exponent) = text.split_once('e').expect("scientific decimal");
    let fractional = mantissa.split_once('.').map_or(0, |(_, tail)| tail.len());
    let exponent = exponent.parse::<i64>().unwrap() - fractional as i64;
    let numerator = BigInt::parse_bytes(mantissa.replace('.', "").as_bytes(), 10).unwrap();
    let scale = BigInt::from(10).pow(exponent.unsigned_abs() as u32);
    if exponent >= 0 {
        BigRational::from_integer(numerator * scale)
    } else {
        BigRational::new(numerator, scale)
    }
}

fn rounded(value: &BigRational, digits: u32) -> String {
    let (mantissa, exponent) = metered_round_rational(value, digits, &mut Unbounded).unwrap();
    if mantissa == "0" {
        mantissa
    } else {
        format!("{mantissa}e{exponent}")
    }
}

fn solve(source: &[BigRational], digits: u32) -> ComplexRootDecimalCertificate {
    metered_complex_root_disk_decimals(
        source,
        digits,
        DEFAULT_COMPLEX_ROOT_ITERATIONS,
        &mut Unbounded,
        &mut Unbounded,
    )
    .expect("independently checked complete complex-root decimals")
}

fn assert_receipt(
    source: &[BigRational],
    digits: u32,
    certificate: &ComplexRootDecimalCertificate,
) {
    assert_eq!(certificate.coefficients(), source);
    assert_eq!(certificate.precision(), digits);
    assert_eq!(certificate.count_with_multiplicity(), source.len() - 1);
    assert_eq!(
        certificate
            .roots()
            .iter()
            .map(|root| root.multiplicity())
            .sum::<usize>(),
        source.len() - 1
    );
    for root in certificate.roots() {
        assert!(root.disk().radius > q(0));
        for (text, center) in [
            (root.real_decimal(), &root.disk().re),
            (root.imaginary_decimal(), &root.disk().im),
        ] {
            if text == "0" {
                assert!(center.is_zero(), "zero needs an axis-centered witness");
            } else {
                let lower = center - &root.disk().radius;
                let upper = center + &root.disk().radius;
                assert_eq!(rounded(&lower, digits), text);
                assert_eq!(rounded(&upper, digits), text);
            }
        }
    }
    assert!(certificate.roots().windows(2).all(|pair| {
        let key = |root: &fsym_core::complex_root_decimals::ComplexRootDecimal| {
            (
                root.imaginary_decimal() != "0",
                decimal(root.real_decimal()),
                decimal(root.imaginary_decimal()),
            )
        };
        key(&pair[0]) <= key(&pair[1])
    }));
}

#[test]
fn irreducible_quintic_and_septic_have_complete_thirty_five_digit_values() {
    for source in [
        polynomial(&[1, -1, 0, 0, 0, 1]),
        polynomial(&[-2, 0, 0, 0, 0, 0, 0, 1]),
    ] {
        let receipt = solve(&source, 35);
        assert_receipt(&source, 35, &receipt);
        assert_eq!(receipt.roots().len(), source.len() - 1);
        assert!(receipt.roots().iter().all(|root| root.multiplicity() == 1));
        assert_eq!(receipt.roots()[0].imaginary_decimal(), "0");
        assert!(
            receipt
                .roots()
                .iter()
                .any(|root| decimal(root.imaginary_decimal()) > q(0))
        );
        assert!(
            receipt
                .roots()
                .iter()
                .any(|root| decimal(root.imaginary_decimal()) < q(0))
        );
    }
    let receipt = solve(&polynomial(&[1, -1, 0, 0, 0, 1]), 35);
    assert!(
        receipt.roots()[0]
            .real_decimal()
            .starts_with("-1.167303978261418684256045899854842")
    );
}

#[test]
fn public_capability_fallback_keeps_the_same_complete_request_budgets() {
    let quintic = polynomial(&[-2, 0, 0, 0, 0, 1]);
    let repeated = power(&quintic, 2);
    for (source, digits, multiplicity) in [(&quintic, 30, 1), (&quintic, 70, 1), (&repeated, 35, 2)]
    {
        // Mirror QueryMeter::complex and its coefficient/output prepayments.
        // The failed old representation and the complete new proof must fit
        // together, without replacing either generator or verifier meter.
        let mut limits = BudgetLimits::uniform(512 * 1024 * 1024, 0);
        limits.dimensions[Dimension::ComputeSteps.index()] = 200_000_000;
        let mut generator = Budget::new(limits);
        let mut verifier = Budget::new(limits);
        generator
            .charge_batch(&[
                (Dimension::ComputeSteps, source.len() as u64 + 1),
                (Dimension::MemoryBytes, (source.len() as u64 + 1) * 2048),
                (Dimension::AllocationCount, 1),
            ])
            .unwrap();
        match metered_complex_root_decimals(source, digits, &mut generator, &mut verifier) {
            Err(ComplexRootError::UnsupportedDistinctDegree) => {}
            Err(error) => panic!("the old lane must reach a capability refusal: {error:?}"),
            Ok(_) => panic!("an irreducible quintic must exercise the new disk lane"),
        }
        let after_old_generator = generator.remaining(Dimension::ComputeSteps);
        let after_old_verifier = verifier.remaining(Dimension::ComputeSteps);
        assert!(after_old_generator < 200_000_000);
        // Degree admission can refuse before verifier work begins. That same
        // untouched verifier is still used for the accepted disk proof.
        let receipt = metered_complex_root_disk_decimals(
            source,
            digits,
            DEFAULT_COMPLEX_ROOT_ITERATIONS,
            &mut generator,
            &mut verifier,
        )
        .expect("the public capability fallback fits the original cumulative request caps");
        let bytes: usize = receipt
            .roots()
            .iter()
            .map(|root| root.real_decimal().len() + root.imaginary_decimal().len())
            .sum();
        generator
            .charge_batch(&[
                (Dimension::ComputeSteps, receipt.roots().len() as u64 + 1),
                (Dimension::MemoryBytes, bytes as u64 + 1024),
                (Dimension::AllocationCount, 1),
            ])
            .expect("decimal publication remains inside the same request allowance");
        assert!(generator.remaining(Dimension::ComputeSteps) < after_old_generator);
        assert!(verifier.remaining(Dimension::ComputeSteps) < after_old_verifier);
        assert_receipt(source, digits, &receipt);
        assert_eq!(receipt.roots().len(), 5);
        assert!(
            receipt
                .roots()
                .iter()
                .all(|root| root.multiplicity() == multiplicity)
        );
    }
}

#[test]
fn repeated_high_degree_roots_keep_original_exact_multiplicities_and_scale() {
    let quintic = polynomial(&[1, -1, 0, 0, 0, 1]);
    let source: Vec<_> = product(&power(&quintic, 3), &polynomial(&[2, 0, 1]))
        .into_iter()
        .map(|value| value * BigRational::new((-7).into(), 3.into()))
        .collect();
    let receipt = solve(&source, 30);
    assert_receipt(&source, 30, &receipt);
    assert_eq!(receipt.roots().len(), 7);
    assert_eq!(
        receipt
            .roots()
            .iter()
            .filter(|root| root.multiplicity() == 3)
            .count(),
        5
    );
    let imaginary: Vec<_> = receipt
        .roots()
        .iter()
        .filter(|root| root.multiplicity() == 1)
        .collect();
    assert_eq!(imaginary.len(), 2);
    assert!(imaginary.iter().all(|root| root.real_decimal() == "0"));
    assert!(
        imaginary[1]
            .imaginary_decimal()
            .starts_with("1.41421356237309504880168872421")
    );
}

#[test]
fn parity_extraction_proves_imaginary_axis_components_among_unrelated_roots() {
    // All roots have the same multiplicity. Yun alone would leave a mixed
    // degree-seven factor, whose lack of parity cannot certify Re(root)=0.
    let source = product(&polynomial(&[1, -1, 0, 0, 0, 1]), &polynomial(&[2, 0, 1]));
    let factors = propose_complex_root_decimal_disks_with_meter(
        &source,
        30,
        DEFAULT_COMPLEX_ROOT_ITERATIONS,
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(factors.len(), 2);
    assert!(
        factors
            .iter()
            .any(|factor| factor.coefficients == polynomial(&[2, 0, 1]))
    );
    let receipt = verify_complex_root_decimals_with_meter(&source, &factors, 30, &mut Unbounded)
        .expect("independent product, global separation and multiplicity replay");
    assert_receipt(&source, 30, &receipt);
    assert_eq!(
        receipt
            .roots()
            .iter()
            .filter(|root| root.real_decimal() == "0")
            .count(),
        2
    );
}

#[test]
fn repeated_zero_and_nonreal_roots_are_distinct_checked_entries() {
    let source = product(
        &power(&polynomial(&[1, 0, 0, 0, 0, 1]), 2),
        &polynomial(&[0, 0, 0, 1]),
    );
    let receipt = solve(&source, 25);
    assert_receipt(&source, 25, &receipt);
    assert_eq!(receipt.roots().len(), 6);
    let zero = receipt
        .roots()
        .iter()
        .find(|root| root.real_decimal() == "0" && root.imaginary_decimal() == "0")
        .expect("the exact zero survives with its original multiplicity");
    assert_eq!(zero.multiplicity(), 3);
    assert_eq!(
        receipt
            .roots()
            .iter()
            .filter(|root| root.multiplicity() == 2)
            .count(),
        5
    );
}

#[test]
fn relative_refinement_keeps_small_nonzero_components_and_proves_axis_zeros() {
    let magnitude = BigRational::new(BigInt::one(), BigInt::one() << 40u32);
    let source = vec![
        magnitude.pow(6).unwrap(),
        q(0),
        q(0),
        q(0),
        q(0),
        q(0),
        q(1),
    ];
    let receipt = solve(&source, 30);
    assert_receipt(&source, 30, &receipt);
    assert_eq!(receipt.roots().len(), 6);
    assert!(
        receipt
            .roots()
            .iter()
            .all(|root| root.imaginary_decimal() != "0")
    );
    let axes: Vec<_> = receipt
        .roots()
        .iter()
        .filter(|root| root.real_decimal() == "0")
        .collect();
    assert_eq!(axes.len(), 2);
    assert_eq!(axes[0].imaginary_decimal(), rounded(&-&magnitude, 30));
    assert_eq!(axes[1].imaginary_decimal(), rounded(&magnitude, 30));
    assert!(receipt.roots().iter().all(|root| {
        decimal(root.imaginary_decimal()).abs() > q(0)
            && decimal(root.imaginary_decimal()).abs() <= magnitude
    }));
}

#[test]
fn repeated_imaginary_unit_keeps_seventy_digit_components() {
    let source = power(&polynomial(&[1, 0, 1]), 5);
    let receipt = solve(&source, 70);
    assert_receipt(&source, 70, &receipt);
    assert_eq!(receipt.roots().len(), 2);
    for (root, sign) in receipt.roots().iter().zip([-1, 1]) {
        assert_eq!(root.real_decimal(), "0");
        assert_eq!(root.imaginary_decimal(), rounded(&q(sign), 70));
        assert_eq!(root.multiplicity(), 5);
    }
}

#[test]
fn decimal_boundary_without_an_exact_coordinate_proof_stays_inconclusive() {
    // At two significant digits, 1.25 is exactly the tie between 1.2 and 1.3.
    // Shrinking a nondegenerate disk cannot decide this tie. The existing RUR
    // lane handles exact low-degree coordinates; this API must not guess.
    assert!(matches!(
        propose_complex_root_decimal_disks_with_meter(
            &polynomial(&[-5, 4]),
            2,
            DEFAULT_COMPLEX_ROOT_ITERATIONS,
            &mut Unbounded,
        ),
        Err(ComplexRootDiskDecimalError::Inconclusive(_))
    ));
}

#[test]
fn independent_replay_rejects_source_multiplicity_and_disk_mutations() {
    let source = product(&power(&polynomial(&[1, 0, 1]), 2), &polynomial(&[-2, 1]));
    let factors = propose_complex_root_decimal_disks_with_meter(
        &source,
        20,
        DEFAULT_COMPLEX_ROOT_ITERATIONS,
        &mut Unbounded,
    )
    .unwrap();
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 20, &mut Unbounded).unwrap();
    assert_receipt(&source, 20, &receipt);

    let mut changed_source = source.clone();
    changed_source[0] = &changed_source[0] + q(1);
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&changed_source, &factors, 20, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidCertificate(_))
    ));
    let mut changed = factors.clone();
    changed[0].multiplicity += 1;
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &changed, 20, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidCertificate(_))
    ));
    let mut changed = factors.clone();
    changed[0].disks.pop();
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &changed, 20, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidCertificate(_))
    ));
    let mut changed = factors;
    changed[0].disks[0].radius = q(0);
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &changed, 20, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidDisks(_))
    ));
}

#[test]
fn degree_height_iteration_and_precision_envelopes_are_explicit() {
    let source = polynomial(&[1, 0, 1]);
    for digits in [0, 513] {
        assert!(matches!(
            propose_complex_root_decimal_disks_with_meter(&source, digits, 128, &mut Unbounded),
            Err(ComplexRootDiskDecimalError::InvalidPrecision)
        ));
    }
    for iterations in [0, 1025] {
        assert!(matches!(
            propose_complex_root_decimal_disks_with_meter(&source, 30, iterations, &mut Unbounded),
            Err(ComplexRootDiskDecimalError::InvalidIterations)
        ));
    }
    let mut large = vec![q(0); 34];
    large[0] = q(1);
    large[33] = q(1);
    assert!(matches!(
        propose_complex_root_decimal_disks_with_meter(&large, 30, 128, &mut Unbounded),
        Err(ComplexRootDiskDecimalError::ResourceLimit(
            "polynomial degree"
        ))
    ));
    let huge = BigRational::from_integer(BigInt::one() << 4096u32);
    assert!(matches!(
        propose_complex_root_decimal_disks_with_meter(&[huge, q(1)], 30, 128, &mut Unbounded),
        Err(ComplexRootDiskDecimalError::ResourceLimit(
            "input coefficient height"
        ))
    ));
    for invalid in [vec![], vec![q(1)], vec![q(1), q(0)]] {
        assert!(matches!(
            propose_complex_root_decimal_disks_with_meter(&invalid, 30, 128, &mut Unbounded),
            Err(ComplexRootDiskDecimalError::InvalidPolynomial(_))
        ));
    }
    assert!(matches!(
        propose_complex_root_decimal_disks_with_meter(&[q(0)], 30, 128, &mut Unbounded),
        Err(ComplexRootDiskDecimalError::Certificate(
            ComplexRootDecimalError::ZeroPolynomial
        ))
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

fn typed_cancelled(mut error: &(dyn Error + 'static)) -> bool {
    loop {
        if matches!(
            error.downcast_ref::<MeterError>(),
            Some(MeterError::Cancelled)
        ) {
            return true;
        }
        match error.source() {
            Some(source) => error = source,
            None => return false,
        }
    }
}

#[test]
fn cancellation_of_any_phase_is_terminal_and_preserves_its_type() {
    let source = power(&polynomial(&[1, 0, 1]), 2);
    let mut generation = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    let mut verification = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    metered_complex_root_disk_decimals(&source, 20, 128, &mut generation, &mut verification)
        .unwrap();
    for (generation_phase, total) in [
        (true, generation.checkpoints),
        (false, verification.checkpoints),
    ] {
        for stop in [1, total / 2, total - 1, total] {
            let mut meter = StopAt {
                checkpoints: 0,
                stop,
            };
            let result = if generation_phase {
                metered_complex_root_disk_decimals(&source, 20, 128, &mut meter, &mut Unbounded)
            } else {
                metered_complex_root_disk_decimals(&source, 20, 128, &mut Unbounded, &mut meter)
            };
            let error = result.expect_err("cancellation cannot produce a partial receipt");
            assert!(typed_cancelled(&error), "{error:?}");
            assert_eq!(meter.checkpoints, stop);
        }
    }
}

#[test]
fn exact_cumulative_budget_includes_decomposition_refinement_replay_and_output() {
    let source = power(&polynomial(&[1, 0, 1]), 2);
    let unlimited = || Budget::new(BudgetLimits::uniform(u64::MAX, 0));
    let mut generation = unlimited();
    let mut verification = unlimited();
    metered_complex_root_disk_decimals(&source, 20, 128, &mut generation, &mut verification)
        .unwrap();
    let mut limits_g = BudgetLimits::uniform(u64::MAX, 0);
    let mut limits_v = BudgetLimits::uniform(u64::MAX, 0);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        limits_g.dimensions[dimension.index()] = u64::MAX - generation.remaining(dimension);
        limits_v.dimensions[dimension.index()] = u64::MAX - verification.remaining(dimension);
    }
    metered_complex_root_disk_decimals(
        &source,
        20,
        128,
        &mut Budget::new(limits_g),
        &mut Budget::new(limits_v),
    )
    .expect("the exactly measured cumulative allowances suffice");
    for generation_phase in [true, false] {
        for dimension in [
            Dimension::ComputeSteps,
            Dimension::MemoryBytes,
            Dimension::AllocationCount,
        ] {
            let mut g = limits_g;
            let mut v = limits_v;
            let selected = if generation_phase { &mut g } else { &mut v };
            selected.dimensions[dimension.index()] -= 1;
            assert!(
                metered_complex_root_disk_decimals(
                    &source,
                    20,
                    128,
                    &mut Budget::new(g),
                    &mut Budget::new(v),
                )
                .is_err(),
                "a depleted {dimension:?} allowance cannot be reset"
            );
        }
    }
}
