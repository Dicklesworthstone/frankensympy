//! Authored multiplicity, rounding, hostile-witness and resource checks.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::complex_root_decimals::{
    ComplexRootDecimalError, ComplexRootFactorDisks, MAX_COMPLEX_ROOT_DECIMAL_DEGREE,
    MAX_COMPLEX_ROOT_DECIMAL_DIGITS, verify_complex_root_decimals_with_meter,
};
use fsym_core::complex_root_disks::{ComplexRootDisk, MAX_COMPLEX_ROOT_INPUT_BITS};
use fsym_core::{BigInt, BigRational};

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn disk(re: BigRational, im: BigRational, radius: BigRational) -> ComplexRootDisk {
    ComplexRootDisk { re, im, radius }
}

fn linear(root: BigRational, multiplicity: usize) -> ComplexRootFactorDisks {
    ComplexRootFactorDisks {
        coefficients: vec![-root.clone(), q(1, 1)],
        multiplicity,
        disks: vec![disk(root, q(0, 1), q(1, 100_000_000))],
    }
}

fn repeated_fixture() -> (Vec<BigRational>, Vec<ComplexRootFactorDisks>) {
    // (x - 3)^2 * (x^2 + 1)^3: degree eight, three distinct roots.
    let source = [9, -6, 28, -18, 30, -18, 12, -6, 1]
        .map(|n| q(n, 1))
        .to_vec();
    let factors = vec![
        linear(q(3, 1), 2),
        ComplexRootFactorDisks {
            coefficients: vec![q(1, 1), q(0, 1), q(1, 1)],
            multiplicity: 3,
            disks: vec![
                disk(q(0, 1), q(1, 1), q(1, 100_000_000)),
                disk(q(0, 1), q(-1, 1), q(1, 100_000_000)),
            ],
        },
    ];
    (source, factors)
}

#[test]
fn degree_eight_multiplicities_and_both_axis_symmetries_bind_original_source() {
    let (source, factors) = repeated_fixture();
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded).unwrap();
    assert_eq!(receipt.coefficients(), source);
    assert_eq!(receipt.precision(), 6);
    assert_eq!(receipt.count_with_multiplicity(), 8);
    let rows: Vec<_> = receipt
        .roots()
        .iter()
        .map(|root| {
            (
                root.real_decimal(),
                root.imaginary_decimal(),
                root.multiplicity(),
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            ("3.00000e0", "0", 2),
            ("0", "-1.00000e0", 3),
            ("0", "1.00000e0", 3),
        ]
    );
}

#[test]
fn rational_leading_scale_is_reconstructed_instead_of_assuming_monic_source() {
    let (source, factors) = repeated_fixture();
    let source: Vec<_> = source
        .iter()
        .map(|coefficient| coefficient * q(-2, 7))
        .collect();
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded).unwrap();
    assert_eq!(receipt.coefficients(), source);
    assert_eq!(receipt.roots().len(), 3);
    assert_eq!(receipt.count_with_multiplicity(), 8);
}

#[test]
fn an_exact_zero_of_multiplicity_seven_uses_the_odd_factor_symmetry() {
    let source = [0, 0, 0, 0, 0, 0, 0, 1].map(|n| q(n, 1));
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &[linear(q(0, 1), 7)], 30, &mut Unbounded)
            .unwrap();
    assert_eq!(receipt.roots().len(), 1);
    assert_eq!(receipt.roots()[0].real_decimal(), "0");
    assert_eq!(receipt.roots()[0].imaginary_decimal(), "0");
    assert_eq!(receipt.roots()[0].multiplicity(), 7);
    assert_eq!(receipt.count_with_multiplicity(), 7);
}

#[test]
fn irreducible_quintic_rounding_comes_from_exact_component_bounds() {
    let source = [-2, 0, 0, 0, 0, 1].map(|n| q(n, 1));
    let centers = [
        (1_148_698, 0),
        (354_967, 1_092_477),
        (-929_316, 675_188),
        (-929_316, -675_188),
        (354_967, -1_092_477),
    ];
    let factors = [ComplexRootFactorDisks {
        coefficients: source.to_vec(),
        multiplicity: 1,
        disks: centers
            .map(|(re, im)| disk(q(re, 1_000_000), q(im, 1_000_000), q(1, 100_000)))
            .to_vec(),
    }];
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 3, &mut Unbounded).unwrap();
    let rows: Vec<_> = receipt
        .roots()
        .iter()
        .map(|root| (root.real_decimal(), root.imaginary_decimal()))
        .collect();
    assert_eq!(
        rows,
        [
            ("1.15e0", "0"),
            ("-9.29e-1", "-6.75e-1"),
            ("-9.29e-1", "6.75e-1"),
            ("3.55e-1", "-1.09e0"),
            ("3.55e-1", "1.09e0"),
        ]
    );
}

#[test]
fn product_and_original_multiplicity_mutations_cannot_reuse_disks() {
    let (source, factors) = repeated_fixture();
    let mut changed_factor = factors.clone();
    changed_factor[0].coefficients[0] = q(-4, 1);
    let mut changed_multiplicity = factors.clone();
    changed_multiplicity[0].multiplicity = 4;
    changed_multiplicity[1].multiplicity = 2; // Same weighted degree, wrong product.
    let mut nonmonic = factors.clone();
    nonmonic[0].coefficients[1] = q(2, 1);
    for forged in [changed_factor, changed_multiplicity, nonmonic] {
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&source, &forged, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::InvalidCertificate(_)),
        ));
    }
    for multiplicity in [0, usize::MAX] {
        let mut forged = factors.clone();
        forged[0].multiplicity = multiplicity;
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&source, &forged, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::InvalidCertificate(_)),
        ));
    }
}

#[test]
fn omitted_extra_or_moved_roots_do_not_publish_partial_results() {
    let (source, factors) = repeated_fixture();
    let mut omitted = factors.clone();
    omitted[1].disks.pop();
    let mut extra = factors.clone();
    let duplicate = extra[1].disks[0].clone();
    extra[1].disks.push(duplicate);
    for forged in [omitted, extra, factors[..1].to_vec()] {
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&source, &forged, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::InvalidCertificate(_)),
        ));
    }
    let mut moved = factors;
    moved[1].disks[0].im = q(2, 1);
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &moved, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidDisks(_)),
    ));
}

#[test]
fn overlapping_factors_cannot_split_one_repeated_root_into_two_distinct_roots() {
    let source = [q(1, 1), q(-2, 1), q(1, 1)];
    let factors = [linear(q(1, 1), 1), linear(q(1, 1), 1)];
    assert_eq!(
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::OverlappingDisks),
    );
}

#[test]
fn imaginary_axis_center_without_polynomial_symmetry_cannot_erase_a_tiny_real_part() {
    let epsilon = BigRational::new(BigInt::from(1), BigInt::from(10).pow(20));
    let source = vec![q(1, 1) + &epsilon * &epsilon, q(-2, 1) * &epsilon, q(1, 1)];
    // The valid disks contain epsilon +/- i but are centered at +/- i.
    // They do not prove Re(root)=0 because this factor is not even or odd.
    let mut factors = [ComplexRootFactorDisks {
        coefficients: source.clone(),
        multiplicity: 1,
        disks: vec![
            disk(q(0, 1), q(1, 1), q(1, 10_000_000)),
            disk(q(0, 1), q(-1, 1), q(1, 10_000_000)),
        ],
    }];
    assert_eq!(
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::AmbiguousRounding),
    );
    for disk in &mut factors[0].disks {
        disk.re = epsilon.clone();
        disk.radius = BigRational::new(BigInt::from(1), BigInt::from(10).pow(30));
    }
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded).unwrap();
    assert!(
        receipt
            .roots()
            .iter()
            .all(|root| root.real_decimal() == "1.00000e-20")
    );
}

#[test]
fn projecting_nonreal_roots_onto_the_real_axis_requires_a_new_unique_root_proof() {
    let source = [q(1, 1), q(0, 1), q(1, 1)];
    let factors = [ComplexRootFactorDisks {
        coefficients: source.to_vec(),
        multiplicity: 1,
        disks: vec![
            disk(q(0, 1), q(0, 1), q(1, 100)),
            disk(q(0, 1), q(-1, 1), q(1, 100)),
        ],
    }];
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidDisks(_)),
    ));
}

#[test]
fn rounding_boundary_is_explicitly_inconclusive_but_decade_carry_is_accepted() {
    let source = [q(-5, 4), q(1, 1)];
    let factors = [linear(q(5, 4), 1)];
    assert_eq!(
        verify_complex_root_decimals_with_meter(&source, &factors, 2, &mut Unbounded),
        Err(ComplexRootDecimalError::AmbiguousRounding),
    );
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 3, &mut Unbounded).unwrap();
    assert_eq!(receipt.roots()[0].real_decimal(), "1.25e0");
    let receipt = verify_complex_root_decimals_with_meter(
        &[q(-1, 1), q(1, 1)],
        &[linear(q(1, 1), 1)],
        1,
        &mut Unbounded,
    )
    .unwrap();
    assert_eq!(receipt.roots()[0].real_decimal(), "1e0");
}

#[test]
fn decimal_numeric_order_handles_exponents_signs_and_stable_rounded_ties() {
    // (x^2 - 100)(x^2 - 4)(x - 1/10).
    let source = [
        q(-40, 1),
        q(400, 1),
        q(52, 5),
        q(-104, 1),
        q(-1, 10),
        q(1, 1),
    ];
    let factors = [q(10, 1), q(2, 1), q(-10, 1), q(-2, 1), q(1, 10)].map(|root| linear(root, 1));
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 3, &mut Unbounded).unwrap();
    let rows: Vec<_> = receipt
        .roots()
        .iter()
        .map(|root| root.real_decimal())
        .collect();
    assert_eq!(rows, ["-1.00e1", "-2.00e0", "1.00e-1", "2.00e0", "1.00e1"]);

    let source = [q(50_015_001, 50_000_000), q(-20_003, 10_000), q(1, 1)];
    let factors = [linear(q(10_002, 10_000), 1), linear(q(10_001, 10_000), 1)];
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 3, &mut Unbounded).unwrap();
    assert!(
        receipt
            .roots()
            .iter()
            .all(|root| root.real_decimal() == "1.00e0")
    );
    assert_eq!(receipt.roots()[0].disk().re, q(10_002, 10_000));
    assert_eq!(receipt.roots()[1].disk().re, q(10_001, 10_000));
}

#[test]
fn receipt_owns_its_source_and_witnesses_cannot_be_rebound() {
    let (mut source, mut factors) = repeated_fixture();
    let original = source.clone();
    let receipt =
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded).unwrap();
    source[0] = q(10, 1);
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::InvalidCertificate(_)),
    ));
    factors[0].disks[0].re = q(7, 1);
    assert_eq!(receipt.coefficients(), original);
    assert_eq!(receipt.roots()[0].disk().re, q(3, 1));
    assert_eq!(receipt.roots()[0].real_decimal(), "3.00000e0");
}

#[test]
fn request_and_witness_shape_height_and_precision_are_bounded() {
    let source = [q(-1, 1), q(1, 1)];
    let factors = [linear(q(1, 1), 1)];
    for digits in [0, MAX_COMPLEX_ROOT_DECIMAL_DIGITS + 1] {
        assert_eq!(
            verify_complex_root_decimals_with_meter(&source, &factors, digits, &mut Unbounded),
            Err(ComplexRootDecimalError::InvalidPrecision)
        );
    }
    let oversized =
        BigRational::from_integer(BigInt::from(1) << MAX_COMPLEX_ROOT_INPUT_BITS as u32);
    for location in 0..4 {
        let mut original = source.to_vec();
        let mut witness = factors.to_vec();
        match location {
            0 => original[0] = oversized.clone(),
            1 => witness[0].coefficients[0] = oversized.clone(),
            2 => witness[0].disks[0].re = oversized.clone(),
            _ => witness[0].disks[0].radius = oversized.clone(),
        }
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&original, &witness, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::ResourceLimit(_))
        ));
    }
    let too_long = vec![q(1, 1); MAX_COMPLEX_ROOT_DECIMAL_DEGREE + 2];
    assert!(matches!(
        verify_complex_root_decimals_with_meter(&too_long, &factors, 6, &mut Unbounded),
        Err(ComplexRootDecimalError::ResourceLimit(_))
    ));
    for bad in [vec![], vec![q(0, 1)], vec![q(0, 1), q(0, 1)]] {
        assert_eq!(
            verify_complex_root_decimals_with_meter(&bad, &factors, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::ZeroPolynomial)
        );
    }
    for bad in [vec![q(1, 1)], vec![q(1, 1), q(0, 1)]] {
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&bad, &factors, 6, &mut Unbounded),
            Err(ComplexRootDecimalError::InvalidPolynomial(_))
        ));
    }
}

#[derive(Default)]
struct Cancellation {
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Cancellation {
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

#[test]
fn cancellation_survives_nested_factor_proofs_rounding_sorting_and_publication() {
    let (source, factors) = repeated_fixture();
    let mut baseline = Cancellation::default();
    verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut baseline).unwrap();
    assert!(baseline.checkpoints > 50);
    for checkpoint in [
        1,
        baseline.checkpoints / 4,
        baseline.checkpoints / 2,
        3 * baseline.checkpoints / 4,
        baseline.checkpoints - 1,
        baseline.checkpoints,
    ] {
        let mut meter = Cancellation {
            checkpoints: 0,
            cancel_at: Some(checkpoint),
        };
        assert_eq!(
            verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut meter),
            Err(ComplexRootDecimalError::Meter(MeterError::Cancelled))
        );
    }
}

#[test]
fn every_factor_and_retry_uses_one_cumulative_compute_memory_allocation_ledger() {
    let (source, factors) = repeated_fixture();
    let allowance = 1_000_000_000;
    let mut measured = Budget::new(BudgetLimits::uniform(allowance, 0));
    let expected =
        verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut measured).unwrap();
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let cost = allowance - measured.remaining(dimension);
        assert!(cost > 1);
        let mut limits = BudgetLimits::uniform(allowance, 0);
        limits.dimensions[dimension.index()] = 2 * cost - 1;
        let mut meter = Budget::new(limits);
        assert_eq!(
            verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut meter).unwrap(),
            expected
        );
        assert!(matches!(
            verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut meter),
            Err(ComplexRootDecimalError::Meter(MeterError::Budget(_)))
        ));
        let after = meter.remaining(dimension);
        assert!(verify_complex_root_decimals_with_meter(&source, &factors, 6, &mut meter).is_err());
        assert!(meter.remaining(dimension) <= after);
    }
}
