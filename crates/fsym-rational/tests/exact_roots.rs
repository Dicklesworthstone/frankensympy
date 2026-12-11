//! Exact real rational roots, independently checked against integer powers and resource failures.

use fsym_bigint::{BigInt, gcd};
use fsym_budget::{
    Budget, BudgetError, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError,
    Unbounded,
};
use fsym_rational::{BigRational, RationalArithmeticError};

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn assert_canonical(value: &BigRational) {
    assert!(value.denom().is_positive());
    assert_eq!(gcd(value.numer(), value.denom()), BigInt::one());
}

#[test]
fn greatest_rational_powers_preserve_units_sign_and_the_requested_degree_bound() {
    for (source, cap, expected) in [
        (rational(0, 1), u32::MAX, None),
        (rational(1, 1), u32::MAX, None),
        (rational(-1, 1), u32::MAX, None),
        (rational(64, 1), u32::MAX, Some((rational(2, 1), 6))),
        (rational(1, 64), u32::MAX, Some((rational(1, 2), 6))),
        (rational(-1, 64), u32::MAX, Some((rational(-1, 4), 3))),
        (rational(64, 729), u32::MAX, Some((rational(2, 3), 6))),
        (rational(-64, 729), u32::MAX, Some((rational(-4, 9), 3))),
        (rational(4096, 729), 5, Some((rational(16, 9), 3))),
        (rational(16, 81), 3, Some((rational(4, 9), 2))),
        (rational(16, 81), 1, None),
        (rational(16, 81), 0, None),
        (rational(-16, 81), u32::MAX, None),
        (rational(8, 81), u32::MAX, None),
        (rational(6, 25), u32::MAX, None),
        (rational(72, 243), 9, Some((rational(2, 3), 3))),
    ] {
        let actual = source.greatest_perfect_power_up_to(cap);
        assert_eq!(actual, expected, "source {source}, cap {cap}");
        assert_eq!(
            source.metered_greatest_perfect_power_up_to(cap, &mut Unbounded),
            Ok(expected),
        );
        if let Some((base, degree)) = actual {
            assert_canonical(&base);
            assert_eq!(base.pow(degree as i32), Ok(source));
        }
    }
}

#[test]
fn maximal_rational_powers_match_independent_complete_small_base_enumeration() {
    use std::collections::BTreeMap;

    fn reduced(mut numerator: i64, mut denominator: i64) -> (i64, i64) {
        let (mut a, mut b) = (numerator.abs(), denominator);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        numerator /= a;
        denominator /= a;
        (numerator, denominator)
    }

    // Every nontrivial root of a reduced coefficient at most64 has magnitude
    // at most8. Enumerating bases therefore gives an independent complete
    // oracle, without relying on native root tests or the implementation's scan.
    let mut powers = BTreeMap::new();
    for numerator in -8_i64..=8 {
        for denominator in 1_i64..=8 {
            if numerator == 0 || numerator.abs() == denominator {
                continue;
            }
            for degree in 2..=8_u32 {
                let value = reduced(numerator.pow(degree), denominator.pow(degree));
                if value.0.abs() > 64 || value.1 > 64 {
                    continue;
                }
                let base = reduced(
                    if value.0 > 0 {
                        numerator.abs()
                    } else {
                        numerator
                    },
                    denominator,
                );
                for cap in degree..=8 {
                    let entry = powers
                        .entry((value.0, value.1, cap))
                        .or_insert((base, degree));
                    if degree > entry.1 {
                        *entry = (base, degree);
                    }
                }
            }
        }
    }
    for numerator in -64_i64..=64 {
        for denominator in 1_i64..=64 {
            let value = reduced(numerator, denominator);
            let source = rational(numerator, denominator);
            for cap in 0..=8 {
                let expected = powers
                    .get(&(value.0, value.1, cap))
                    .map(|&((num, den), degree)| (rational(num, den), degree));
                assert_eq!(
                    source.metered_greatest_perfect_power_up_to(cap, &mut Unbounded),
                    Ok(expected),
                    "source {source}, cap {cap}",
                );
            }
        }
    }
}

#[test]
fn rational_power_search_handles_large_coefficients_and_mismatched_exponents() {
    for (numerator_degree, denominator_degree, expected_degree) in
        [(128_u32, 128_u32, 128_u32), (120, 84, 12), (127, 128, 1)]
    {
        let source = BigRational::new(
            BigInt::from(3).pow(numerator_degree),
            BigInt::from(5).pow(denominator_degree),
        );
        let actual = source
            .metered_greatest_perfect_power_up_to(u32::MAX, &mut Unbounded)
            .unwrap();
        if expected_degree == 1 {
            assert_eq!(actual, None);
        } else {
            let expected = BigRational::new(
                BigInt::from(3).pow(numerator_degree / expected_degree),
                BigInt::from(5).pow(denominator_degree / expected_degree),
            );
            assert_eq!(actual, Some((expected, expected_degree)));
        }
    }
}

#[test]
fn rational_power_search_uses_one_meter_and_checks_every_terminal_publication() {
    for source in [
        rational(64, 729),
        rational(-64, 729),
        rational(8, 81),
        rational(0, 1),
    ] {
        let mut measured = TraceMeter::default();
        let expected = source
            .metered_greatest_perfect_power_up_to(u32::MAX, &mut measured)
            .unwrap();
        for checkpoint in 1..=measured.checkpoints {
            let mut cancelled = TraceMeter {
                cancel_at: Some(checkpoint),
                ..TraceMeter::default()
            };
            assert_eq!(
                source.metered_greatest_perfect_power_up_to(u32::MAX, &mut cancelled),
                Err(RationalArithmeticError::Meter(MeterError::Cancelled)),
                "source {source}, checkpoint {checkpoint}",
            );
            assert_eq!(cancelled.checkpoints, checkpoint);
        }
        let limits = BudgetLimits {
            dimensions: measured.spent,
            verifier_pool: 0,
        };
        let mut exact = Budget::new(limits);
        assert_eq!(
            source.metered_greatest_perfect_power_up_to(u32::MAX, &mut exact),
            Ok(expected),
        );
        for dimension in Dimension::ALL {
            if measured.spent[dimension.index()] == 0 {
                continue;
            }
            let mut refused_limits = limits;
            refused_limits.dimensions[dimension.index()] -= 1;
            let mut refused = Budget::new(refused_limits);
            assert!(
                matches!(
                    source.metered_greatest_perfect_power_up_to(u32::MAX, &mut refused),
                    Err(RationalArithmeticError::Meter(MeterError::Budget(
                        BudgetError::Exhausted { .. }
                    )))
                ),
                "source {source}, dimension {dimension:?}"
            );
        }
    }
}

#[derive(Default)]
struct TraceMeter {
    spent: [u64; DIMENSION_COUNT],
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for TraceMeter {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        for &(dimension, amount) in charges {
            self.spent[dimension.index()] += amount;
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

#[test]
fn known_real_roots_preserve_sign_reduction_and_positive_denominators() {
    for (source, degree, expected) in [
        (rational(0, 13), 7, rational(0, 1)),
        (rational(81, 625), 2, rational(9, 25)),
        (rational(-343, 729), 3, rational(-7, 9)),
        (rational(16, 81), 4, rational(2, 3)),
        (rational(-32, 243), 5, rational(-2, 3)),
        (rational(128, -2187), 7, rational(-2, 3)),
        (rational(144, 324), 2, rational(2, 3)),
        (rational(-17, 11), 1, rational(-17, 11)),
        (rational(i64::MIN, 1), 3, rational(-2_097_152, 1)),
    ] {
        let actual = source
            .exact_nth_root(degree)
            .expect("known real rational root");
        assert_eq!(actual, expected, "source {source}, degree {degree}");
        assert_canonical(&actual);
        assert_eq!(
            source.metered_exact_nth_root(degree, &mut Unbounded),
            Ok(Some(expected)),
            "governed source {source}, degree {degree}",
        );
        assert_eq!(actual.pow(degree as i32), Ok(source));
    }
}

#[test]
fn nonpowers_and_nonreal_roots_never_return_rounded_candidates() {
    for (source, degree) in [
        (rational(2, 9), 2),
        (rational(4, 5), 2),
        (rational(8, 25), 3),
        (rational(-9, 27), 3),
        (rational(-4, 9), 2),
        (rational(-16, 81), 4),
        (rational(1, 1), 0),
        (rational(0, 1), 0),
        (rational(-1, 1), 0),
    ] {
        assert_eq!(source.exact_nth_root(degree), None);
        assert_eq!(
            source.metered_exact_nth_root(degree, &mut Unbounded),
            Ok(None),
        );
    }

    let root = (BigInt::one() << 256u32) + 1i64;
    let square = &root * &root;
    let denominator = BigInt::from(9i64);
    for numerator in [&square - 1i64, &square + 1i64] {
        let source = BigRational::new(numerator, denominator.clone());
        assert_eq!(source.exact_sqrt(), None);
        assert_eq!(source.metered_exact_sqrt(&mut Unbounded), Ok(None));
    }
}

#[test]
fn exhaustive_small_rationals_match_an_independent_integer_power_oracle() {
    for numerator in -32i64..=32 {
        for denominator in 1i64..=16 {
            let source = rational(numerator, denominator);
            let reduced_numerator = source.numer().to_i64().unwrap();
            let reduced_denominator = source.denom().to_i64().unwrap();
            for degree in 1u32..=5 {
                // Enumerate scalar integer powers independently of every bigint root kernel.
                // The reduced coefficients are at most 32 and 32^5 fits in i64.
                let numerator_root = (-32i64..=32).find(|candidate| {
                    (!degree.is_multiple_of(2) || *candidate >= 0)
                        && candidate.pow(degree) == reduced_numerator
                });
                let denominator_root =
                    (1i64..=16).find(|candidate| candidate.pow(degree) == reduced_denominator);
                let expected = numerator_root
                    .zip(denominator_root)
                    .map(|(n, d)| rational(n, d));
                assert_eq!(source.exact_nth_root(degree), expected);
                assert_eq!(
                    source.metered_exact_nth_root(degree, &mut Unbounded),
                    Ok(expected),
                    "source {source}, degree {degree}",
                );
            }
        }
    }
}

#[test]
fn large_exact_roots_are_recognized_without_binary_float_conversion() {
    for (degree, bits) in [(2u32, 256u32), (3, 128), (7, 64), (17, 32)] {
        let numerator = (BigInt::one() << bits) + 1i64;
        let denominator = (BigInt::one() << (bits - 1)) + 3i64;
        let expected = BigRational::new(numerator.clone(), denominator.clone());
        let source = BigRational::new(numerator.pow(degree), denominator.pow(degree));
        assert_eq!(source.exact_nth_root(degree), Some(expected.clone()));
        let root = source
            .metered_exact_nth_root(degree, &mut Unbounded)
            .unwrap()
            .expect("both large coefficients are exact powers");
        assert_eq!(root, expected);
        assert_canonical(&root);
        assert_eq!(root.pow(degree as i32), Ok(source.clone()));
        if !degree.is_multiple_of(2) {
            assert_eq!(
                (-source).metered_exact_nth_root(degree, &mut Unbounded),
                Ok(Some(-root)),
            );
        }
    }

    // Neither source nor root is representable as a finite nonzero binary64 number.
    for expected in [
        BigRational::from_integer(BigInt::one() << 1100u32),
        BigRational::new(BigInt::one(), BigInt::one() << 1100u32),
    ] {
        let source = &expected * &expected;
        assert_eq!(source.exact_sqrt(), Some(expected.clone()));
        assert_eq!(
            source.metered_exact_sqrt(&mut Unbounded),
            Ok(Some(expected))
        );
    }
}

#[test]
fn extreme_degrees_classify_trivial_values_without_materializing_huge_powers() {
    for degree in [u32::MAX - 1, u32::MAX] {
        for (source, expected) in [
            (rational(0, 1), Some(rational(0, 1))),
            (rational(1, 1), Some(rational(1, 1))),
            (
                rational(-1, 1),
                (!degree.is_multiple_of(2)).then(|| rational(-1, 1)),
            ),
            (rational(2, 1), None),
            (rational(-2, 1), None),
            (rational(1, 2), None),
            (rational(2, 3), None),
        ] {
            let mut budget = Budget::new(BudgetLimits::uniform(1024, 0));
            assert_eq!(source.exact_nth_root(degree), expected);
            assert_eq!(
                source.metered_exact_nth_root(degree, &mut budget),
                Ok(expected),
                "source {source}, degree {degree}",
            );
        }
    }
}

#[test]
fn square_root_wrappers_retain_the_existing_nonnegative_real_contract() {
    for numerator in -12i64..=30 {
        for denominator in 1i64..=9 {
            let source = rational(numerator, denominator);
            assert_eq!(source.exact_sqrt(), source.exact_nth_root(2));
            assert_eq!(
                source.metered_exact_sqrt(&mut Unbounded),
                source.metered_exact_nth_root(2, &mut Unbounded),
            );
            if let Some(root) = source.exact_sqrt() {
                assert!(!root.numer().is_negative());
                assert_eq!(&root * &root, source);
            }
        }
    }
}

#[test]
fn every_checkpoint_stops_both_success_and_refusal_before_publication() {
    for (source, degree) in [
        (rational(8, 27), 3),
        (rational(-8, 27), 3),
        (rational(4, 5), 2),
        (rational(2, 9), 2),
        (rational(-4, 9), 2),
        (rational(2, 3), 0),
        (rational(0, 1), 7),
        (rational(1, 1), u32::MAX),
    ] {
        let mut baseline = TraceMeter::default();
        assert_eq!(
            source.metered_exact_nth_root(degree, &mut baseline),
            Ok(source.exact_nth_root(degree)),
        );
        assert!(baseline.checkpoints >= 2);
        for checkpoint in 1..=baseline.checkpoints {
            let mut stopped = TraceMeter {
                cancel_at: Some(checkpoint),
                ..TraceMeter::default()
            };
            assert_eq!(
                source.metered_exact_nth_root(degree, &mut stopped),
                Err(RationalArithmeticError::Meter(MeterError::Cancelled)),
                "source {source}, degree {degree}, checkpoint {checkpoint}",
            );
            assert_eq!(stopped.checkpoints, checkpoint);
            if checkpoint == 1 {
                assert_eq!(stopped.spent, [0; DIMENSION_COUNT]);
            }
            if checkpoint == baseline.checkpoints {
                // A final cancellation cannot refund work already completed by either root.
                assert_eq!(stopped.spent, baseline.spent);
            }
        }
    }
}

#[test]
fn compute_memory_and_allocation_limits_apply_cumulatively_to_both_coefficients() {
    let source = rational(81, 625);
    let mut baseline = TraceMeter::default();
    assert_eq!(
        source.metered_exact_sqrt(&mut baseline),
        Ok(Some(rational(9, 25))),
    );
    let mut exact = Budget::new(BudgetLimits {
        dimensions: baseline.spent,
        verifier_pool: 73,
    });
    let identity = exact.ledger_identity();
    assert_eq!(
        source.metered_exact_sqrt(&mut exact),
        Ok(Some(rational(9, 25))),
    );
    assert_eq!(exact.snapshot().dimensions, [0; DIMENSION_COUNT]);
    assert_eq!(exact.ledger_identity(), identity);
    assert_eq!(exact.verifier_remaining(), 73);

    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let amount = baseline.spent[dimension.index()];
        assert!(amount > 1);
        for allowance in [0, amount - 1] {
            let mut limits = BudgetLimits::uniform(u64::MAX, 73);
            limits.dimensions[dimension.index()] = allowance;
            let mut budget = Budget::new(limits);
            let identity = budget.ledger_identity();
            assert!(matches!(
                source.metered_exact_sqrt(&mut budget),
                Err(RationalArithmeticError::Meter(MeterError::Budget(
                    BudgetError::Exhausted { dimension: refused, .. }
                ))) if refused == dimension
            ));
            assert_eq!(budget.ledger_identity(), identity);
            assert_eq!(budget.verifier_remaining(), 73);
            let spent = allowance - budget.remaining(dimension);
            if allowance > 0 {
                assert!(spent > 0, "a late refusal must retain earlier charges");
            }
            assert!(matches!(
                source.metered_exact_sqrt(&mut budget),
                Err(RationalArithmeticError::Meter(MeterError::Budget(_)))
            ));
            assert!(budget.remaining(dimension) <= allowance - spent);
        }
    }
}

#[test]
fn a_denominator_failure_never_publishes_the_completed_numerator_root() {
    let source = rational(1, 625);
    let mut numerator_only = TraceMeter::default();
    fsym_bigint::metered_nth_root_floor(source.numer(), 2, &mut numerator_only)
        .unwrap()
        .expect("the numerator has root one");
    let mut budget = Budget::new(BudgetLimits {
        dimensions: numerator_only.spent,
        verifier_pool: 17,
    });
    assert!(matches!(
        source.metered_exact_nth_root(2, &mut budget),
        Err(RationalArithmeticError::Meter(MeterError::Budget(_)))
    ));
    assert_eq!(budget.verifier_remaining(), 17);
    assert_eq!(budget.snapshot().dimensions, [0; DIMENSION_COUNT]);
}
