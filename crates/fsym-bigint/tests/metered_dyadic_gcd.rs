//! Dyadic normalization must retain exact GCD, cumulative work, and cancellation.

use fsym_bigint::{BigInt, gcd, metered_gcd};
use fsym_budget::{
    Budget, BudgetError, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError,
};

#[test]
fn signed_dyadic_gcd_matches_the_independent_integer_reference() {
    for shift in [0_u32, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 255] {
        let power = BigInt::one() << shift;
        for trailing in [0_u32, 1, 2, 31, 32, 33, 63, 64, 127, 256] {
            for odd in [1_i64, 3, 17, 257] {
                let value = BigInt::from(odd) << trailing;
                let expected = BigInt::one() << shift.min(trailing);
                for left in [power.clone(), -&power] {
                    for right in [value.clone(), -&value] {
                        assert_eq!(gcd(&left, &right), expected);
                        for (a, b) in [(&left, &right), (&right, &left)] {
                            assert_eq!(
                                metered_gcd(a, b, &mut fsym_budget::Unbounded),
                                Ok(expected.clone()),
                                "shift={shift}, trailing={trailing}, odd={odd}"
                            );
                        }
                    }
                }
            }
        }
        for signed in [power.clone(), -power] {
            let expected = BigInt::one() << shift;
            assert_eq!(
                metered_gcd(&signed, &BigInt::zero(), &mut fsym_budget::Unbounded),
                Ok(expected.clone())
            );
            assert_eq!(
                metered_gcd(&BigInt::zero(), &signed, &mut fsym_budget::Unbounded),
                Ok(expected)
            );
        }
    }
    assert_eq!(
        metered_gcd(
            &BigInt::zero(),
            &BigInt::zero(),
            &mut fsym_budget::Unbounded
        ),
        Ok(BigInt::zero())
    );
}

#[test]
fn multiple_nonzero_digits_and_multiple_set_bits_keep_general_gcd_semantics() {
    for shift in [0_u32, 1, 31, 32, 63, 64, 127] {
        let two_bits = (BigInt::one() << shift) + (BigInt::one() << (shift + 17));
        let value = BigInt::from(3) * &two_bits;
        for a in [two_bits.clone(), -&two_bits] {
            for b in [value.clone(), -&value] {
                assert_eq!(
                    metered_gcd(&a, &b, &mut fsym_budget::Unbounded),
                    Ok(gcd(&a, &b))
                );
            }
        }
        let dense = (BigInt::from(7) << shift) + 3_i64;
        let other = (BigInt::from(13) << shift) + 5_i64;
        assert_eq!(
            metered_gcd(&dense, &other, &mut fsym_budget::Unbounded),
            Ok(gcd(&dense, &other))
        );
    }
}

#[test]
fn large_odd_dyadic_coefficients_fit_a_small_unchanged_caller_allowance() {
    // These exact bit patterns are constructed independently of any root.
    // A denominator power of two shares no factor with an odd numerator.
    let power = BigInt::one() << 4096_u32;
    let odd = &power / BigInt::from(3);
    let mut limits = BudgetLimits::uniform(16_384, 0);
    limits.dimensions[Dimension::MemoryBytes.index()] = 4096;
    limits.dimensions[Dimension::AllocationCount.index()] = 16;
    for (a, b) in [(&power, &odd), (&odd, &power)] {
        let mut budget = Budget::new(limits);
        assert_eq!(metered_gcd(a, b, &mut budget), Ok(BigInt::one()));
        assert!(budget.remaining(Dimension::ComputeSteps) < 16_384);
        assert!(budget.remaining(Dimension::MemoryBytes) < 4096);
    }
}

#[derive(Default)]
struct Observed {
    spent: [u64; DIMENSION_COUNT],
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Observed {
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
        if self.cancel_at.is_some_and(|stop| self.checkpoints >= stop) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn every_scan_construction_and_publication_checkpoint_is_cancellation_safe() {
    let dyadic = -(BigInt::one() << 65_u32);
    let other = BigInt::from(3) << 33_u32;
    for (a, b) in [
        (dyadic.clone(), other.clone()),
        (other, dyadic.clone()),
        (dyadic, BigInt::zero()),
        (BigInt::one(), BigInt::from(-7)),
    ] {
        let mut baseline = Observed::default();
        assert_eq!(metered_gcd(&a, &b, &mut baseline), Ok(gcd(&a, &b)));
        for stop in 1..=baseline.checkpoints {
            let mut meter = Observed {
                cancel_at: Some(stop),
                ..Observed::default()
            };
            assert_eq!(metered_gcd(&a, &b, &mut meter), Err(MeterError::Cancelled));
        }
    }
}

#[test]
fn all_resource_dimensions_accumulate_and_preserve_verifier_reserves() {
    let a = BigInt::one() << 129_u32;
    let b = -(BigInt::from(5) << 65_u32);
    let expected = BigInt::one() << 65_u32;
    let mut measured = Observed::default();
    assert_eq!(metered_gcd(&a, &b, &mut measured), Ok(expected.clone()));
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let total = measured.spent[dimension.index()];
        assert!(total > 0);
        let mut limits = BudgetLimits::uniform(u64::MAX, total);
        limits.dimensions[dimension.index()] = total;
        let mut exact = Budget::new(limits);
        assert_eq!(metered_gcd(&a, &b, &mut exact), Ok(expected.clone()));
        assert_eq!(exact.remaining(dimension), 0);
        assert!(metered_gcd(&a, &b, &mut exact).is_err());

        limits.dimensions[dimension.index()] = total - 1;
        let mut short = Budget::new(limits);
        let reserved = short.snapshot().verifier_pool;
        assert!(matches!(
            metered_gcd(&a, &b, &mut short),
            Err(MeterError::Budget(BudgetError::Exhausted { dimension: refused, .. }))
                if refused == dimension
        ));
        assert_eq!(short.snapshot().verifier_pool, reserved);
    }
}
