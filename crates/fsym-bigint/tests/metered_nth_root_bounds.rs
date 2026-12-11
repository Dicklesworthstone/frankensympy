//! Large integer roots must fit governed work without losing exact floor semantics.

use fsym_bigint::{BigInt, metered_nth_root_floor};
use fsym_budget::{
    Budget, BudgetError, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError,
};

fn root_budget() -> Budget {
    let mut limits = BudgetLimits::uniform(512_000_000, 0);
    limits.dimensions[Dimension::MemoryBytes.index()] = 256 * 1024 * 1024;
    limits.dimensions[Dimension::AllocationCount.index()] = 4_000_000;
    Budget::new(limits)
}

#[test]
fn signed_power_neighbors_keep_floors_across_strategy_and_limb_boundaries() {
    // Expected roots are constructed first, not obtained from another root implementation.
    // Both signs of non-powers distinguish floor from truncation toward zero.
    for bits in [62u32, 63, 64, 65, 127, 128, 255] {
        for degree in [3u32, 5, 7, 17] {
            for offset in [0i64, 1] {
                let root = (BigInt::from(1) << bits) + offset;
                let power = root.pow(degree);
                for delta in [-1i64, 0, 1] {
                    let value = &power + delta;
                    let positive = if delta < 0 {
                        &root - 1i64
                    } else {
                        root.clone()
                    };
                    let negative = if delta > 0 { -(&root + 1i64) } else { -&root };
                    assert_eq!(
                        metered_nth_root_floor(&value, degree, &mut root_budget()),
                        Ok(Some((positive, delta == 0))),
                        "root bits={bits}, degree={degree}, offset={offset}, delta={delta}",
                    );
                    assert_eq!(
                        metered_nth_root_floor(&(-value), degree, &mut root_budget()),
                        Ok(Some((negative, delta == 0))),
                    );
                }
            }
        }
    }
}

#[test]
fn thousand_digit_cube_root_fits_the_existing_numeric_work_envelope() {
    // This is the scaled integer required to enclose cbrt(2) on a 4096-bit dyadic grid.
    // Repeated full-width bisection previously exhausted this same finite envelope.
    let value = BigInt::from(1) << (3 * 4096u32 + 1);
    let (root, exact) = metered_nth_root_floor(&value, 3, &mut root_budget())
        .expect("the bounded high-precision root is admitted")
        .expect("the positive integer has a real root");
    assert!(!exact);
    assert!(root.pow(3) < value);
    assert!((&root + 1i64).pow(3) > value);
    assert_eq!(root.bits(), 4097);

    let exact_root = (BigInt::from(1) << 4096u32) + 1i64;
    assert_eq!(
        metered_nth_root_floor(&exact_root.pow(3), 3, &mut root_budget()),
        Ok(Some((exact_root, true))),
    );
}

#[test]
fn large_decimal_power_neighbors_fit_the_public_integer_root_envelope() {
    let power = BigInt::from(10).pow(5000);
    for delta in [-1i64, 0, 1] {
        let mut limits = BudgetLimits::uniform(64_000_000, 0);
        limits.dimensions[Dimension::MemoryBytes.index()] = 128 * 1024 * 1024;
        limits.dimensions[Dimension::AllocationCount.index()] = 1_000_000;
        let mut budget = Budget::new(limits);
        assert_eq!(
            metered_nth_root_floor(&(&power + delta), 5000, &mut budget),
            Ok(Some((
                BigInt::from(if delta < 0 { 9 } else { 10 }),
                delta == 0
            ))),
            "lower/exact/upper decimal power neighbor {delta}",
        );
    }
}

#[derive(Default)]
struct WorkMeter {
    spent: [u64; DIMENSION_COUNT],
}

impl BudgetMeter for WorkMeter {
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
        Ok(())
    }
}

#[test]
fn newton_charges_cumulatively_and_cannot_consume_a_verifier_reservation() {
    let root = (BigInt::from(1) << 80u32) + 17i64;
    let value = root.pow(3) + 1i64;
    let expected = Some((root, false));
    let mut measured = WorkMeter::default();
    assert_eq!(
        metered_nth_root_floor(&value, 3, &mut measured),
        Ok(expected.clone())
    );

    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let total = measured.spent[dimension.index()];
        assert!(total > 1);
        let mut limits = BudgetLimits::uniform(u64::MAX, 0);
        limits.dimensions[dimension.index()] = total;
        let mut exact_budget = Budget::new(limits);
        assert_eq!(
            metered_nth_root_floor(&value, 3, &mut exact_budget),
            Ok(expected.clone()),
        );
        assert_eq!(exact_budget.remaining(dimension), 0);
        assert!(matches!(
            metered_nth_root_floor(&value, 3, &mut exact_budget),
            Err(MeterError::Budget(BudgetError::Exhausted { dimension: refused, .. }))
                if refused == dimension
        ));

        // The protected verifier pool must not complete an underfunded generator root.
        let mut limits = BudgetLimits::uniform(u64::MAX, total);
        limits.dimensions[dimension.index()] = total - 1;
        let mut short_budget = Budget::new(limits);
        let reserved = short_budget.snapshot().verifier_pool;
        assert!(matches!(
            metered_nth_root_floor(&value, 3, &mut short_budget),
            Err(MeterError::Budget(BudgetError::Exhausted { dimension: refused, .. }))
                if refused == dimension
        ));
        assert_eq!(short_budget.snapshot().verifier_pool, reserved);
    }
}
