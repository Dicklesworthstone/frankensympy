//! Root-size admission must permit useful exact work without weakening its resource limits.

use fsym_bigint::{BigInt, metered_sqrt_floor, sqrt_floor};
use fsym_budget::{Budget, BudgetError, BudgetLimits, Dimension, MeterError};

fn root_budget() -> Budget {
    let mut limits = BudgetLimits::uniform(1_000_000, 0);
    limits.dimensions[Dimension::MemoryBytes.index()] = 4 * 1024 * 1024;
    limits.dimensions[Dimension::AllocationCount.index()] = 8192;
    Budget::new(limits)
}

#[test]
fn large_square_boundaries_fit_the_existing_exact_source_budget() {
    // These are independently constructed roots, including both sides of limb boundaries.
    // Starting Newton at the radicand spends the budget on repeated halvings before reaching
    // the root's magnitude; starting at a bit-length upper bound admits every case.
    for bits in [31, 32, 63, 64, 127, 128, 255, 256, 511] {
        for offset in [-1_i64, 0, 1, 17] {
            let root = (BigInt::from(1) << bits) + offset;
            let square = &root * &root;
            for delta in [-1_i64, 0, 1] {
                let radicand = &square + delta;
                let expected = if delta < 0 {
                    &root - 1_i64
                } else {
                    root.clone()
                };
                assert_eq!(
                    metered_sqrt_floor(&radicand, &mut root_budget()),
                    Ok(Some(expected.clone())),
                    "root bits={bits}, offset={offset}, square delta={delta}"
                );
                assert_eq!(sqrt_floor(&radicand), Some(expected));
            }
        }
    }
}

#[test]
fn floor_bound_handles_every_small_nonsquare_and_newton_two_cycle() {
    let mut expected = 0_i64;
    for radicand in 0_i64..=4096 {
        if (expected + 1) * (expected + 1) <= radicand {
            expected += 1;
        }
        assert_eq!(
            metered_sqrt_floor(&BigInt::from(radicand), &mut root_budget()),
            Ok(Some(BigInt::from(expected))),
            "radicand={radicand}"
        );
    }
}

#[test]
fn initial_root_bound_obeys_compute_memory_and_allocation_admission() {
    let radicand = (BigInt::from(1) << 1024) + 17_i64;
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let mut limits = BudgetLimits::uniform(u64::MAX, 0);
        limits.dimensions[dimension.index()] = 0;
        let mut budget = Budget::new(limits);
        assert!(matches!(
            metered_sqrt_floor(&radicand, &mut budget),
            Err(MeterError::Budget(BudgetError::Exhausted { dimension: refused, .. }))
                if refused == dimension
        ));
    }
}
