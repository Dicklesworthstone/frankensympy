//! Root acceptance is checked by independent exact polynomial inequalities.
//! No floating-point or transcendental approximation supplies the reference.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BallError, BigInt, BigRational, NthRootError, RealBall};
use num_traits::{Signed, Zero};

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn interval(low: BigRational, high: BigRational) -> RealBall {
    RealBall::new((&low + &high) / q(2, 1), (high - low) / q(2, 1)).unwrap()
}

fn tolerance(bits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << bits)
}

fn check_point(value: BigRational, degree: u32, bits: u32) -> RealBall {
    let root = RealBall::exact(value.clone())
        .nth_root(degree, bits)
        .unwrap();
    let low = root.lower();
    let high = root.upper();
    assert!(low.pow(degree as i32).unwrap() <= value);
    assert!(high.pow(degree as i32).unwrap() >= value);
    assert!(root.width() <= tolerance(bits));
    if !value.is_zero() {
        // width/2^-bits <= |root|, checked without approximating that root.
        let relative_width = root.width() / tolerance(bits);
        assert!(relative_width.pow(degree as i32).unwrap() <= value.abs());
    }
    root
}

#[test]
fn exact_rational_roots_remain_exact_at_any_requested_grid() {
    for (value, degree, expected) in [
        (q(0, 1), 3, q(0, 1)),
        (q(1, 1), 37, q(1, 1)),
        (q(8, 27), 3, q(2, 3)),
        (q(-8, 27), 3, q(-2, 3)),
        (q(16, 81), 4, q(2, 3)),
        (q(-243, 32), 5, q(-3, 2)),
        (q(1, 32), 5, q(1, 2)),
    ] {
        for bits in [0, 20, u32::MAX] {
            let result = RealBall::exact(value.clone())
                .nth_root(degree, bits)
                .unwrap();
            assert_eq!(result, RealBall::exact(expected.clone()));
        }
    }
    let input = interval(q(-9, 7), q(11, 5));
    assert_eq!(input.nth_root(1, u32::MAX).unwrap(), input);
    assert_eq!(
        RealBall::from_i64(1).nth_root(u32::MAX, u32::MAX).unwrap(),
        RealBall::from_i64(1)
    );
}

#[test]
fn endpoint_polynomials_prove_inexact_roots_over_signs_and_degrees() {
    for degree in [2, 3, 4, 5, 7, 13] {
        for value in [q(2, 1), q(17, 3), q(2, 19), q(65, 64)] {
            for bits in [0, 1, 17, 80] {
                check_point(value.clone(), degree, bits);
                if !degree.is_multiple_of(2) {
                    check_point(-value.clone(), degree, bits);
                }
            }
        }
    }
}

#[test]
fn an_exact_integer_floor_root_does_not_erase_a_division_remainder() {
    // At precision zero the relative grid is 1/2. Scaling gives 65/8:
    // its integer part is the perfect cube 8, but the rational input is
    // strictly larger than 1 and must not become an exact singleton 1.
    let result = check_point(q(65, 64), 3, 0);
    assert_eq!(result.lower(), q(1, 1));
    assert_eq!(result.upper(), q(3, 2));
    assert!(!result.radius().is_zero());
}

#[test]
fn wide_intervals_keep_the_whole_monotone_image_including_zero_crossings() {
    for (input, degree, expected) in [
        (interval(q(8, 1), q(27, 1)), 3, interval(q(2, 1), q(3, 1))),
        (interval(q(-27, 1), q(8, 1)), 3, interval(q(-3, 1), q(2, 1))),
        (
            interval(q(-32, 1), q(-1, 1)),
            5,
            interval(q(-2, 1), q(-1, 1)),
        ),
        (interval(q(0, 1), q(16, 1)), 4, interval(q(0, 1), q(2, 1))),
    ] {
        assert_eq!(input.nth_root(degree, 40).unwrap(), expected);
    }
    let input = interval(q(-5, 7), q(19, 3));
    let output = input.nth_root(3, 60).unwrap();
    assert!(output.lower().pow(3).unwrap() <= input.lower());
    assert!(output.upper().pow(3).unwrap() >= input.upper());
    assert!(output.contains_zero());
    assert!(output.width() > q(2, 1));
}

#[test]
fn even_root_domain_checks_the_lower_endpoint_and_zero_degree_is_distinct() {
    for input in [
        RealBall::from_i64(-1),
        interval(q(-1, 100), q(3, 1)),
        interval(q(-1, 1), q(0, 1)),
    ] {
        for degree in [2, 4, 18] {
            assert_eq!(
                input.metered_nth_root(degree, 40, &mut Unbounded),
                Err(NthRootError::OutsideRealDomain)
            );
        }
    }
    assert_eq!(
        RealBall::from_i64(1).metered_nth_root(0, 40, &mut Unbounded),
        Err(NthRootError::ZeroDegree)
    );
}

#[test]
fn tiny_and_large_magnitudes_keep_absolute_and_relative_grid_guarantees() {
    let scale = BigInt::from(10).pow(600);
    let tiny = BigRational::new(2.into(), scale.clone());
    let large = BigRational::from_integer(BigInt::from(2) * scale);
    let small_root = check_point(tiny, 3, 80);
    assert!(small_root.lower() > BigRational::zero());
    check_point(large, 3, 80);
}

#[test]
fn four_thousand_bit_root_precision_has_exact_polynomial_witnesses() {
    let mut meter = ObservedMeter::new(None);
    let result = RealBall::from_i64(2)
        .metered_nth_root(3, 4096, &mut meter)
        .unwrap();
    assert!(result.lower().pow(3).unwrap() < q(2, 1));
    assert!(result.upper().pow(3).unwrap() > q(2, 1));
    assert!(result.width() <= tolerance(4096));
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        assert!(meter.used()[dimension.index()] > 0);
    }
}

#[test]
fn large_exact_endpoints_use_rational_recognition_without_grid_growth() {
    let expected = (BigInt::one() << 4096_u32) + BigInt::one();
    let original = RealBall::exact(BigRational::from_integer(expected.pow(3)));
    assert_eq!(
        original.nth_root(3, u32::MAX).unwrap(),
        RealBall::exact(BigRational::from_integer(expected))
    );
}

#[test]
fn impractical_inexact_grid_growth_refuses_before_constructing_it() {
    for (degree, bits) in [(3, u32::MAX), (u32::MAX, 64)] {
        assert!(matches!(
            RealBall::from_i64(2).metered_nth_root(degree, bits, &mut Unbounded),
            Err(NthRootError::Ball(BallError::ResourceLimitExceeded { .. }))
        ));
    }
}

const CALLER_LIMIT: u64 = 1_000_000_000;

struct ObservedMeter {
    budget: Budget,
    checkpoints: usize,
    cancel_at: Option<usize>,
}

impl ObservedMeter {
    fn new(cancel_at: Option<usize>) -> Self {
        Self {
            budget: Budget::new(BudgetLimits::uniform(CALLER_LIMIT, 0)),
            checkpoints: 0,
            cancel_at,
        }
    }

    fn used(&self) -> [u64; DIMENSION_COUNT] {
        let mut used = [0; DIMENSION_COUNT];
        for dimension in Dimension::ALL {
            used[dimension.index()] = CALLER_LIMIT - self.budget.remaining(dimension);
        }
        used
    }
}

impl BudgetMeter for ObservedMeter {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        BudgetMeter::charge(&mut self.budget, dimension, amount)
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        BudgetMeter::charge_batch(&mut self.budget, charges)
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
fn cancellation_at_every_endpoint_and_publication_checkpoint_returns_no_ball() {
    let input = interval(q(2, 1), q(3, 1));
    let mut baseline = ObservedMeter::new(None);
    input.metered_nth_root(3, 0, &mut baseline).unwrap();
    for stop in 1..=baseline.checkpoints {
        let mut meter = ObservedMeter::new(Some(stop));
        assert_eq!(
            input.metered_nth_root(3, 0, &mut meter),
            Err(NthRootError::Meter(MeterError::Cancelled)),
            "checkpoint {stop}"
        );
    }
    for degree in [0, 2] {
        assert_eq!(
            RealBall::from_i64(-1).metered_nth_root(degree, 0, &mut ObservedMeter::new(Some(1))),
            Err(NthRootError::Meter(MeterError::Cancelled))
        );
    }
}

#[test]
fn both_endpoints_and_publication_share_exact_caller_resource_limits() {
    let input = interval(q(2, 1), q(19, 3));
    let mut baseline = ObservedMeter::new(None);
    let expected = input.metered_nth_root(3, 12, &mut baseline).unwrap();
    let limits = BudgetLimits {
        dimensions: baseline.used(),
        verifier_pool: 0,
    };
    let mut exact = Budget::new(limits);
    assert_eq!(input.metered_nth_root(3, 12, &mut exact).unwrap(), expected);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let mut short = limits;
        short.dimensions[dimension.index()] -= 1;
        let mut meter = Budget::new(short);
        assert!(matches!(
            input.metered_nth_root(3, 12, &mut meter),
            Err(NthRootError::Meter(MeterError::Budget(_)))
        ));
        let remaining = meter.remaining(dimension);
        assert!(remaining < short.dimensions[dimension.index()]);
        assert!(input.metered_nth_root(3, 12, &mut meter).is_err());
        assert!(meter.remaining(dimension) <= remaining);
    }
}
