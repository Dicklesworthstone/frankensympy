//! Independent integer witnesses, complete bounded point enumeration, and
//! malformed-period/resource regressions for the unit-norm Pell lane.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::BigInt;
use fsym_solvers::pell::{
    MAX_PELL_PERIOD, MAX_PELL_RADICAND_BITS, MAX_PELL_SOLUTION_BITS, PellError, PellPoint,
    metered_pell_fundamentals, pell_fundamentals, verify_pell_fundamentals,
};
use num_traits::ToPrimitive;
use std::collections::BTreeSet;

fn point(x: i64, y: i64) -> PellPoint {
    PellPoint {
        x: x.into(),
        y: y.into(),
    }
}

fn decimal(value: &str) -> BigInt {
    BigInt::parse_bytes(value.as_bytes(), 10).unwrap()
}

#[test]
fn fundamental_positive_and_negative_units_match_exact_integer_witnesses() {
    let cases = [
        (2, (3, 2), Some((1, 1))),
        (3, (2, 1), None),
        (5, (9, 4), Some((2, 1))),
        (6, (5, 2), None),
        (7, (8, 3), None),
        (10, (19, 6), Some((3, 1))),
        (12, (7, 2), None),
        (13, (649, 180), Some((18, 5))),
        (17, (33, 8), Some((4, 1))),
        (19, (170, 39), None),
        (29, (9801, 1820), Some((70, 13))),
        (61, (1766319049, 226153980), Some((29718, 3805))),
    ];
    for (d, positive, negative) in cases {
        let d = BigInt::from(d);
        let result = pell_fundamentals(&d).unwrap();
        assert_eq!(result.radicand(), &d);
        assert_eq!(result.positive(), &point(positive.0, positive.1));
        assert_eq!(
            result.negative(),
            negative.map(|(x, y)| point(x, y)).as_ref()
        );
        let p = result.positive();
        assert_eq!(&p.x * &p.x - &d * &p.y * &p.y, BigInt::one());
        if let Some(p) = result.negative() {
            assert_eq!(&p.x * &p.x - &d * &p.y * &p.y, -BigInt::one());
        }
        assert_eq!(
            result.negative().is_none(),
            result.period().len().is_multiple_of(2)
        );
        assert_eq!(
            verify_pell_fundamentals(&d, result.certificate(), &mut Unbounded),
            Ok(result)
        );
    }
}

#[test]
fn large_fundamental_solution_is_not_limited_to_machine_integer_coordinates() {
    // Isolated SymPy 1.14.0 diop_DN reference; the residuals below independently
    // check the exact integer identities without radical evaluation.
    let d = BigInt::from(661);
    let expected = PellPoint {
        x: decimal("16421658242965910275055840472270471049"),
        y: decimal("638728478116949861246791167518480580"),
    };
    let negative = PellPoint {
        x: decimal("2865454435422583218"),
        y: decimal("111453260296346905"),
    };
    assert_eq!(
        &expected.x * &expected.x - &d * &expected.y * &expected.y,
        BigInt::one()
    );
    assert_eq!(
        &negative.x * &negative.x - &d * &negative.y * &negative.y,
        -BigInt::one()
    );
    let accepted = pell_fundamentals(&d).unwrap();
    assert_eq!(accepted.positive(), &expected);
    assert_eq!(accepted.negative(), Some(&negative));
}

#[test]
fn wide_exact_radicands_and_one_digit_periods_preserve_all_bits() {
    let a = BigInt::from(2).pow(512);
    let square = &a * &a;
    let d = &square + BigInt::one();
    let accepted = pell_fundamentals(&d).unwrap();
    assert_eq!(accepted.period(), &[&a + &a]);
    assert_eq!(
        accepted.negative(),
        Some(&PellPoint {
            x: a.clone(),
            y: BigInt::one()
        })
    );
    assert_eq!(
        accepted.positive(),
        &PellPoint {
            x: &square + &square + BigInt::one(),
            y: &a + &a,
        }
    );
}

fn multiply_unit(left: (u128, u128), unit: (u128, u128), d: u128) -> (u128, u128) {
    (
        left.0 * unit.0 + d * left.1 * unit.1,
        left.0 * unit.1 + left.1 * unit.0,
    )
}

#[test]
fn all_small_positive_points_equal_the_generated_integer_families() {
    // Independent exhaustive integer lattice enumeration checks both the
    // fundamental pair and the complete positive portion of each family.
    const BOUND: u128 = 1000;
    for d in 2u128..=80 {
        if d.isqrt().pow(2) == d {
            continue;
        }
        let accepted = pell_fundamentals(&BigInt::from(u64::try_from(d).unwrap())).unwrap();
        let unit = (
            accepted.positive().x.to_u128().unwrap(),
            accepted.positive().y.to_u128().unwrap(),
        );
        for norm in [1i128, -1] {
            let mut brute = BTreeSet::new();
            for y in 1..=BOUND {
                let square = (d * y * y) as i128 + norm;
                if square <= 0 {
                    continue;
                }
                let x = (square as u128).isqrt();
                if x * x == square as u128 {
                    brute.insert((x, y));
                }
            }
            let seed = if norm == 1 {
                Some(unit)
            } else {
                accepted
                    .negative()
                    .map(|p| (p.x.to_u128().unwrap(), p.y.to_u128().unwrap()))
            };
            let mut generated = BTreeSet::new();
            if let Some(mut current) = seed {
                while current.1 <= BOUND {
                    generated.insert(current);
                    current = multiply_unit(current, unit, d);
                }
            }
            assert_eq!(generated, brute, "D={d}, norm={norm}");
        }
    }
}

#[test]
fn complete_period_is_required_before_negative_pell_can_be_declared_unsolvable() {
    let d = BigInt::from(13);
    let accepted = pell_fundamentals(&d).unwrap();
    assert_eq!(accepted.period(), &[1i64, 1, 1, 1, 6].map(BigInt::from));
    let mut absent = accepted.certificate().clone();
    absent.negative = None;
    assert!(matches!(
        verify_pell_fundamentals(&d, &absent, &mut Unbounded),
        Err(PellError::InvalidCertificate(_))
    ));
    let mut truncated = accepted.certificate().clone();
    truncated.period.pop();
    truncated.negative = None;
    assert!(matches!(
        verify_pell_fundamentals(&d, &truncated, &mut Unbounded),
        Err(PellError::InvalidCertificate(_))
    ));
    let even = pell_fundamentals(&BigInt::from(7)).unwrap();
    assert!(even.negative().is_none());
    assert_eq!(even.period(), &[1i64, 1, 1, 4].map(BigInt::from));
}

#[test]
fn norm_correct_nonfundamental_powers_are_not_accepted() {
    let d = BigInt::from(2);
    let accepted = pell_fundamentals(&d).unwrap();
    let mut positive = accepted.certificate().clone();
    positive.positive = point(17, 12);
    assert_eq!(
        &positive.positive.x * &positive.positive.x
            - &d * &positive.positive.y * &positive.positive.y,
        BigInt::one()
    );
    assert!(matches!(
        verify_pell_fundamentals(&d, &positive, &mut Unbounded),
        Err(PellError::InvalidCertificate(_))
    ));
    let mut negative = accepted.certificate().clone();
    negative.negative = Some(point(7, 5));
    assert_eq!(
        BigInt::from(7).pow(2) - &d * BigInt::from(5).pow(2),
        -BigInt::one()
    );
    assert!(matches!(
        verify_pell_fundamentals(&d, &negative, &mut Unbounded),
        Err(PellError::InvalidCertificate(_))
    ));
}

#[test]
fn repeated_period_wrong_floor_and_altered_coordinates_are_rejected() {
    let d = BigInt::from(13);
    let accepted = pell_fundamentals(&d).unwrap();
    for mutation in 0..7 {
        let mut certificate = accepted.certificate().clone();
        match mutation {
            0 => {
                let repeat = certificate.period.clone();
                certificate.period.extend(repeat);
            }
            1 => certificate.integer_part += BigInt::one(),
            2 => certificate.period[0] += BigInt::one(),
            3 => *certificate.period.last_mut().unwrap() -= BigInt::one(),
            4 => certificate.positive.x += BigInt::one(),
            5 => certificate.negative.as_mut().unwrap().y += BigInt::one(),
            6 => certificate.radicand += BigInt::one(),
            _ => unreachable!(),
        }
        assert!(
            matches!(
                verify_pell_fundamentals(&d, &certificate, &mut Unbounded),
                Err(PellError::InvalidCertificate(_))
            ),
            "mutation {mutation}"
        );
    }
    let mut zero_digit = accepted.certificate().clone();
    zero_digit.period[0] = 0.into();
    assert!(matches!(
        verify_pell_fundamentals(&d, &zero_digit, &mut Unbounded),
        Err(PellError::InvalidCertificate(_))
    ));
}

#[test]
fn nonpositive_square_and_oversized_inputs_are_explicit_refusals() {
    for d in [-7, 0, 1, 4, 9, 100] {
        assert!(matches!(
            pell_fundamentals(&BigInt::from(d)),
            Err(PellError::InvalidInput(_))
        ));
    }
    let wide = BigInt::from(2).pow(MAX_PELL_RADICAND_BITS as u32);
    assert!(matches!(
        pell_fundamentals(&wide),
        Err(PellError::ResourceLimit(_))
    ));
    let d = BigInt::from(2);
    let accepted = pell_fundamentals(&d).unwrap();
    let mut long = accepted.certificate().clone();
    long.period = vec![BigInt::from(2); MAX_PELL_PERIOD + 1];
    assert!(matches!(
        verify_pell_fundamentals(&d, &long, &mut Unbounded),
        Err(PellError::ResourceLimit(_))
    ));
    let mut wide_digit = accepted.certificate().clone();
    wide_digit.period[0] = wide;
    assert!(matches!(
        verify_pell_fundamentals(&d, &wide_digit, &mut Unbounded),
        Err(PellError::ResourceLimit(_))
    ));
    let mut wide_point = accepted.certificate().clone();
    wide_point.positive.x = BigInt::from(2).pow(MAX_PELL_SOLUTION_BITS as u32);
    assert!(matches!(
        verify_pell_fundamentals(&d, &wide_point, &mut Unbounded),
        Err(PellError::ResourceLimit(_))
    ));
}

#[derive(Default)]
struct Checkpoints {
    seen: usize,
    stop: Option<usize>,
}

impl BudgetMeter for Checkpoints {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }
    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.seen += 1;
        if self.stop == Some(self.seen) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn every_generator_and_verifier_safe_point_keeps_cancellation_terminal() {
    let d = BigInt::from(2);
    let mut generator = Checkpoints::default();
    let mut verifier = Checkpoints::default();
    metered_pell_fundamentals(&d, &mut generator, &mut verifier).unwrap();
    assert!(generator.seen > 10 && verifier.seen > 10);
    for stop in 1..=generator.seen {
        let mut cancelled = Checkpoints {
            seen: 0,
            stop: Some(stop),
        };
        assert_eq!(
            metered_pell_fundamentals(&d, &mut cancelled, &mut Unbounded),
            Err(PellError::Meter(MeterError::Cancelled)),
            "generator checkpoint {stop}"
        );
    }
    for stop in 1..=verifier.seen {
        let mut cancelled = Checkpoints {
            seen: 0,
            stop: Some(stop),
        };
        assert_eq!(
            metered_pell_fundamentals(&d, &mut Unbounded, &mut cancelled),
            Err(PellError::Meter(MeterError::Cancelled)),
            "verifier checkpoint {stop}"
        );
    }
}

#[test]
fn phase_budgets_do_not_turn_incomplete_searches_into_no_solution() {
    let d = BigInt::from(61);
    let mut ordinary = Budget::new(BudgetLimits::uniform(1, 0));
    let mut unused = Checkpoints::default();
    assert!(matches!(
        metered_pell_fundamentals(&d, &mut ordinary, &mut unused),
        Err(PellError::Meter(MeterError::Budget(_)))
    ));
    assert_eq!(unused.seen, 0);
    let mut verifier = Budget::new(BudgetLimits::uniform(1, 0));
    assert!(matches!(
        metered_pell_fundamentals(&d, &mut Unbounded, &mut verifier),
        Err(PellError::Meter(MeterError::Budget(_)))
    ));
}
