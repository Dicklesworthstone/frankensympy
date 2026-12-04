//! Complete checked nonreal polynomial values, including original multiplicity.
use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{BigInt, BigRational};
use fsym_solvers::complex_roots::{
    ComplexRootError, MAX_COMPLEX_ROOT_DEGREE, VerifiedComplexRoots, metered_complex_root_decimals,
    verify_complex_root_multiplicities,
};
use num_traits::Signed;

fn q(value: i64) -> BigRational {
    BigRational::from(value)
}

fn coefficients(values: &[i64]) -> Vec<BigRational> {
    values.iter().map(|&value| q(value)).collect()
}

fn solve(values: &[i64], digits: u32) -> VerifiedComplexRoots {
    metered_complex_root_decimals(
        &coefficients(values),
        digits,
        &mut Unbounded,
        &mut Unbounded,
    )
    .expect("bounded complete root composition")
}

fn width_bound(digits: u32) -> BigRational {
    BigRational::new(1.into(), BigInt::from(10).pow(digits))
}

fn parameter_multiplicities(result: &VerifiedComplexRoots) -> Vec<usize> {
    let mut values = vec![0; result.roots().len()];
    for root in result.roots() {
        values[root.parameter_index()] = root.multiplicity();
    }
    values
}

#[test]
fn imaginary_unit_roots_are_exact_without_numerical_cleanup() {
    let result = solve(&[1, 0, 1], 30);
    assert_eq!(result.coefficients(), coefficients(&[1, 0, 1]));
    assert_eq!(result.precision(), 30);
    assert_eq!(result.roots().len(), 2);
    for (root, expected) in result.roots().iter().zip([-1, 1]) {
        assert_eq!(root.multiplicity(), 1);
        assert!(!root.is_real());
        assert_eq!(root.real().decimal(), "0");
        assert_eq!(root.real().lower(), &q(0));
        assert_eq!(root.real().upper(), &q(0));
        assert_eq!(root.imaginary().lower(), &q(expected));
        assert_eq!(root.imaginary().upper(), &q(expected));
    }
}

#[test]
fn seventy_digit_nonreal_quadratic_is_bounded_by_independent_square_signs() {
    let result = solve(&[2, 0, 1], 70);
    assert_eq!(result.roots().len(), 2);
    let negative = &result.roots()[0];
    let positive = &result.roots()[1];
    assert_eq!(positive.real().decimal(), "0");
    assert_eq!(negative.real().decimal(), "0");
    assert!(
        positive
            .imaginary()
            .decimal()
            .starts_with("1.414213562373095048801688724209698078569671875376948073176679737990")
    );
    assert!(
        negative
            .imaginary()
            .decimal()
            .starts_with("-1.414213562373095048801688724209698078569671875376948073176679737990")
    );
    let low = positive.imaginary().lower();
    let high = positive.imaginary().upper();
    assert!(low > &q(0));
    assert!(low * low < q(2));
    assert!(high * high > q(2));
    assert!(high - low < width_bound(69));
    let low = negative.imaginary().lower();
    let high = negative.imaginary().upper();
    assert!(high < &q(0));
    assert!(low * low > q(2));
    assert!(high * high < q(2));
    assert!(high - low < width_bound(69));
}

#[test]
fn shifted_nonreal_roots_keep_an_exact_nonzero_real_component() {
    // (z-2)^2 + 2, independently fixing Re(z)=2 and Im(z)^2=2.
    let result = solve(&[6, -4, 1], 100);
    assert_eq!(result.roots().len(), 2);
    for root in result.roots() {
        assert_eq!(root.real().lower(), &q(2));
        assert_eq!(root.real().upper(), &q(2));
        assert!(root.imaginary().upper() - root.imaginary().lower() < width_bound(99));
    }
}

#[test]
fn irreducible_cubic_includes_both_nonreal_roots_and_the_real_root_first() {
    let result = solve(&[-2, 0, 0, 1], 30);
    assert_eq!(result.roots().len(), 3);
    assert_eq!(
        result
            .roots()
            .iter()
            .map(|r| r.multiplicity())
            .sum::<usize>(),
        3
    );
    let real = &result.roots()[0];
    assert!(real.is_real());
    assert_eq!(real.imaginary().decimal(), "0");
    assert!(
        real.real()
            .decimal()
            .starts_with("1.259921049894873164767210607")
    );
    assert!(real.real().lower().pow(3).unwrap() < q(2));
    assert!(real.real().upper().pow(3).unwrap() > q(2));
    for root in &result.roots()[1..] {
        assert!(!root.is_real());
        assert!(root.real().lower() < &q(0));
        assert!(root.real().upper() < &q(0));
        // Re(z)^3=-1/4, |Im(z)|^6=27/16 for the two nonreal cube roots of 2.
        assert!(root.real().lower().pow(3).unwrap() < BigRational::new((-1).into(), 4.into()));
        assert!(root.real().upper().pow(3).unwrap() > BigRational::new((-1).into(), 4.into()));
        let low = root
            .imaginary()
            .lower()
            .abs()
            .min(root.imaginary().upper().abs());
        let high = root
            .imaginary()
            .lower()
            .abs()
            .max(root.imaginary().upper().abs());
        assert!(low.pow(6).unwrap() < BigRational::new(27.into(), 16.into()));
        assert!(high.pow(6).unwrap() > BigRational::new(27.into(), 16.into()));
    }
    assert!(result.roots()[1].imaginary().upper() < &q(0));
    assert!(result.roots()[2].imaginary().lower() > &q(0));
}

#[test]
fn quartic_roots_cover_all_four_signed_quadrants() {
    let result = solve(&[1, 0, 0, 0, 1], 30);
    assert_eq!(result.roots().len(), 4);
    let mut quadrants = Vec::new();
    for root in result.roots() {
        assert!(!root.is_real());
        assert_eq!(root.multiplicity(), 1);
        quadrants.push((
            root.real().lower().is_positive(),
            root.imaginary().lower().is_positive(),
        ));
        for component in [root.real(), root.imaginary()] {
            let low = component.lower().abs().min(component.upper().abs());
            let high = component.lower().abs().max(component.upper().abs());
            assert!(&low * &low < BigRational::new(1.into(), 2.into()));
            assert!(&high * &high > BigRational::new(1.into(), 2.into()));
            assert!(component.upper() - component.lower() < width_bound(29));
        }
    }
    quadrants.sort();
    assert_eq!(
        quadrants,
        [(false, false), (false, true), (true, false), (true, true)]
    );
}

#[test]
fn repeated_quadratic_preserves_original_scale_and_multiplicity() {
    // 3*(z-2)^2 has discriminant zero; Q=P'/2=3*z-6 keeps the source scale.
    let original = coefficients(&[12, -12, 3]);
    let result =
        metered_complex_root_decimals(&original, 30, &mut Unbounded, &mut Unbounded).unwrap();
    assert_eq!(result.coefficients(), original);
    assert_eq!(result.roots().len(), 1);
    let root = &result.roots()[0];
    assert_eq!(root.multiplicity(), 2);
    assert!(root.is_real());
    assert_eq!(root.real().lower(), &q(2));
    assert_eq!(root.real().upper(), &q(2));
    assert_eq!(root.imaginary().decimal(), "0");
}

#[test]
fn repeated_mixed_quartic_retains_original_not_real_scheme_multiplicity() {
    // (z-2)^2 (z^2+1) = z^4-4z^3+5z^2-4z+4.
    let result = solve(&[4, -4, 5, -4, 1], 30);
    assert_eq!(result.roots().len(), 3);
    let real = &result.roots()[0];
    assert!(real.is_real());
    assert_eq!(real.real().lower(), &q(2));
    assert_eq!(real.real().upper(), &q(2));
    assert_eq!(real.multiplicity(), 2);
    for (root, imaginary) in result.roots()[1..].iter().zip([-1, 1]) {
        assert_eq!(root.real().lower(), &q(0));
        assert_eq!(root.imaginary().lower(), &q(imaginary));
        assert_eq!(root.imaginary().upper(), &q(imaginary));
        assert_eq!(root.multiplicity(), 1);
    }
    let correct = parameter_multiplicities(&result);
    let representation = result.representation().unwrap();
    verify_complex_root_multiplicities(
        result.coefficients(),
        representation,
        &correct,
        &mut Unbounded,
    )
    .unwrap();
    let mut wrong = correct.clone();
    let double = wrong.iter().position(|&m| m == 2).unwrap();
    let single = wrong.iter().position(|&m| m == 1).unwrap();
    wrong[double] = 1;
    wrong[single] = 2;
    assert!(
        verify_complex_root_multiplicities(
            result.coefficients(),
            representation,
            &wrong,
            &mut Unbounded
        )
        .is_err()
    );
}

#[test]
fn independent_composition_rejects_source_rebinding_and_omitted_roots() {
    let result = solve(&[1, 0, 1], 20);
    let representation = result.representation().unwrap();
    for other in [coefficients(&[2, 0, 1]), coefficients(&[2, 0, 2])] {
        assert!(
            verify_complex_root_multiplicities(&other, representation, &[1, 1], &mut Unbounded)
                .is_err()
        );
    }
    // Q=x^2+1 divides this P, but P has the additional root 2. The reverse
    // divisibility check must reject it before any multiplicity-sum check.
    assert!(matches!(
        verify_complex_root_multiplicities(
            &coefficients(&[-2, 1, -2, 1]),
            representation,
            &[1, 1],
            &mut Unbounded,
        ),
        Err(ComplexRootError::InvalidCertificate(
            "root source omits an original complex root"
        ))
    ));
    for wrong in [vec![], vec![2], vec![0, 2], vec![2, 2], vec![1, 1, 1]] {
        assert!(
            verify_complex_root_multiplicities(
                result.coefficients(),
                representation,
                &wrong,
                &mut Unbounded
            )
            .is_err()
        );
    }
}

#[test]
fn small_nonreal_roots_cannot_be_chopped_into_real_roots() {
    let values = [
        BigRational::new(1.into(), BigInt::from(10).pow(80)),
        q(0),
        q(1),
    ];
    let result =
        metered_complex_root_decimals(&values, 100, &mut Unbounded, &mut Unbounded).unwrap();
    let expected = BigRational::new(1.into(), BigInt::from(10).pow(40));
    assert_eq!(result.roots().len(), 2);
    for (root, sign) in result.roots().iter().zip([-1, 1]) {
        assert_eq!(root.real().decimal(), "0");
        assert!(!root.is_real());
        assert_eq!(root.imaginary().lower(), &(&expected * q(sign)));
        assert_eq!(root.imaginary().upper(), &(&expected * q(sign)));
        assert!(root.imaginary().decimal().ends_with("e-40"));
    }
}

#[test]
fn exact_large_linear_root_never_passes_through_binary64() {
    let large = BigRational::from_integer(BigInt::from(10).pow(400));
    let values = [large.clone(), q(1)];
    let result =
        metered_complex_root_decimals(&values, 100, &mut Unbounded, &mut Unbounded).unwrap();
    assert_eq!(result.roots().len(), 1);
    assert_eq!(result.roots()[0].real().lower(), &-large.clone());
    assert_eq!(result.roots()[0].real().upper(), &-large);
    assert!(result.roots()[0].real().decimal().ends_with("e400"));
    assert!(result.roots()[0].is_real());
}

#[test]
fn constants_original_trailing_zeros_and_invalid_universes_are_explicit() {
    assert_eq!(MAX_COMPLEX_ROOT_DEGREE, 4);
    let original = coefficients(&[3, 0, 0]);
    let result =
        metered_complex_root_decimals(&original, 20, &mut Unbounded, &mut Unbounded).unwrap();
    assert_eq!(result.coefficients(), original);
    assert!(result.roots().is_empty());
    assert!(result.representation().is_none());
    assert!(matches!(
        metered_complex_root_decimals(&coefficients(&[0, 0]), 20, &mut Unbounded, &mut Unbounded),
        Err(ComplexRootError::ZeroPolynomial)
    ));
    for values in [
        vec![],
        coefficients(&[1, 0, 0, 0, 0, 1]),
        vec![BigRational::from_integer(BigInt::from(1) << 4096u32), q(1)],
    ] {
        assert!(
            metered_complex_root_decimals(&values, 20, &mut Unbounded, &mut Unbounded).is_err()
        );
    }
    for precision in [0, 513, u32::MAX] {
        assert!(matches!(
            metered_complex_root_decimals(
                &coefficients(&[1, 0, 1]),
                precision,
                &mut Unbounded,
                &mut Unbounded
            ),
            Err(ComplexRootError::InvalidPrecision)
        ));
    }
}

#[test]
fn both_phase_budgets_are_terminal_and_produce_no_partial_root_set() {
    let values = coefficients(&[1, 0, 1]);
    let empty = || Budget::new(BudgetLimits::uniform(0, 0));
    assert!(metered_complex_root_decimals(&values, 30, &mut empty(), &mut Unbounded).is_err());
    assert!(metered_complex_root_decimals(&values, 30, &mut Unbounded, &mut empty()).is_err());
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
fn cancellation_at_early_middle_and_final_boundaries_returns_no_partial_roots() {
    let values = coefficients(&[1, 0, 1]);
    let mut generator = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    let mut verifier = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    metered_complex_root_decimals(&values, 8, &mut generator, &mut verifier).unwrap();
    for (generator_phase, total) in [(true, generator.checkpoints), (false, verifier.checkpoints)] {
        assert!(total > 2);
        for stop in [1, total / 2, total] {
            let mut meter = StopAt {
                checkpoints: 0,
                stop,
            };
            let result = if generator_phase {
                metered_complex_root_decimals(&values, 8, &mut meter, &mut Unbounded)
            } else {
                metered_complex_root_decimals(&values, 8, &mut Unbounded, &mut meter)
            };
            assert!(result.is_err());
            assert_eq!(meter.checkpoints, stop);
        }
    }
}
