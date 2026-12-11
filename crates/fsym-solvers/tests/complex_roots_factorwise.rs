//! Exact factor composition extends complex decimals beyond four distinct roots.
use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{BigInt, BigRational, Symbol};
use fsym_polys::{CompleteFactorTerm, CompleteFactorization, UnivariatePoly};
use fsym_solvers::complex_roots::{
    ComplexRootError, MAX_COMPLEX_ROOT_FACTOR_BITS, VerifiedComplexRoots,
    metered_complex_root_decimals, verify_complex_root_factorization,
};
use num_traits::Zero;

fn q(value: i64) -> BigRational {
    BigRational::from(value)
}

fn coefficients(values: &[i64]) -> Vec<BigRational> {
    values.iter().map(|&value| q(value)).collect()
}

// Fixture convolution is independent of native factorization and division.
fn product(left: &[BigRational], right: &[BigRational]) -> Vec<BigRational> {
    let mut result = vec![q(0); left.len() + right.len() - 1];
    for (i, a) in left.iter().enumerate() {
        for (j, b) in right.iter().enumerate() {
            result[i + j] = &result[i + j] + a * b;
        }
    }
    result
}

fn quadratic_product(exponents: [usize; 3]) -> Vec<BigRational> {
    let mut result = vec![q(1)];
    for (constant, exponent) in [1, 2, 3].into_iter().zip(exponents) {
        for _ in 0..exponent {
            result = product(&result, &coefficients(&[constant, 0, 1]));
        }
    }
    result
}

fn solve(values: &[BigRational], digits: u32) -> VerifiedComplexRoots {
    metered_complex_root_decimals(values, digits, &mut Unbounded, &mut Unbounded)
        .expect("complete bounded factorwise roots")
}

fn assert_quadratic_roots(result: &VerifiedComplexRoots, exponents: [usize; 3]) {
    assert_eq!(result.roots().len(), 6);
    assert_eq!(result.representations().len(), 3);
    assert!(result.representation().is_none());
    assert_eq!(
        result
            .roots()
            .iter()
            .map(|root| root.multiplicity())
            .sum::<usize>(),
        2 * exponents.iter().sum::<usize>()
    );
    for root in result.roots() {
        let component = &result.representations()[root.representation_index()];
        let constant = component.coefficients()[0].clone();
        let index = [q(1), q(2), q(3)]
            .iter()
            .position(|value| value == &constant)
            .unwrap();
        assert_eq!(component.coefficients(), [constant.clone(), q(0), q(1)]);
        assert_eq!(component.multiplicity(), exponents[index]);
        assert_eq!(root.multiplicity(), exponents[index]);
        assert_eq!(root.real().decimal(), "0");
        assert!(root.real().lower().is_zero() && root.real().upper().is_zero());
        assert_eq!(root.imaginary().index(), root.parameter_index());
        assert_eq!(
            root.imaginary().defining_polynomial(),
            component.representation().eliminant()
        );
        let low = root.imaginary().lower();
        let high = root.imaginary().upper();
        if low > &q(0) {
            assert!(low * low <= constant && high * high >= constant);
        } else {
            assert!(high < &q(0));
            assert!(low * low >= constant && high * high <= constant);
        }
        assert!(
            high - low < BigRational::new(1.into(), BigInt::from(10).pow(result.precision() - 1))
        );
    }
}

#[test]
fn three_quadratic_factors_have_six_complete_high_precision_nonreal_roots() {
    let original = quadratic_product([1, 1, 1]);
    let result = solve(&original, 70);
    assert_eq!(result.coefficients(), original);
    assert_quadratic_roots(&result, [1, 1, 1]);
    assert!(
        result.roots()[0]
            .imaginary()
            .decimal()
            .starts_with("-1.732050807568877293527446341505872366942805253810380628055806979451")
    );
    assert!(
        result.roots()[1]
            .imaginary()
            .decimal()
            .starts_with("-1.414213562373095048801688724209698078569671875376948073176679737990")
    );
    assert_eq!(result.roots()[2].imaginary().lower(), &q(-1));
    assert_eq!(result.roots()[3].imaginary().lower(), &q(1));
}

#[test]
fn factorwise_original_multiplicities_survive_degree_sixty_four() {
    for exponents in [[2, 3, 2], [16, 8, 8]] {
        let original = quadratic_product(exponents);
        let result = solve(&original, 20);
        assert_eq!(result.coefficients(), original);
        assert_quadratic_roots(&result, exponents);
    }
}

#[test]
fn reducible_quintic_and_mixed_quartic_keep_complete_real_first_output() {
    let source = product(
        &coefficients(&[-2, 1]),
        &product(&coefficients(&[1, 0, 1]), &coefficients(&[2, 0, 1])),
    );
    let quintic = solve(&source, 30);
    assert_eq!(quintic.roots().len(), 5);
    assert_eq!(quintic.representations().len(), 3);
    assert_eq!(quintic.roots()[0].real().lower(), &q(2));
    assert!(quintic.roots()[0].is_real());
    assert!(quintic.roots().iter().skip(1).all(|root| !root.is_real()));
    let source = product(&coefficients(&[-2, 1]), &coefficients(&[1, 0, 0, 0, 1]));
    let mixed = solve(&source, 30);
    assert_eq!(mixed.roots().len(), 5);
    assert_eq!(mixed.roots()[0].real().lower(), &q(2));
    assert!(mixed.roots()[0].is_real());
    assert!(mixed.roots().iter().skip(1).all(|root| !root.is_real()));
}

#[test]
fn factorwise_nested_rur_limits_remain_terminal() {
    // Its degree-four cyclotomic factor reaches the existing bounded FGLM
    // limit. Factoring does not authorize a larger or fresh subproblem budget.
    let error = metered_complex_root_decimals(
        &coefficients(&[1, 0, 0, 0, 0, 1]),
        30,
        &mut Unbounded,
        &mut Unbounded,
    )
    .unwrap_err();
    assert!(matches!(error, ComplexRootError::System(_)));
    assert!(error.to_string().contains("budget exhausted"));
}

#[test]
fn nonmonic_rational_factor_product_retains_original_scale_and_coefficients() {
    let mut source = product(&coefficients(&[1, 0, 3]), &coefficients(&[1, 0, 2]));
    source = product(&source, &coefficients(&[1, 0, 1]));
    for value in &mut source {
        *value = value.clone() / q(-7);
    }
    let result = solve(&source, 30);
    assert_eq!(result.coefficients(), source);
    assert_eq!(result.roots().len(), 6);
    for root in result.roots() {
        let factor = &result.representations()[root.representation_index()];
        assert_eq!(factor.coefficients().last(), Some(&q(1)));
        assert_eq!(root.real().decimal(), "0");
        assert_eq!(root.multiplicity(), 1);
    }
}

fn proposal(variable: &Symbol, exponents: [usize; 3]) -> CompleteFactorization {
    CompleteFactorization {
        scale: q(1),
        factors: [1, 2, 3]
            .into_iter()
            .zip(exponents)
            .map(|(constant, multiplicity)| CompleteFactorTerm {
                poly: UnivariatePoly::new(variable.clone(), coefficients(&[constant, 0, 1])),
                multiplicity,
                irreducibility: None,
            })
            .collect(),
    }
}

#[test]
fn reference_factor_verifier_rejects_product_exponent_scale_and_generator_mutants() {
    let variable = Symbol::new("factor_source");
    let original = quadratic_product([1, 2, 3]);
    let correct = proposal(&variable, [1, 2, 3]);
    verify_complex_root_factorization(&original, &variable, &correct, &mut Unbounded).unwrap();
    let mut wrong_product = correct.clone();
    wrong_product.factors[0].poly.coeffs[0] = q(4);
    let mut wrong_exponents = correct.clone();
    wrong_exponents.factors[0].multiplicity = 2;
    wrong_exponents.factors[1].multiplicity = 1;
    let mut wrong_scale = correct.clone();
    wrong_scale.scale = q(2);
    let mut wrong_generator = correct.clone();
    wrong_generator.factors[0].poly.gen_sym = Symbol::new("different_generator");
    let mut zero_exponent = correct.clone();
    zero_exponent.factors[0].multiplicity = 0;
    let mut oversized_exponent = correct.clone();
    oversized_exponent.factors[0].multiplicity = usize::MAX;
    let mut omitted = correct.clone();
    omitted.factors.pop();
    for mutant in [
        wrong_product,
        wrong_exponents,
        wrong_scale,
        wrong_generator,
        zero_exponent,
        oversized_exponent,
        omitted,
    ] {
        assert!(
            verify_complex_root_factorization(&original, &variable, &mutant, &mut Unbounded)
                .is_err()
        );
    }
}

#[test]
fn factor_generator_names_are_bounded_before_comparison_or_copy() {
    let original = quadratic_product([1, 1, 1]);
    let boundary = Symbol::new("x".repeat(1024));
    verify_complex_root_factorization(
        &original,
        &boundary,
        &proposal(&boundary, [1, 1, 1]),
        &mut Unbounded,
    )
    .unwrap();
    let variable = Symbol::new("source");
    let oversized = Symbol::new("x".repeat(1025));
    let accepted = proposal(&variable, [1, 1, 1]);
    assert!(matches!(
        verify_complex_root_factorization(&original, &oversized, &accepted, &mut Unbounded),
        Err(ComplexRootError::ResourceLimit(
            "factor generator name exceeds 1024 bytes"
        ))
    ));
    let mut oversized_factor = accepted;
    oversized_factor.factors[0].poly.gen_sym = oversized;
    assert!(matches!(
        verify_complex_root_factorization(&original, &variable, &oversized_factor, &mut Unbounded),
        Err(ComplexRootError::ResourceLimit(
            "factor generator name exceeds 1024 bytes"
        ))
    ));
}

#[test]
fn exact_product_alone_cannot_admit_overlapping_or_repeated_factor_roots() {
    let variable = Symbol::new("overlap_source");
    let mut overlap = proposal(&variable, [1, 1, 1]);
    overlap.factors[1] = overlap.factors[0].clone();
    // The product and weighted degree are correct; only pairwise coprimality
    // distinguishes this malformed multiplicity certificate.
    let original = quadratic_product([2, 0, 1]);
    assert!(matches!(
        verify_complex_root_factorization(&original, &variable, &overlap, &mut Unbounded),
        Err(ComplexRootError::InvalidCertificate(
            "factors are not square-free and pairwise coprime"
        ))
    ));
    let repeated = CompleteFactorization {
        scale: q(1),
        factors: vec![CompleteFactorTerm {
            poly: UnivariatePoly::new(variable.clone(), coefficients(&[1, 0, 2, 0, 1])),
            multiplicity: 1,
            irreducibility: None,
        }],
    };
    assert!(matches!(
        verify_complex_root_factorization(
            &coefficients(&[1, 0, 2, 0, 1]),
            &variable,
            &repeated,
            &mut Unbounded
        ),
        Err(ComplexRootError::InvalidCertificate(
            "factors are not square-free and pairwise coprime"
        ))
    ));
}

#[test]
fn factorwise_coefficient_bound_does_not_reduce_the_unsplit_input_bound() {
    assert_eq!(MAX_COMPLEX_ROOT_FACTOR_BITS, 2048);
    let scale = BigRational::from_integer(BigInt::from(1) << 2048u32);
    let original: Vec<_> = quadratic_product([1, 1, 1])
        .into_iter()
        .map(|value| value * &scale)
        .collect();
    assert!(matches!(
        metered_complex_root_decimals(&original, 20, &mut Unbounded, &mut Unbounded),
        Err(ComplexRootError::ResourceLimit(
            "factorwise input coefficient exceeds 2048 bits"
        ))
    ));
    let low_degree = vec![scale.clone(), q(0), scale];
    let low = solve(&low_degree, 20);
    assert_eq!(low.roots().len(), 2);
    assert!(low.representation().is_some());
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
fn factorwise_cancellation_after_completed_components_never_publishes_partial_roots() {
    let original = quadratic_product([1, 1, 1]);
    let mut generator = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    let mut verifier = StopAt {
        checkpoints: 0,
        stop: usize::MAX,
    };
    metered_complex_root_decimals(&original, 8, &mut generator, &mut verifier).unwrap();
    for (generation, total) in [(true, generator.checkpoints), (false, verifier.checkpoints)] {
        for stop in [total / 2, total - 1, total] {
            let mut meter = StopAt {
                checkpoints: 0,
                stop,
            };
            let result = if generation {
                metered_complex_root_decimals(&original, 8, &mut meter, &mut Unbounded)
            } else {
                metered_complex_root_decimals(&original, 8, &mut Unbounded, &mut meter)
            };
            assert!(result.is_err());
            assert_eq!(meter.checkpoints, stop);
        }
    }
}

#[test]
fn factorwise_exact_global_phase_budgets_succeed_and_one_short_refuses() {
    let original = quadratic_product([1, 1, 1]);
    let unlimited = || Budget::new(BudgetLimits::uniform(u64::MAX, 0));
    let mut generator = unlimited();
    let mut verifier = unlimited();
    metered_complex_root_decimals(&original, 8, &mut generator, &mut verifier).unwrap();
    let mut generation_limits = BudgetLimits::uniform(u64::MAX, 0);
    let mut verification_limits = BudgetLimits::uniform(u64::MAX, 0);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        generation_limits.dimensions[dimension.index()] = u64::MAX - generator.remaining(dimension);
        verification_limits.dimensions[dimension.index()] =
            u64::MAX - verifier.remaining(dimension);
    }
    let exact = metered_complex_root_decimals(
        &original,
        8,
        &mut Budget::new(generation_limits),
        &mut Budget::new(verification_limits),
    )
    .unwrap();
    assert_eq!(exact.roots().len(), 6);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        for generation in [true, false] {
            let mut limits = if generation {
                generation_limits
            } else {
                verification_limits
            };
            limits.dimensions[dimension.index()] -= 1;
            let mut short = Budget::new(limits);
            let result = if generation {
                metered_complex_root_decimals(&original, 8, &mut short, &mut unlimited())
            } else {
                metered_complex_root_decimals(&original, 8, &mut unlimited(), &mut short)
            };
            assert!(
                result.is_err(),
                "one-short {dimension} in generation={generation}"
            );
        }
    }
}
