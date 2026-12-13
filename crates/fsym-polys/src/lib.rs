//! # fsym-polys
//!
//! Polynomial algebra, polynomial rings, multivariate sparse representations,
//! polynomial identity testing (PIT), and verified identity certificates (WS08).

#![forbid(unsafe_code)]

pub mod checked_groebner;
pub mod composition;
pub mod division;
pub mod evaluation;
pub mod factorization;
pub mod fglm;
pub mod finite_field;
pub mod finite_field_arithmetic;
pub mod finite_field_element_source;
pub mod finite_field_evaluation;
pub mod finite_field_fglm;
pub mod finite_field_groebner;
pub mod finite_field_ideal;
pub mod finite_field_ideal_inverse;
pub mod finite_field_ideal_quotient;
pub mod finite_field_multivariate;
pub mod finite_field_multivariate_elimination;
pub mod finite_field_multivariate_gcd;
pub mod finite_field_multivariate_source;
pub mod finite_field_multivariate_square_free;
pub mod finite_field_quotient_algebra;
pub mod finite_field_quotient_minpoly;
pub mod finite_field_radical;
pub mod finite_field_recursive_division;
mod finite_field_resultant;
pub mod finite_field_source;
pub mod finite_field_syzygy;
pub mod gcd;
pub mod groebner;
pub mod hilbert;
pub mod ideal;
pub mod ideal_inverse;
pub mod ideal_quotient;
pub mod identity;
pub mod interpolation;
pub mod multifactor;
pub mod multivariate;
pub mod multivariate_gcd;
pub mod multivariate_square_free;
pub mod pseudo_division;
pub mod quotient_algebra;
pub mod quotient_minpoly;
pub mod radical;
pub mod rational;
pub mod rational_cancel;
pub mod recursive_division;
pub mod syzygy;
pub mod univariate;

pub use checked_groebner::*;
pub use composition::*;
pub use division::*;
pub use evaluation::*;
pub use factorization::*;
pub use fglm::*;
pub use finite_field::*;
pub use finite_field_arithmetic::*;
pub use finite_field_element_source::{
    PrimeFieldElementSourceError, VerifiedPrimeFieldElementSource,
    checked_prime_field_element_source, verify_prime_field_element_source,
};
pub use finite_field_evaluation::*;
pub use finite_field_fglm::*;
pub use finite_field_groebner::{
    PrimeFieldGroebnerCertificate, PrimeFieldGroebnerSPairCertificate,
    VerifiedPrimeFieldGroebnerBasis, bounded_prime_field_groebner_certificate,
    checked_prime_field_groebner_basis, checked_prime_field_groebner_reduction,
    verify_prime_field_groebner_certificate,
};
pub use finite_field_ideal::*;
pub use finite_field_ideal_inverse::*;
pub use finite_field_ideal_quotient::*;
pub use finite_field_multivariate::*;
pub use finite_field_multivariate_elimination::*;
pub use finite_field_multivariate_gcd::*;
pub use finite_field_multivariate_source::{
    VerifiedPrimeFieldMultivariateSource, checked_prime_field_multivariate_source,
    verify_prime_field_multivariate_source,
};
pub use finite_field_multivariate_square_free::*;
pub use finite_field_quotient_algebra::*;
pub use finite_field_quotient_minpoly::*;
pub use finite_field_radical::*;
pub use finite_field_recursive_division::{
    PrimeFieldRecursiveDivisionCertificate, VerifiedPrimeFieldRecursiveDivision,
    bounded_prime_field_recursive_division_certificate, checked_prime_field_recursive_division,
    verify_prime_field_recursive_division,
};
pub use finite_field_source::*;
pub use finite_field_syzygy::*;
pub use gcd::*;
pub use groebner::*;
pub use ideal::*;
pub use ideal_inverse::*;
pub use ideal_quotient::*;
pub use identity::*;
pub use interpolation::*;
pub use multifactor::*;
pub use multivariate::*;
pub use multivariate_gcd::*;
pub use multivariate_square_free::*;
pub use pseudo_division::*;
pub use quotient_algebra::*;
pub use quotient_minpoly::*;
pub use radical::*;
pub use rational::*;
pub use rational_cancel::*;
pub use recursive_division::*;
pub use syzygy::*;
pub use univariate::*;

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PolyError {
    #[error("Division by zero polynomial")]
    DivisionByZero,
    #[error("Incompatible polynomial ring generators: expected {0}, got {1}")]
    IncompatibleGenerators(String, String),
    #[error("Non-polynomial expression: {0}")]
    NonPolynomialExpression(String),
    #[error("Polynomial identity verification failed: {0}")]
    IdentityCheckFailed(String),
    #[error("General polynomial error: {0}")]
    General(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_assumptions::ImmutableAssumptionsSnapshot;
    use fsym_budget::{
        Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
    };
    use fsym_core::{BigInt, BigRational, Expr, Symbol};
    use fsym_proof_kernel::verify_derivation_independent;
    use num_traits::{One, Zero};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[derive(Debug, Default)]
    struct EvaluationTestMeter {
        dimensions: [u64; DIMENSION_COUNT],
        checkpoints: usize,
        cancel_at: Option<usize>,
    }

    impl EvaluationTestMeter {
        fn cancelling_at(checkpoint: usize) -> Self {
            Self {
                cancel_at: Some(checkpoint),
                ..Self::default()
            }
        }
    }

    impl BudgetMeter for EvaluationTestMeter {
        fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
            self.dimensions[dimension.index()] = self.dimensions[dimension.index()]
                .checked_add(amount)
                .expect("test meter charge must remain representable");
            Ok(())
        }

        fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
            for &(dimension, amount) in charges {
                self.charge(dimension, amount)?;
            }
            Ok(())
        }

        fn checkpoint(&mut self) -> Result<(), MeterError> {
            self.checkpoints = self.checkpoints.saturating_add(1);
            if self.cancel_at == Some(self.checkpoints) {
                Err(MeterError::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn test_univariate_div_rem_identity() {
        let x = Symbol::new("x");
        // A(x) = 2*x^3 + 3*x^2 + x + 5
        let a = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(5)),
                BigRational::from_integer(BigInt::from(1)),
                BigRational::from_integer(BigInt::from(3)),
                BigRational::from_integer(BigInt::from(2)),
            ],
        );
        // B(x) = x + 1
        let b = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(1)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );

        let (q, r) = a.div_rem(&b).unwrap();
        // Check A = Q * B + R
        let q_times_b = q.mul(&b).unwrap();
        let reconstructed = q_times_b.add(&r).unwrap();
        assert_eq!(reconstructed, a);
    }

    #[test]
    fn test_univariate_integrate_and_discriminant() {
        let x = Symbol::new("x");
        // P(x) = 3*x^2 + 2*x + 1
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(1)),
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(3)),
            ],
        );

        // int P(x) dx + 5 = x^3 + x^2 + x + 5
        let int_p = p
            .integrate(BigRational::from_integer(BigInt::from(5)))
            .unwrap();
        assert_eq!(
            int_p.coeffs,
            vec![
                BigRational::from_integer(BigInt::from(5)),
                BigRational::from_integer(BigInt::from(1)),
                BigRational::from_integer(BigInt::from(1)),
                BigRational::from_integer(BigInt::from(1)),
            ]
        );
        // derivative of integral is original polynomial
        assert_eq!(int_p.derivative(), p);

        // Discriminant of 3*x^2 + 2*x + 1 is 2^2 - 4*(3)*(1) = 4 - 12 = -8
        let disc = p.discriminant().unwrap();
        assert_eq!(disc, BigRational::from_integer(BigInt::from(-8)));

        // Discriminant of x^2 - 5*x + 6 is (-5)^2 - 4*(1)*(6) = 25 - 24 = 1
        let p2 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(6)),
                BigRational::from_integer(BigInt::from(-5)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );
        assert_eq!(p2.discriminant().unwrap(), BigRational::one());

        // Discriminant of x^3 - x = x*(x-1)*(x+1) is 4
        let p_cubic = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::zero(),
                BigRational::from_integer(BigInt::from(-1)),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        assert_eq!(
            p_cubic.discriminant().unwrap(),
            BigRational::from_integer(BigInt::from(4))
        );

        // Discriminant of (x-1)^2 * (x+2) = x^3 - 3*x + 2 is 0 (repeated root)
        let p_rep = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        assert_eq!(p_rep.discriminant().unwrap(), BigRational::zero());

        // Constant polynomial (degree 0) and zero polynomial have discriminant 0 matching SymPy
        let p_const =
            UnivariatePoly::new(x.clone(), vec![BigRational::from_integer(BigInt::from(5))]);
        assert_eq!(p_const.discriminant().unwrap(), BigRational::zero());
        let p_zero = UnivariatePoly::zero(x);
        assert_eq!(p_zero.discriminant().unwrap(), BigRational::zero());
    }

    #[test]
    fn test_multivariate_product_and_derivatives() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // P(x, y) = x^2 + 2*x*y + y^2
        let expr = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(2))),
            Expr::Mul(vec![
                Expr::from_i64(2),
                Expr::Sym(x.clone()),
                Expr::Sym(y.clone()),
            ]),
            Expr::Pow(Arc::new(Expr::Sym(y.clone())), Arc::new(Expr::from_i64(2))),
        ]);

        let poly = MultivariatePoly::from_expr(&expr, &gens).unwrap();
        assert_eq!(poly.total_degree(), Some(2));
        assert_eq!(poly.degree_in(0), 2);
        assert_eq!(poly.degree_in(1), 2);

        // ∂P/∂x = 2*x + 2*y
        let d_dx = poly.derivative(0).unwrap();
        assert_eq!(d_dx.total_degree(), Some(1));

        // Evaluate at x=3, y=4 -> (3+4)^2 = 49
        let eval_pt = vec![
            BigRational::from_integer(BigInt::from(3)),
            BigRational::from_integer(BigInt::from(4)),
        ];
        let val = poly.eval(&eval_pt).unwrap();
        assert_eq!(val, BigRational::from_integer(BigInt::from(49)));

        // Positive powers of zero remain ordinary polynomial evaluation,
        // even though negative powers of zero are rejected by BigRational.
        let zero_pt = vec![BigRational::zero(), BigRational::zero()];
        assert_eq!(poly.eval(&zero_pt).unwrap(), BigRational::zero());
    }

    #[test]
    fn test_multivariate_from_expr_constant_division() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // (x + y) / 2 = (x + y) * 2^(-1)
        let expr = Expr::Mul(vec![
            Expr::Add(vec![Expr::Sym(x), Expr::Sym(y)]),
            Expr::Pow(Arc::new(Expr::from_i64(2)), Arc::new(Expr::from_i64(-1))),
        ]);
        let poly = MultivariatePoly::from_expr(&expr, &gens).unwrap();
        assert_eq!(poly.total_degree(), Some(1));

        // Evaluate at x=3, y=5 -> (3+5)/2 = 4
        let eval_pt = vec![
            BigRational::from_integer(BigInt::from(3)),
            BigRational::from_integer(BigInt::from(5)),
        ];
        let val = poly.eval(&eval_pt).unwrap();
        assert_eq!(val, BigRational::from_integer(BigInt::from(4)));
    }

    #[test]
    fn metered_multivariate_evaluation_matches_exact_result_and_honors_every_budget() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let generators = vec![x.clone(), y.clone()];
        let expression = Expr::Add(vec![
            Expr::Mul(vec![
                Expr::from_i64(3),
                Expr::Pow(Arc::new(Expr::Sym(x)), Arc::new(Expr::from_i64(5))),
                Expr::Pow(Arc::new(Expr::Sym(y)), Arc::new(Expr::from_i64(2))),
            ]),
            Expr::from_i64(-7),
        ]);
        let polynomial = MultivariatePoly::from_expr(&expression, &generators).unwrap();
        let point = [
            BigRational::from_integer(BigInt::from(2)),
            BigRational::from_integer(BigInt::from(-3)),
        ];
        let expected = BigRational::from_integer(BigInt::from(857));

        let mut measured = EvaluationTestMeter::default();
        assert_eq!(
            polynomial.metered_eval(&point, &mut measured).unwrap(),
            expected
        );
        assert!(measured.checkpoints > 0);
        assert_eq!(measured.dimensions[Dimension::DepthLimit.index()], 0);
        assert_eq!(measured.dimensions[Dimension::RandomDraws.index()], 0);

        let exact_limits = BudgetLimits {
            dimensions: measured.dimensions,
            verifier_pool: 0,
        };
        let mut exact = Budget::new(exact_limits);
        assert_eq!(
            polynomial.metered_eval(&point, &mut exact).unwrap(),
            expected
        );
        for dimension in Dimension::ALL {
            assert_eq!(exact.remaining(dimension), 0);
        }

        for dimension in Dimension::ALL {
            let used = measured.dimensions[dimension.index()];
            if used == 0 {
                continue;
            }
            let mut short_limits = exact_limits;
            short_limits.dimensions[dimension.index()] = used - 1;
            let mut short = Budget::new(short_limits);
            assert!(matches!(
                polynomial.metered_eval(&point, &mut short),
                Err(PolyError::General(message))
                    if message.contains(&format!("budget exhausted for {dimension}"))
            ));
        }

        let mut terminal_cancelled = EvaluationTestMeter::cancelling_at(measured.checkpoints);
        assert!(matches!(
            polynomial.metered_eval(&point, &mut terminal_cancelled),
            Err(PolyError::General(message)) if message.contains("region cancelled")
        ));
    }

    #[test]
    fn multivariate_evaluation_refuses_extreme_growth_and_unsupported_exponents() {
        let x = Symbol::new("x");
        let mut extreme_terms = BTreeMap::new();
        extreme_terms.insert(vec![i32::MAX.unsigned_abs()], BigRational::one());
        let extreme = MultivariatePoly::new(vec![x.clone()], extreme_terms).unwrap();
        let two = [BigRational::from_integer(BigInt::from(2))];
        assert!(matches!(
            extreme.eval(&two),
            Err(PolyError::General(message)) if message.contains("budget exhausted")
        ));

        let mut unsupported_terms = BTreeMap::new();
        unsupported_terms.insert(vec![i32::MAX.unsigned_abs() + 1], BigRational::one());
        let unsupported = MultivariatePoly::new(vec![x], unsupported_terms).unwrap();
        let mut meter = Budget::new(BudgetLimits::uniform(u64::MAX, 0));
        assert_eq!(
            unsupported.metered_eval(&two, &mut meter),
            Err(PolyError::General(
                "polynomial evaluation exponent exceeds the supported i32 range".to_string()
            ))
        );
    }

    #[test]
    fn test_schwartz_zippel_detects_non_identity_with_witness() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // P = x * y - (x + y)  (not identically zero)
        let expr = Expr::Add(vec![
            Expr::Mul(vec![Expr::Sym(x.clone()), Expr::Sym(y.clone())]),
            Expr::Mul(vec![Expr::from_i64(-1), Expr::Sym(x.clone())]),
            Expr::Mul(vec![Expr::from_i64(-1), Expr::Sym(y.clone())]),
        ]);

        let poly = MultivariatePoly::from_expr(&expr, &gens).unwrap();
        let witness = schwartz_zippel_test(&poly, 10, 42).unwrap();
        assert!(
            witness.is_some(),
            "Schwartz-Zippel must find non-zero witness"
        );
        let w = witness.unwrap();
        assert_eq!(poly.eval(&w.point).unwrap(), w.evaluated_value);
    }

    #[test]
    fn test_verified_polynomial_identity_certificate() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];
        let context = Arc::new(ImmutableAssumptionsSnapshot::empty());
        let mut meter = Unbounded;

        // (x + y)^2
        let lhs = Expr::Pow(
            Arc::new(Expr::Add(vec![Expr::Sym(x.clone()), Expr::Sym(y.clone())])),
            Arc::new(Expr::from_i64(2)),
        );

        // x^2 + 2*x*y + y^2
        let rhs = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(2))),
            Expr::Mul(vec![
                Expr::from_i64(2),
                Expr::Sym(x.clone()),
                Expr::Sym(y.clone()),
            ]),
            Expr::Pow(Arc::new(Expr::Sym(y.clone())), Arc::new(Expr::from_i64(2))),
        ]);

        let envelope = verify_polynomial_identity(
            &lhs,
            &rhs,
            &gens,
            &context,
            fsym_id::ReceiptId::new(1).unwrap(),
            &mut meter,
        )
        .unwrap();
        assert!(
            verify_derivation_independent(envelope.derivation.as_ref().unwrap(), &context).is_ok()
        );
    }

    #[test]
    fn test_negative_corpus_identity_refusal() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];
        let context = Arc::new(ImmutableAssumptionsSnapshot::empty());
        let mut meter = Unbounded;

        // x + y != x * y
        let lhs = Expr::Add(vec![Expr::Sym(x.clone()), Expr::Sym(y.clone())]);
        let rhs = Expr::Mul(vec![Expr::Sym(x.clone()), Expr::Sym(y.clone())]);

        let res = verify_polynomial_identity(
            &lhs,
            &rhs,
            &gens,
            &context,
            fsym_id::ReceiptId::new(2).unwrap(),
            &mut meter,
        );
        assert!(matches!(res, Err(PolyError::IdentityCheckFailed(_))));
    }

    #[test]
    fn multivariate_conversion_refuses_exponents_that_do_not_fit_u32() {
        let x = Symbol::new("x");
        let exponent = BigInt::from(u64::from(u32::MAX) + 1);
        let expr = Expr::Pow(
            Arc::new(Expr::Sym(x.clone())),
            Arc::new(Expr::Integer(exponent)),
        );

        assert!(matches!(
            MultivariatePoly::from_expr(&expr, &[x]),
            Err(PolyError::NonPolynomialExpression(_))
        ));
    }

    #[test]
    fn verified_identity_refuses_duplicate_generators() {
        let x = Symbol::new("x");
        let expr = Expr::Sym(x.clone());
        let context = Arc::new(ImmutableAssumptionsSnapshot::empty());

        assert!(matches!(
            verify_polynomial_identity(
                &expr,
                &expr,
                &[x.clone(), x],
                &context,
                fsym_id::ReceiptId::new(3).unwrap(),
                &mut Unbounded,
            ),
            Err(PolyError::General(message)) if message.contains("duplicate")
        ));
    }

    #[test]
    fn metered_multivariate_zero_product_does_not_issue_a_zero_charge() {
        let x = Symbol::new("x");
        let zero = MultivariatePoly::zero(vec![x.clone()]);
        let variable = MultivariatePoly::var(vec![x.clone()], &x).unwrap();
        let mut meter = fsym_budget::Budget::new(fsym_budget::BudgetLimits::uniform(1, 0));

        assert_eq!(
            zero.metered_mul(&variable, &mut meter).unwrap(),
            MultivariatePoly::zero(vec![x])
        );
    }

    #[test]
    fn multivariate_json_wire_roundtrips_without_non_string_map_keys() {
        let x = Symbol::new("x");
        let poly = MultivariatePoly::var(vec![x.clone()], &x).unwrap();
        let wire = serde_json::to_value(&poly).unwrap();
        assert!(wire["terms"].is_array());

        let restored: MultivariatePoly = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(restored, poly);

        let mut malformed = wire;
        malformed["terms"][0]["exponents"] = serde_json::json!([1, 0]);
        assert!(serde_json::from_value::<MultivariatePoly>(malformed).is_err());
    }

    #[test]
    fn test_extended_gcd_bezout_certificate_verified() {
        let x = Symbol::new("x");
        // A(x) = (x - 1)*(x - 2) = x^2 - 3x + 2
        let a = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );
        // B(x) = (x - 2)*(x - 3) = x^2 - 5x + 6
        let b = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(6)),
                BigRational::from_integer(BigInt::from(-5)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );

        let cert = a.extended_gcd(&b).unwrap();
        // Expect monic gcd = x - 2
        let expected_gcd = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(-2)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );
        assert_eq!(cert.gcd, expected_gcd);
        assert!(verify_bezout_certificate(&a, &b, &cert).is_ok());
    }

    #[test]
    fn test_mutant_tampered_bezout_rejected() {
        let x = Symbol::new("x");
        let a = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );
        let b = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(6)),
                BigRational::from_integer(BigInt::from(-5)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );

        let mut cert = a.extended_gcd(&b).unwrap();
        // Tamper U coefficient
        cert.u.coeffs[0] = BigRational::from_integer(BigInt::from(999));
        assert!(verify_bezout_certificate(&a, &b, &cert).is_err());
    }

    #[test]
    fn test_bezout_verifier_rejects_zero_gcd_for_nonzero_inputs() {
        let x = Symbol::new("x");
        let a = UnivariatePoly::new(x.clone(), vec![BigRational::one(), BigRational::one()]);
        let b = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::one(),
            ],
        );
        let zero = UnivariatePoly::zero(x);
        let forged = BezoutCertificate {
            gcd: zero.clone(),
            u: zero.clone(),
            v: zero,
        };

        // The linear-combination identity alone is vacuous for this forgery: 0*A + 0*B = 0.
        assert_eq!(
            forged
                .u
                .mul(&a)
                .unwrap()
                .add(&forged.v.mul(&b).unwrap())
                .unwrap(),
            forged.gcd
        );
        assert!(verify_bezout_certificate(&a, &b, &forged).is_err());
    }

    #[test]
    fn test_bezout_verifier_requires_canonical_monic_gcd() {
        let x = Symbol::new("x");
        let a = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::one(),
            ],
        );
        let b = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(6)),
                BigRational::from_integer(BigInt::from(-5)),
                BigRational::one(),
            ],
        );
        let cert = a.extended_gcd(&b).unwrap();
        let scale = UnivariatePoly::new(x, vec![BigRational::from_integer(BigInt::from(2))]);
        let scaled = BezoutCertificate {
            gcd: cert.gcd.mul(&scale).unwrap(),
            u: cert.u.mul(&scale).unwrap(),
            v: cert.v.mul(&scale).unwrap(),
        };

        // Scaling preserves both the Bezout identity and common-divisor property over Q[x], but
        // the result is only an associate of the canonical monic GCD.
        let combination = scaled
            .u
            .mul(&a)
            .unwrap()
            .add(&scaled.v.mul(&b).unwrap())
            .unwrap();
        assert_eq!(combination, scaled.gcd);
        assert!(a.div_rem(&scaled.gcd).unwrap().1.is_zero());
        assert!(b.div_rem(&scaled.gcd).unwrap().1.is_zero());
        assert!(!scaled.gcd.leading_coeff().is_one());
        assert!(verify_bezout_certificate(&a, &b, &scaled).is_err());
    }

    #[test]
    fn test_bezout_verifier_accepts_zero_gcd_for_two_zero_inputs() {
        let x = Symbol::new("x");
        let zero = UnivariatePoly::zero(x);
        let cert = BezoutCertificate {
            gcd: zero.clone(),
            u: zero.clone(),
            v: zero.clone(),
        };

        assert!(verify_bezout_certificate(&zero, &zero, &cert).is_ok());

        // Even the degenerate zero identity remains scoped to one polynomial ring.
        let other_ring_zero = UnivariatePoly::zero(Symbol::new("y"));
        assert!(verify_bezout_certificate(&zero, &other_ring_zero, &cert).is_err());
    }

    #[test]
    fn test_square_free_decomposition_and_verification() {
        let x = Symbol::new("x");
        // P(x) = (x - 1)^2 * (x + 2) = (x^2 - 2x + 1)*(x + 2) = x^3 - 3x + 2
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::from_integer(BigInt::from(0)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );

        let factorization = square_free_decomposition(&p).unwrap();
        assert!(verify_square_free_product_decomposition(&p, &factorization).is_ok());
        assert_eq!(factorization.factors.len(), 2);
    }

    #[test]
    fn test_mutant_tampered_factorization_rejected() {
        let x = Symbol::new("x");
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::from_integer(BigInt::from(-3)),
                BigRational::from_integer(BigInt::from(0)),
                BigRational::from_integer(BigInt::from(1)),
            ],
        );

        let mut factorization = square_free_decomposition(&p).unwrap();
        // Tamper factor power
        factorization.factors[0].multiplicity = 99;
        assert!(verify_square_free_product_decomposition(&p, &factorization).is_err());
    }

    #[test]
    fn product_decomposition_checker_rejects_noncanonical_shapes() {
        let x = Symbol::new("x");
        let x_poly = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer(0.into()), BigRational::one()],
        );

        let non_monic = FactorizationResult {
            scale: BigRational::new(1.into(), 2.into()),
            factors: vec![FactorTerm {
                poly: UnivariatePoly::new(
                    x.clone(),
                    vec![
                        BigRational::from_integer(0.into()),
                        BigRational::from_integer(2.into()),
                    ],
                ),
                multiplicity: 1,
            }],
        };
        assert!(verify_square_free_product_decomposition(&x_poly, &non_monic).is_err());

        let one = UnivariatePoly::one(x.clone());
        let zero_multiplicity = FactorizationResult {
            scale: BigRational::one(),
            factors: vec![FactorTerm {
                poly: x_poly.clone(),
                multiplicity: 0,
            }],
        };
        assert!(verify_square_free_product_decomposition(&one, &zero_multiplicity).is_err());

        #[cfg(target_pointer_width = "64")]
        {
            let wrapped_multiplicity = FactorizationResult {
                scale: BigRational::one(),
                factors: vec![FactorTerm {
                    poly: x_poly,
                    multiplicity: (u32::MAX as usize) + 1,
                }],
            };
            assert!(verify_square_free_product_decomposition(&one, &wrapped_multiplicity).is_err());
        }
    }

    #[test]
    fn univariate_boundaries_reject_noncanonical_wire_and_exponent_narrowing() {
        let x = Symbol::new("x");
        let poly = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer(1.into()), BigRational::one()],
        );
        let mut wire = serde_json::to_value(&poly).unwrap();
        wire.get_mut("coeffs")
            .and_then(serde_json::Value::as_array_mut)
            .unwrap()
            .push(serde_json::to_value(BigRational::from_integer(0.into())).unwrap());
        assert!(serde_json::from_value::<UnivariatePoly>(wire).is_err());

        let oversized_power = Expr::Pow(
            Arc::new(Expr::Sym(x.clone())),
            Arc::new(Expr::Integer(BigInt::from(u64::from(u32::MAX) + 1))),
        );
        assert!(matches!(
            UnivariatePoly::from_expr(&oversized_power, &x),
            Err(PolyError::NonPolynomialExpression(_))
        ));

        let excessive_dense_power = Expr::Pow(
            Arc::new(Expr::Sym(x.clone())),
            Arc::new(Expr::from_i64(65_536)),
        );
        assert!(matches!(
            UnivariatePoly::from_expr(&excessive_dense_power, &x),
            Err(PolyError::General(_))
        ));

        assert!(matches!(
            UnivariatePoly::monomial(x, BigRational::one(), usize::MAX),
            Err(PolyError::General(_))
        ));

        let invalid = UnivariatePoly {
            gen_sym: Symbol::new("x"),
            coeffs: Vec::new(),
        };
        let one = UnivariatePoly::one(Symbol::new("x"));
        assert!(!invalid.is_monic());
        assert!(invalid.add(&one).is_err());
        assert!(invalid.sub(&one).is_err());
        assert!(invalid.mul(&one).is_err());
        assert!(invalid.div_rem(&one).is_err());
        assert!(invalid.gcd(&one).is_err());
        assert!(invalid.extended_gcd(&one).is_err());
        assert!(square_free_decomposition(&invalid).is_err());
        assert!(serde_json::to_value(&invalid).is_err());

        let oversized_wire = serde_json::json!({
            "gen_sym": Symbol::new("x"),
            "coeffs": vec![BigRational::from_integer(0.into()); 65_537],
        });
        assert!(serde_json::from_value::<UnivariatePoly>(oversized_wire).is_err());
    }

    #[test]
    fn test_groebner_basis_computation_and_ideal_membership() {
        // Ideal I = <x^2 + y, x*y + x> in Q[x, y]
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // f1 = x^2 + y
        let mut t1 = BTreeMap::new();
        t1.insert(vec![2, 0], BigRational::one());
        t1.insert(vec![0, 1], BigRational::one());
        let f1 = MultivariatePoly::new(gens.clone(), t1).unwrap();

        // f2 = x*y + x
        let mut t2 = BTreeMap::new();
        t2.insert(vec![1, 1], BigRational::one());
        t2.insert(vec![1, 0], BigRational::one());
        let f2 = MultivariatePoly::new(gens.clone(), t2).unwrap();

        let gb = groebner_basis(&[f1.clone(), f2.clone()], TermOrder::Lex).unwrap();
        assert!(!gb.is_empty());

        // Check ideal membership of original generators
        assert!(ideal_membership(&f1, &gb, TermOrder::Lex).unwrap());
        assert!(ideal_membership(&f2, &gb, TermOrder::Lex).unwrap());

        // Check non-member polynomial is correctly rejected
        // g = y + 5
        let mut tg = BTreeMap::new();
        tg.insert(vec![0, 1], BigRational::one());
        tg.insert(vec![0, 0], BigRational::from_integer(BigInt::from(5)));
        let g = MultivariatePoly::new(gens.clone(), tg).unwrap();
        assert!(!ideal_membership(&g, &gb, TermOrder::Lex).unwrap());
    }

    #[test]
    fn test_variable_elimination() {
        // System:
        // x - y^2 = 0
        // x - z = 0
        // Eliminate x -> yields y^2 - z = 0
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let z = Symbol::new("z");
        let gens = vec![x.clone(), y.clone(), z.clone()];

        // f1 = x - y^2
        let mut t1 = BTreeMap::new();
        t1.insert(vec![1, 0, 0], BigRational::one());
        t1.insert(vec![0, 2, 0], BigRational::from_integer(BigInt::from(-1)));
        let f1 = MultivariatePoly::new(gens.clone(), t1).unwrap();

        // f2 = x - z
        let mut t2 = BTreeMap::new();
        t2.insert(vec![1, 0, 0], BigRational::one());
        t2.insert(vec![0, 0, 1], BigRational::from_integer(BigInt::from(-1)));
        let f2 = MultivariatePoly::new(gens.clone(), t2).unwrap();

        let elim = eliminate(&[f1, f2], std::slice::from_ref(&x)).unwrap();
        assert!(!elim.is_empty());
        // Verify that none of the polynomials in elim contain x (deg in x is 0)
        for p in &elim {
            assert_eq!(p.degree_in(0), 0);
        }
    }

    #[test]
    fn multivariate_division_refuses_incompatible_rings() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let dividend = MultivariatePoly::one(vec![x.clone()]);
        let divisor = MultivariatePoly::one(vec![y]);

        assert!(matches!(
            dividend.div_rem(&[divisor], TermOrder::Lex),
            Err(PolyError::IncompatibleGenerators(_, _))
        ));
        assert!(matches!(
            groebner_basis(
                &[dividend, MultivariatePoly::one(vec![x, Symbol::new("z")])],
                TermOrder::Lex,
            ),
            Err(PolyError::IncompatibleGenerators(_, _))
        ));
    }

    #[test]
    fn graded_orders_do_not_overflow_total_degree() {
        let large = [u32::MAX, u32::MAX];
        let smaller = [u32::MAX, u32::MAX - 1];
        assert_eq!(
            TermOrder::DegLex.compare_monomials(&large, &smaller),
            std::cmp::Ordering::Greater
        );
        assert_eq!(
            TermOrder::DegRevLex.compare_monomials(&large, &smaller),
            std::cmp::Ordering::Greater
        );
    }

    #[test]
    fn multivariate_construction_refuses_malformed_ring_shape() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let generators = vec![x.clone(), y.clone()];

        let mut narrow = BTreeMap::new();
        narrow.insert(vec![1], BigRational::one());
        assert!(matches!(
            MultivariatePoly::new(generators.clone(), narrow),
            Err(PolyError::General(message))
                if message.contains("width 1") && message.contains("generator count 2")
        ));

        let mut wide = BTreeMap::new();
        wide.insert(vec![1, 0], BigRational::from_integer((-1).into()));
        wide.insert(vec![1, 0, 7], BigRational::one());
        assert!(matches!(
            MultivariatePoly::new(generators.clone(), wide),
            Err(PolyError::General(message))
                if message.contains("width 3") && message.contains("generator count 2")
        ));

        let mut zero_term = BTreeMap::new();
        zero_term.insert(vec![9, 4], BigRational::zero());
        assert!(
            MultivariatePoly::new(generators, zero_term)
                .unwrap()
                .is_zero()
        );

        assert!(matches!(
            MultivariatePoly::new(vec![x.clone(), x], BTreeMap::new()),
            Err(PolyError::General(message)) if message.contains("duplicate")
        ));
    }

    #[test]
    fn elimination_refuses_unknown_variables() {
        let x = Symbol::new("x");
        let poly = MultivariatePoly::one(vec![x]);
        let missing = Symbol::new("missing");
        assert!(matches!(
            eliminate(&[poly], &[missing]),
            Err(PolyError::IncompatibleGenerators(_, _))
        ));
    }

    #[test]
    fn test_bounded_rational_root_decomposition() {
        let x = Symbol::new("x");

        // 1. Quadratic: x^2 - 1 = (x - 1)(x + 1)
        let p1 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(-1)),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        let res1 = bounded_rational_root_decomposition(&p1).unwrap();
        assert_eq!(res1.factors.len(), 2);
        assert_eq!(res1.scale, BigRational::one());
        assert!(verify_square_free_product_decomposition(&p1, &res1).is_ok());

        // The checker proves an exact square-free product, not irreducibility. A single reducible
        // square-free component is intentionally within its stated acceptance boundary.
        let reducible_component = FactorizationResult {
            scale: BigRational::one(),
            factors: vec![FactorTerm {
                poly: p1.clone(),
                multiplicity: 1,
            }],
        };
        assert!(verify_square_free_product_decomposition(&p1, &reducible_component).is_ok());

        // 2. Cubic with 3 roots: (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6
        let p2 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(-6)),
                BigRational::from_integer(BigInt::from(11)),
                BigRational::from_integer(BigInt::from(-6)),
                BigRational::one(),
            ],
        );
        let res2 = bounded_rational_root_decomposition(&p2).unwrap();
        assert_eq!(res2.factors.len(), 3);
        assert!(verify_square_free_product_decomposition(&p2, &res2).is_ok());

        // 3. Repeated roots: 3*(x - 2)^2 = 3*(x^2 - 4x + 4) = 3x^2 - 12x + 12
        let p3 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(12)),
                BigRational::from_integer(BigInt::from(-12)),
                BigRational::from_integer(BigInt::from(3)),
            ],
        );
        let res3 = bounded_rational_root_decomposition(&p3).unwrap();
        assert_eq!(res3.scale, BigRational::from_integer(BigInt::from(3)));
        assert_eq!(res3.factors.len(), 1);
        assert_eq!(res3.factors[0].multiplicity, 2);
        assert!(verify_square_free_product_decomposition(&p3, &res3).is_ok());

        // 4. A quadratic with no rational roots remains unsplit.
        let p4 = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::one(), BigRational::zero(), BigRational::one()],
        );
        let res4 = bounded_rational_root_decomposition(&p4).unwrap();
        assert_eq!(res4.factors.len(), 1);
        assert_eq!(res4.factors[0].poly, p4);
        assert!(verify_square_free_product_decomposition(&p4, &res4).is_ok());

        // 5. A reducible quartic with no rational roots also remains one component:
        // (x^2 + 1)(x^2 + 2) = x^4 + 3*x^2 + 2. This pins the non-completeness contract.
        let p5 = UnivariatePoly::new(
            x,
            vec![
                BigRational::from_integer(BigInt::from(2)),
                BigRational::zero(),
                BigRational::from_integer(BigInt::from(3)),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        let res5 = bounded_rational_root_decomposition(&p5).unwrap();
        assert_eq!(res5.factors.len(), 1);
        assert_eq!(res5.factors[0].poly, p5);
        assert!(verify_square_free_product_decomposition(&p5, &res5).is_ok());

        // 6. Trial division is bounded by attempted candidates, not by divisors found. This large
        // prime coefficient previously caused billions of iterations in a path described as
        // bounded (and could overflow the `d * d` loop condition in checked builds).
        let large_prime = BigInt::from(18_446_744_073_709_551_557_u64);
        let p6 = UnivariatePoly::new(
            Symbol::new("x"),
            vec![BigRational::from_integer(large_prime), BigRational::one()],
        );
        let res6 = bounded_rational_root_decomposition(&p6).unwrap();
        assert_eq!(res6.factors.len(), 1);
        assert_eq!(res6.factors[0].poly, p6);
        assert!(verify_square_free_product_decomposition(&p6, &res6).is_ok());

        // 7. A zero root is extracted through exact division; internal division failures are not
        // silently treated as "no root".
        let p7 = UnivariatePoly::new(
            Symbol::new("x"),
            vec![
                BigRational::zero(),
                BigRational::from_integer(BigInt::from(-1)),
                BigRational::one(),
            ],
        );
        let res7 = bounded_rational_root_decomposition(&p7).unwrap();
        assert_eq!(res7.factors.len(), 2);
        assert!(verify_square_free_product_decomposition(&p7, &res7).is_ok());
    }

    #[test]
    fn test_groebner_basis_certificate_and_verification() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // Ideal I = <x^2 + y, x*y + x> under DegLex
        // f1 = x^2 + y
        let mut t1 = BTreeMap::new();
        t1.insert(vec![2, 0], BigRational::one());
        t1.insert(vec![0, 1], BigRational::one());
        let f1 = MultivariatePoly::new(gens.clone(), t1).unwrap();

        // f2 = x*y + x
        let mut t2 = BTreeMap::new();
        t2.insert(vec![1, 1], BigRational::one());
        t2.insert(vec![1, 0], BigRational::one());
        let f2 = MultivariatePoly::new(gens, t2).unwrap();

        let initial = vec![f1, f2];
        let cert = groebner_basis_with_certificate(&initial, TermOrder::DegLex).unwrap();
        assert_eq!(
            cert.basis,
            groebner_basis(&initial, TermOrder::DegLex).unwrap()
        );
        assert!(verify_groebner_certificate(&initial, &cert).is_ok());

        // Mutants:
        // 1. Non-monic basis element
        let mut non_monic_cert = cert.clone();
        let mut tampered_terms = non_monic_cert.basis[0].terms.clone();
        for val in tampered_terms.values_mut() {
            *val *= BigRational::from_integer(2.into());
        }
        non_monic_cert.basis[0].terms = tampered_terms;
        assert!(verify_groebner_certificate(&initial, &non_monic_cert).is_err());

        // 2. Incomplete basis (missing generator)
        let incomplete_cert = GroebnerBasisCertificate {
            order: TermOrder::DegLex,
            basis: vec![cert.basis[0].clone()],
            input_ideal_witnesses: vec![cert.input_ideal_witnesses[0].clone()],
        };
        assert!(verify_groebner_certificate(&initial, &incomplete_cert).is_err());

        // 3. A larger ideal is not the same ideal: <1> contains the input ideal, but the unit
        // polynomial cannot be expressed as a linear combination of these generators.
        let forged_unit_ideal = GroebnerBasisCertificate {
            order: TermOrder::DegLex,
            basis: vec![MultivariatePoly::one(initial[0].generators.clone())],
            input_ideal_witnesses: vec![vec![
                MultivariatePoly::zero(initial[0].generators.clone());
                initial.len()
            ]],
        };
        assert!(verify_groebner_certificate(&initial, &forged_unit_ideal).is_err());

        // 4. Membership witnesses are checked as exact identities, not trusted metadata.
        let mut tampered_witness_cert = cert.clone();
        tampered_witness_cert.input_ideal_witnesses[0][0] = tampered_witness_cert
            .input_ideal_witnesses[0][0]
            .add(&MultivariatePoly::one(initial[0].generators.clone()))
            .unwrap();
        assert!(verify_groebner_certificate(&initial, &tampered_witness_cert).is_err());
    }

    #[test]
    fn test_multivariate_gcd_candidate_and_divisibility_verification() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // f = x^2 - y^2 = (x - y)(x + y)
        let mut t1 = BTreeMap::new();
        t1.insert(vec![2, 0], BigRational::one());
        t1.insert(vec![0, 2], BigRational::from_integer(BigInt::from(-1)));
        let f = MultivariatePoly::new(gens.clone(), t1).unwrap();

        // g = x^2 + 2*x*y + y^2 = (x + y)^2
        let mut t2 = BTreeMap::new();
        t2.insert(vec![2, 0], BigRational::one());
        t2.insert(vec![1, 1], BigRational::from_integer(BigInt::from(2)));
        t2.insert(vec![0, 2], BigRational::one());
        let g = MultivariatePoly::new(gens.clone(), t2).unwrap();

        let divisibility_cert = f.gcd_candidate_with_divisibility_certificate(&g).unwrap();
        // Expected gcd = x + y
        let mut expected_gcd_terms = BTreeMap::new();
        expected_gcd_terms.insert(vec![1, 0], BigRational::one());
        expected_gcd_terms.insert(vec![0, 1], BigRational::one());
        let expected_gcd = MultivariatePoly::new(gens, expected_gcd_terms).unwrap();

        assert_eq!(divisibility_cert.divisor, expected_gcd);
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &divisibility_cert).is_ok());

        // This verifier deliberately proves divisibility, not maximality: the unit polynomial is
        // therefore a valid witness even though the generator happened to find a larger divisor.
        let weak_but_valid = MultivariateDivisibilityCertificate {
            divisor: MultivariatePoly::one(f.generators.clone()),
            quotient_a: f.clone(),
            quotient_b: g.clone(),
        };
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &weak_but_valid).is_ok());
        assert_ne!(weak_but_valid.divisor, expected_gcd);

        // Mutants:
        // 1. Tamper quotient
        let mut tampered_cert = divisibility_cert.clone();
        tampered_cert.quotient_a = f.clone();
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &tampered_cert).is_err());

        // 2. Tamper divisor without changing the quotients.
        let mut tampered_divisor = divisibility_cert;
        tampered_divisor.divisor = f.clone();
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &tampered_divisor).is_err());
    }

    /// Sanity: a constant coprime pair in $\mathbb{Q}[x, y]$ has GCD = 1.
    #[test]
    fn test_multivariate_gcd_constants_are_coprime() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x, y];

        let mut fa = BTreeMap::new();
        fa.insert(vec![0, 0], BigRational::from_integer(BigInt::from(6)));
        let f = MultivariatePoly::new(gens.clone(), fa).unwrap();

        let mut fb = BTreeMap::new();
        fb.insert(vec![0, 0], BigRational::from_integer(BigInt::from(35)));
        let g = MultivariatePoly::new(gens.clone(), fb).unwrap();

        let gcd = f.gcd(&g).unwrap();
        let mut one_terms = BTreeMap::new();
        one_terms.insert(vec![0, 0], BigRational::one());
        let expected = MultivariatePoly::new(gens, one_terms).unwrap();
        assert_eq!(gcd, expected);
    }

    /// Sanity: a shared monomial factor $(x y)$ is recovered.
    #[test]
    fn test_multivariate_gcd_shared_monomial_factor() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // f = x^2 * y, g = x * y^2 -> gcd = x * y (primitive).
        let mut fa = BTreeMap::new();
        fa.insert(vec![2, 1], BigRational::one());
        let f = MultivariatePoly::new(gens.clone(), fa).unwrap();

        let mut fb = BTreeMap::new();
        fb.insert(vec![1, 2], BigRational::one());
        let g = MultivariatePoly::new(gens.clone(), fb).unwrap();

        let gcd = f.gcd(&g).unwrap();
        let mut exp_terms = BTreeMap::new();
        exp_terms.insert(vec![1, 1], BigRational::one());
        let expected = MultivariatePoly::new(gens, exp_terms).unwrap();
        assert_eq!(gcd, expected);
    }

    /// Sanity: disjoint generators (no common factor) have GCD = 1.
    #[test]
    fn test_multivariate_gcd_disjoint_irreducibles() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // f = x, g = y -> gcd = 1
        let mut fa = BTreeMap::new();
        fa.insert(vec![1, 0], BigRational::one());
        let f = MultivariatePoly::new(gens.clone(), fa).unwrap();

        let mut fb = BTreeMap::new();
        fb.insert(vec![0, 1], BigRational::one());
        let g = MultivariatePoly::new(gens.clone(), fb).unwrap();

        let gcd = f.gcd(&g).unwrap();
        let mut one_terms = BTreeMap::new();
        one_terms.insert(vec![0, 0], BigRational::one());
        let expected = MultivariatePoly::new(gens, one_terms).unwrap();
        assert_eq!(gcd, expected);
    }

    /// Sanity: any polynomial paired with 1 has GCD = 1.
    #[test]
    fn test_multivariate_gcd_with_one_is_one() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x, y];

        let mut fa = BTreeMap::new();
        fa.insert(vec![3, 2], BigRational::from_integer(BigInt::from(7)));
        let f = MultivariatePoly::new(gens.clone(), fa).unwrap();

        let one = MultivariatePoly::one(gens.clone());
        let gcd = f.gcd(&one).unwrap();
        assert_eq!(gcd, one);
    }

    /// Mutant: the divisibility verifier must reject a non-monic representative.
    #[test]
    fn test_multivariate_divisibility_certificate_rejects_non_monic() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        // f = 2*(x+y), g = 3*(x+y)
        let mut fa = BTreeMap::new();
        fa.insert(vec![1, 0], BigRational::from_integer(BigInt::from(2)));
        fa.insert(vec![0, 1], BigRational::from_integer(BigInt::from(2)));
        let f = MultivariatePoly::new(gens.clone(), fa).unwrap();

        let mut fb = BTreeMap::new();
        fb.insert(vec![1, 0], BigRational::from_integer(BigInt::from(3)));
        fb.insert(vec![0, 1], BigRational::from_integer(BigInt::from(3)));
        let g = MultivariatePoly::new(gens.clone(), fb).unwrap();

        let cert = f.gcd_candidate_with_divisibility_certificate(&g).unwrap();
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &cert).is_ok());

        // Mutant: non-monic divisor 2*(x+y). Both quotient identities are otherwise valid.
        let mut bad_divisor_terms = BTreeMap::new();
        bad_divisor_terms.insert(vec![1, 0], BigRational::from_integer(BigInt::from(2)));
        bad_divisor_terms.insert(vec![0, 1], BigRational::from_integer(BigInt::from(2)));
        let bad_divisor = MultivariatePoly::new(gens.clone(), bad_divisor_terms).unwrap();

        let one_poly = MultivariatePoly::one(gens.clone());
        let mut three_halves_terms = BTreeMap::new();
        three_halves_terms.insert(
            vec![0, 0],
            BigRational::new(BigInt::from(3), BigInt::from(2)),
        );
        let three_halves = MultivariatePoly::new(gens, three_halves_terms).unwrap();
        let bad_cert = MultivariateDivisibilityCertificate {
            divisor: bad_divisor,
            quotient_a: one_poly.clone(),
            quotient_b: three_halves,
        };
        assert_eq!(bad_cert.divisor.mul(&bad_cert.quotient_a).unwrap(), f);
        assert_eq!(bad_cert.divisor.mul(&bad_cert.quotient_b).unwrap(), g);
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &bad_cert).is_err());
    }

    /// Mutant: certificate with mismatched ring generators must be rejected.
    #[test]
    fn test_multivariate_divisibility_certificate_rejects_incompatible_rings() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let z = Symbol::new("z");
        let gens_xy = vec![x.clone(), y.clone()];
        let gens_xyz = vec![x.clone(), y.clone(), z.clone()];

        let mut fa = BTreeMap::new();
        fa.insert(vec![1, 0], BigRational::one());
        let f = MultivariatePoly::new(gens_xy.clone(), fa).unwrap();

        let mut fb = BTreeMap::new();
        fb.insert(vec![1, 0], BigRational::one());
        let g = MultivariatePoly::new(gens_xy.clone(), fb).unwrap();

        let one = MultivariatePoly::one(gens_xyz);
        let bad_cert = MultivariateDivisibilityCertificate {
            divisor: one.clone(),
            quotient_a: one.clone(),
            quotient_b: one,
        };
        assert!(verify_multivariate_divisibility_certificate(&f, &g, &bad_cert).is_err());
    }

    #[test]
    fn test_univariate_compose_and_l2_norm() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        // P(x) = x^2 + 2x + 1 = (x + 1)^2
        // coeffs: [1, 2, 1]
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(1.into()),
                BigRational::from_integer(2.into()),
                BigRational::from_integer(1.into()),
            ],
        );

        // Q(x) = 2x + 3
        // coeffs: [3, 2]
        let q = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(3.into()),
                BigRational::from_integer(2.into()),
            ],
        );

        // P(Q(x)) = (2x + 3)^2 + 2(2x + 3) + 1
        //         = 4x^2 + 12x + 9 + 4x + 6 + 1
        //         = 4x^2 + 16x + 16
        // coeffs: [16, 16, 4]
        let composed = p.compose(&q).unwrap();
        assert_eq!(
            composed.coeffs,
            vec![
                BigRational::from_integer(16.into()),
                BigRational::from_integer(16.into()),
                BigRational::from_integer(4.into()),
            ]
        );

        // Squared L2 norm of P: 1^2 + 2^2 + 1^2 = 1 + 4 + 1 = 6
        let norm_p = p.l2_norm_squared().unwrap();
        assert_eq!(norm_p, BigRational::from_integer(6.into()));

        // Incompatible generator error
        let q_y = UnivariatePoly::new(
            y,
            vec![
                BigRational::from_integer(3.into()),
                BigRational::from_integer(2.into()),
            ],
        );
        assert!(matches!(
            p.compose(&q_y),
            Err(PolyError::IncompatibleGenerators(..))
        ));
    }

    #[test]
    fn test_univariate_resultant_and_higher_degree_discriminant() {
        let x = Symbol::new("x");

        // 1. Res(x^2 - 1, x - 1) = 0 because they share root x = 1
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer((-1).into()),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        let q = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer((-1).into()), BigRational::one()],
        );
        let res = p.resultant(&q).unwrap();
        assert_eq!(res, BigRational::zero());

        // 2. Res(x + 2, x + 3) = 1
        let a = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer(2.into()), BigRational::one()],
        );
        let b = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer(3.into()), BigRational::one()],
        );
        assert_eq!(a.resultant(&b).unwrap(), BigRational::one());

        // 3. Degree 4 polynomial discriminant:
        // P(x) = x^4 - 1 = (x - 1)(x + 1)(x^2 + 1)
        // Discriminant of x^4 - 1 is -256
        let p4 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer((-1).into()),
                BigRational::zero(),
                BigRational::zero(),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        let disc_p4 = p4.discriminant().unwrap();
        assert_eq!(disc_p4, BigRational::from_integer((-256).into()));

        // Res(P, Q) = (-1)^(deg(P)deg(Q)) Res(Q, P).
        assert_eq!(a.resultant(&b).unwrap(), -b.resultant(&a).unwrap());

        // Res(P, Q*R) = Res(P, Q) Res(P, R).
        let r = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::from_integer(5.into()), BigRational::one()],
        );
        let b_times_r = b.mul(&r).unwrap();
        assert_eq!(
            a.resultant(&b_times_r).unwrap(),
            a.resultant(&b).unwrap() * a.resultant(&r).unwrap()
        );
    }

    #[test]
    fn resultant_refuses_unbounded_numeric_materialization_and_growth() {
        let x = Symbol::new("x");

        let constant = UnivariatePoly::new(x.clone(), vec![BigRational::from_integer(2.into())]);
        let high_degree = UnivariatePoly::monomial(x.clone(), BigRational::one(), 129).unwrap();
        assert_eq!(
            constant.resultant(&high_degree).unwrap(),
            BigRational::from_integer(BigInt::one() << 129u32)
        );

        let linear = UnivariatePoly::new(x.clone(), vec![BigRational::one(), BigRational::one()]);
        let degree_128 = UnivariatePoly::monomial(x.clone(), BigRational::one(), 128).unwrap();
        assert!(matches!(
            linear.resultant(&degree_128),
            Err(PolyError::General(message)) if message.contains("dimension 129")
        ));

        let oversized = BigRational::from_integer(BigInt::one() << 1_048_576u32);
        let oversized_input = UnivariatePoly::new(x.clone(), vec![oversized, BigRational::one()]);
        let quadratic = UnivariatePoly::new(
            x.clone(),
            vec![BigRational::one(), BigRational::zero(), BigRational::one()],
        );
        assert!(matches!(
            oversized_input.resultant(&quadratic),
            Err(PolyError::General(message)) if message.contains("input scalar")
        ));

        let large = BigRational::from_integer(BigInt::one() << 575_936u32);
        let lhs = UnivariatePoly::new(x.clone(), vec![large.clone(), BigRational::one()]);
        let rhs = UnivariatePoly::new(x.clone(), vec![BigRational::one(), large]);
        assert!(matches!(
            lhs.resultant(&rhs),
            Err(PolyError::General(message))
                if message.contains("determinant scalar")
                    || message.contains("elimination product scalar")
        ));

        let oversized_quadratic = UnivariatePoly::new(
            x,
            vec![
                BigRational::one(),
                BigRational::zero(),
                oversized_input.coeffs[0].clone(),
            ],
        );
        assert!(matches!(
            oversized_quadratic.discriminant(),
            Err(PolyError::General(message)) if message.contains("input scalar")
        ));
    }

    #[test]
    fn test_univariate_make_monic_scale_reverse_shift() {
        let x = Symbol::new("x");
        // P(x) = 6*x^2 + 4*x + 2
        let p = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(2.into()),
                BigRational::from_integer(4.into()),
                BigRational::from_integer(6.into()),
            ],
        );

        // Monic: x^2 + (2/3)*x + (1/3)
        let monic = p.make_monic().unwrap();
        assert!(monic.is_monic());
        assert_eq!(
            monic.coeffs,
            vec![
                BigRational::new(1.into(), 3.into()),
                BigRational::new(2.into(), 3.into()),
                BigRational::one(),
            ]
        );

        // Scale x by 2: P(2x) = 6*(2x)^2 + 4*(2x) + 2 = 24*x^2 + 8*x + 2
        let scaled = p.scale_x(&BigRational::from_integer(2.into())).unwrap();
        assert_eq!(
            scaled.coeffs,
            vec![
                BigRational::from_integer(2.into()),
                BigRational::from_integer(8.into()),
                BigRational::from_integer(24.into()),
            ]
        );

        // Reverse: 2*x^2 + 4*x + 6
        let rev = p.reverse();
        assert_eq!(
            rev.coeffs,
            vec![
                BigRational::from_integer(6.into()),
                BigRational::from_integer(4.into()),
                BigRational::from_integer(2.into()),
            ]
        );

        // Shift x by 1: P(x + 1) = 6*(x+1)^2 + 4*(x+1) + 2
        // = 6*(x^2 + 2x + 1) + 4x + 4 + 2 = 6x^2 + 16x + 12
        let shifted = p.shift(&BigRational::one()).unwrap();
        assert_eq!(
            shifted.coeffs,
            vec![
                BigRational::from_integer(12.into()),
                BigRational::from_integer(16.into()),
                BigRational::from_integer(6.into()),
            ]
        );
    }

    #[test]
    fn test_polynomial_representation_round_trip_invariants() {
        use std::collections::BTreeMap;

        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let z = Symbol::new("z");

        // 1. Univariate representation round-trips: Poly -> Expr -> Poly
        let test_cases_uni = vec![
            UnivariatePoly::new(x.clone(), vec![]), // zero poly
            UnivariatePoly::new(x.clone(), vec![BigRational::from_integer(7.into())]), // constant 7
            UnivariatePoly::new(
                x.clone(),
                vec![
                    BigRational::new((-5).into(), 3.into()),
                    BigRational::from_integer(2.into()),
                ],
            ), // 2*x - 5/3
            UnivariatePoly::new(
                x.clone(),
                vec![
                    BigRational::one(),
                    BigRational::zero(),
                    BigRational::new(3.into(), 4.into()),
                    BigRational::from_integer((-1).into()),
                ],
            ), // -x^3 + 3/4*x^2 + 1
        ];

        for poly in test_cases_uni {
            let expr = poly.to_expr();
            let round_tripped = UnivariatePoly::from_expr(&expr, &x)
                .expect("UnivariatePoly::from_expr must succeed on to_expr output");
            assert_eq!(
                poly.coeffs, round_tripped.coeffs,
                "Univariate representation round-trip failed for {:?}",
                poly
            );
            assert_eq!(poly.gen_sym, round_tripped.gen_sym);
        }

        // 2. Multivariate representation round-trips: Poly -> Expr -> Poly
        let gens = vec![x.clone(), y.clone(), z.clone()];
        let test_cases_multi = vec![
            MultivariatePoly::new(gens.clone(), BTreeMap::new()).unwrap(), // zero poly
            MultivariatePoly::new(
                gens.clone(),
                BTreeMap::from([(vec![0, 0, 0], BigRational::from_integer(42.into()))]),
            )
            .unwrap(), // constant 42
            MultivariatePoly::new(
                gens.clone(),
                BTreeMap::from([
                    (vec![1, 0, 0], BigRational::from_integer(3.into())),
                    (vec![0, 1, 0], BigRational::from_integer((-4).into())),
                    (vec![0, 0, 1], BigRational::from_integer(5.into())),
                ]),
            )
            .unwrap(), // 3*x - 4*y + 5*z
            MultivariatePoly::new(
                gens.clone(),
                BTreeMap::from([
                    (vec![2, 1, 0], BigRational::one()),
                    (vec![1, 2, 0], BigRational::from_integer(2.into())),
                    (vec![0, 0, 3], BigRational::from_integer((-7).into())),
                    (vec![0, 0, 0], BigRational::one()),
                ]),
            )
            .unwrap(), // x^2*y + 2*x*y^2 - 7*z^3 + 1
        ];

        for poly in test_cases_multi {
            let expr = poly
                .to_expr()
                .expect("MultivariatePoly::to_expr must succeed");
            let round_tripped = MultivariatePoly::from_expr(&expr, &gens)
                .expect("MultivariatePoly::from_expr must succeed on to_expr output");
            assert_eq!(
                poly.terms, round_tripped.terms,
                "Multivariate representation round-trip failed for {:?}",
                poly
            );
            assert_eq!(poly.generators, round_tripped.generators);
        }

        // 3. Dense Univariate vs Sparse 1-Variable Multivariate equivalence
        let uni_poly = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(3.into()),
                BigRational::from_integer((-2).into()),
                BigRational::from_integer(5.into()),
            ],
        ); // 5*x^2 - 2*x + 3
        let multi_poly = MultivariatePoly::new(
            vec![x.clone()],
            BTreeMap::from([
                (vec![0], BigRational::from_integer(3.into())),
                (vec![1], BigRational::from_integer((-2).into())),
                (vec![2], BigRational::from_integer(5.into())),
            ]),
        )
        .unwrap();

        for test_val in [-5, -1, 0, 1, 2, 10] {
            let q = BigRational::from_integer(test_val.into());
            let val_uni = uni_poly.eval(&q);
            let val_multi = multi_poly.eval(&[q]).unwrap();
            assert_eq!(val_uni, val_multi, "Evaluation mismatch at x={}", test_val);
        }
    }
}
