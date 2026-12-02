//! Complete polynomial RHS families, independently authored witnesses,
//! specialization-sensitive contradictions and cumulative execution bounds.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BigInt, Constant, Expr, Symbol, SymbolIdentity};
use fsym_matrices::{GaussianRrefCandidate, Matrix, MatrixError, PolynomialAffineCandidate};
use std::collections::BTreeSet;
use std::sync::Arc;

fn z(value: i64) -> Expr {
    Expr::from_i64(value)
}
fn x(name: &str) -> Expr {
    Expr::symbol(name)
}
fn i() -> Expr {
    Expr::Const(Constant::I)
}
fn add(values: Vec<Expr>) -> Expr {
    Expr::Add(values)
}
fn mul(values: Vec<Expr>) -> Expr {
    Expr::Mul(values)
}
fn pow(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(z(exponent)))
}
fn matrix(rows: usize, cols: usize, values: Vec<Expr>) -> Matrix {
    Matrix::new(rows, cols, values).unwrap()
}
fn zeros(rows: usize, cols: usize) -> Matrix {
    Matrix::zeros(rows, cols).unwrap()
}

fn equal_expression(actual: &Expr, expected: &Expr) {
    let difference = add(vec![actual.clone(), mul(vec![z(-1), expected.clone()])]);
    // A separate expression expansion oracle, not the solver's coefficient
    // interpreter, row-reduction generator or certificate checker.
    assert_eq!(
        fsym_simplify::simplify(&fsym_simplify::expand(&difference)),
        z(0),
        "actual={actual}; expected={expected}"
    );
}

fn same(actual: &Matrix, expected: &Matrix) {
    assert_eq!(
        (actual.rows(), actual.cols()),
        (expected.rows(), expected.cols())
    );
    for (a, b) in actual.data().iter().zip(expected.data()) {
        equal_expression(a, b);
    }
}

fn replace(source: &Matrix, offset: usize, value: Expr) -> Matrix {
    let mut entries = source.data().to_vec();
    entries[offset] = value;
    matrix(source.rows(), source.cols(), entries)
}

fn authored() -> (Matrix, Matrix, PolynomialAffineCandidate) {
    let f = add(vec![pow(x("t"), 2), x("s")]);
    let g = add(vec![z(1), mul(vec![i(), x("t"), x("s")])]);
    // A's second row is i times its first. These row transforms, kernel
    // and two-column RHS are hand-derived, without invoking a generator.
    let a = matrix(2, 2, vec![z(1), i(), i(), z(-1)]);
    let b = matrix(
        2,
        2,
        vec![
            f.clone(),
            g.clone(),
            mul(vec![i(), f.clone()]),
            add(vec![i(), mul(vec![z(-1), x("t"), x("s")])]),
        ],
    );
    let candidate = PolynomialAffineCandidate {
        reduction: GaussianRrefCandidate {
            reduced: matrix(2, 2, vec![z(1), i(), z(0), z(0)]),
            transform: matrix(2, 2, vec![z(1), z(0), mul(vec![z(-1), i()]), z(1)]),
            inverse_transform: matrix(2, 2, vec![z(1), z(0), i(), z(1)]),
            pivots: vec![0],
        },
        transformed_rhs: matrix(2, 2, vec![f.clone(), g.clone(), z(0), z(0)]),
        particular: Some(matrix(2, 2, vec![f, g, z(0), z(0)])),
        kernel: Some(matrix(2, 1, vec![mul(vec![z(-1), i()]), z(1)])),
    };
    (a, b, candidate)
}

#[test]
fn independent_witness_proves_complete_complex_multivariate_family() {
    let (a, b, candidate) = authored();
    let accepted = a
        .verify_polynomial_affine_candidate(&b, &candidate, &mut Unbounded)
        .unwrap()
        .unwrap();
    same(accepted.coefficients(), &a);
    same(accepted.rhs(), &b);
    same(
        accepted.particular(),
        candidate.particular.as_ref().unwrap(),
    );
    same(accepted.kernel(), candidate.kernel.as_ref().unwrap());
    assert_eq!(accepted.free_columns(), &[1]);
    let generated = a
        .metered_polynomial_affine_solution(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    same(generated.particular(), accepted.particular());
    same(generated.kernel(), accepted.kernel());
    let (solution, parameters, free) = a
        .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1]);
    assert_eq!(parameters, matrix(1, 2, vec![x("tau0"), x("tau1")]));
    equal_expression(
        solution.get(0, 0).unwrap(),
        &add(vec![
            pow(x("t"), 2),
            x("s"),
            mul(vec![z(-1), i(), x("tau0")]),
        ]),
    );
    equal_expression(
        solution.get(0, 1).unwrap(),
        &add(vec![
            z(1),
            mul(vec![i(), x("t"), x("s")]),
            mul(vec![z(-1), i(), x("tau1")]),
        ]),
    );
    assert_eq!(solution.get(1, 0).unwrap(), &x("tau0"));
    assert_eq!(solution.get(1, 1).unwrap(), &x("tau1"));
}

#[test]
fn wide_system_keeps_skipped_and_trailing_free_coordinates() {
    let a = matrix(1, 3, vec![z(0), z(2), z(4)]);
    let b = matrix(1, 1, vec![pow(x("t"), 2)]);
    let (solution, parameters, free) = a
        .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![0, 2]);
    assert_eq!(parameters, matrix(2, 1, vec![x("tau0"), x("tau1")]));
    same(
        &solution,
        &matrix(
            3,
            1,
            vec![
                x("tau0"),
                add(vec![
                    mul(vec![Expr::rational(1, 2).unwrap(), pow(x("t"), 2)]),
                    mul(vec![z(-2), x("tau1")]),
                ]),
                x("tau1"),
            ],
        ),
    );
}

#[test]
fn tall_system_checks_every_original_polynomial_residual() {
    let a = matrix(3, 2, vec![z(1), z(0), z(0), z(2), z(1), z(2)]);
    let b = matrix(
        3,
        1,
        vec![
            pow(x("x"), 2),
            mul(vec![z(2), x("y")]),
            add(vec![pow(x("x"), 2), mul(vec![z(2), x("y")])]),
        ],
    );
    let accepted = a
        .metered_polynomial_affine_solution(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    same(
        accepted.particular(),
        &matrix(2, 1, vec![pow(x("x"), 2), x("y")]),
    );
    assert_eq!(accepted.kernel(), &zeros(2, 0));
    let symbolic = replace(&b, 2, add(vec![b.get(2, 0).unwrap().clone(), x("x")]));
    assert_eq!(
        a.metered_polynomial_affine_solution(&symbolic, &mut Unbounded),
        Err(MatrixError::UnsupportedCertificateDomain)
    );
    let constant = replace(&b, 2, add(vec![b.get(2, 0).unwrap().clone(), z(1)]));
    assert_eq!(
        a.metered_polynomial_affine_solution(&constant, &mut Unbounded)
            .unwrap(),
        None
    );
}

#[test]
fn exhaustive_small_integer_sources_retain_independently_known_rank_and_residuals() {
    let first = add(vec![pow(x("p"), 2), z(1)]);
    let second = x("q");
    for a in -1..=1 {
        for b in -1..=1 {
            for c in -1..=1 {
                for d in -1..=1 {
                    let source = matrix(2, 2, vec![z(a), z(b), z(c), z(d)]);
                    let rhs = matrix(
                        2,
                        1,
                        vec![
                            add(vec![
                                mul(vec![z(a), first.clone()]),
                                mul(vec![z(b), second.clone()]),
                            ]),
                            add(vec![
                                mul(vec![z(c), first.clone()]),
                                mul(vec![z(d), second.clone()]),
                            ]),
                        ],
                    );
                    let accepted = source
                        .metered_polynomial_affine_solution(&rhs, &mut Unbounded)
                        .unwrap()
                        .unwrap();
                    let rank = if a * d != b * c {
                        2
                    } else if [a, b, c, d].iter().any(|v| *v != 0) {
                        1
                    } else {
                        0
                    };
                    assert_eq!(accepted.kernel().cols(), 2 - rank);
                    let p = accepted.particular();
                    equal_expression(
                        &add(vec![
                            mul(vec![z(a), p.get(0, 0).unwrap().clone()]),
                            mul(vec![z(b), p.get(1, 0).unwrap().clone()]),
                        ]),
                        rhs.get(0, 0).unwrap(),
                    );
                    equal_expression(
                        &add(vec![
                            mul(vec![z(c), p.get(0, 0).unwrap().clone()]),
                            mul(vec![z(d), p.get(1, 0).unwrap().clone()]),
                        ]),
                        rhs.get(1, 0).unwrap(),
                    );
                    for column in 0..accepted.kernel().cols() {
                        let k = accepted.kernel();
                        equal_expression(
                            &add(vec![
                                mul(vec![z(a), k.get(0, column).unwrap().clone()]),
                                mul(vec![z(b), k.get(1, column).unwrap().clone()]),
                            ]),
                            &z(0),
                        );
                        equal_expression(
                            &add(vec![
                                mul(vec![z(c), k.get(0, column).unwrap().clone()]),
                                mul(vec![z(d), k.get(1, column).unwrap().clone()]),
                            ]),
                            &z(0),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn symbolic_obstruction_is_not_a_universal_inconsistency_claim() {
    let a = zeros(1, 1);
    for value in [x("t"), pow(x("t"), 2), add(vec![pow(x("t"), 2), z(1)])] {
        let rhs = matrix(1, 1, vec![value]);
        assert_eq!(
            a.metered_polynomial_gauss_jordan_solve(&rhs, &mut Unbounded),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
    }
    for (rows, columns, values) in [
        (2, 1, vec![x("t"), z(1)]),
        (2, 1, vec![z(1), x("t")]),
        (1, 2, vec![x("t"), i()]),
        (1, 2, vec![i(), x("t")]),
    ] {
        let source = zeros(rows, 1);
        let rhs = matrix(rows, columns, values);
        assert_eq!(
            source
                .metered_polynomial_affine_solution(&rhs, &mut Unbounded)
                .unwrap(),
            None
        );
    }
}

#[test]
fn inconsistency_certificate_cannot_forge_a_constant_obstruction() {
    let a = zeros(1, 1);
    let b = matrix(1, 1, vec![z(1)]);
    let candidate = a
        .polynomial_affine_candidate_with_meter(&b, &mut Unbounded)
        .unwrap();
    assert_eq!(
        a.verify_polynomial_affine_candidate(&b, &candidate, &mut Unbounded)
            .unwrap(),
        None
    );
    let changed = matrix(1, 1, vec![x("t")]);
    assert!(matches!(
        a.verify_polynomial_affine_candidate(&changed, &candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_))
    ));
    let conditional = PolynomialAffineCandidate {
        transformed_rhs: changed.clone(),
        ..candidate.clone()
    };
    assert_eq!(
        a.verify_polynomial_affine_candidate(&changed, &conditional, &mut Unbounded),
        Err(MatrixError::UnsupportedCertificateDomain)
    );
    assert!(matches!(
        a.verify_polynomial_affine_candidate(&zeros(1, 1), &candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

#[test]
fn rank_kernel_particular_transform_and_source_mutants_are_rejected() {
    let (a, b, good) = authored();
    let mut mutants = Vec::new();
    let mut changed = good.clone();
    changed.kernel = Some(zeros(2, 0));
    mutants.push(changed);
    let mut changed = good.clone();
    changed.kernel = Some(zeros(2, 1));
    mutants.push(changed);
    let mut changed = good.clone();
    changed.kernel = Some(matrix(2, 1, vec![mul(vec![z(-2), i()]), z(2)]));
    mutants.push(changed);
    let mut changed = good.clone();
    changed.particular = None;
    changed.kernel = None;
    mutants.push(changed);
    let mut changed = good.clone();
    changed.particular = Some(zeros(2, 2));
    mutants.push(changed);
    let mut changed = good.clone();
    changed.transformed_rhs = replace(&changed.transformed_rhs, 0, x("forged"));
    mutants.push(changed);
    let mut changed = good.clone();
    changed.reduction.pivots.clear();
    mutants.push(changed);
    let mut changed = good.clone();
    changed.reduction.inverse_transform = Matrix::eye(2).unwrap();
    mutants.push(changed);
    let mut changed = good.clone();
    changed.reduction.transform = zeros(2, 2);
    mutants.push(changed);
    let mut changed = good.clone();
    let p = changed.particular.as_ref().unwrap();
    // This adds a valid kernel vector to the particular, so the residual is
    // still zero. Canonical free-coordinate requirements must reject it.
    changed.particular = Some(matrix(
        2,
        2,
        vec![
            add(vec![p.get(0, 0).unwrap().clone(), mul(vec![z(-1), i()])]),
            p.get(0, 1).unwrap().clone(),
            z(1),
            z(0),
        ],
    ));
    mutants.push(changed);
    for changed in mutants {
        assert!(matches!(
            a.verify_polynomial_affine_candidate(&b, &changed, &mut Unbounded),
            Err(MatrixError::InvalidCertificate(_))
        ));
    }
    assert!(
        a.verify_polynomial_affine_candidate(&replace(&b, 0, z(5)), &good, &mut Unbounded)
            .is_err()
    );
    assert!(
        replace(&a, 0, z(2))
            .verify_polynomial_affine_candidate(&b, &good, &mut Unbounded)
            .is_err()
    );
}

#[test]
fn typed_coordinates_cannot_be_replaced_by_equal_printed_names() {
    let first = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([1; 32]));
    let second = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([2; 32]));
    let b = matrix(
        1,
        1,
        vec![add(vec![
            Expr::Sym(first.clone()),
            mul(vec![z(2), Expr::Sym(second.clone())]),
        ])],
    );
    let a = matrix(1, 2, vec![z(1), z(0)]);
    let mut candidate = a
        .polynomial_affine_candidate_with_meter(&b, &mut Unbounded)
        .unwrap();
    let accepted = a
        .verify_polynomial_affine_candidate(&b, &candidate, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(
        accepted
            .generators()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([first, second])
    );
    candidate.particular = Some(matrix(2, 1, vec![x("same"), z(0)]));
    assert!(matches!(
        a.verify_polynomial_affine_candidate(&b, &candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

#[test]
fn fresh_parameters_reserve_even_cancelled_source_atoms() {
    let a = matrix(1, 3, vec![z(1), z(1), z(0)]);
    let b = matrix(
        1,
        2,
        vec![
            add(vec![x("tau0"), mul(vec![z(-1), x("tau0")]), x("tau2")]),
            mul(vec![z(0), x("tau1")]),
        ],
    );
    let (solution, parameters, free) = a
        .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1, 2]);
    assert_eq!(
        parameters,
        matrix(2, 2, vec![x("tau3"), x("tau4"), x("tau5"), x("tau6")])
    );
    equal_expression(
        solution.get(0, 0).unwrap(),
        &add(vec![x("tau2"), mul(vec![z(-1), x("tau3")])]),
    );
    equal_expression(solution.get(0, 1).unwrap(), &mul(vec![z(-1), x("tau4")]));
}

#[test]
fn all_empty_axes_and_zero_rank_sources_keep_complete_freedom() {
    for (rows, columns) in [(0, 0), (0, 3), (4, 0), (2, 4)] {
        for rhs_columns in [0, 1, 3] {
            let a = zeros(rows, columns);
            let b = zeros(rows, rhs_columns);
            let accepted = a
                .metered_polynomial_affine_solution(&b, &mut Unbounded)
                .unwrap()
                .unwrap();
            assert_eq!(accepted.particular(), &zeros(columns, rhs_columns));
            assert_eq!(accepted.kernel(), &Matrix::eye(columns).unwrap());
            let (solution, parameters, free) = a
                .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
                .unwrap()
                .unwrap();
            assert_eq!(solution, parameters);
            assert_eq!((solution.rows(), solution.cols()), (columns, rhs_columns));
            assert_eq!(free, (0..columns).collect::<Vec<_>>());
        }
    }
}

#[test]
fn original_poles_and_unsupported_held_terms_never_disappear() {
    let source = zeros(1, 2);
    for value in [
        mul(vec![z(0), x("x"), pow(z(0), -1)]),
        mul(vec![x("x"), pow(z(0), 0)]),
    ] {
        assert_eq!(
            source
                .metered_polynomial_gauss_jordan_solve(&matrix(1, 1, vec![value]), &mut Unbounded),
            Err(MatrixError::DivisionByZero)
        );
    }
    for value in [
        pow(x("x"), -1),
        mul(vec![z(0), pow(x("x"), -1)]),
        pow(x("x"), 0),
        mul(vec![z(0), Expr::Function("unknown".into(), vec![x("x")])]),
    ] {
        assert_eq!(
            source
                .metered_polynomial_gauss_jordan_solve(&matrix(1, 1, vec![value]), &mut Unbounded),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
    }
    let bad_source = matrix(1, 1, vec![mul(vec![z(0), pow(z(0), -1)])]);
    assert_eq!(
        bad_source
            .metered_polynomial_gauss_jordan_solve(&matrix(1, 1, vec![x("x")]), &mut Unbounded),
        Err(MatrixError::DivisionByZero)
    );
}

#[test]
fn bounded_axes_coefficients_and_ring_expansion_refuse_explicitly() {
    for (a, b) in [
        (zeros(0, 33), zeros(0, 1)),
        (zeros(33, 0), zeros(33, 1)),
        (zeros(1, 1), matrix(1, 33, vec![x("x"); 33])),
        (
            zeros(1, 1),
            matrix(1, 1, vec![Expr::Integer(BigInt::from(1) << 4096u32)]),
        ),
        (zeros(1, 1), matrix(1, 1, vec![pow(x("x"), 65)])),
        (
            zeros(1, 1),
            matrix(
                1,
                1,
                vec![add((0..9).map(|n| x(&format!("x{n}"))).collect())],
            ),
        ),
    ] {
        assert!(matches!(
            a.metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
}

#[derive(Default)]
struct Recording {
    charges: [u64; DIMENSION_COUNT],
    checkpoints: usize,
    cancel_at: Option<usize>,
}
impl BudgetMeter for Recording {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charges[dimension.index()] += amount;
        Ok(())
    }
    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        for &(d, n) in charges {
            self.charge(d, n)?;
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
fn generation_verification_and_publication_share_exact_cumulative_limits() {
    let a = matrix(1, 2, vec![i(), z(1)]);
    let b = matrix(1, 1, vec![add(vec![pow(x("x"), 2), x("tau0")])]);
    let mut recorded = Recording::default();
    a.metered_polynomial_gauss_jordan_solve(&b, &mut recorded)
        .unwrap()
        .unwrap();
    let limits = BudgetLimits {
        dimensions: recorded.charges,
        verifier_pool: 0,
    };
    a.metered_polynomial_gauss_jordan_solve(&b, &mut Budget::new(limits))
        .unwrap()
        .unwrap();
    for dimension in Dimension::ALL {
        if recorded.charges[dimension.index()] == 0 {
            continue;
        }
        let mut short = limits;
        short.dimensions[dimension.index()] -= 1;
        assert!(matches!(
            a.metered_polynomial_gauss_jordan_solve(&b, &mut Budget::new(short)),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    for point in [
        1,
        recorded.checkpoints / 4,
        recorded.checkpoints / 2,
        recorded.checkpoints * 3 / 4,
        recorded.checkpoints - 1,
        recorded.checkpoints,
    ] {
        let mut meter = Recording {
            cancel_at: Some(point),
            ..Recording::default()
        };
        assert_eq!(
            a.metered_polynomial_gauss_jordan_solve(&b, &mut meter),
            Err(MatrixError::Cancelled)
        );
    }
}

#[test]
fn independent_verifier_respects_its_own_budget_and_terminal_checkpoint() {
    let (a, b, candidate) = authored();
    let mut recorded = Recording::default();
    a.verify_polynomial_affine_candidate(&b, &candidate, &mut recorded)
        .unwrap()
        .unwrap();
    let mut limits = BudgetLimits {
        dimensions: recorded.charges,
        verifier_pool: 0,
    };
    limits.dimensions[Dimension::ComputeSteps.index()] -= 1;
    assert!(matches!(
        a.verify_polynomial_affine_candidate(&b, &candidate, &mut Budget::new(limits)),
        Err(MatrixError::ResourceLimit(_))
    ));
    let mut meter = Recording {
        cancel_at: Some(recorded.checkpoints),
        ..Recording::default()
    };
    assert_eq!(
        a.verify_polynomial_affine_candidate(&b, &candidate, &mut meter),
        Err(MatrixError::Cancelled)
    );
}
