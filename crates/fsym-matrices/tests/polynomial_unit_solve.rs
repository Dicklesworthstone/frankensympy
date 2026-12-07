//! General polynomial coefficient solves with unconditional uniqueness.
//! Hand-derived inverse families, independent expansion, forged witnesses,
//! original-domain refusals and shared request limits exercise both phases.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BigInt, Constant, Expr, Symbol, SymbolIdentity};
use fsym_matrices::{Matrix, MatrixError, PolynomialLinearSystemCandidate};
use std::collections::BTreeSet;
use std::sync::Arc;

fn integer(value: i64) -> Expr {
    Expr::from_i64(value)
}

fn variable(name: &str) -> Expr {
    Expr::symbol(name)
}

fn add(values: Vec<Expr>) -> Expr {
    Expr::Add(values)
}

fn multiply(values: Vec<Expr>) -> Expr {
    Expr::Mul(values)
}

fn negative(value: Expr) -> Expr {
    multiply(vec![integer(-1), value])
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(integer(exponent)))
}

fn matrix(rows: usize, columns: usize, entries: Vec<Expr>) -> Matrix {
    Matrix::new(rows, columns, entries).unwrap()
}

fn assert_same(actual: &Matrix, expected: &Matrix) {
    assert_eq!(
        (actual.rows(), actual.cols()),
        (expected.rows(), expected.cols())
    );
    for (actual, expected) in actual.data().iter().zip(expected.data()) {
        let difference = add(vec![actual.clone(), negative(expected.clone())]);
        // This oracle expands through a separate crate, not the solve's
        // polynomial reader, scatter product or reference coefficient dots.
        assert_eq!(
            fsym_simplify::simplify(&fsym_simplify::expand(&difference)),
            integer(0),
            "actual={actual}; expected={expected}"
        );
    }
}

fn shear_pair(x: Expr, y: Expr) -> (Matrix, Matrix) {
    let diagonal = add(vec![integer(1), multiply(vec![x.clone(), y.clone()])]);
    (
        matrix(
            2,
            2,
            vec![diagonal.clone(), x.clone(), y.clone(), integer(1)],
        ),
        matrix(2, 2, vec![integer(1), negative(x), negative(y), diagonal]),
    )
}

#[test]
fn both_row_and_column_swaps_solve_a_nonlinear_parameter_matrix() {
    let (a, inverse) = shear_pair(variable("x"), variable("y"));
    let b = Matrix::eye(2).unwrap();
    let candidate = a
        .polynomial_unit_linear_system_candidate_with_meter(&b, &mut Unbounded)
        .unwrap();
    assert_same(&candidate.solution, &inverse);
    assert_same(&candidate.left_inverse, &inverse);
    a.verify_polynomial_unit_linear_system_candidate(&b, &candidate, &mut Unbounded)
        .unwrap();
    assert_same(
        &a.metered_polynomial_unit_solve(&b, &mut Unbounded).unwrap(),
        &inverse,
    );
    assert_same(&a.solve(&b).unwrap(), &inverse);
}

#[test]
fn column_only_and_row_only_permutations_preserve_multiple_rhs_coordinates() {
    let x = variable("x");
    let y = variable("y");
    let xy_plus_one = add(vec![integer(1), multiply(vec![x.clone(), y.clone()])]);
    let cases = [
        (
            matrix(
                2,
                2,
                vec![x.clone(), integer(1), xy_plus_one.clone(), y.clone()],
            ),
            matrix(
                2,
                2,
                vec![
                    negative(y.clone()),
                    integer(1),
                    xy_plus_one.clone(),
                    negative(x.clone()),
                ],
            ),
        ),
        (
            matrix(
                2,
                2,
                vec![x.clone(), xy_plus_one.clone(), integer(1), y.clone()],
            ),
            matrix(
                2,
                2,
                vec![negative(y), xy_plus_one, integer(1), negative(x)],
            ),
        ),
    ];
    for (a, expected) in cases {
        let identity = Matrix::eye(2).unwrap();
        assert_same(
            &a.metered_polynomial_unit_solve(&identity, &mut Unbounded)
                .unwrap(),
            &expected,
        );
    }
}

#[test]
fn a_three_cycle_column_permutation_restores_the_original_unknown_order() {
    // The selected columns are [1, 2, 0]. Unlike a single transposition,
    // this permutation differs from its inverse.
    let x = variable("x");
    let y = variable("y");
    let a = matrix(
        3,
        3,
        vec![
            x.clone(),
            integer(1),
            integer(0),
            y.clone(),
            integer(0),
            integer(1),
            integer(1),
            integer(0),
            integer(0),
        ],
    );
    let inverse = matrix(
        3,
        3,
        vec![
            integer(0),
            integer(0),
            integer(1),
            integer(1),
            integer(0),
            negative(x),
            integer(0),
            integer(1),
            negative(y),
        ],
    );
    assert_same(
        &a.metered_polynomial_unit_solve(&Matrix::eye(3).unwrap(), &mut Unbounded)
            .unwrap(),
        &inverse,
    );
}

#[test]
fn new_rhs_coordinates_and_nonlinear_multi_rhs_terms_use_the_original_ring() {
    let x = variable("x");
    let y = variable("y");
    let z = variable("z");
    let (a, _) = shear_pair(x.clone(), y.clone());
    let b = matrix(
        2,
        2,
        vec![
            power(z.clone(), 2),
            integer(3),
            z.clone(),
            power(y.clone(), 2),
        ],
    );
    let common = add(vec![integer(1), multiply(vec![x.clone(), y.clone()])]);
    let expected = matrix(
        2,
        2,
        vec![
            add(vec![
                power(z.clone(), 2),
                negative(multiply(vec![x.clone(), z.clone()])),
            ]),
            add(vec![
                integer(3),
                negative(multiply(vec![x, power(y.clone(), 2)])),
            ]),
            add(vec![
                negative(multiply(vec![y.clone(), power(z.clone(), 2)])),
                multiply(vec![common.clone(), z]),
            ]),
            add(vec![
                negative(multiply(vec![integer(3), y.clone()])),
                multiply(vec![common, power(y, 2)]),
            ]),
        ],
    );
    assert_same(
        &a.metered_polynomial_unit_solve(&b, &mut Unbounded).unwrap(),
        &expected,
    );
}

#[test]
fn nonreal_rational_units_are_divided_exactly() {
    let x = variable("x");
    let i = Expr::Const(Constant::I);
    let unit = add(vec![integer(1), i.clone()]);
    let a = matrix(2, 2, vec![x.clone(), unit, integer(1), integer(0)]);
    let b = matrix(2, 1, vec![integer(0), integer(1)]);
    let expected = matrix(
        2,
        1,
        vec![
            integer(1),
            multiply(vec![
                Expr::rational(-1, 2).unwrap(),
                add(vec![integer(1), negative(i)]),
                x,
            ]),
        ],
    );
    assert_same(
        &a.metered_polynomial_unit_solve(&b, &mut Unbounded).unwrap(),
        &expected,
    );
}

#[test]
fn hand_derived_shear_family_covers_distinct_nonconstant_entries() {
    for first in [-3, -1, 1, 2] {
        for second in [-2, 1, 3] {
            let x = add(vec![
                multiply(vec![integer(first), variable("x")]),
                integer(2),
            ]);
            let y = add(vec![power(variable("y"), 2), integer(second)]);
            let (a, inverse) = shear_pair(x, y);
            assert_same(
                &a.metered_polynomial_unit_solve(&Matrix::eye(2).unwrap(), &mut Unbounded)
                    .unwrap(),
                &inverse,
            );
        }
    }
}

#[test]
fn checker_accepts_a_handwritten_inverse_outside_the_generator_subset() {
    // Every entry is nonconstant, but the determinant is identically one.
    // This requires more than selecting an existing constant pivot. The
    // independent checker must not repeat the generator's search or refusal.
    let x = variable("x");
    let a = matrix(
        2,
        2,
        vec![
            x.clone(),
            add(vec![x.clone(), integer(1)]),
            add(vec![x.clone(), integer(-1)]),
            x.clone(),
        ],
    );
    let inverse = matrix(
        2,
        2,
        vec![
            x.clone(),
            add(vec![negative(x.clone()), integer(-1)]),
            add(vec![integer(1), negative(x.clone())]),
            x,
        ],
    );
    let b = Matrix::eye(2).unwrap();
    assert_eq!(
        a.metered_polynomial_unit_solve(&b, &mut Unbounded),
        Err(MatrixError::SymbolicZeroUndetermined)
    );
    a.verify_polynomial_unit_linear_system_candidate(
        &b,
        &PolynomialLinearSystemCandidate {
            left_inverse: inverse.clone(),
            solution: inverse,
        },
        &mut Unbounded,
    )
    .unwrap();
}

#[test]
fn full_residual_and_uniqueness_checks_reject_independent_witness_mutations() {
    let (a, inverse) = shear_pair(variable("x"), variable("y"));
    let b = Matrix::eye(2).unwrap();
    let original = PolynomialLinearSystemCandidate {
        left_inverse: inverse.clone(),
        solution: inverse,
    };
    for changed_inverse in [false, true] {
        for index in 0..4 {
            let mut bad = original.clone();
            let witness = if changed_inverse {
                &mut bad.left_inverse
            } else {
                &mut bad.solution
            };
            let mut values = witness.data().to_vec();
            values[index] = add(vec![values[index].clone(), variable("x")]);
            *witness = matrix(2, 2, values);
            assert!(matches!(
                a.verify_polynomial_unit_linear_system_candidate(&b, &bad, &mut Unbounded),
                Err(MatrixError::InvalidCertificate(_))
            ));
        }
    }
    // Even a correct zero residual cannot prove uniqueness for a singular A.
    let singular = Matrix::zeros(1, 1).unwrap();
    let candidate = PolynomialLinearSystemCandidate {
        left_inverse: singular.clone(),
        solution: singular.clone(),
    };
    assert!(matches!(
        singular.verify_polynomial_unit_linear_system_candidate(
            &singular,
            &candidate,
            &mut Unbounded
        ),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

#[test]
fn verifier_catches_rhs_terms_missing_from_every_proposed_product() {
    let a = Matrix::eye(1).unwrap();
    let b = matrix(
        1,
        1,
        vec![add(vec![variable("x"), power(variable("x"), 3)])],
    );
    let candidate = PolynomialLinearSystemCandidate {
        left_inverse: a.clone(),
        solution: matrix(1, 1, vec![variable("x")]),
    };
    assert!(matches!(
        a.verify_polynomial_unit_linear_system_candidate(&b, &candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

fn symbols(expression: &Expr, result: &mut BTreeSet<Symbol>) {
    match expression {
        Expr::Sym(symbol) => {
            result.insert(symbol.clone());
        }
        Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
            for child in children {
                symbols(child, result);
            }
        }
        Expr::Pow(base, exponent) => {
            symbols(base, result);
            symbols(exponent, result);
        }
        _ => {}
    }
}

#[test]
fn complete_symbol_identity_is_preserved_and_cannot_be_forged_by_name() {
    let first = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([1; 32]));
    let second = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([2; 32]));
    let (a, inverse) = shear_pair(Expr::Sym(first.clone()), Expr::Sym(second.clone()));
    let b = Matrix::eye(2).unwrap();
    let solved = a.metered_polynomial_unit_solve(&b, &mut Unbounded).unwrap();
    let mut found = BTreeSet::new();
    for entry in solved.data() {
        symbols(entry, &mut found);
    }
    assert_eq!(found, BTreeSet::from([first, second]));
    let mut entries = inverse.data().to_vec();
    entries[1] = negative(variable("same"));
    let candidate = PolynomialLinearSystemCandidate {
        left_inverse: inverse,
        solution: matrix(2, 2, entries),
    };
    assert!(matches!(
        a.verify_polynomial_unit_linear_system_candidate(&b, &candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

#[test]
fn nonunit_residual_blocks_refuse_without_claiming_singularity() {
    let x = variable("x");
    let a = matrix(2, 2, vec![x.clone(), integer(0), integer(0), integer(1)]);
    assert_eq!(
        a.metered_polynomial_unit_solve(&Matrix::eye(2).unwrap(), &mut Unbounded),
        Err(MatrixError::SymbolicZeroUndetermined)
    );
    let singular = matrix(
        2,
        2,
        vec![
            x.clone(),
            integer(1),
            multiply(vec![integer(2), x]),
            integer(2),
        ],
    );
    assert_eq!(
        singular.metered_polynomial_unit_solve(&Matrix::zeros(2, 1).unwrap(), &mut Unbounded),
        Err(MatrixError::SingularMatrix)
    );
}

#[test]
fn empty_right_sides_still_require_a_full_inverse_and_empty_sources_preserve_shape() {
    let (a, _) = shear_pair(variable("x"), variable("y"));
    assert_eq!(
        a.metered_polynomial_unit_solve(&Matrix::zeros(2, 0).unwrap(), &mut Unbounded)
            .unwrap(),
        Matrix::zeros(2, 0).unwrap()
    );
    let empty = Matrix::zeros(0, 0).unwrap();
    assert_eq!(
        empty
            .metered_polynomial_unit_solve(&Matrix::zeros(0, 3).unwrap(), &mut Unbounded)
            .unwrap(),
        Matrix::zeros(0, 3).unwrap()
    );
    assert_eq!(
        Matrix::zeros(1, 1)
            .unwrap()
            .metered_polynomial_unit_solve(&Matrix::zeros(1, 0).unwrap(), &mut Unbounded),
        Err(MatrixError::SingularMatrix)
    );
}

#[test]
fn malformed_shapes_and_unrelated_witness_coordinates_are_rejected() {
    assert!(matches!(
        Matrix::zeros(2, 1)
            .unwrap()
            .metered_polynomial_unit_solve(&Matrix::zeros(2, 1).unwrap(), &mut Unbounded),
        Err(MatrixError::NotSquare(2, 1))
    ));
    assert!(matches!(
        Matrix::eye(2)
            .unwrap()
            .metered_polynomial_unit_solve(&Matrix::zeros(1, 1).unwrap(), &mut Unbounded),
        Err(MatrixError::ShapeMismatch(..))
    ));
    let a = Matrix::eye(1).unwrap();
    for candidate in [
        PolynomialLinearSystemCandidate {
            left_inverse: Matrix::eye(2).unwrap(),
            solution: a.clone(),
        },
        PolynomialLinearSystemCandidate {
            left_inverse: a.clone(),
            solution: matrix(1, 1, vec![variable("foreign")]),
        },
    ] {
        assert!(matches!(
            a.verify_polynomial_unit_linear_system_candidate(&a, &candidate, &mut Unbounded),
            Err(MatrixError::InvalidCertificate(_))
        ));
    }
}

#[test]
fn undefined_original_coefficient_and_rhs_children_cannot_cancel_away() {
    let zero_times_pole = multiply(vec![integer(0), power(integer(0), -1)]);
    let invalid = matrix(1, 1, vec![add(vec![integer(1), zero_times_pole])]);
    let identity = Matrix::eye(1).unwrap();
    for (a, b) in [(&invalid, &identity), (&identity, &invalid)] {
        assert_eq!(
            a.metered_polynomial_unit_solve(b, &mut Unbounded),
            Err(MatrixError::DivisionByZero)
        );
    }
    let cancelled_denominator = matrix(
        1,
        1,
        vec![multiply(vec![variable("x"), power(variable("x"), -1)])],
    );
    assert_eq!(
        cancelled_denominator.metered_polynomial_unit_solve(&identity, &mut Unbounded),
        Err(MatrixError::UnsupportedCertificateDomain)
    );
}

#[test]
fn existing_axis_symbol_degree_and_coefficient_limits_are_not_relaxed() {
    let identity = Matrix::eye(1).unwrap();
    for entry in [
        Expr::Integer(BigInt::one() << 4097u32),
        power(variable("x"), 65),
        add((0..9)
            .map(|i| variable(&format!("coordinate_{i}")))
            .collect()),
    ] {
        let large = matrix(1, 1, vec![entry]);
        assert!(matches!(
            large.metered_polynomial_unit_solve(&identity, &mut Unbounded),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    assert!(matches!(
        Matrix::eye(33)
            .unwrap()
            .metered_polynomial_unit_solve(&Matrix::zeros(33, 0).unwrap(), &mut Unbounded),
        Err(MatrixError::ResourceLimit(_))
    ));
    // The degree increase happens during elimination, after source admission.
    let x = variable("x");
    let overflowing = matrix(
        2,
        2,
        vec![integer(1), power(x.clone(), 40), power(x, 40), integer(1)],
    );
    assert!(matches!(
        overflowing.metered_polynomial_unit_solve(&Matrix::eye(2).unwrap(), &mut Unbounded),
        Err(MatrixError::ResourceLimit(_))
    ));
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
        for &(dimension, amount) in charges {
            self.charge(dimension, amount)?;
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
fn generation_verification_and_publication_share_one_exact_budget() {
    let (a, _) = shear_pair(variable("x"), variable("y"));
    let b = matrix(2, 1, vec![integer(1), integer(0)]);
    let mut measured = Recording::default();
    let expected = a.metered_polynomial_unit_solve(&b, &mut measured).unwrap();
    let limits = BudgetLimits {
        dimensions: measured.charges,
        verifier_pool: 0,
    };
    assert_eq!(
        a.metered_polynomial_unit_solve(&b, &mut Budget::new(limits))
            .unwrap(),
        expected
    );
    for dimension in Dimension::ALL {
        if limits.dimensions[dimension.index()] == 0 {
            continue;
        }
        let mut short = limits;
        short.dimensions[dimension.index()] -= 1;
        assert!(matches!(
            a.metered_polynomial_unit_solve(&b, &mut Budget::new(short)),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    for cancel_at in [
        1,
        measured.checkpoints / 4,
        measured.checkpoints / 2,
        measured.checkpoints * 3 / 4,
        measured.checkpoints - 1,
        measured.checkpoints,
    ] {
        assert_eq!(
            a.metered_polynomial_unit_solve(
                &b,
                &mut Recording {
                    cancel_at: Some(cancel_at),
                    ..Default::default()
                }
            ),
            Err(MatrixError::Cancelled)
        );
    }
}

#[test]
fn independent_verifier_observes_original_domains_and_final_cancellation() {
    let (a, inverse) = shear_pair(variable("x"), variable("y"));
    let b = Matrix::eye(2).unwrap();
    let candidate = PolynomialLinearSystemCandidate {
        left_inverse: inverse.clone(),
        solution: inverse,
    };
    let mut measured = Recording::default();
    a.verify_polynomial_unit_linear_system_candidate(&b, &candidate, &mut measured)
        .unwrap();
    for cut in [1, measured.checkpoints / 2, measured.checkpoints] {
        assert_eq!(
            a.verify_polynomial_unit_linear_system_candidate(
                &b,
                &candidate,
                &mut Recording {
                    cancel_at: Some(cut),
                    ..Default::default()
                }
            ),
            Err(MatrixError::Cancelled)
        );
    }
    let mut short = BudgetLimits {
        dimensions: measured.charges,
        verifier_pool: 0,
    };
    short.dimensions[Dimension::ComputeSteps.index()] -= 1;
    assert!(matches!(
        a.verify_polynomial_unit_linear_system_candidate(&b, &candidate, &mut Budget::new(short)),
        Err(MatrixError::ResourceLimit(_))
    ));
    let invalid_rhs = matrix(
        2,
        2,
        vec![
            integer(1),
            integer(0),
            integer(0),
            add(vec![
                integer(1),
                multiply(vec![integer(0), power(integer(0), -1)]),
            ]),
        ],
    );
    assert_eq!(
        a.verify_polynomial_unit_linear_system_candidate(&invalid_rhs, &candidate, &mut Unbounded),
        Err(MatrixError::DivisionByZero)
    );
}
