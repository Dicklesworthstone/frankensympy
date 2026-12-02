//! Caller-owned typed coordinates composed with independently checked
//! constant-Q(i) affine families, without substitution or source capture.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{Constant, Expr, Symbol, SymbolIdentity};
use fsym_matrices::{Matrix, MatrixError};
use std::sync::Arc;

fn z(value: i64) -> Expr {
    Expr::from_i64(value)
}
fn x(name: &str) -> Expr {
    Expr::symbol(name)
}
fn typed(name: &str, tag: u8) -> Expr {
    Expr::Sym(Symbol::with_identity(
        name,
        SymbolIdentity::from_assumptions_digest([tag; 32]),
    ))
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
fn matrix(rows: usize, columns: usize, values: Vec<Expr>) -> Matrix {
    Matrix::new(rows, columns, values).unwrap()
}
fn zeros(rows: usize, columns: usize) -> Matrix {
    Matrix::zeros(rows, columns).unwrap()
}

fn equal(actual: &Expr, expected: &Expr) {
    let residual = add(vec![actual.clone(), mul(vec![z(-1), expected.clone()])]);
    // This expression expansion oracle is independent of the affine
    // generator, its row transforms and its polynomial coefficient checker.
    assert_eq!(
        fsym_simplify::simplify(&fsym_simplify::expand(&residual)),
        z(0),
        "actual={actual}; expected={expected}"
    );
}

fn residuals(a: &Matrix, b: &Matrix, solution: &Matrix) {
    assert_eq!((solution.rows(), solution.cols()), (a.cols(), 1));
    for row in 0..a.rows() {
        let terms = (0..a.cols())
            .map(|column| {
                mul(vec![
                    a.get(row, column).unwrap().clone(),
                    solution.get(column, 0).unwrap().clone(),
                ])
            })
            .collect();
        equal(&add(terms), b.get(row, 0).unwrap());
    }
}

#[test]
fn independently_derived_complex_family_preserves_every_caller_free_coordinate() {
    let coordinates = vec![x("u"), x("v"), x("w")];
    let polynomial = add(vec![pow(x("p"), 2), mul(vec![i(), x("q")])]);
    let a = matrix(
        2,
        3,
        vec![i(), z(1), z(0), mul(vec![z(2), i()]), z(2), z(0)],
    );
    let b = matrix(2, 1, vec![polynomial.clone(), mul(vec![z(2), polynomial])]);
    let original = (a.clone(), b.clone(), coordinates.clone());
    let (solution, free) = a
        .metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1, 2]);
    equal(
        solution.get(0, 0).unwrap(),
        &add(vec![
            x("q"),
            mul(vec![z(-1), i(), pow(x("p"), 2)]),
            mul(vec![i(), x("v")]),
        ]),
    );
    assert_eq!(solution.get(1, 0).unwrap(), &coordinates[1]);
    assert_eq!(solution.get(2, 0).unwrap(), &coordinates[2]);
    residuals(&a, &b, &solution);
    assert_eq!((a, b, coordinates), original);
}

#[test]
fn exhaustive_small_integer_sources_keep_known_rank_residuals_and_free_coordinates() {
    let coordinates = vec![x("unknown_first"), x("unknown_second")];
    let first = add(vec![pow(x("p"), 2), z(1)]);
    let second = x("q");
    for a00 in -1..=1 {
        for a01 in -1..=1 {
            for a10 in -1..=1 {
                for a11 in -1..=1 {
                    let entries = [a00, a01, a10, a11];
                    let a = matrix(2, 2, entries.into_iter().map(z).collect());
                    let b = matrix(
                        2,
                        1,
                        vec![
                            add(vec![
                                mul(vec![z(a00), first.clone()]),
                                mul(vec![z(a01), second.clone()]),
                            ]),
                            add(vec![
                                mul(vec![z(a10), first.clone()]),
                                mul(vec![z(a11), second.clone()]),
                            ]),
                        ],
                    );
                    let (solution, free) = a
                        .metered_polynomial_linsolve_with_coordinates(
                            &b,
                            &coordinates,
                            &mut Unbounded,
                        )
                        .unwrap()
                        .unwrap();
                    let rank = if a00 * a11 - a01 * a10 != 0 {
                        2
                    } else if entries.iter().any(|value| *value != 0) {
                        1
                    } else {
                        0
                    };
                    assert_eq!(free.len(), 2 - rank, "source={entries:?}");
                    assert!(free.windows(2).all(|pair| pair[0] < pair[1]));
                    for column in free {
                        assert_eq!(solution.get(column, 0).unwrap(), &coordinates[column]);
                    }
                    residuals(&a, &b, &solution);
                    if rank == 2 {
                        equal(solution.get(0, 0).unwrap(), &first);
                        equal(solution.get(1, 0).unwrap(), &second);
                    }
                }
            }
        }
    }
}

#[test]
fn plain_assumed_and_encoded_dummy_identities_are_not_printed_name_aliases() {
    let coordinates = vec![x("same"), typed("same", 0), typed("__fsymDummy_17_same", 2)];
    let parameter = typed("same", 1);
    let a = matrix(1, 3, vec![z(1), z(1), z(0)]);
    let b = matrix(1, 1, vec![pow(parameter.clone(), 2)]);
    let (solution, free) = a
        .metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1, 2]);
    assert_eq!(solution.get(1, 0).unwrap(), &coordinates[1]);
    assert_eq!(solution.get(2, 0).unwrap(), &coordinates[2]);
    equal(
        solution.get(0, 0).unwrap(),
        &add(vec![
            pow(parameter, 2),
            mul(vec![z(-1), coordinates[1].clone()]),
        ]),
    );
    residuals(&a, &b, &solution);
}

#[test]
fn source_overlap_includes_cancelled_held_pivot_and_inconsistent_coordinates() {
    let coordinate = typed("coordinate", 3);
    let coordinates = vec![coordinate.clone(), x("free")];
    for value in [
        coordinate.clone(),
        add(vec![
            coordinate.clone(),
            mul(vec![z(-1), coordinate.clone()]),
            x("parameter"),
        ]),
        mul(vec![z(0), coordinate.clone()]),
    ] {
        let a = matrix(1, 2, vec![z(1), z(0)]);
        assert!(matches!(
            a.metered_polynomial_linsolve_with_coordinates(
                &matrix(1, 1, vec![value]),
                &coordinates,
                &mut Unbounded
            ),
            Err(MatrixError::InvalidAffineParameters(
                "caller coordinate overlaps an original RHS coordinate"
            ))
        ));
    }
    let hidden = mul(vec![z(0), coordinate]);
    for (a, b) in [
        (
            Matrix::eye(2).unwrap(),
            matrix(2, 1, vec![hidden.clone(), z(2)]),
        ),
        (zeros(2, 2), matrix(2, 1, vec![hidden, z(1)])),
    ] {
        assert!(matches!(
            a.metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Unbounded),
            Err(MatrixError::InvalidAffineParameters(_))
        ));
    }
}

#[test]
fn every_coordinate_is_admitted_before_unique_empty_or_inconsistent_solving() {
    for (a, b) in [
        (Matrix::eye(2).unwrap(), zeros(2, 1)),
        (zeros(0, 2), zeros(0, 1)),
        (zeros(1, 2), matrix(1, 1, vec![z(1)])),
        (matrix(1, 2, vec![pow(z(0), -1), z(0)]), zeros(1, 1)),
    ] {
        for coordinates in [
            vec![x("a")],
            vec![x("a"), x("b"), x("c")],
            vec![x("a"), x("a")],
            vec![typed("a", 4), typed("a", 4)],
            vec![x("a"), z(0)],
            vec![x("a"), pow(x("b"), 2)],
        ] {
            assert!(matches!(
                a.metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Unbounded),
                Err(MatrixError::InvalidAffineParameters(_))
            ));
        }
    }
}

#[test]
fn coordinate_names_have_explicit_utf8_bounds_including_unused_atoms() {
    let boundary = x(&"n".repeat(4096));
    let (solution, free) = zeros(0, 1)
        .metered_polynomial_linsolve_with_coordinates(
            &zeros(0, 1),
            &[boundary.clone()],
            &mut Unbounded,
        )
        .unwrap()
        .unwrap();
    assert_eq!(solution, matrix(1, 1, vec![boundary]));
    assert_eq!(free, vec![0]);
    for oversized in [x(&"n".repeat(4097)), x(&"🦀".repeat(1025))] {
        assert!(matches!(
            Matrix::eye(1)
                .unwrap()
                .metered_polynomial_linsolve_with_coordinates(
                    &zeros(1, 1),
                    &[oversized],
                    &mut Unbounded
                ),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    let coordinates: Vec<_> = (0..33).map(|index| x(&format!("c{index}"))).collect();
    assert!(matches!(
        zeros(0, 33).metered_polynomial_linsolve_with_coordinates(
            &zeros(0, 1),
            &coordinates,
            &mut Unbounded
        ),
        Err(MatrixError::ResourceLimit(_))
    ));
}

#[test]
fn empty_axes_single_rhs_and_original_shape_contract_are_explicit() {
    for rows in [0, 1, 3] {
        for columns in [0, 1, 4] {
            let coordinates: Vec<_> = (0..columns)
                .map(|index| typed(&format!("c{index}"), index as u8))
                .collect();
            let (solution, free) = zeros(rows, columns)
                .metered_polynomial_linsolve_with_coordinates(
                    &zeros(rows, 1),
                    &coordinates,
                    &mut Unbounded,
                )
                .unwrap()
                .unwrap();
            assert_eq!(solution, matrix(columns, 1, coordinates.clone()));
            assert_eq!(free, (0..columns).collect::<Vec<_>>());
            for rhs_columns in [0, 2] {
                assert!(matches!(
                    zeros(rows, columns).metered_polynomial_linsolve_with_coordinates(
                        &zeros(rows, rhs_columns),
                        &coordinates,
                        &mut Unbounded
                    ),
                    Err(MatrixError::InvalidAffineParameters(_))
                ));
            }
        }
    }
    assert!(matches!(
        zeros(2, 1).metered_polynomial_linsolve_with_coordinates(
            &zeros(3, 1),
            &[x("u")],
            &mut Unbounded
        ),
        Err(MatrixError::ShapeMismatch(2, 1, 3, 1))
    ));
}

#[test]
fn constant_contradictions_and_symbolic_conditions_keep_their_distinct_meaning() {
    for columns in [0, 2] {
        let coordinates: Vec<_> = (0..columns).map(|index| x(&format!("u{index}"))).collect();
        let a = zeros(2, columns);
        for residual in [x("p"), pow(x("p"), 2), add(vec![pow(x("p"), 2), z(1)])] {
            assert_eq!(
                a.metered_polynomial_linsolve_with_coordinates(
                    &matrix(2, 1, vec![residual.clone(), z(0)]),
                    &coordinates,
                    &mut Unbounded
                ),
                Err(MatrixError::UnsupportedCertificateDomain)
            );
            assert_eq!(
                a.metered_polynomial_linsolve_with_coordinates(
                    &matrix(2, 1, vec![residual, z(1)]),
                    &coordinates,
                    &mut Unbounded
                ),
                Ok(None)
            );
        }
    }
}

#[test]
fn original_undefined_and_unsupported_rhs_sources_are_not_simplified_away() {
    let a = matrix(1, 2, vec![i(), z(1)]);
    let coordinates = vec![x("u"), x("v")];
    for rhs in [mul(vec![z(0), x("p"), pow(z(0), -1)]), pow(z(0), 0)] {
        assert_eq!(
            a.metered_polynomial_linsolve_with_coordinates(
                &matrix(1, 1, vec![rhs]),
                &coordinates,
                &mut Unbounded
            ),
            Err(MatrixError::DivisionByZero)
        );
    }
    for rhs in [
        pow(x("p"), -1),
        pow(x("p"), 0),
        mul(vec![z(0), Expr::Function("unknown".into(), vec![x("p")])]),
    ] {
        assert_eq!(
            a.metered_polynomial_linsolve_with_coordinates(
                &matrix(1, 1, vec![rhs]),
                &coordinates,
                &mut Unbounded
            ),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
    }
}

#[test]
fn named_rendering_does_not_change_automatic_parameter_policy() {
    let a = matrix(1, 2, vec![z(1), z(1)]);
    let b = matrix(1, 1, vec![pow(x("tau0"), 2)]);
    let before = a
        .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    let coordinates = [typed("tau0", 1), typed("tau1", 2)];
    let (solution, free) = a
        .metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1]);
    assert_eq!(solution.get(1, 0).unwrap(), &coordinates[1]);
    residuals(&a, &b, &solution);
    let after = a
        .metered_polynomial_gauss_jordan_solve(&b, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(before, after);
    assert_eq!(after.1, matrix(1, 1, vec![x("tau1")]));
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
fn coordinate_admission_sources_verification_and_rendering_share_one_budget() {
    let a = matrix(1, 2, vec![i(), z(1)]);
    let b = matrix(1, 1, vec![add(vec![pow(x("p"), 2), z(1)])]);
    let coordinates = vec![typed("named_pivot", 1), typed(&"named_free".repeat(20), 2)];
    let mut measured = Recording::default();
    a.metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut measured)
        .unwrap()
        .unwrap();
    let limits = BudgetLimits {
        dimensions: measured.charges,
        verifier_pool: 0,
    };
    a.metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut Budget::new(limits))
        .unwrap()
        .unwrap();
    for dimension in Dimension::ALL {
        if measured.charges[dimension.index()] == 0 {
            continue;
        }
        let mut short = limits;
        short.dimensions[dimension.index()] -= 1;
        assert!(matches!(
            a.metered_polynomial_linsolve_with_coordinates(
                &b,
                &coordinates,
                &mut Budget::new(short)
            ),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    for checkpoint in [
        1,
        2,
        measured.checkpoints / 4,
        measured.checkpoints / 2,
        measured.checkpoints - 1,
        measured.checkpoints,
    ] {
        let mut meter = Recording {
            cancel_at: Some(checkpoint),
            ..Recording::default()
        };
        assert_eq!(
            a.metered_polynomial_linsolve_with_coordinates(&b, &coordinates, &mut meter),
            Err(MatrixError::Cancelled)
        );
    }
}

#[test]
fn row_rhs_is_checked_against_its_original_order_without_a_transpose_copy() {
    let coordinates = [typed("row_pivot", 1), typed("row_free", 2)];
    let polynomial = add(vec![pow(x("p"), 2), mul(vec![i(), x("q")])]);
    let a = matrix(
        3,
        2,
        vec![z(1), i(), z(2), mul(vec![z(2), i()]), z(0), z(0)],
    );
    let row = matrix(
        1,
        3,
        vec![
            polynomial.clone(),
            mul(vec![z(2), polynomial.clone()]),
            z(0),
        ],
    );
    let original_row = row.clone();
    let (solution, free) = a
        .metered_polynomial_linsolve_row_with_coordinates(&row, &coordinates, &mut Unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(free, vec![1]);
    assert_eq!(solution.get(1, 0).unwrap(), &coordinates[1]);
    equal(
        solution.get(0, 0).unwrap(),
        &add(vec![
            polynomial,
            mul(vec![z(-1), i(), coordinates[1].clone()]),
        ]),
    );
    residuals(&a, &matrix(3, 1, original_row.data().to_vec()), &solution);
    assert_eq!(row, original_row);
    for columns in [0, 1, 3] {
        let coordinates: Vec<_> = (0..columns)
            .map(|column| typed(&format!("empty{column}"), column as u8))
            .collect();
        let (solution, free) = zeros(0, columns)
            .metered_polynomial_linsolve_row_with_coordinates(
                &zeros(1, 0),
                &coordinates,
                &mut Unbounded,
            )
            .unwrap()
            .unwrap();
        assert_eq!(solution, matrix(columns, 1, coordinates));
        assert_eq!(free, (0..columns).collect::<Vec<_>>());
    }
}

#[test]
fn row_rhs_keeps_shape_original_domain_overlap_and_consistency_guards() {
    let coordinates = [x("u"), x("v")];
    let a = zeros(2, 2);
    for rhs in [zeros(0, 2), zeros(2, 1), zeros(2, 2)] {
        assert!(matches!(
            a.metered_polynomial_linsolve_row_with_coordinates(
                &rhs,
                &coordinates,
                &mut Unbounded,
            ),
            Err(MatrixError::InvalidAffineParameters(_))
        ));
    }
    assert!(matches!(
        a.metered_polynomial_linsolve_row_with_coordinates(
            &zeros(1, 3),
            &coordinates,
            &mut Unbounded,
        ),
        Err(MatrixError::ShapeMismatch(2, 2, 3, 1))
    ));
    assert!(matches!(
        a.metered_polynomial_linsolve_with_coordinates(
            &zeros(1, 2),
            &coordinates,
            &mut Unbounded,
        ),
        Err(MatrixError::InvalidAffineParameters(_))
    ));
    assert_eq!(
        a.metered_polynomial_linsolve_row_with_coordinates(
            &matrix(1, 2, vec![x("p"), z(1)]),
            &coordinates,
            &mut Unbounded,
        ),
        Ok(None)
    );
    assert_eq!(
        a.metered_polynomial_linsolve_row_with_coordinates(
            &matrix(1, 2, vec![x("p"), z(0)]),
            &coordinates,
            &mut Unbounded,
        ),
        Err(MatrixError::UnsupportedCertificateDomain)
    );
    assert!(matches!(
        a.metered_polynomial_linsolve_row_with_coordinates(
            &matrix(1, 2, vec![z(1), mul(vec![z(0), coordinates[0].clone()])]),
            &coordinates,
            &mut Unbounded,
        ),
        Err(MatrixError::InvalidAffineParameters(_))
    ));
    assert_eq!(
        a.metered_polynomial_linsolve_row_with_coordinates(
            &matrix(1, 2, vec![z(1), mul(vec![z(0), x("p"), pow(z(0), -1)])]),
            &coordinates,
            &mut Unbounded,
        ),
        Err(MatrixError::DivisionByZero)
    );
}

#[test]
fn row_normalization_and_independent_rereading_remain_cumulative_and_cancellable() {
    let a = matrix(2, 2, vec![i(), z(1), mul(vec![z(2), i()]), z(2)]);
    let row = matrix(
        1,
        2,
        vec![pow(x("p"), 2), mul(vec![z(2), pow(x("p"), 2)])],
    );
    let coordinates = [x("u"), typed("v", 3)];
    let mut recorded = Recording::default();
    a.metered_polynomial_linsolve_row_with_coordinates(&row, &coordinates, &mut recorded)
        .unwrap()
        .unwrap();
    let limits = BudgetLimits {
        dimensions: recorded.charges,
        verifier_pool: 0,
    };
    a.metered_polynomial_linsolve_row_with_coordinates(
        &row,
        &coordinates,
        &mut Budget::new(limits),
    )
    .unwrap()
    .unwrap();
    for dimension in Dimension::ALL {
        if recorded.charges[dimension.index()] == 0 {
            continue;
        }
        let mut short = limits;
        short.dimensions[dimension.index()] -= 1;
        assert!(matches!(
            a.metered_polynomial_linsolve_row_with_coordinates(
                &row,
                &coordinates,
                &mut Budget::new(short),
            ),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    for checkpoint in [
        1,
        recorded.checkpoints / 3,
        recorded.checkpoints * 2 / 3,
        recorded.checkpoints,
    ] {
        let mut meter = Recording {
            cancel_at: Some(checkpoint),
            ..Recording::default()
        };
        assert_eq!(
            a.metered_polynomial_linsolve_row_with_coordinates(&row, &coordinates, &mut meter),
            Err(MatrixError::Cancelled)
        );
    }
}
