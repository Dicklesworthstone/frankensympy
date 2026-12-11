//! Hand-derived polynomial powers, original-source admission and cumulative
//! budget boundaries. The expression oracle lives outside the power engine.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BigInt, Constant, Expr, Symbol, SymbolIdentity};
use fsym_matrices::{Matrix, MatrixError};
use std::collections::BTreeSet;
use std::sync::Arc;

fn integer(value: i64) -> Expr {
    Expr::from_i64(value)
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
        assert_eq!(
            fsym_simplify::simplify(&fsym_simplify::expand(&difference)),
            integer(0),
            "actual={actual}; expected={expected}"
        );
    }
}

fn assert_power(source: &Matrix, exponent: i64, expected: &Matrix) {
    assert_same(
        &source
            .metered_polynomial_power(exponent, &mut Unbounded)
            .unwrap_or_else(|error| panic!("polynomial power exponent {exponent}: {error:?}")),
        expected,
    );
}

// N = [[1,-1],[1,-1]] has N^2 = 0, so (I+pN)^m = I+mpN for
// every signed integer m. No coefficient entry is a constant pivot.
fn rank_one_power(parameter: Expr, exponent: i64) -> Matrix {
    let term = multiply(vec![integer(exponent), parameter]);
    matrix(
        2,
        2,
        vec![
            add(vec![integer(1), term.clone()]),
            negative(term.clone()),
            term.clone(),
            add(vec![integer(1), negative(term)]),
        ],
    )
}

#[test]
fn multivariate_unipotent_powers_match_the_signed_binomial_identity() {
    let p = add(vec![Expr::symbol("x"), power(Expr::symbol("y"), 2)]);
    let source = rank_one_power(p.clone(), 1);
    for exponent in [-9, -1, 0, 1, 2, 13] {
        assert_power(&source, exponent, &rank_one_power(p.clone(), exponent));
    }
}

#[test]
fn dense_polynomial_units_accept_both_i64_endpoints_without_constant_pivots() {
    let p = Expr::symbol("x");
    let source = rank_one_power(p.clone(), 1);
    for exponent in [i64::MIN, i64::MAX] {
        assert_power(&source, exponent, &rank_one_power(p.clone(), exponent));
    }
}

#[test]
fn dense_multivariate_full_power_still_observes_the_intrinsic_work_limit() {
    let p = add(vec![Expr::symbol("x"), power(Expr::symbol("y"), 2)]);
    let source = rank_one_power(p, 1);
    // All 63 magnitude bits are set. The independent dense polynomial
    // passes together exceed the intrinsic 20M-step envelope even though
    // the final answer has few terms. An unbounded caller cannot waive it.
    assert!(matches!(
        source.metered_polynomial_power(i64::MAX, &mut Unbounded),
        Err(MatrixError::ResourceLimit(message)) if message.contains("compute_steps"),
    ));
}

#[test]
fn dense_nilpotent_chain_checks_quadratic_signed_binomial_coefficients() {
    // These fixed integer matrices satisfy N^3=0 and N^2 != 0.
    let n = [-3, -1, 7, -3, -2, 8, -2, -1, 5];
    let n_squared = [-2, -2, 6, -1, -1, 3, -1, -1, 3];
    let p = add(vec![Expr::symbol("x"), Expr::symbol("y")]);
    let source = matrix(
        3,
        3,
        (0..9)
            .map(|index| {
                add(vec![
                    integer(i64::from(index / 3 == index % 3)),
                    multiply(vec![integer(n[index]), p.clone()]),
                ])
            })
            .collect(),
    );
    for exponent in [-5, -2, -1, 0, 1, 2, 6] {
        let choose_two = exponent * (exponent - 1) / 2;
        let expected = matrix(
            3,
            3,
            (0..9)
                .map(|index| {
                    add(vec![
                        integer(i64::from(index / 3 == index % 3)),
                        multiply(vec![integer(exponent * n[index]), p.clone()]),
                        multiply(vec![
                            integer(choose_two * n_squared[index]),
                            power(p.clone(), 2),
                        ]),
                    ])
                })
                .collect(),
        );
        assert_power(&source, exponent, &expected);
    }
}

fn imaginary_power(exponent: i64) -> Expr {
    match exponent.rem_euclid(4) {
        0 => integer(1),
        1 => Expr::Const(Constant::I),
        2 => integer(-1),
        _ => negative(Expr::Const(Constant::I)),
    }
}

#[test]
fn gaussian_polynomial_units_keep_the_exact_signed_phase() {
    let p = add(vec![
        multiply(vec![Expr::rational(1, 2).unwrap(), Expr::symbol("x")]),
        multiply(vec![Expr::Const(Constant::I), Expr::symbol("y")]),
    ]);
    let source = matrix(
        2,
        2,
        vec![
            add(vec![Expr::Const(Constant::I), p.clone()]),
            negative(p.clone()),
            p.clone(),
            add(vec![Expr::Const(Constant::I), negative(p.clone())]),
        ],
    );
    // (iI+pN)^m = i^m I + m i^(m-1) p N, from N^2=0.
    for exponent in [-7, -2, -1, 0, 1, 3, 6] {
        let diagonal = imaginary_power(exponent);
        let term = multiply(vec![
            integer(exponent),
            imaginary_power(exponent - 1),
            p.clone(),
        ]);
        assert_power(
            &source,
            exponent,
            &matrix(
                2,
                2,
                vec![
                    add(vec![diagonal.clone(), term.clone()]),
                    negative(term.clone()),
                    term.clone(),
                    add(vec![diagonal, negative(term)]),
                ],
            ),
        );
    }
}

#[test]
fn positive_powers_admit_arbitrary_polynomials_and_singular_matrices() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let w = Expr::symbol("w");
    let source = matrix(2, 2, vec![x.clone(), y.clone(), z.clone(), w.clone()]);
    let expected = matrix(
        2,
        2,
        vec![
            add(vec![
                power(x.clone(), 2),
                multiply(vec![y.clone(), z.clone()]),
            ]),
            add(vec![
                multiply(vec![x.clone(), y.clone()]),
                multiply(vec![y.clone(), w.clone()]),
            ]),
            add(vec![
                multiply(vec![z.clone(), x.clone()]),
                multiply(vec![w.clone(), z.clone()]),
            ]),
            add(vec![multiply(vec![z, y]), power(w, 2)]),
        ],
    );
    assert_power(&source, 2, &expected);
    let companion = matrix(2, 2, vec![x.clone(), integer(1), integer(1), integer(0)]);
    assert_power(
        &companion,
        3,
        &matrix(
            2,
            2,
            vec![
                add(vec![
                    power(x.clone(), 3),
                    multiply(vec![integer(2), x.clone()]),
                ]),
                add(vec![power(x.clone(), 2), integer(1)]),
                add(vec![power(x.clone(), 2), integer(1)]),
                x.clone(),
            ],
        ),
    );
    let singular = matrix(2, 2, vec![x.clone(), integer(0), integer(0), integer(0)]);
    assert_power(&singular, 0, &Matrix::eye(2).unwrap());
    assert_power(&singular, 1, &singular);
    assert_power(
        &singular,
        3,
        &matrix(2, 2, vec![power(x, 3), integer(0), integer(0), integer(0)]),
    );
}

#[test]
fn negative_powers_distinguish_singular_and_nonconstant_determinants() {
    let x = Expr::symbol("x");
    let singular = matrix(2, 2, vec![x.clone(), x.clone(), x.clone(), x.clone()]);
    let nonconstant = matrix(2, 2, vec![x, integer(0), integer(0), integer(1)]);
    for exponent in [-1, -3, i64::MIN] {
        assert_eq!(
            singular.metered_polynomial_power(exponent, &mut Unbounded),
            Err(MatrixError::SingularMatrix),
        );
        assert_eq!(
            nonconstant.metered_polynomial_power(exponent, &mut Unbounded),
            Err(MatrixError::SymbolicZeroUndetermined),
        );
    }
}

#[test]
fn empty_and_rectangular_shapes_have_explicit_power_semantics() {
    let empty = Matrix::zeros(0, 0).unwrap();
    for exponent in [i64::MIN, -1, 0, 1, i64::MAX] {
        assert_power(&empty, exponent, &empty);
    }
    for (rows, cols) in [(0, 1), (1, 0), (2, 3)] {
        let source = Matrix::zeros(rows, cols).unwrap();
        for exponent in [-1, 0, 1, 2] {
            assert_eq!(
                source.metered_polynomial_power(exponent, &mut Unbounded),
                Err(MatrixError::NotSquare(rows, cols)),
            );
        }
    }
}

#[test]
fn held_undefined_and_unsupported_sources_survive_zero_and_one() {
    let pole = power(integer(0), -1);
    for entry in [
        multiply(vec![integer(0), pole.clone()]),
        power(pole, 0),
        power(integer(0), 0),
    ] {
        let source = matrix(1, 1, vec![add(vec![integer(1), entry])]);
        for exponent in [-1, 0, 1, 2] {
            assert_eq!(
                source.metered_polynomial_power(exponent, &mut Unbounded),
                Err(MatrixError::DivisionByZero),
            );
        }
    }
    for entry in [
        multiply(vec![Expr::symbol("x"), power(Expr::symbol("x"), -1)]),
        multiply(vec![integer(0), Expr::Const(Constant::Pi)]),
    ] {
        let source = matrix(1, 1, vec![entry]);
        for exponent in [0, 1] {
            assert_eq!(
                source.metered_polynomial_power(exponent, &mut Unbounded),
                Err(MatrixError::UnsupportedCertificateDomain),
            );
        }
    }
}

fn symbols(expression: &Expr, found: &mut BTreeSet<Symbol>) {
    match expression {
        Expr::Sym(symbol) => {
            found.insert(symbol.clone());
        }
        Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
            for child in children {
                symbols(child, found);
            }
        }
        Expr::Pow(base, exponent) => {
            symbols(base, found);
            symbols(exponent, found);
        }
        _ => {}
    }
}

#[test]
fn complete_symbol_identities_survive_positive_and_negative_powers() {
    let first = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([1; 32]));
    let second = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([2; 32]));
    let p = add(vec![
        Expr::Sym(first.clone()),
        power(Expr::Sym(second.clone()), 2),
    ]);
    let source = rank_one_power(p, 1);
    for exponent in [-3, 1, 4] {
        let result = source
            .metered_polynomial_power(exponent, &mut Unbounded)
            .unwrap();
        let mut found = BTreeSet::new();
        for entry in result.data() {
            symbols(entry, &mut found);
        }
        assert_eq!(found, BTreeSet::from([first.clone(), second.clone()]));
    }
}

#[test]
fn source_axes_coordinates_degree_terms_and_coefficient_growth_remain_bounded() {
    let over_input = matrix(1, 1, vec![Expr::Integer(BigInt::from(1) << 4096u32)]);
    let nine_coordinates = matrix(
        1,
        1,
        vec![add((0..9)
            .map(|index| Expr::symbol(format!("x{index}")))
            .collect())],
    );
    let over_degree = matrix(1, 1, vec![power(Expr::symbol("x"), 65)]);
    for source in [
        over_input,
        nine_coordinates,
        over_degree,
        Matrix::eye(33).unwrap(),
    ] {
        assert!(matches!(
            source.metered_polynomial_power(0, &mut Unbounded),
            Err(MatrixError::ResourceLimit(_)),
        ));
    }
    let x = matrix(1, 1, vec![Expr::symbol("x")]);
    assert_power(&x, 64, &matrix(1, 1, vec![power(Expr::symbol("x"), 64)]));
    for (source, exponent) in [
        (x, 65),
        (matrix(1, 1, vec![integer(2)]), 4096),
        (
            matrix(
                1,
                1,
                vec![add(vec![
                    integer(1),
                    Expr::symbol("x"),
                    Expr::symbol("y"),
                    Expr::symbol("z"),
                ])],
            ),
            10,
        ),
    ] {
        assert!(matches!(
            source.metered_polynomial_power(exponent, &mut Unbounded),
            Err(MatrixError::ResourceLimit(_)),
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
fn inverse_generation_reference_replay_and_publication_share_one_budget() {
    let source = rank_one_power(Expr::symbol("x"), 1);
    for exponent in [-3, 0, 1, 7] {
        let mut recording = Recording::default();
        source
            .metered_polynomial_power(exponent, &mut recording)
            .unwrap();
        let limits = BudgetLimits {
            dimensions: recording.charges,
            verifier_pool: 0,
        };
        let mut exact = Budget::new(limits);
        source
            .metered_polynomial_power(exponent, &mut exact)
            .unwrap();
        assert!(matches!(
            source.metered_polynomial_power(exponent, &mut exact),
            Err(MatrixError::ResourceLimit(_)),
        ));
        for dimension in [
            Dimension::ComputeSteps,
            Dimension::MemoryBytes,
            Dimension::AllocationCount,
        ] {
            assert!(recording.charges[dimension.index()] > 0);
            let mut short = limits;
            short.dimensions[dimension.index()] -= 1;
            assert!(matches!(
                source.metered_polynomial_power(exponent, &mut Budget::new(short)),
                Err(MatrixError::ResourceLimit(_)),
            ));
        }
    }
}

#[test]
fn cancellation_is_terminal_during_every_phase_including_empty_publication() {
    for source in [
        rank_one_power(Expr::symbol("x"), 1),
        Matrix::zeros(0, 0).unwrap(),
    ] {
        for exponent in [-3, 0, 1, 7] {
            let mut recording = Recording::default();
            source
                .metered_polynomial_power(exponent, &mut recording)
                .unwrap();
            for cancel_at in [
                1,
                recording.checkpoints / 3,
                recording.checkpoints / 2,
                recording.checkpoints - 1,
                recording.checkpoints,
            ] {
                let mut cancelled = Recording {
                    cancel_at: Some(cancel_at),
                    ..Default::default()
                };
                assert_eq!(
                    source.metered_polynomial_power(exponent, &mut cancelled),
                    Err(MatrixError::Cancelled),
                );
                assert_eq!(cancelled.checkpoints, cancel_at);
            }
        }
    }
}
