//! Hand-derived characteristic polynomials and determinants, adversarial
//! witnesses, original-source admission and cumulative budget boundaries.

use fsym_budget::{
    Budget, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError, Unbounded,
};
use fsym_core::{BigInt, Constant, Expr, Symbol, SymbolIdentity};
use fsym_matrices::{Matrix, MatrixError};
use std::collections::BTreeSet;
use std::sync::Arc;

fn z(value: i64) -> Expr {
    Expr::from_i64(value)
}

fn add(values: Vec<Expr>) -> Expr {
    Expr::Add(values)
}

fn mul(values: Vec<Expr>) -> Expr {
    Expr::Mul(values)
}

fn neg(value: Expr) -> Expr {
    mul(vec![z(-1), value])
}

fn pow(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(z(exponent)))
}

fn matrix(rows: usize, columns: usize, entries: Vec<Expr>) -> Matrix {
    Matrix::new(rows, columns, entries).unwrap()
}

fn assert_same(actual: &Expr, expected: &Expr) {
    let difference = add(vec![actual.clone(), neg(expected.clone())]);
    assert_eq!(
        fsym_simplify::simplify(&fsym_simplify::expand(&difference)),
        z(0),
        "actual={actual}; expected={expected}",
    );
}

fn assert_coefficients(source: &Matrix, expected: &[Expr]) {
    let actual = source.metered_polynomial_charpoly(&mut Unbounded).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_same(actual, expected);
    }
    source
        .verify_polynomial_charpoly_candidate(expected, &mut Unbounded)
        .unwrap();
}

fn sample() -> Matrix {
    matrix(
        2,
        2,
        vec![
            Expr::symbol("x"),
            Expr::Const(Constant::I),
            Expr::symbol("y"),
            Expr::symbol("z"),
        ],
    )
}

#[test]
fn gaussian_multivariate_coefficients_match_the_two_by_two_formula() {
    let source = sample();
    let determinant = add(vec![
        mul(vec![Expr::symbol("x"), Expr::symbol("z")]),
        neg(mul(vec![Expr::Const(Constant::I), Expr::symbol("y")])),
    ]);
    let expected = vec![
        z(1),
        neg(add(vec![Expr::symbol("x"), Expr::symbol("z")])),
        determinant.clone(),
    ];
    assert_coefficients(&source, &expected);
    assert_same(
        &source.metered_polynomial_det(&mut Unbounded).unwrap(),
        &determinant,
    );
    assert_same(&source.det().unwrap(), &determinant);
    for (actual, expected) in source.char_poly().unwrap().iter().zip(&expected) {
        assert_same(actual, expected);
    }
}

#[test]
fn dense_three_by_three_coefficients_match_principal_minors_and_expansion() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let zed = Expr::symbol("z");
    let imaginary = Expr::Const(Constant::I);
    let source = matrix(
        3,
        3,
        vec![
            x.clone(),
            z(1),
            imaginary.clone(),
            y.clone(),
            zed.clone(),
            z(2),
            z(3),
            x.clone(),
            y.clone(),
        ],
    );
    let determinant = add(vec![
        mul(vec![x.clone(), y.clone(), zed.clone()]),
        mul(vec![z(-2), pow(x.clone(), 2)]),
        neg(pow(y.clone(), 2)),
        z(6),
        mul(vec![imaginary.clone(), x.clone(), y.clone()]),
        mul(vec![z(-3), imaginary.clone(), zed.clone()]),
    ]);
    let principal_minors = add(vec![
        mul(vec![x.clone(), zed.clone()]),
        neg(y.clone()),
        mul(vec![x.clone(), y.clone()]),
        mul(vec![z(-3), imaginary]),
        mul(vec![zed.clone(), y.clone()]),
        mul(vec![z(-2), x.clone()]),
    ]);
    assert_coefficients(
        &source,
        &[
            z(1),
            neg(add(vec![x, y, zed])),
            principal_minors,
            neg(determinant.clone()),
        ],
    );
    assert_same(
        &source.metered_polynomial_det(&mut Unbounded).unwrap(),
        &determinant,
    );
}

#[test]
fn nonzero_closed_gaussian_denominators_are_exact_polynomial_coefficients() {
    let imaginary = Expr::Const(Constant::I);
    let source = matrix(
        1,
        1,
        vec![mul(vec![
            Expr::symbol("x"),
            pow(add(vec![z(1), imaginary.clone()]), -1),
        ])],
    );
    let half = Expr::Rational(fsym_core::BigRational::new(1.into(), 2.into()));
    let expected = mul(vec![
        half,
        add(vec![z(1), neg(imaginary)]),
        Expr::symbol("x"),
    ]);
    assert_coefficients(&source, &[z(1), neg(expected.clone())]);
    assert_same(
        &source.metered_polynomial_det(&mut Unbounded).unwrap(),
        &expected,
    );
}

fn weighted_cycle(size: usize) -> Matrix {
    let mut entries = vec![z(0); size * size];
    for row in 0..size {
        entries[row * size + (row + 1) % size] = match row {
            0 => Expr::symbol("x"),
            1 => Expr::symbol("y"),
            _ => z(1),
        };
    }
    matrix(size, size, entries)
}

#[test]
fn nontriangular_multivariate_determinants_cross_the_old_laplace_limit() {
    // A weighted cycle has charpoly t^n - product(weights), with no pivot
    // assumption on x or y. Odd and even n exercise the determinant sign.
    let product = mul(vec![Expr::symbol("x"), Expr::symbol("y")]);
    for size in [9, 10] {
        let source = weighted_cycle(size);
        let mut expected = vec![z(0); size + 1];
        expected[0] = z(1);
        expected[size] = neg(product.clone());
        assert_coefficients(&source, &expected);
        let determinant = if size.is_multiple_of(2) {
            neg(product.clone())
        } else {
            product.clone()
        };
        assert_same(&source.det().unwrap(), &determinant);
        assert_same(
            &source.metered_polynomial_det(&mut Unbounded).unwrap(),
            &determinant,
        );
    }
}

#[test]
fn singular_and_scalar_cases_do_not_need_symbolic_nonzero_decisions() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let singular = matrix(2, 2, vec![x.clone(), y.clone(), x.clone(), y.clone()]);
    assert_coefficients(&singular, &[z(1), neg(add(vec![x.clone(), y])), z(0)]);
    assert_eq!(
        singular.metered_polynomial_det(&mut Unbounded).unwrap(),
        z(0)
    );
    let scalar = matrix(1, 1, vec![pow(x.clone(), 64)]);
    assert_coefficients(&scalar, &[z(1), neg(pow(x.clone(), 64))]);
    assert_same(
        &scalar.metered_polynomial_det(&mut Unbounded).unwrap(),
        &pow(x, 64),
    );
}

#[test]
fn empty_and_maximum_axis_have_the_correct_number_of_coefficients() {
    let empty = Matrix::zeros(0, 0).unwrap();
    assert_eq!(
        empty.metered_polynomial_charpoly(&mut Unbounded).unwrap(),
        vec![z(1)]
    );
    assert_eq!(empty.metered_polynomial_det(&mut Unbounded).unwrap(), z(1));
    // A 32x32 source publishes 33 coefficients; that vector is not a new
    // matrix axis subject to the source's dimension-32 admission limit.
    let maximum = Matrix::zeros(32, 32).unwrap();
    let mut expected = vec![z(0); 33];
    expected[0] = z(1);
    assert_eq!(
        maximum.metered_polynomial_charpoly(&mut Unbounded).unwrap(),
        expected
    );
}

#[test]
fn every_forged_coefficient_and_shape_is_rejected() {
    let source = sample();
    let proposal = source
        .polynomial_charpoly_candidate_with_meter(&mut Unbounded)
        .unwrap();
    source
        .verify_polynomial_charpoly_candidate(&proposal, &mut Unbounded)
        .unwrap();
    for index in 0..proposal.len() {
        let mut changed = proposal.clone();
        changed[index] = add(vec![changed[index].clone(), z(1)]);
        assert!(matches!(
            source.verify_polynomial_charpoly_candidate(&changed, &mut Unbounded),
            Err(MatrixError::InvalidCertificate(_)),
        ));
    }
    for changed in [Vec::new(), proposal[..2].to_vec(), vec![z(1); 4]] {
        assert!(matches!(
            source.verify_polynomial_charpoly_candidate(&changed, &mut Unbounded),
            Err(MatrixError::InvalidCertificate(_)),
        ));
    }
    let mut changed = proposal.clone();
    changed[2] = add(vec![changed[2].clone(), pow(Expr::symbol("x"), 3)]);
    assert!(matches!(
        source.verify_polynomial_charpoly_candidate(&changed, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_)),
    ));
}

#[test]
fn an_annihilating_monic_polynomial_is_not_a_characteristic_certificate() {
    let x = Expr::symbol("x");
    let source = matrix(2, 2, vec![x.clone(), z(0), z(0), x.clone()]);
    // t^2-x^2 annihilates xI and has the right degree and leading coefficient.
    // It is nevertheless different from the true (t-x)^2.
    let forged = [z(1), z(0), neg(pow(x, 2))];
    assert!(matches!(
        source.verify_polynomial_charpoly_candidate(&forged, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_)),
    ));
}

#[test]
fn verification_reinterprets_originals_and_all_candidate_children() {
    let source = sample();
    let candidate = source
        .polynomial_charpoly_candidate_with_meter(&mut Unbounded)
        .unwrap();
    let mut changed_entries = source.data().to_vec();
    changed_entries[0] = add(vec![changed_entries[0].clone(), z(1)]);
    assert!(matches!(
        matrix(2, 2, changed_entries)
            .verify_polynomial_charpoly_candidate(&candidate, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_)),
    ));
    let pole = mul(vec![z(0), pow(z(0), -1)]);
    let mut changed_entries = source.data().to_vec();
    changed_entries[0] = add(vec![changed_entries[0].clone(), pole.clone()]);
    assert_eq!(
        matrix(2, 2, changed_entries)
            .verify_polynomial_charpoly_candidate(&candidate, &mut Unbounded),
        Err(MatrixError::DivisionByZero),
    );
    for index in 0..candidate.len() {
        let mut changed = candidate.clone();
        changed[index] = add(vec![changed[index].clone(), pole.clone()]);
        assert_eq!(
            source.verify_polynomial_charpoly_candidate(&changed, &mut Unbounded),
            Err(MatrixError::DivisionByZero),
        );
    }
}

#[test]
fn held_poles_and_symbolic_denominators_do_not_disappear_in_zero_determinants() {
    for entry in [
        mul(vec![z(0), pow(z(0), -1)]),
        pow(pow(z(0), -1), 0),
        pow(z(0), 0),
    ] {
        let source = matrix(2, 2, vec![entry, z(0), z(0), z(0)]);
        assert_eq!(
            source.metered_polynomial_det(&mut Unbounded),
            Err(MatrixError::DivisionByZero)
        );
        assert_eq!(
            source.metered_polynomial_charpoly(&mut Unbounded),
            Err(MatrixError::DivisionByZero)
        );
    }
    for entry in [
        mul(vec![Expr::symbol("x"), pow(Expr::symbol("x"), -1)]),
        mul(vec![z(0), Expr::Const(Constant::Pi)]),
        mul(vec![
            z(0),
            Expr::Function("sin".into(), vec![Expr::symbol("x")]),
        ]),
    ] {
        let source = matrix(2, 2, vec![entry, z(0), z(0), z(0)]);
        assert_eq!(
            source.metered_polynomial_det(&mut Unbounded),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
        assert_eq!(
            source.metered_polynomial_charpoly(&mut Unbounded),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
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
fn equal_spellings_keep_distinct_typed_coordinates_and_cannot_forge_ownership() {
    let first = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([1; 32]));
    let second = Symbol::with_identity("same", SymbolIdentity::from_assumptions_digest([2; 32]));
    let source = matrix(
        2,
        2,
        vec![
            Expr::Sym(first.clone()),
            z(1),
            z(0),
            Expr::Sym(second.clone()),
        ],
    );
    let coefficients = source.metered_polynomial_charpoly(&mut Unbounded).unwrap();
    let determinant = source.metered_polynomial_det(&mut Unbounded).unwrap();
    for expression in [&coefficients[1], &coefficients[2], &determinant] {
        let mut found = BTreeSet::new();
        symbols(expression, &mut found);
        assert_eq!(found, BTreeSet::from([first.clone(), second.clone()]));
    }
    let forged = Expr::Sym(Symbol::with_identity(
        "same",
        SymbolIdentity::from_assumptions_digest([3; 32]),
    ));
    let mut changed = coefficients;
    changed[0] = add(vec![changed[0].clone(), mul(vec![z(0), forged])]);
    assert!(matches!(
        source.verify_polynomial_charpoly_candidate(&changed, &mut Unbounded),
        Err(MatrixError::InvalidCertificate(_)),
    ));
}

#[test]
fn source_and_intermediate_envelopes_remain_bounded() {
    for source in [
        Matrix::eye(33).unwrap(),
        matrix(1, 1, vec![Expr::Integer(BigInt::from(1) << 4096u32)]),
        matrix(1, 1, vec![pow(Expr::symbol("x"), 65)]),
        matrix(
            1,
            1,
            vec![add((0..9)
                .map(|index| Expr::symbol(format!("x{index}")))
                .collect())],
        ),
        matrix(
            2,
            2,
            vec![pow(Expr::symbol("x"), 64), z(0), z(0), Expr::symbol("y")],
        ),
        matrix(
            1,
            1,
            vec![pow(
                add(vec![
                    z(1),
                    Expr::symbol("x"),
                    Expr::symbol("y"),
                    Expr::symbol("z"),
                ]),
                10,
            )],
        ),
    ] {
        assert!(matches!(
            source.metered_polynomial_charpoly(&mut Unbounded),
            Err(MatrixError::ResourceLimit(_))
        ));
        assert!(matches!(
            source.metered_polynomial_det(&mut Unbounded),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    for (rows, cols) in [(0, 1), (1, 0), (2, 3)] {
        let source = Matrix::zeros(rows, cols).unwrap();
        assert_eq!(
            source.metered_polynomial_charpoly(&mut Unbounded),
            Err(MatrixError::NotSquare(rows, cols))
        );
        assert_eq!(
            source.metered_polynomial_det(&mut Unbounded),
            Err(MatrixError::NotSquare(rows, cols))
        );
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

fn operation(
    source: &Matrix,
    determinant: bool,
    meter: &mut impl BudgetMeter,
) -> Result<(), MatrixError> {
    if determinant {
        source.metered_polynomial_det(meter).map(|_| ())
    } else {
        source.metered_polynomial_charpoly(meter).map(|_| ())
    }
}

#[test]
fn generator_checker_and_publication_share_the_exact_cumulative_budget() {
    let source = sample();
    for determinant in [false, true] {
        let mut recorded = Recording::default();
        operation(&source, determinant, &mut recorded).unwrap();
        let limits = BudgetLimits {
            dimensions: recorded.charges,
            verifier_pool: 0,
        };
        let mut exact = Budget::new(limits);
        operation(&source, determinant, &mut exact).unwrap();
        assert!(matches!(
            operation(&source, determinant, &mut exact),
            Err(MatrixError::ResourceLimit(_))
        ));
        for dimension in [
            Dimension::ComputeSteps,
            Dimension::MemoryBytes,
            Dimension::AllocationCount,
        ] {
            assert!(recorded.charges[dimension.index()] > 0);
            let mut short = limits;
            short.dimensions[dimension.index()] -= 1;
            assert!(matches!(
                operation(&source, determinant, &mut Budget::new(short)),
                Err(MatrixError::ResourceLimit(_))
            ));
        }
    }
}

#[test]
fn standalone_checker_owns_its_budget_and_cancellation_boundary() {
    let source = sample();
    let candidate = source
        .polynomial_charpoly_candidate_with_meter(&mut Unbounded)
        .unwrap();
    let mut recorded = Recording::default();
    source
        .verify_polynomial_charpoly_candidate(&candidate, &mut recorded)
        .unwrap();
    let mut limits = BudgetLimits {
        dimensions: recorded.charges,
        verifier_pool: 0,
    };
    source
        .verify_polynomial_charpoly_candidate(&candidate, &mut Budget::new(limits))
        .unwrap();
    limits.dimensions[Dimension::ComputeSteps.index()] -= 1;
    assert!(matches!(
        source.verify_polynomial_charpoly_candidate(&candidate, &mut Budget::new(limits)),
        Err(MatrixError::ResourceLimit(_)),
    ));
    for cancel_at in [1, recorded.checkpoints / 2, recorded.checkpoints] {
        let mut cancelled = Recording {
            cancel_at: Some(cancel_at),
            ..Default::default()
        };
        assert_eq!(
            source.verify_polynomial_charpoly_candidate(&candidate, &mut cancelled),
            Err(MatrixError::Cancelled)
        );
        assert_eq!(cancelled.checkpoints, cancel_at);
    }
}

#[test]
fn cancellation_is_terminal_at_ingress_verification_and_final_publication() {
    for source in [sample(), Matrix::zeros(0, 0).unwrap()] {
        for determinant in [false, true] {
            let mut recorded = Recording::default();
            operation(&source, determinant, &mut recorded).unwrap();
            for cancel_at in [
                1,
                recorded.checkpoints / 3,
                recorded.checkpoints / 2,
                recorded.checkpoints - 1,
                recorded.checkpoints,
            ] {
                let mut cancelled = Recording {
                    cancel_at: Some(cancel_at),
                    ..Default::default()
                };
                assert_eq!(
                    operation(&source, determinant, &mut cancelled),
                    Err(MatrixError::Cancelled)
                );
                assert_eq!(cancelled.checkpoints, cancel_at);
            }
        }
    }
}
