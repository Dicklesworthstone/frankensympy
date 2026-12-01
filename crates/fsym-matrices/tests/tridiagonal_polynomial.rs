use fsym_core::{BigRational, Expr, Symbol};
use fsym_matrices::{MatrixError, SparseMatrix};
use fsym_polys::UnivariatePoly as Poly;

#[test]
fn hessenberg_minors_check_distant_cofactors_in_both_orientations() {
    let var = Symbol::new("x");
    let x = Expr::Sym(var.clone());
    let q = Expr::from_i64;
    for (link, coefficients) in [(x.clone(), [-30, 37, 5, 2, 2]), (q(0), [-30, 19, 9, 0, 2])] {
        let entries = [
            [x.clone(), q(1), q(2), q(3)],
            [q(2), x.clone() + q(1), q(-1), q(4)],
            [q(0), link, x.clone() - q(1), q(5)],
            [q(0), q(0), q(-3), q(2) * x.clone()],
        ];
        for transpose in [false, true] {
            let mut cells = std::collections::BTreeMap::new();
            for (r, row) in entries.iter().enumerate() {
                for (c, entry) in row.iter().enumerate() {
                    if !entry.is_zero() {
                        cells.insert(if transpose { (c, r) } else { (r, c) }, entry.clone());
                    }
                }
            }
            let matrix = SparseMatrix::new(4, 4, cells).unwrap();
            let poly = |a: [i64; 5]| {
                Poly::new(
                    var.clone(),
                    a.map(|v| BigRational::from_integer(v.into())).into(),
                )
            };
            let expected = poly(coefficients);
            let det = matrix.det().unwrap();
            assert_eq!(Poly::from_expr(&det, &var).unwrap(), expected);
            assert_eq!(matrix.tridiagonal_polynomial_det().unwrap(), None);
            matrix
                .verify_hessenberg_polynomial_determinant(&expected)
                .unwrap();
            let mut wrong = coefficients;
            // x(x+2)(x+1)(x-1) vanishes at the first four checker points.
            for (c, delta) in wrong.iter_mut().zip([0, -2, -1, 2, 1]) {
                *c += delta;
            }
            assert!(matches!(
                matrix.verify_hessenberg_polynomial_determinant(&poly(wrong)),
                Err(MatrixError::InvalidCertificate(_))
            ));
        }
    }
}

#[test]
fn hessenberg_source_admission_checks_off_band_and_symbolic_poles() {
    let x = Expr::symbol("x");
    let mut cells = std::collections::BTreeMap::from([
        ((0, 0), x.clone()),
        ((0, 4), Expr::from_i64(1)),
        ((4, 0), Expr::from_i64(2)),
    ]);
    let matrix = SparseMatrix::new(5, 5, cells.clone()).unwrap();
    assert_eq!(matrix.hessenberg_polynomial_det().unwrap(), None);
    cells.remove(&(4, 0));
    cells.insert((2, 3), Expr::Pow(x.into(), Expr::from_i64(-1).into()));
    let matrix = SparseMatrix::new(5, 5, cells).unwrap();
    assert_eq!(matrix.hessenberg_polynomial_det().unwrap(), None);
}

#[test]
fn companion_characteristic_polynomial_crosses_the_dense_limit() {
    let x = Symbol::new("x");
    let n = 33;
    let mut cells = std::collections::BTreeMap::new();
    for i in 0..n {
        cells.insert((i, i), Expr::Sym(x.clone()));
        if i > 0 {
            cells.insert((i, i - 1), Expr::from_i64(-1));
        }
    }
    cells.insert((0, n - 1), Expr::from_i64(2));
    cells.insert((2, n - 1), Expr::from_i64(-3));
    let mat = SparseMatrix::new(n, n, cells).unwrap();
    let expected = Expr::Sym(x.clone()).pow(Expr::from_i64(33))
        - Expr::from_i64(3) * Expr::Sym(x.clone()).pow(Expr::from_i64(2))
        + Expr::from_i64(2);
    assert_eq!(
        Poly::from_expr(&mat.det().unwrap(), &x).unwrap(),
        Poly::from_expr(&expected, &x).unwrap()
    );
}

#[test]
fn independently_rejects_a_wrong_candidate_even_if_first_points_agree() {
    // det [[x,1],[2,x]] = x^2 - 2. A planted error x(x+1) vanishes
    // at the first two verifier points, and only the final point detects it.
    let x = Symbol::new("x");
    let entries = [
        (0, 0, Expr::Sym(x.clone())),
        (0, 1, Expr::from_i64(1)),
        (1, 0, Expr::from_i64(2)),
        (1, 1, Expr::Sym(x.clone())),
    ];
    let matrix = SparseMatrix::new(
        2,
        2,
        entries.into_iter().map(|(r, c, p)| ((r, c), p)).collect(),
    )
    .unwrap();
    let polynomial = |coeffs: &[i64]| {
        Poly::new(
            x.clone(),
            coeffs
                .iter()
                .map(|&v| BigRational::from_integer(v.into()))
                .collect(),
        )
    };
    let expected = polynomial(&[-2, 0, 1]);
    assert_eq!(
        matrix.tridiagonal_polynomial_det().unwrap().unwrap(),
        expected.to_expr()
    );
    assert!(
        matrix
            .verify_tridiagonal_polynomial_determinant(&expected)
            .is_ok()
    );
    assert!(matches!(
        matrix.verify_tridiagonal_polynomial_determinant(&polynomial(&[-2, 1, 2])),
        Err(MatrixError::InvalidCertificate(_))
    ));
    assert!(matches!(
        matrix.verify_tridiagonal_polynomial_determinant(&polynomial(&[-2, 0, 0, 1])),
        Err(MatrixError::InvalidCertificate(_))
    ));
}

#[test]
fn unsupported_entries_are_not_erased_by_a_singular_row() {
    let x = Expr::symbol("x");
    let pole = Expr::Pow(x.clone().into(), Expr::from_i64(-1).into());
    let mixed = Expr::symbol("y");
    for cell in [pole, mixed] {
        let stored = [((0, 0), x.clone()), ((8, 8), cell)].into_iter().collect();
        let matrix = SparseMatrix::new(9, 9, stored).unwrap();
        assert_eq!(matrix.tridiagonal_polynomial_det().unwrap(), None);
    }
    let high_power = Expr::Pow(x.into(), Expr::from_i64(100_000_000).into());
    let matrix = SparseMatrix::new(9, 9, [((0, 0), high_power)].into_iter().collect()).unwrap();
    assert!(matches!(
        matrix.tridiagonal_polynomial_det(),
        Err(MatrixError::ResourceLimit(_))
    ));
}

#[test]
fn reference_verifier_requires_the_original_shape_band_and_typed_generator() {
    use fsym_core::SymbolIdentity;
    let x = Symbol::with_identity("x", SymbolIdentity::from_assumptions_digest([1; 32]));
    let y = Symbol::with_identity("x", SymbolIdentity::from_assumptions_digest([2; 32]));
    let candidate = Poly::monomial(y.clone(), BigRational::from_integer(1.into()), 1).unwrap();
    let diag = [((0, 0), Expr::Sym(x.clone())), ((1, 1), Expr::from_i64(1))];
    let matrix = SparseMatrix::new(2, 2, diag.into_iter().collect()).unwrap();
    assert!(matches!(
        matrix.verify_tridiagonal_polynomial_determinant(&candidate),
        Err(MatrixError::InvalidCertificate(_))
    ));
    let rectangular =
        SparseMatrix::new(2, 3, [((0, 0), Expr::Sym(x.clone()))].into_iter().collect()).unwrap();
    assert!(matches!(
        rectangular.verify_tridiagonal_polynomial_determinant(&candidate),
        Err(MatrixError::NotSquare(2, 3))
    ));
    let off_band = SparseMatrix::new(
        3,
        3,
        [((0, 0), Expr::Sym(x.clone())), ((0, 2), Expr::from_i64(2))]
            .into_iter()
            .collect(),
    )
    .unwrap();
    assert_eq!(off_band.tridiagonal_polynomial_det().unwrap(), None);
    assert!(matches!(
        off_band.verify_tridiagonal_polynomial_determinant(&candidate),
        Err(MatrixError::InvalidCertificate(_))
    ));
    let typed_mismatch = SparseMatrix::new(
        2,
        2,
        [((0, 0), Expr::Sym(x)), ((1, 1), Expr::Sym(y))]
            .into_iter()
            .collect(),
    )
    .unwrap();
    assert_eq!(typed_mismatch.tridiagonal_polynomial_det().unwrap(), None);
}

#[test]
fn characteristic_polynomial_of_a_path_and_large_sparse_boundary() {
    use fsym_matrices::Matrix;
    let x = Symbol::new("x");
    let n: usize = 12;
    let cells = (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .map(|(r, c)| {
            if r == c {
                Expr::Sym(x.clone())
            } else {
                Expr::from_i64(i64::from(r.abs_diff(c) == 1))
            }
        })
        .collect();
    let polynomial = Poly::new(
        x.clone(),
        [1, 0, -21, 0, 70, 0, -84, 0, 45, 0, -11, 0, 1]
            .into_iter()
            .map(|v| BigRational::from_integer(i64::from(v).into()))
            .collect(),
    );
    let determinant = Matrix::new(n, n, cells).unwrap().det().unwrap();
    assert_eq!(Poly::from_expr(&determinant, &x).unwrap(), polynomial);
    let Expr::Add(terms) = determinant else {
        panic!("expected the characteristic polynomial sum")
    };
    assert!(
        terms
            .windows(2)
            .all(|pair| fsym_core::cmp_add_args(&pair[0], &pair[1]).is_le())
    );
    let n = 600;
    let mut cells: std::collections::BTreeMap<_, _> =
        (0..n).map(|i| ((i, i), Expr::from_i64(1))).collect();
    cells.insert((0, 0), Expr::Sym(x.clone()));
    cells.insert((n - 1, n - 2), Expr::from_i64(-1));
    cells.insert((n - 2, n - 1), Expr::from_i64(2));
    let large = SparseMatrix::new(n, n, cells).unwrap();
    assert!(large.to_dense().is_err());
    let expected = Poly::monomial(x, BigRational::from_integer(3.into()), 1).unwrap();
    assert_eq!(
        large.tridiagonal_polynomial_det().unwrap(),
        Some(expected.to_expr())
    );
}

#[test]
fn standard_sparse_determinant_charges_the_caller_through_reference_verification() {
    use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError};
    let n = 12;
    let x = Expr::symbol("x");
    let cells = (0..n)
        .map(|i| ((i, i), x.clone()))
        .chain((1..n).flat_map(|i| {
            [
                ((i - 1, i), Expr::from_i64(1)),
                ((i, i - 1), Expr::from_i64(1)),
            ]
        }))
        .collect();
    let matrix = SparseMatrix::new(n, n, cells).unwrap();
    let answer = matrix.tridiagonal_polynomial_det().unwrap().unwrap();
    assert_eq!(matrix.det().unwrap(), answer);
    let limits = BudgetLimits::uniform(256 * 1024 * 1024, 0);
    let mut measured = Budget::new(limits);
    assert_eq!(matrix.metered_det(&mut measured).unwrap(), answer);
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let spent = limits.dimensions[dimension.index()] - measured.remaining(dimension);
        assert!(spent > 100);
        let mut tight = limits;
        tight.dimensions[dimension.index()] = spent - 1;
        assert!(matches!(
            matrix.metered_det(&mut Budget::new(tight)),
            Err(MatrixError::ResourceLimit(_))
        ));
    }
    struct CancelAfter(usize);
    impl BudgetMeter for CancelAfter {
        fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
            Ok(())
        }
        fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
            Ok(())
        }
        fn checkpoint(&mut self) -> Result<(), MeterError> {
            if self.0 == 0 {
                return Err(MeterError::Cancelled);
            }
            self.0 -= 1;
            Ok(())
        }
    }
    for stop in [0, 25, 200, 1000] {
        assert!(matches!(
            matrix.metered_det(&mut CancelAfter(stop)),
            Err(MatrixError::Cancelled)
        ));
    }
}

#[test]
fn general_polynomial_det_handles_singular_samples_and_detects_late_mutants() {
    let x = Symbol::new("x");
    let input = Expr::Sym(x.clone());
    // Weighted permutation with both distant orientations. Its determinant
    // vanishes at -1, 0 and 1, three of the five interpolation points.
    let entries = [
        ((0, 6), input.clone() + Expr::from_i64(1)),
        ((6, 0), input.clone() - Expr::from_i64(1)),
        ((1, 1), input.clone().pow(Expr::from_i64(2))),
        ((2, 2), Expr::from_i64(3)),
        ((3, 3), Expr::from_i64(1)),
        ((4, 4), Expr::from_i64(1)),
        ((5, 5), Expr::from_i64(1)),
    ];
    let matrix = SparseMatrix::new(7, 7, entries.into_iter().collect()).unwrap();
    let poly = |a: [i64; 5]| {
        Poly::new(
            x.clone(),
            a.map(|v| BigRational::from_integer(v.into())).into(),
        )
    };
    let expected = poly([0, 0, 3, 0, -3]);
    assert!(matrix.hessenberg_polynomial_det().unwrap().is_none());
    assert_eq!(
        Poly::from_expr(&matrix.det().unwrap(), &x).unwrap(),
        expected
    );
    matrix
        .verify_univariate_polynomial_determinant(&expected)
        .unwrap();
    // Difference (x+2)(x+1)x(x-1) agrees at all except the last point.
    assert!(matches!(
        matrix.verify_univariate_polynomial_determinant(&poly([0, -2, 2, 2, -2])),
        Err(MatrixError::InvalidCertificate(_))
    ));
    let singular = SparseMatrix::new(8, 8, matrix.entries().clone()).unwrap();
    assert!(singular.det().unwrap().is_zero());
}

#[test]
fn general_irreducible_characteristic_pencil_exceeds_dense_block_limit() {
    let n = 34;
    let x = Symbol::new("s");
    let var = Expr::Sym(x.clone());
    let mut entries = std::collections::BTreeMap::new();
    for i in 0..n {
        entries.insert((i, i), var.clone());
        entries.insert((i, (i + 1) % n), Expr::from_i64(-1));
    }
    entries.insert((n - 1, 0), Expr::rational(-1, 3).unwrap());
    entries.insert((0, 3), Expr::from_i64(-2));
    let matrix = SparseMatrix::new(n, n, entries).unwrap();
    let expected = var.clone().pow(Expr::from_i64(n as i64))
        + Expr::rational(-2, 3).unwrap() * var.pow(Expr::from_i64(2))
        + Expr::rational(-1, 3).unwrap();
    assert_eq!(
        Poly::from_expr(&matrix.det().unwrap(), &x).unwrap(),
        Poly::from_expr(&expected, &x).unwrap()
    );
}

#[test]
fn mixed_row_and_column_degree_bound_admits_a_polynomial_arrowhead() {
    // Both naive degree sums are 72. Each monomial can take at most one
    // nonconstant entry in the last row and one in the last column, giving degree 8.
    // With an identity leading block, the exact Schur complement is 1-17x^8.
    let x = Symbol::new("x");
    let n = 18;
    let fourth = Expr::Sym(x.clone()).pow(Expr::from_i64(4));
    let hub = n - 1;
    let mut entries = std::collections::BTreeMap::new();
    for i in 0..n {
        entries.insert((i, i), Expr::from_i64(1));
        if i != hub {
            entries.insert((hub, i), fourth.clone());
            entries.insert((i, hub), fourth.clone());
        }
    }
    let a = SparseMatrix::new(n, n, entries).unwrap();
    let expected = Expr::from_i64(1) - Expr::from_i64(17) * fourth.clone() * fourth;
    let expected = Poly::from_expr(&expected, &x).unwrap();
    assert_eq!(Poly::from_expr(&a.det().unwrap(), &x).unwrap(), expected);
    a.verify_univariate_polynomial_determinant(&expected)
        .unwrap();
    let mut forged = expected.clone();
    forged.coeffs[8] = BigRational::from_integer((-16).into());
    assert!(matches!(
        a.verify_univariate_polynomial_determinant(&forged),
        Err(MatrixError::InvalidCertificate(_))
    ));
}
