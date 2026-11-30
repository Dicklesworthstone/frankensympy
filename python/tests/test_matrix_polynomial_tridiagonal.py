"""Division-free determinants of tridiagonal and Hessenberg polynomial matrices."""

from math import comb

import pytest

from sympy import ImmutableMatrix, ImmutableSparseMatrix, Matrix, Poly, Rational, SparseMatrix, Symbol


@pytest.mark.parametrize("cls", [Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix])
def test_polynomial_path_determinant(cls):
    x = Symbol("x")
    n = 12
    # xI minus the adjacency matrix of a path. k disjoint edges give the
    # sign and coefficient of degree n-2k in its characteristic polynomial.
    matrix = cls(n, n, lambda i, j: x if i == j else int(abs(i - j) == 1))
    expected = sum((-1)**k * comb(n-k, k) * x**(n-2*k) for k in range(n//2+1))
    assert matrix.det() == expected


@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
def test_zero_pivots_rational_entries_and_nonlinear_offdiagonals(cls):
    x = Symbol("x")
    n = 11
    rows = [[int(i == j) for j in range(n)] for i in range(n)]
    rows[0][:2] = [0, (1 + x)**2]
    rows[1][:2] = [Rational(2, 3), x + 5]
    rows[-1][-1] = 3*x
    determinant = cls(rows).det()
    assert Poly(determinant, x).all_coeffs() == [-2, -4, -2, 0]
    rows[-1][-1] = 0
    assert cls(rows).det() == 0


@pytest.mark.parametrize("cls", [SparseMatrix, ImmutableSparseMatrix])
def test_sparse_polynomial_system_larger_than_dense_storage(cls):
    n = 600
    x = Symbol("x")
    diagonals = {(i, i): 1 for i in range(n)}
    diagonals[0, 0] = x
    diagonals[n-1, n-2] = -1
    diagonals[n-2, n-1] = 2
    assert cls(n, n, diagonals).det() == 3*x


@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
def test_rejects_a_hidden_symbolic_denominator_even_in_a_zero_row_product(cls):
    from sympy import Mul, Pow

    if not hasattr(Matrix([[1]]), "_native_storage"):
        pytest.skip("bounded native polynomial-domain admission")
    x = Symbol("x")
    hidden_pole = Mul(0, Pow(x, -1, evaluate=False), evaluate=False)
    entries = [[0]*9 for _ in range(9)]
    entries[0][0] = x
    entries[8][8] = hidden_pole
    with pytest.raises(ValueError, match="determinant|resource"):
        cls(entries).det()


@pytest.mark.parametrize("cls", [Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix])
@pytest.mark.parametrize("transpose", [False, True])
def test_hessenberg_companion_det_and_characteristic_polynomial(cls, transpose):
    n = 33
    t = Symbol("t")
    # The constant and quadratic coefficients require cofactors crossing
    # many subdiagonal entries. All proper leading principal minors vanish at t=0.
    edges = {(i + 1, i): 1 for i in range(n - 1)}
    edges[0, n - 1] = -2
    edges[2, n - 1] = Rational(3, 2)
    if transpose:
        edges = {(c, r): v for (r, c), v in edges.items()}
    if cls in (SparseMatrix, ImmutableSparseMatrix):
        matrix = cls(n, n, edges)
    else:
        matrix = cls(n, n, lambda i, j: edges.get((i, j), 0))
    assert matrix.charpoly(t).all_coeffs() == [1] + [0] * (n - 3) + [-Rational(3, 2), 0, 2]
    shifted = cls(n, n, lambda i, j: (t if i == j else 0) - edges.get((i, j), 0))
    assert shifted.det() == t**n - Rational(3, 2)*t**2 + 2


@pytest.mark.parametrize("cls", [Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix])
def test_general_polynomial_determinant_outside_both_hessenberg_bands(cls):
    x = Symbol("x")
    n = 11
    # Three distant coordinates form a dense polynomial block. Its first
    # principal pivot vanishes at zero. The smaller identity block is inert.
    block = [[x, 1, 2], [3, x*x, Rational(1, 2)], [-2, 4, x+1]]
    indices = (1, 5, 10)
    entries = {(i, i): 1 for i in range(n) if i not in indices}
    entries.update({(i, j): block[r][c] for r, i in enumerate(indices)
                    for c, j in enumerate(indices)})
    matrix = cls(n, n, lambda i, j: entries.get((i, j), 0))
    assert Poly(matrix.det(), x).all_coeffs() == [1, 1, 4, -5, 20]
