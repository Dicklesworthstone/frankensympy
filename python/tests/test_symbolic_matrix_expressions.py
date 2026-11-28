"""Symbolic matrix workflows shared with the isolated SymPy 1.14 oracle.

Comparators are exact classes/arguments/structure and exact matrix entries.
Native-only tests name bounded refusals and request/source guarantees; they
do not redefine the upstream compatibility expectations.
"""

import copy
import pickle
import threading

import pytest
import sympy as s
from sympy.core.symbol import Str
from sympy.matrices.exceptions import ShapeError
from sympy.matrices.expressions.matexpr import MatrixElement

native_only = pytest.mark.skipif(not hasattr(s, "_native"), reason="native request/resource contract")


def square_symbols():
    return s.MatrixSymbol("A", 2, 2), s.MatrixSymbol("B", 2, 2), s.MatrixSymbol("C", 2, 2)


def test_matrix_symbol_is_a_typed_noncommuting_atom():
    n = s.Symbol("n", integer=True, nonnegative=True)
    A = s.MatrixSymbol("A", n, 3)
    assert isinstance(A, s.MatrixExpr)
    assert isinstance(A, s.Expr)
    assert A.is_commutative is False
    assert A.is_Matrix is True
    assert A.is_number is False
    assert A.shape == (n, s.Integer(3))
    assert A.args == (Str("A"), n, s.Integer(3))
    assert A.name == "A"
    assert A.free_symbols == {A}
    assert type(A).__module__ == "sympy.matrices.expressions.matexpr"
    assert s.srepr(A) == "MatrixSymbol(Str('A'), Symbol('n', integer=True, nonnegative=True), Integer(3))"
    assert A.func(*A.args) == A


def test_matrix_atom_identity_includes_name_shape_and_typed_dimensions():
    n = s.Symbol("n", positive=True, integer=True)
    other_n = s.Symbol("n", integer=True)
    assert s.MatrixSymbol("A", n, 2) != s.MatrixSymbol("A", other_n, 2)
    assert s.MatrixSymbol("A", 2, 2) != s.MatrixSymbol("A", 3, 2)
    assert s.MatrixSymbol("A", 2, 2) != s.Symbol("A", commutative=False)
    A = s.MatrixSymbol("A", n, 2)
    assert hash(A) == hash(s.MatrixSymbol("A", n, 2))
    assert {A: 7}[s.MatrixSymbol("A", n, 2)] == 7


@pytest.mark.parametrize("rows,cols", [(0, 0), (0, 3), (3, 0), (2, 3)])
def test_nonnegative_matrix_shapes(rows, cols):
    A = s.MatrixSymbol("A", rows, cols)
    assert A.shape == (rows, cols)
    assert A.T.shape == (cols, rows)
    # Pinned SymPy1.14 materialization uses an empty row list for zero rows.
    assert s.ZeroMatrix(rows, cols).as_explicit() == s.zeros(rows, cols if rows else 0)


@pytest.mark.parametrize("dimension", [-1, s.Rational(3, 2), s.Float(2.0)])
def test_invalid_dimensions_are_rejected(dimension):
    with pytest.raises(ValueError):
        s.MatrixSymbol("A", dimension, 2)


def test_matching_symbolic_dimensions_compose_and_substitute():
    m, n, p = s.symbols("m n p", integer=True, positive=True)
    A, B = s.MatrixSymbol("A", m, n), s.MatrixSymbol("B", n, p)
    assert (A*B).shape == (m, p)
    concrete_shape = (A*B).subs({m: 2, n: 3, p: 4})
    assert concrete_shape.shape == (2, 4)
    assert concrete_shape.args == (s.MatrixSymbol("A", 2, 3), s.MatrixSymbol("B", 3, 4))


def test_matrix_addition_collects_coefficients_and_preserves_zero_shape():
    A, B, _ = square_symbols()
    assert A + A == 2*A
    assert 2*A + A - B == 3*A - B
    assert A - A == s.ZeroMatrix(2, 2)
    assert type(A - A) is s.ZeroMatrix
    assert A - A != s.Integer(0)
    assert A + s.ZeroMatrix(2, 2) == A
    assert s.Add(A, B) == A+B


@pytest.mark.parametrize("which", ["right_zero", "left_zero", "right_scalar", "explicit_constructor"])
def test_matrix_scalar_addition_is_not_scalar_arithmetic(which):
    A, _, _ = square_symbols()
    with pytest.raises(TypeError):
        if which == "right_zero":
            A + 0
        elif which == "left_zero":
            0 + A
        elif which == "right_scalar":
            A + s.Symbol("x")
        else:
            s.MatAdd(A, 1)


def test_products_keep_matrix_order_and_move_only_commuting_scalars():
    A, B, C = square_symbols()
    x = s.Symbol("x")
    assert A*B != B*A
    assert (A*B).args == (A, B)
    assert (A*B)*C == A*(B*C)
    assert A*x*B == x*A*B
    assert s.Mul(x, A, B) == x*A*B
    assert A*A == A**2
    assert A**2*A**3 == A**5
    assert s.Identity(2)*A == A
    assert A*s.Identity(2) == A
    assert 0*A == s.ZeroMatrix(2, 2)


@pytest.mark.parametrize("operation", ["add", "multiply", "identity", "power"])
def test_known_shape_mismatches_are_rejected(operation):
    A = s.MatrixSymbol("A", 2, 3)
    B = s.MatrixSymbol("B", 2, 2)
    with pytest.raises(ShapeError):
        if operation == "add":
            A+B
        elif operation == "multiply":
            A*B
        elif operation == "identity":
            s.Identity(4)*A
        else:
            A**2


def test_noncommuting_scalar_coefficients_are_not_reordered():
    A, _, _ = square_symbols()
    q = s.Symbol("q", commutative=False)
    with pytest.raises(NotImplementedError):
        q*A


def test_held_constructors_keep_original_arguments_until_doit():
    A, B, _ = square_symbols()
    product = s.MatMul(2, A, 1, B, evaluate=False)
    addition = s.MatAdd(B, A, A, evaluate=False)
    power = s.MatPow(A, 0)
    assert product.args == (s.Integer(2), A, s.Integer(1), B)
    assert addition.args == (B, A, A)
    assert power.args == (A, s.Integer(0))
    assert product.doit() == 2*A*B
    assert addition.doit() == 2*A+B
    assert power.doit() == s.Identity(2)


def test_transpose_distributes_without_reversing_scalar_coefficients():
    A, B, _ = square_symbols()
    assert (A*B).T == B.T*A.T
    assert (A+B).T == A.T+B.T
    assert (2*s.I*A*B).T == 2*s.I*B.T*A.T
    assert (A**3).T == A.T**3
    assert A.T.T == A
    held = s.Transpose(A*B)
    assert type(held) is s.Transpose
    assert held.args == (A*B,)
    assert held.doit() == B.T*A.T
    assert str((A*B+2*A).T) == "2*A.T + B.T*A.T"


def test_matrix_entries_are_structural_scalars_with_parent_identity():
    A, B, _ = square_symbols()
    entry = A[0, 1]
    assert type(entry) is MatrixElement
    assert entry.args == (A, s.Integer(0), s.Integer(1))
    assert entry.is_commutative is True
    assert entry.free_symbols == {A}
    assert str(entry) == "A[0, 1]"
    assert s.srepr(entry) == "MatrixElement(MatrixSymbol(Str('A'), Integer(2), Integer(2)), Integer(0), Integer(1))"
    assert entry != B[0, 1]
    assert entry + entry == 2*entry
    assert entry*entry == entry**2
    assert hash(entry) == hash(A[0, 1])


def test_dot_product_entry_expansion_is_exact():
    A = s.MatrixSymbol("A", 2, 3)
    B = s.MatrixSymbol("B", 3, 2)
    expected = A[0, 0]*B[0, 1] + A[0, 1]*B[1, 1] + A[0, 2]*B[2, 1]
    assert (A*B)[0, 1] == expected
    assert (A+A)[1, 2] == 2*A[1, 2]
    assert A.T[2, 1] == A[1, 2]
    assert str((A*B)[0, 1]) == "A[0, 0]*B[0, 1] + A[0, 1]*B[1, 1] + A[0, 2]*B[2, 1]"


def test_three_factor_and_power_entry_expansion():
    A, B, C = square_symbols()
    expected = sum(A[0, j]*B[j, k]*C[k, 1] for j in range(2) for k in range(2))
    # The entry expression may retain grouped scalar sums; exact substitution
    # checks the complete multi-index contraction independently.
    replacements = {A: s.Matrix([[1, 2], [3, 4]]),
                    B: s.Matrix([[2, 1], [0, 3]]),
                    C: s.Matrix([[4, 0], [1, 2]])}
    assert (A*B*C)[0, 1].subs(replacements) == expected.subs(replacements)
    assert (A**3)[1, 0].subs(A, replacements[A]) == (replacements[A]**3)[1, 0]


def test_symbolic_and_negative_indices_are_retained():
    A = s.MatrixSymbol("A", 2, 3)
    i, j = s.symbols("i j", integer=True)
    entry = A[i, j]
    assert entry.args == (A, i, j)
    assert entry.free_symbols == {A, i, j}
    assert entry.subs({i: 1, j: 2}) == A[1, 2]
    assert A[-1, -1].args == (A, -1, -1)
    assert A[3] == A[1, 0]


@pytest.mark.parametrize("indices", [(2, 0), (0, 3), (-3, 0), (0, s.Rational(7, 2))])
def test_out_of_range_indices_are_rejected(indices):
    A = s.MatrixSymbol("A", 2, 3)
    with pytest.raises(IndexError):
        A[indices]


def test_complete_symbolic_formula_evaluates_after_matrix_substitution():
    A, B, _ = square_symbols()
    formula = (A*B+2*A).T
    inputs = {A: s.Matrix([[1, 2], [3, 4]]), B: s.Matrix([[2, 0], [0, 3]])}
    actual = formula.subs(inputs).doit()
    assert actual == s.Matrix([[4, 12], [10, 20]])
    assert type(actual) is s.ImmutableDenseMatrix
    assert formula.subs(A, inputs[A]).subs(B, inputs[B]).doit() == actual


def test_explicit_expansion_has_exact_matrix_elements():
    A, B, _ = square_symbols()
    expanded = (A*B).as_explicit()
    assert type(expanded) is s.ImmutableDenseMatrix
    assert expanded.shape == (2, 2)
    for i in range(2):
        for j in range(2):
            assert expanded[i, j] == A[i, 0]*B[0, j]+A[i, 1]*B[1, j]
    assert (A*B).as_mutable() == expanded
    with pytest.raises(TypeError):
        expanded[0, 0] = 0


@pytest.mark.parametrize("factory", [s.Matrix, s.ImmutableDenseMatrix, s.SparseMatrix, s.ImmutableSparseMatrix])
def test_explicit_matrix_operands_compose_on_both_sides(factory):
    A, _, _ = square_symbols()
    M = factory([[1, 2], [3, 4]])
    N = s.Matrix([[2, 0], [0, 3]])
    assert (M*A).subs(A, N).doit() == M*N
    assert (A*M).subs(A, N).doit() == N*M
    assert (M+A).subs(A, N).doit() == M+N
    assert (M-A).subs(A, N).doit() == M-N
    assert (M@A).subs(A, N).doit() == M*N


def test_mutable_explicit_operand_is_snapshotted():
    A, _, _ = square_symbols()
    M = s.Matrix([[1, 2], [3, 4]])
    expr = A*M
    M[0, 0] = 99
    assert expr.args[-1] == s.ImmutableDenseMatrix([[1, 2], [3, 4]])
    assert expr.subs(A, s.eye(2)).doit() == s.Matrix([[1, 2], [3, 4]])


def test_substitution_and_exact_replacement_keep_their_distinct_root_contract():
    A, B, _ = square_symbols()
    M = s.Matrix([[1, 2], [3, 4]])
    assert type(A.subs(A, M)) is s.ImmutableDenseMatrix
    assert A.xreplace({A: M}) is M
    with pytest.raises(NotImplementedError, match="noncommutative scalars"):
        (A*B).subs({A: B, B: A}, simultaneous=True)
    assert A.subs(A, B, simultaneous=True) == B
    assert (A*B).subs([(A, B), (B, A)]).doit() == A**2
    assert (A*B).xreplace({A: B, B: A}).args == (B, A)


@pytest.mark.parametrize("kind", ["symbol", "element", "sum", "product", "power", "transpose", "zero", "identity"])
def test_copy_pickle_and_func_reconstruction(kind):
    A, B, _ = square_symbols()
    value = {"symbol": A, "element": A[0, 1], "sum": A+B, "product": A*B,
             "power": A**3, "transpose": A.T, "zero": s.ZeroMatrix(2, 3),
             "identity": s.Identity(2)}[kind]
    assert copy.copy(value) == value
    assert copy.deepcopy(value) == value
    assert pickle.loads(pickle.dumps(value)) == value
    assert value.func(*value.args) == value
    assert hash(pickle.loads(pickle.dumps(value))) == hash(value)


@native_only
def test_undecided_shape_equality_does_not_gain_an_unproved_identity():
    m, n = s.symbols("m n", positive=True, integer=True)
    A, B = s.MatrixSymbol("A", 2, m), s.MatrixSymbol("B", n, 2)
    with pytest.raises(NotImplementedError, match="undecided equality"):
        A*B
    with pytest.raises(NotImplementedError, match="undecided equality"):
        s.Identity(m)*B


@native_only
def test_symbolic_contraction_retains_complete_indexed_parent():
    n = s.Symbol("n", integer=True, positive=True)
    A, B = s.MatrixSymbol("A", 2, n), s.MatrixSymbol("B", n, 3)
    value = (A*B)[0, 1]
    assert type(value) is MatrixElement
    assert value.parent == A*B
    with pytest.raises(ValueError, match="symbolic shape"):
        A.as_explicit()


@native_only
@pytest.mark.parametrize("exponent", [-1, s.Rational(1, 2), s.Symbol("n")])
def test_unsupported_matrix_powers_are_explicit(exponent):
    A, _, _ = square_symbols()
    with pytest.raises(NotImplementedError, match="nonnegative integer"):
        A**exponent


@native_only
def test_large_expansion_is_rejected_before_allocating_cells():
    A = s.MatrixSymbol("A", 1000, 1000)
    with pytest.raises(ValueError, match="entry limit"):
        A.as_explicit()
    B = s.MatrixSymbol("B", 2, 2)
    with pytest.raises(ValueError, match="work limit"):
        (B**100)[0, 0]


@native_only
def test_matrix_and_entry_have_no_scalar_native_lowering():
    from sympy.core import _native_expr
    A, _, _ = square_symbols()
    for source in (A, A[0, 0], A+A, A*A):
        with pytest.raises(NotImplementedError):
            _native_expr(source)


@native_only
def test_active_request_budget_covers_symbolic_composition():
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    A, B, _ = square_symbols()
    session = SupervisedCallbackSession(max_nested_steps=1)
    with supervised_callback_session(session):
        with pytest.raises(ValueError, match="budget"):
            A*B
    assert session.cancelled


@native_only
@pytest.mark.parametrize("source_kind", ["symbolic", "explicit"])
def test_source_mutation_during_ownership_check_cannot_publish(source_kind, monkeypatch):
    from sympy.core import Basic, SupervisedCallbackSession, supervised_callback_session
    A, B, _ = square_symbols()
    M = s.Matrix([[1, 2], [3, 4]])
    original_args = A.args
    original_ident = threading.get_ident
    changed = []

    def mutating_ident():
        current = original_ident()
        if not changed:
            changed.append(True)
            if source_kind == "symbolic":
                Basic.__dict__["_struct_args"].__set__(A, (original_args[0], s.Integer(3), s.Integer(2)))
            else:
                M[0, 0] = 9
        return current

    session = SupervisedCallbackSession(max_nested_steps=1_000_000, max_wall_time_ms=10000)
    try:
        with supervised_callback_session(session):
            with monkeypatch.context() as scoped:
                scoped.setattr(threading, "get_ident", mutating_ident)
                with pytest.raises(RuntimeError, match="changed"):
                    A*(B if source_kind == "symbolic" else M)
    finally:
        Basic.__dict__["_struct_args"].__set__(A, original_args)
    assert changed


@native_only
def test_custom_matrix_class_does_not_acquire_builtin_algebra():
    class ForeignMatrix(s.MatrixSymbol):
        pass
    A = ForeignMatrix("A", 2, 2)
    B = s.MatrixSymbol("B", 2, 2)
    with pytest.raises(NotImplementedError):
        A*B


def test_formal_fractional_index_is_retained_until_concrete_indexing_is_supported():
    A = s.MatrixSymbol("A", 2, 3)
    entry = A[0, s.Rational(1, 2)]
    assert type(entry) is MatrixElement
    assert entry.args == (A, s.Integer(0), s.Rational(1, 2))
    M = s.Matrix([[1, 2, 3], [4, 5, 6]])
    replaced = entry.subs(A, M)
    assert type(replaced) is MatrixElement
    assert replaced.args[0] == M
    assert replaced.args[1:] == (s.Integer(0), s.Rational(1, 2))


def test_noncommuting_scalar_cannot_hide_inside_a_coefficient_product():
    A, _, _ = square_symbols()
    q = s.Symbol("q", commutative=False)
    x = s.Symbol("x")
    with pytest.raises(NotImplementedError):
        (q*x)*A
