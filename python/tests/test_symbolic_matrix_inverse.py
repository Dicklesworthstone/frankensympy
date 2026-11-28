"""Square inverse workflows, compared with the isolated SymPy 1.14 oracle.

Shared tests compare public classes, retained arguments, exact identities and
exact matrix entries. Native-only tests exercise declared resource, ownership
and refusal contracts; formal inverses do not grant invertibility evidence.
"""

import copy
import pickle
import threading

import pytest
import sympy as s
from sympy.matrices.exceptions import NonInvertibleMatrixError, NonSquareMatrixError
from sympy.matrices.expressions.inverse import Inverse
from sympy.matrices.expressions.matexpr import MatrixElement

native_only = pytest.mark.skipif(not hasattr(s, "_native"), reason="native ownership/resource contract")


def matrices():
    return tuple(s.MatrixSymbol(name, 2, 2) for name in ("A", "B", "C"))


def test_inverse_is_a_formal_square_matrix_power_with_public_identity():
    A, _, _ = matrices()
    value = s.Inverse(A)
    assert type(value) is Inverse
    assert isinstance(value, s.MatPow)
    assert value.args == (A, s.Integer(-1))
    assert value.arg is A
    assert value.base is A
    assert value.exp == -1
    assert value.shape == (2, 2)
    assert value.is_commutative is False
    assert value.free_symbols == {A}
    assert type(value).__module__ == "sympy.matrices.expressions.inverse"
    assert str(value) == "A**(-1)"
    assert s.srepr(value) == "Inverse(MatrixSymbol(Str('A'), Integer(2), Integer(2)), Integer(-1))"
    assert A.I == A.inverse() == A.inv() == A**-1 == value


def test_held_negative_power_and_inverse_reconstruct_without_evaluation():
    A, _, _ = matrices()
    power = s.MatPow(A, -1)
    assert type(power) is s.MatPow
    assert power.args == (A, -1)
    assert type(power.doit()) is Inverse
    nested = Inverse(Inverse(A))
    assert type(nested) is Inverse
    assert nested.args == (Inverse(A), -1)
    assert nested.doit() == A
    assert nested.doit(deep=False) == A


@pytest.mark.parametrize("exponent", [-1, -2, -5])
def test_copy_pickle_and_exact_reconstruction_of_negative_powers(exponent):
    A, _, _ = matrices()
    value = A**exponent
    for recreated in (value.func(*value.args), copy.copy(value),
                      copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
        assert recreated == value
        assert type(recreated) is type(value)
        assert hash(recreated) == hash(value)
    assert str(value) == f"A**({exponent})"


def test_inverse_product_reverses_only_matrix_factors():
    A, B, C = matrices()
    assert (A*B).I == B.I*A.I
    assert (2*A*B).I == s.Rational(1, 2)*B.I*A.I
    assert (A*B*C).I == C.I*B.I*A.I
    assert (A.I*B.I).I == B*A
    assert (A+B).I == Inverse(A+B)
    assert (A+B).I != A.I+B.I


def test_unknown_scalar_factor_stays_a_formal_reciprocal():
    A, _, _ = matrices()
    x = s.Symbol("x")
    assert (x*A).I == (1/x)*A.I
    assert (x*A).I.free_symbols == {x, A}


def test_rectangular_factors_of_a_square_product_are_not_inverted():
    R = s.MatrixSymbol("R", 2, 3)
    T = s.MatrixSymbol("T", 3, 2)
    result = (R*T).I
    assert type(result) is Inverse
    assert result.arg == R*T
    assert result.shape == (2, 2)


def test_adjacent_inverse_cancellation_keeps_noncommutative_order():
    A, B, C = matrices()
    assert A*A.I == s.Identity(2)
    assert A.I*A == s.Identity(2)
    assert A*B*B.I*C == A*C
    assert A*B*B.I*A.I == s.Identity(2)
    assert A**2*A**-3 == A.I
    assert A.I*A.I == A**-2
    assert A*B*A.I != B
    assert (A**-2)**-3 == A**6


def test_inverse_transpose_and_negative_power_transpose_preserve_order():
    A, B, _ = matrices()
    assert A.I.T == A.T.I
    assert (A**-3).T == A.T**-3
    assert ((A*B).I).T == A.T.I*B.T.I
    assert s.Transpose(Inverse(A*B)).doit() == A.T.I*B.T.I
    assert str(A.T**-2) == "A.T**(-2)"


@pytest.mark.parametrize("source", [lambda: s.MatrixSymbol("R", 2, 3),
                                    lambda: s.Matrix([[1, 2, 3], [4, 5, 6]])])
def test_inverse_requires_a_square_operand(source):
    with pytest.raises(NonSquareMatrixError):
        Inverse(source())


def test_scalar_source_is_not_promoted_to_a_matrix_inverse():
    with pytest.raises(TypeError):
        Inverse(s.Symbol("x"))


def test_identity_and_zero_have_distinct_evaluated_inverse_behavior():
    assert s.Identity(2).I == s.Identity(2)
    assert s.Identity(2)**-3 == s.Identity(2)
    held = Inverse(s.ZeroMatrix(2, 2))
    assert held.args == (s.ZeroMatrix(2, 2), -1)
    for operation in (held.doit, held.as_explicit, lambda: s.ZeroMatrix(2, 2).I,
                      lambda: s.ZeroMatrix(2, 2)**-2):
        with pytest.raises(NonInvertibleMatrixError):
            operation()


@pytest.mark.parametrize("factory", [s.Matrix, s.ImmutableDenseMatrix,
                                      s.SparseMatrix, s.ImmutableSparseMatrix])
def test_explicit_inverse_retains_a_snapshot_then_uses_exact_matrix_arithmetic(factory):
    source = factory([[1, 2], [3, 4]])
    held = Inverse(source)
    expected = s.Matrix([[-2, 1], [s.Rational(3, 2), s.Rational(-1, 2)]])
    assert held.doit() == expected
    assert held.as_explicit() == expected
    if factory in (s.Matrix, s.SparseMatrix):
        source[0, 0] = 99
        assert held.doit() == expected


@pytest.mark.parametrize("exponent", [-1, -2, -3])
def test_substitution_evaluates_negative_powers_after_numeric_source_binding(exponent):
    A, _, _ = matrices()
    source = s.Matrix([[1, 2], [3, 4]])
    held = (A**exponent).subs(A, source)
    assert held.args[0] == source
    assert held.args[1] == exponent
    assert held.doit() == source**exponent
    assert held.as_explicit() == source**exponent


def test_complete_inverse_composition_evaluates_after_matrix_substitution():
    A, B, C = matrices()
    sources = {A: s.Matrix([[1, 2], [3, 4]]),
               B: s.Matrix([[2, 1], [0, 3]]), C: s.Matrix([[1, 1], [0, 1]])}
    formula = (A*B).I*C+A**-2
    actual = formula.subs(sources).doit()
    expected = (sources[A]*sources[B]).inv()*sources[C]+sources[A]**-2
    assert actual == expected


def test_exact_replacement_keeps_original_inverse_matrix_order():
    A, B, _ = matrices()
    value = (A*B).I.xreplace({A: B, B: A})
    assert value.doit() == A.I*B.I


def test_singular_explicit_source_cannot_publish_inverse_entries():
    A, _, _ = matrices()
    singular = s.Matrix([[1, 2], [2, 4]])
    held = A.I.subs(A, singular)
    for operation in (held.doit, held.as_explicit, lambda: held[0, 0],
                      lambda: (A**-2).subs(A, singular).doit()):
        with pytest.raises(NonInvertibleMatrixError):
            operation()


@pytest.mark.parametrize("factory", [s.Matrix, s.SparseMatrix])
def test_formal_constructor_cancellation_does_not_assert_invertibility(factory):
    singular = factory([[1, 2], [2, 4]])
    formal_inverse = Inverse(singular)
    cancelled = s.MatMul(singular, formal_inverse, evaluate=True)
    assert cancelled == s.eye(2)
    assert type(cancelled) is type(singular.as_immutable())
    zero_power = s.MatPow(formal_inverse, 0, evaluate=True)
    assert zero_power == s.eye(2)
    assert type(zero_power) is type(singular.as_immutable())
    # An explicitly evaluated held source still checks its inverse before
    # simplifying the surrounding product or zero power.
    for held in (s.MatMul(singular, formal_inverse), s.MatPow(formal_inverse, 0)):
        with pytest.raises(NonInvertibleMatrixError):
            held.doit()


def test_formal_zero_matrix_shortcuts_and_evaluated_inverse_are_distinct():
    zero = s.ZeroMatrix(2, 2)
    inverse = Inverse(zero)
    assert s.MatMul(zero, inverse, evaluate=True) == zero
    assert s.MatPow(inverse, 0, evaluate=True) == s.Identity(2)
    with pytest.raises(NonInvertibleMatrixError):
        inverse**0


@pytest.mark.parametrize("factories", [(s.ImmutableDenseMatrix, s.ImmutableSparseMatrix),
                                      (s.ImmutableSparseMatrix, s.ImmutableDenseMatrix)])
@pytest.mark.parametrize("powers", [(1, -1), (-1, 1), (2, -1), (-1, -1)])
def test_combining_equal_explicit_bases_preserves_first_storage_family(factories, powers):
    first = factories[0]([[1, 2], [3, 4]])
    second = factories[1](first)
    operands = [Inverse(base) if power == -1 else base if power == 1
                else s.MatPow(base, power)
                for base, power in zip((first, second), powers)]
    result = s.MatMul(*operands, evaluate=True)
    assert type(result) is type(first)
    assert result == first**sum(powers)


@pytest.mark.parametrize("outer,inner,nested", [
    ("dense", "sparse", False), ("sparse", "dense", False),
    ("symbolic", "dense", False), ("symbolic", "sparse", False),
    ("dense", "symbolic", True), ("symbolic", "dense", True),
])
def test_complete_cancellation_retains_leading_identity_family(outer, inner, nested):
    sources = {"dense": s.ImmutableDenseMatrix([[1, 2], [3, 4]]),
               "sparse": s.ImmutableSparseMatrix([[1, 2], [3, 4]]),
               "symbolic": s.MatrixSymbol("A", 2, 2)}
    first, second = sources[outer], sources[inner]
    factors = ((first, second, Inverse(second), Inverse(first)) if nested
               else (first, Inverse(first), second, Inverse(second)))
    result = s.MatMul(*factors, evaluate=True)
    assert type(result) is type(first**0)
    assert result == first**0


def test_two_by_two_inverse_entries_use_the_original_symbolic_determinant():
    A, _, _ = matrices()
    determinant = A[0, 0]*A[1, 1]-A[0, 1]*A[1, 0]
    expected = s.Matrix([[A[1, 1]/determinant, -A[0, 1]/determinant],
                         [-A[1, 0]/determinant, A[0, 0]/determinant]])
    assert A.I.as_explicit() == expected
    for i in range(2):
        for j in range(2):
            assert A.I[i, j] == expected[i, j]


@pytest.mark.parametrize("source", [s.Matrix([[0, 2], [3, 4]]),
                                    s.Matrix([[1, 2, 0], [0, 3, 1], [4, 0, 1]])])
def test_symbolic_cofactor_expansion_has_no_unproved_pivot_assumption(source):
    A = s.MatrixSymbol("A", source.rows, source.cols)
    expanded = A.I.as_explicit()
    actual = expanded.subs(A, source)
    assert actual == source.inv()
    assert source*actual == s.eye(source.rows)
    assert actual*source == s.eye(source.rows)


def test_negative_power_entries_evaluate_against_exact_matrix_powers():
    A, _, _ = matrices()
    source = s.Matrix([[0, 2], [3, 4]])
    for exponent in (-1, -2, -3):
        actual = (A**exponent)[1, 0].subs(A, source)
        assert actual == (source**exponent)[1, 0]


@pytest.mark.parametrize("factory", [s.Matrix, s.ImmutableDenseMatrix,
                                      s.SparseMatrix, s.ImmutableSparseMatrix])
def test_explicit_symbolic_entries_remain_composable_under_inverse(factory):
    A, _, _ = matrices()
    explicit = factory(A.as_explicit())
    source = s.Matrix([[0, 2], [3, 4]])
    inverse = Inverse(explicit).doit()
    negative_power = s.MatPow(explicit, -2).doit()
    assert type(inverse) is type(explicit.as_immutable())
    assert type(negative_power) is type(explicit.as_immutable())
    assert type(Inverse(explicit).as_explicit()) is s.ImmutableDenseMatrix
    assert type(s.MatPow(explicit, -2).as_explicit()) is s.ImmutableDenseMatrix
    assert inverse.subs(A, source) == source.inv()
    assert negative_power.subs(A, source) == source**-2


def test_singular_symbolic_entry_matrix_is_rejected_without_selecting_a_pivot():
    A, _, _ = matrices()
    duplicate_rows = s.Matrix([[A[0, 0], A[0, 1]], [A[0, 0], A[0, 1]]])
    with pytest.raises(NonInvertibleMatrixError):
        Inverse(duplicate_rows).doit()


def test_nonadjacent_symbolic_duplicate_rows_cannot_hide_a_zero_determinant():
    A = s.MatrixSymbol("A", 3, 3)
    entries = [[A[row, column] for column in range(3)] for row in (0, 1, 0)]
    with pytest.raises(NonInvertibleMatrixError):
        Inverse(s.Matrix(entries)).doit()


def test_symbolic_dimension_retains_an_indexed_inverse_instead_of_expanding():
    n = s.Symbol("n", integer=True, positive=True)
    A = s.MatrixSymbol("A", n, n)
    entry = A.I[0, 1]
    assert type(entry) is MatrixElement
    assert entry.args == (A.I, 0, 1)
    assert str(entry) == "(A**(-1))[0, 1]"
    assert entry.subs(n, 2).subs(A.subs(n, 2), s.Matrix([[1, 2], [3, 4]])).doit() == 1


@native_only
def test_unknown_square_shape_does_not_gain_an_unproved_equality():
    m, n = s.symbols("m n", integer=True, positive=True)
    with pytest.raises(NotImplementedError, match="undecided equality"):
        Inverse(s.MatrixSymbol("A", m, n))


@native_only
def test_inverse_expansion_bounds_are_checked_before_constructing_cells(monkeypatch):
    from sympy.matrices.expressions import _support

    A = s.MatrixSymbol("A", 9, 9)
    with pytest.raises(ValueError, match="dimension limit"):
        A.I.as_explicit()
    B = s.MatrixSymbol("B", 2, 2)
    with pytest.raises(ValueError, match="work limit"):
        (B**-100)[0, 0]
    value = B.I
    monkeypatch.setattr(_support, "_MAX_WORK", 5)
    with pytest.raises(ValueError, match="work limit"):
        value.as_explicit()


@native_only
def test_changed_inverse_accessors_are_refused_without_executing_them(monkeypatch):
    A, _, _ = matrices()
    value = A.I
    called = []

    def replacement(self):
        called.append(True)
        return s.Identity(2)

    monkeypatch.setattr(Inverse, "arg", property(replacement))
    with pytest.raises(NotImplementedError, match="interfaces"):
        value.doit()
    assert not called


@native_only
def test_changed_explicit_inverse_is_refused_without_executing_it(monkeypatch):
    value = Inverse(s.Matrix([[1, 2], [3, 4]]))
    called = []

    def replacement(self):
        called.append(True)
        return s.eye(2)

    monkeypatch.setattr(s.Matrix, "inv", replacement)
    with pytest.raises(NotImplementedError, match="interfaces"):
        value.doit()
    assert not called


@native_only
def test_explicit_matrix_mro_change_cannot_replace_inverse_dispatch():
    value = Inverse(s.Matrix([[1, 2], [3, 4]]))
    called = []

    class Replacement:
        __slots__ = ()

        def inv(self):
            called.append(True)
            return s.eye(2)

    original_bases = s.ImmutableDenseMatrix.__bases__
    try:
        s.ImmutableDenseMatrix.__bases__ = (Replacement, s.Matrix)
        with pytest.raises(NotImplementedError, match="interfaces"):
            value.doit()
    finally:
        s.ImmutableDenseMatrix.__bases__ = original_bases
    assert not called


@native_only
def test_source_mutation_during_inverse_work_cannot_publish(monkeypatch):
    from sympy.core import Basic, SupervisedCallbackSession, supervised_callback_session

    A, _, _ = matrices()
    value = A.I
    original_args = A.args
    original_ident = threading.get_ident
    changed = []

    def mutating_ident():
        result = original_ident()
        if not changed:
            changed.append(True)
            Basic.__dict__["_struct_args"].__set__(A, (original_args[0], s.Integer(3), s.Integer(3)))
        return result

    session = SupervisedCallbackSession(max_nested_steps=1_000_000, max_wall_time_ms=10000)
    try:
        with supervised_callback_session(session):
            with monkeypatch.context() as scoped:
                scoped.setattr(threading, "get_ident", mutating_ident)
                with pytest.raises(RuntimeError, match="changed"):
                    value.as_explicit()
    finally:
        Basic.__dict__["_struct_args"].__set__(A, original_args)
    assert changed
