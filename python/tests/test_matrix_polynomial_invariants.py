"""Exact polynomial matrix invariants and their original-source boundary.

Closed-form coefficient fixtures run unchanged against isolated SymPy1.14.
Native-only cases exercise the real extension's independent reference check,
source ownership, bounded polynomial admission and cumulative request ledger.
"""

import pytest

from sympy import (
    Add, Dummy, I, ImmutableMatrix, ImmutableSparseMatrix, Integer, Matrix,
    Mul, Pow, PurePoly, Rational, SparseMatrix, Symbol, symbols,
)


CLASSES = (Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix)
CANDIDATE = hasattr(Matrix([[1]]), "_native_storage")
native_only = pytest.mark.skipif(not CANDIDATE, reason="native source and request contract")
AMPLE_STEPS = 20_000_000


def assert_equal(actual, expected):
    assert (actual - expected).expand() == 0


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("size", [9, 10])
def test_nontriangular_multivariate_cycle_exceeds_the_old_determinant_limit(cls, size):
    x, y, t = symbols("poly_cycle_x poly_cycle_y poly_cycle_t")
    entries = {(row, (row + 1) % size): x if row == 0 else y if row == 1 else 1
               for row in range(size)}
    source = cls(size, size, lambda i, j: entries.get((i, j), 0))
    assert_equal(source.det(), (-1)**(size-1)*x*y)
    result = source.charpoly(t)
    assert type(result) is PurePoly and result.gen is t
    assert result.all_coeffs() == [1] + [0]*(size-1) + [-x*y]


@pytest.mark.parametrize("cls", CLASSES)
def test_dense_multivariate_gaussian_coefficients_match_principal_minors(cls):
    x, y, z = symbols("poly_invariant_x poly_invariant_y poly_invariant_z")
    source = cls([[x, 1, I], [y, z, 2], [3, x, y]])
    determinant = x*y*z - 2*x*x - y*y + 6 + I*x*y - 3*I*z
    coefficients = [1, -x-y-z, x*z-y+x*y-3*I+y*z-2*x, -determinant]
    assert_equal(source.det(), determinant)
    result = source.charpoly()
    assert len(result.all_coeffs()) == 4
    for actual, expected in zip(result.all_coeffs(), coefficients):
        assert_equal(actual, expected)


@pytest.mark.parametrize("cls", CLASSES)
def test_singular_polynomial_matrix_never_assumes_a_parameter_is_nonzero(cls):
    x, y = symbols("poly_singular_x poly_singular_y")
    source = cls([[x, y], [x, y]])
    assert source.det() == 0
    assert source.charpoly().all_coeffs() == [1, -x-y, 0]
    assert source.subs(x, 0).det() == 0


@pytest.mark.parametrize("cls", CLASSES)
def test_typed_source_atoms_and_disappearing_parameters_reserve_generator_names(cls):
    first, second = Symbol("invariant_axis", positive=True), Symbol("invariant_axis", negative=True)
    unused = Symbol("_invariant_axis")
    source = cls([[first, unused], [0, second]])
    result = source.charpoly(Symbol("invariant_axis"))
    assert result.gen is Symbol("__invariant_axis")
    assert result.all_coeffs() == [1, -first-second, first*second]
    assert any(symbol is first for symbol in result.as_expr().free_symbols)
    assert any(symbol is second for symbol in result.as_expr().free_symbols)
    assert_equal(source.det(), first*second)


@pytest.mark.parametrize("cls", CLASSES)
def test_distinct_same_named_dummies_are_retained_as_coefficients(cls):
    first, second = Dummy("invariant_dummy"), Dummy("invariant_dummy")
    source = cls([[first, 1], [0, second]])
    result = source.charpoly("invariant_dummy")
    assert result.gen == Symbol("_invariant_dummy")
    assert result.all_coeffs() == [1, -first-second, first*second]
    assert result.as_expr().free_symbols == {first, second, result.gen}


@pytest.mark.parametrize("cls", CLASSES)
def test_gaussian_rational_polynomial_coefficients_are_exact(cls):
    x = Symbol("poly_gaussian_fraction_x")
    source = cls([[x/(1+I), 0], [0, Rational(2, 3)]])
    assert_equal(source.det(), (1-I)*x/3)
    coefficients = source.charpoly().all_coeffs()
    assert_equal(coefficients[1], -(1-I)*x/2-Rational(2, 3))
    assert_equal(coefficients[2], (1-I)*x/3)


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_held_off_diagonal_pole_cannot_disappear_in_an_invariant(cls, operation):
    x = Symbol("poly_undefined_x")
    zero = Add(I, -I, evaluate=False)
    hidden = Mul(0, Pow(zero, -1, evaluate=False), evaluate=False)
    source = cls([[x, hidden], [0, 0]])
    with pytest.raises(ValueError, match="division by zero"):
        getattr(source, operation)()


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
def test_singleton_determinant_preserves_a_defined_held_original(cls):
    x = Symbol("poly_held_x")
    held = Add(x, x, evaluate=False)
    assert cls([[held]]).det() is held


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_source_storage_mutation_at_the_first_charge_is_terminal(cls, operation, monkeypatch):
    from sympy.matrices import _polynomial_invariants

    source = cls([[Symbol("poly_mutation_x"), 1], [1, 0]])
    original = _polynomial_invariants._charge_nested_if_active
    seen = []

    def charge_then_mutate(*args):
        original(*args)
        if not seen:
            seen.append(True)
            source[0, 0] = 7

    monkeypatch.setattr(_polynomial_invariants, "_charge_nested_if_active", charge_then_mutate)
    with pytest.raises(RuntimeError, match="mutated"):
        getattr(source, operation)()
    assert seen == [True]


@native_only
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_source_assumptions_cannot_be_rebound_at_the_first_charge(operation, monkeypatch):
    from sympy.matrices import _polynomial_invariants

    scalar = Symbol("poly_declaration_x", positive=True)
    source = Matrix([[scalar]])
    original = _polynomial_invariants._charge_nested_if_active

    def charge_then_mutate(*args):
        original(*args)
        scalar._assumptions["positive"] = False

    monkeypatch.setattr(_polynomial_invariants, "_charge_nested_if_active", charge_then_mutate)
    try:
        with pytest.raises(RuntimeError, match="assumptions mutated"):
            getattr(source, operation)()
    finally:
        scalar._assumptions["positive"] = True


@native_only
def test_generator_hint_mutation_before_source_binding_is_terminal(monkeypatch):
    from sympy.matrices import _polynomial_invariants

    hint = Dummy("poly_hint")
    source = Matrix([[Symbol("poly_hint_source")]])
    original = _polynomial_invariants._charge_nested_if_active

    def charge_then_mutate(*args):
        original(*args)
        hint._dummy_name = "changed"

    monkeypatch.setattr(_polynomial_invariants, "_charge_nested_if_active", charge_then_mutate)
    try:
        with pytest.raises(RuntimeError, match="mutated"):
            source.charpoly(hint)
    finally:
        hint._dummy_name = "poly_hint"


@native_only
@pytest.mark.parametrize("operation,interface", [
    ("det", "polynomial_det"), ("charpoly", "polynomial_charpoly"),
    ("charpoly", "has_polynomial_rhs_syntax"), ("det", "validate_polynomial_rhs_source"),
])
def test_replaced_native_interfaces_are_refused_before_they_can_run(operation, interface, monkeypatch):
    source = SparseMatrix([[Symbol("poly_descriptor_x")]])
    native_type = type(Matrix([[1]])._native_storage)
    called = []

    def replaced(*args, **kwargs):
        called.append(True)
        raise AssertionError("replaced native interface executed")

    monkeypatch.setattr(native_type, interface, replaced)
    with pytest.raises(NotImplementedError, match="original.*native interfaces"):
        getattr(source, operation)()
    assert called == []


@native_only
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_publication_mutation_cannot_return_a_checked_invariant(operation, monkeypatch):
    from sympy.solvers import _polynomial_linear

    source = Matrix([[Symbol("poly_publish_x"), 1], [1, 0]])
    original = _polynomial_linear._lift
    changed = []

    def lift_then_mutate(*args):
        result = original(*args)
        if not changed:
            changed.append(True)
            source[0, 0] = 11
        return result

    monkeypatch.setattr(_polynomial_linear, "_lift", lift_then_mutate)
    with pytest.raises(RuntimeError, match="mutated"):
        getattr(source, operation)()
    assert changed == [True]


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_generation_checking_and_publication_consume_one_original_request(cls, operation):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session

    source = cls([[Symbol("poly_budget_x"), 1], [I, 0]])
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS) as measured:
        getattr(source, operation)()
    cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        getattr(source, operation)()
    assert exact.consumed_nested_steps == cost
    limited = SupervisedCallbackSession(max_nested_steps=2*cost-1)
    with supervised_callback_session(limited):
        getattr(source, operation)()
        with pytest.raises(ValueError, match="budget exhausted"):
            getattr(source, operation)()
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            getattr(source, operation)()


@native_only
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_cancelled_request_stops_before_copying_original_scalars(operation, monkeypatch):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    from sympy.matrices import _definiteness

    source = Matrix([[Symbol("poly_cancel_x")]])
    session = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS)
    session.cancel()

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled operation copied original scalars")

    monkeypatch.setattr(_definiteness, "_bind_gaussian", forbidden)
    with supervised_callback_session(session):
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            getattr(source, operation)()


@native_only
@pytest.mark.parametrize("operation", ["det", "charpoly"])
def test_cancellation_during_scalar_publication_is_terminal(operation, monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.solvers import _polynomial_linear

    source = Matrix([[Symbol("poly_cancel_publish_x")]])
    original = _polynomial_linear._lift
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS) as session:
        def lift_then_cancel(*args):
            result = original(*args)
            session.cancel()
            return result

        monkeypatch.setattr(_polynomial_linear, "_lift", lift_then_cancel)
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            getattr(source, operation)()


@native_only
@pytest.mark.parametrize("operation", ["det", "charpoly"])
@pytest.mark.parametrize("cancel", [False, True])
def test_last_publication_charge_cannot_hide_mutation_or_cancellation(operation, cancel, monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.matrices import _charpoly, _determinant

    module = _determinant if operation == "det" else _charpoly
    source = Matrix([[Symbol("poly_final_charge_x")]])
    original = module._charge_nested_if_active
    calls = []
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS) as session:
        def charge_then_change(*args):
            original(*args)
            calls.append(True)
            if len(calls) == 2:
                if cancel:
                    session.cancel()
                else:
                    source[0, 0] = 17

        monkeypatch.setattr(module, "_charge_nested_if_active", charge_then_change)
        with pytest.raises(RuntimeError, match="mutated|cancelled|tainted"):
            getattr(source, operation)()
    assert len(calls) == 2


@native_only
def test_full_dimension_polynomial_source_publishes_thirty_three_coefficients():
    x = Symbol("poly_dimension_x")
    source = SparseMatrix(32, 32, {(0, 31): x})
    assert source.charpoly().all_coeffs() == [1] + [0]*32


@native_only
def test_existing_large_triangular_polynomial_and_structured_rational_lanes_remain():
    x, y = symbols("poly_large_x poly_large_y")
    source = SparseMatrix(40, 40, {(0, 0): x, (1, 1): y,
                                  **{(i, i): 1 for i in range(2, 40)}})
    assert_equal(source.det(), x*y)
    rational = SparseMatrix.eye(40)
    assert rational.charpoly("t").degree() == 40
    assert Matrix([[Integer(3)]]).det() == 3
