"""Unconditional exact solves with polynomial coefficient matrices.

The expected inverses and solutions are explicit polynomial identities, with
strict polynomial-output checks. Native-only cases exercise source ownership,
bounded admission and cumulative request accounting.
"""

import pytest

from sympy import (
    Add, Dummy, I, ImmutableMatrix, ImmutableSparseMatrix, Integer, Matrix,
    Mul, Pow, Rational, SparseMatrix, Symbol, symbols,
)


CLASSES = (Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix)
METHODS = ("solve", "LUsolve")
CANDIDATE = hasattr(Matrix([[1]]), "_native_storage")
native_only = pytest.mark.skipif(not CANDIDATE, reason="native source and request contract")
AMPLE_STEPS = 20_000_000


def assert_exact(actual, expected):
    assert actual.shape == expected.shape
    assert all((left-right).expand() == 0 for left, right in zip(actual, expected))


@pytest.mark.parametrize("left", CLASSES)
@pytest.mark.parametrize("right", CLASSES)
@pytest.mark.parametrize("method", METHODS)
def test_parameter_dependent_jacobian_blocks_keep_values_and_result_classes(left, right, method):
    x, y, u, v = symbols("unit_x unit_y unit_u unit_v")
    a = left([[1+x*y, x], [y, 1]])
    b = right([[u, 2], [v, 3]])
    original_a, original_b = a.copy(), b.copy()
    result = getattr(a, method)(b)
    expected_class = right if method == "LUsolve" or left is SparseMatrix else left
    assert type(result) is expected_class
    assert_exact(result, Matrix([[u-x*v, 2-3*x], [-y*u+(1+x*y)*v, 3-2*y+3*x*y]]))
    assert_exact(a*result, b)
    assert a == original_a and b == original_b


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("method", METHODS)
def test_polynomial_coefficients_with_constant_rhs_select_the_new_lane(cls, method):
    x, y = symbols("unit_constant_rhs_x unit_constant_rhs_y")
    a, b = cls([[1+x*y, x], [y, 1]]), cls([[1], [0]])
    assert_exact(getattr(a, method)(b), Matrix([[1], [-y]]))


@pytest.mark.parametrize("method", METHODS)
def test_gaussian_unit_pivots_preserve_exact_complex_coefficients(method):
    x, y, u, v = symbols("unit_gaussian_x unit_gaussian_y unit_gaussian_u unit_gaussian_v")
    a, b = Matrix([[I+x*y, x], [y, 1]]), Matrix([[u], [v]])
    expected = Matrix([[-I*u+I*x*v], [I*y*u+(1-I*x*y)*v]])
    result = getattr(a, method)(b)
    assert_exact(result, expected)
    assert_exact(a*result, b)


@pytest.mark.parametrize("method", METHODS)
def test_three_cycle_unknown_order_is_restored_after_full_pivoting(method):
    x, u, v, w = symbols("unit_cycle_x unit_cycle_u unit_cycle_v unit_cycle_w")
    a = Matrix([[x, 0, 1], [1, 0, 0], [0, 1, 0]])
    b = Matrix([[u, 2], [v, 3], [w, 5]])
    result = getattr(a, method)(b)
    assert_exact(result, Matrix([[v, 3], [w, 5], [u-x*v, 2-3*x]]))
    assert_exact(a*result, b)


@pytest.mark.parametrize("method", METHODS)
def test_tiny_exact_units_never_use_floating_rank_or_division(method):
    x, y = symbols("unit_tiny_x unit_tiny_y")
    unit = Rational(1, 10**200)
    a, b = Matrix([[unit+x*y, x], [y, 1]]), Matrix([[1], [0]])
    result = getattr(a, method)(b)
    assert_exact(result, Matrix([[1/unit], [-y/unit]]))


@pytest.mark.parametrize("method", METHODS)
def test_original_typed_parameters_from_both_sides_remain_distinct(method):
    x = Symbol("unit_same_name", positive=True)
    y = Symbol("unit_same_name", negative=True)
    first, second = Dummy("unit_same_name"), Dummy("unit_same_name")
    a, b = Matrix([[1+x*y, x], [y, 1]]), Matrix([[first], [second]])
    result = getattr(a, method)(b)
    assert_exact(result, Matrix([[first-x*second], [-y*first+(1+x*y)*second]]))
    owners = result.free_symbols
    assert len(owners) == 4
    assert all(any(owner is original for owner in owners) for original in (x, y, first, second))


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("method", METHODS)
def test_no_unit_pivot_does_not_assume_a_parameter_is_nonzero(cls, method):
    x = Symbol("unit_conditional_pivot")
    with pytest.raises(ValueError, match="zero|pivot|undetermined"):
        getattr(cls([[x, 1], [0, x]]), method)(cls([[1], [0]]))


@pytest.mark.parametrize("left", CLASSES)
@pytest.mark.parametrize("right", CLASSES)
@pytest.mark.parametrize("method", METHODS)
def test_constant_determinant_without_any_constant_pivot_is_solved(left, right, method):
    x = Symbol("unit_adjugate_generator")
    # det(A)=-1, even though no original entry is constant. Neither result
    # needs a parameter-dependent denominator or an assumption about x.
    a, b = left([[x+1, x], [x, x-1]]), right([[1, 2], [0, 3]])
    result = getattr(a, method)(b)
    expected_class = right if method == "LUsolve" or left is SparseMatrix else left
    assert type(result) is expected_class
    assert_exact(result, Matrix([[1-x, 2+x], [x, -x-3]]))
    assert_exact(a*result, b)


@native_only
@pytest.mark.parametrize("method", METHODS)
def test_singular_polynomial_system_does_not_publish_an_arbitrary_solution(method):
    x = Symbol("unit_singular_system")
    with pytest.raises(ValueError, match="singular"):
        getattr(Matrix([[1, x], [0, 0]]), method)(Matrix([[1], [0]]))


@native_only
def test_original_undefined_coefficient_children_survive_polynomial_cancellation():
    x, y = symbols("unit_held_x unit_held_y")
    undefined = Mul(Integer(0), Pow(x, -1, evaluate=False), evaluate=False)
    coefficient = Add(1+x*y, undefined, evaluate=False)
    a = Matrix([[coefficient, x], [y, 1]])
    with pytest.raises(ValueError):
        a.solve(Matrix([[1], [0]]))


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("side", ("coefficient", "rhs"))
@pytest.mark.parametrize("native_storage", (False, True))
def test_first_charge_cannot_rebase_original_parameter_assumptions(
        cls, side, native_storage, monkeypatch):
    from sympy.matrices import _pseudoinverse

    x, y, u = symbols("unit_capture_x unit_capture_y unit_capture_u")
    a, b = cls([[1+x*y, x], [y, 1]]), cls([[u], [1]])
    if native_storage:
        object.__setattr__(a, "_surface", None)
        object.__setattr__(b, "_surface", None)
    original = _pseudoinverse._charge_nested_if_active
    calls = [0]

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 1:
            owner = x if side == "coefficient" else u
            monkeypatch.setitem(owner._assumptions, "positive", True)
        return result

    monkeypatch.setattr(_pseudoinverse, "_charge_nested_if_active", mutate)
    with pytest.raises(RuntimeError, match="mutated"):
        a.solve(b)
    assert calls == [1]


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
def test_processing_left_source_cannot_replace_the_original_rhs(cls, monkeypatch):
    from sympy.matrices import _pseudoinverse

    x, y, u = symbols("unit_pair_x unit_pair_y unit_pair_u")
    a, b = cls([[1+x*y, x], [y, 1]]), cls([[u], [1]])
    original = _pseudoinverse._capture

    def capture_then_replace(matrix, *args, **kwargs):
        result = original(matrix, *args, **kwargs)
        if matrix is a:
            b[0, 0] = u+1
        return result

    monkeypatch.setattr(_pseudoinverse, "_capture", capture_then_replace)
    with pytest.raises(RuntimeError, match="mutated"):
        a.solve(b)


@native_only
@pytest.mark.parametrize("cancelled", (False, True))
def test_stopped_requests_do_not_enter_polynomial_source_binding(cancelled, monkeypatch):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    from sympy.matrices import _definiteness

    x, y = symbols("unit_terminal_x unit_terminal_y")
    a, b = Matrix([[1+x*y, x], [y, 1]]), Matrix([[1], [0]])
    session = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS if cancelled else 0)
    if cancelled:
        session.cancel()

    def forbidden(*args, **kwargs):
        raise AssertionError("stopped request reached original polynomial binding")

    monkeypatch.setattr(_definiteness, "_bind_gaussian", forbidden)
    with supervised_callback_session(session):
        with pytest.raises(RuntimeError if cancelled else ValueError, match="cancelled|budget exhausted"):
            a.solve(b)


@native_only
def test_repeated_polynomial_coefficient_solves_share_the_original_request_budget():
    from sympy.core import SupervisedCallbackSession, supervised_callback_session

    x, y = symbols("unit_budget_x unit_budget_y")
    a, b = Matrix([[1+x*y, x], [y, 1]]), Matrix([[1], [0]])
    measured = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS)
    with supervised_callback_session(measured):
        result = a.solve(b)
    assert_exact(result, Matrix([[1], [-y]]))
    cost = measured.consumed_nested_steps
    assert cost > 0
    limited = SupervisedCallbackSession(max_nested_steps=cost)
    with supervised_callback_session(limited):
        a.solve(b)
        with pytest.raises(ValueError, match="budget exhausted"):
            a.solve(b)
        assert limited.consumed_nested_steps <= limited.max_nested_steps


@pytest.mark.parametrize("cls", CLASSES)
def test_polynomial_unit_inverse_with_no_constant_entry(cls):
    x, y = symbols("inverse_unit_x inverse_unit_y")
    p = x+y**2
    source = cls([[1+p, -p], [p, 1-p]])
    result = source.inv()
    assert type(result) is cls
    assert_exact(result, Matrix([[1-p, p], [-p, 1+p]]))
    assert_exact(source*result, Matrix.eye(2))
    assert_exact(result*source, Matrix.eye(2))


@native_only
@pytest.mark.parametrize("cls", CLASSES)
def test_supervised_polynomial_inverse_preserves_exact_gaussian_values_and_owners(cls):
    from sympy.core import supervised_callback_session

    x = Symbol("inverse_typed_x", positive=True)
    y = Symbol("inverse_typed_x", negative=True)
    first, second = Dummy("inverse_typed_x"), Dummy("inverse_typed_x")
    p, c = x+y+first*second, 1+I
    source = cls([[c+p, -p], [p, c-p]])
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS):
        result = source.inv()
    assert type(result) is cls
    assert_exact(result, Matrix([[1/c-p/c**2, p/c**2], [-p/c**2, 1/c+p/c**2]]))
    owners = result.free_symbols
    assert len(owners) == 4
    assert all(any(owner is original for owner in owners)
               for original in (x, y, first, second))
    # Published native-only values remain valid inputs with the same owners.
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS):
        recovered = result.inv()
    assert_exact(recovered, source)


@native_only
@pytest.mark.parametrize("cls", CLASSES)
def test_supervised_inverse_refuses_parameter_dependent_denominators(cls):
    from sympy.core import supervised_callback_session

    x = Symbol("inverse_conditional_x")
    source = cls([[x]])
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS):
        with pytest.raises(ValueError, match="zero|pivot|undetermined"):
            source.inv()
    assert_exact(source.inv(), Matrix([[1/x]]))


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
@pytest.mark.parametrize("native_storage", [False, True])
def test_first_inverse_charge_cannot_rebase_original_symbol_assumptions(
        cls, native_storage, monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.matrices import _pseudoinverse

    x = Symbol("inverse_initial_owner")
    source = cls([[1+x, -x], [x, 1-x]])
    if native_storage:
        object.__setattr__(source, "_surface", None)
    charge = _pseudoinverse._charge_nested_if_active
    calls = []

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        calls.append(True)
        if len(calls) == 1:
            monkeypatch.setitem(x._assumptions, "positive", True)
        return result

    monkeypatch.setattr(_pseudoinverse, "_charge_nested_if_active", mutate)
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS):
        with pytest.raises(RuntimeError, match="mutated"):
            source.inv()
    assert calls == [True]


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
def test_polynomial_inverse_generation_and_checking_share_one_request(cls):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session

    x = Symbol("inverse_polynomial_budget_x")
    source = cls([[1+x, -x], [x, 1-x]])
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS) as measured:
        source.inv()
    cost = measured.consumed_nested_steps
    assert cost > 0
    limited = SupervisedCallbackSession(max_nested_steps=2*cost-1)
    with supervised_callback_session(limited):
        source.inv()
        with pytest.raises(ValueError, match="budget exhausted"):
            source.inv()
    assert cost <= limited.consumed_nested_steps <= limited.max_nested_steps + 1


@native_only
@pytest.mark.parametrize("cls", [Matrix, SparseMatrix])
@pytest.mark.parametrize("cancelled", [False, True])
def test_terminal_polynomial_inverse_request_stops_before_binding(cls, cancelled, monkeypatch):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    from sympy.matrices import _definiteness

    x = Symbol("inverse_terminal_x")
    source = cls([[1+x, -x], [x, 1-x]])
    session = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS if cancelled else 0)
    if cancelled:
        session.cancel()

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal inverse request entered source binding")

    monkeypatch.setattr(_definiteness, "_bind_gaussian", forbidden)
    with supervised_callback_session(session):
        with pytest.raises(RuntimeError if cancelled else ValueError, match="cancelled|budget exhausted"):
            source.inv()


@native_only
def test_polynomial_inverse_cannot_publish_after_request_cancellation(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.matrices import _pseudoinverse

    x = Symbol("inverse_publication_x")
    source = Matrix([[1+x, -x], [x, 1-x]])
    publish = _pseudoinverse._publish
    with supervised_callback_session(max_nested_steps=AMPLE_STEPS) as session:
        def cancel_before_publish(*args):
            session.cancel()
            return publish(*args)

        monkeypatch.setattr(_pseudoinverse, "_publish", cancel_before_publish)
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            source.inv()
