"""Complete matrix-pair linsolve families with original typed coordinates.

Ordinary mathematical fixtures run unchanged against the pinned SymPy oracle.
The ``native_only`` tests exercise the stricter source, refusal, and cumulative
request contracts of the checked FrankenSymPy lane.
"""

from unittest.mock import patch

import pytest

from sympy import (
    Add, Dummy, I, ImmutableMatrix, ImmutableSparseMatrix, Integer,
    Matrix, Mul, Pow, Rational, S, SparseMatrix, Symbol, linsolve, symbols, zeros,
)


MATRIX_CLASSES = (Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix)
CANDIDATE = hasattr(Matrix([[1]]), "_native_storage")
native_only = pytest.mark.skipif(not CANDIDATE, reason="native source and request contract")
AMPLE_STEPS = 20_000_000


def solution(system, *variables):
    rows = tuple(linsolve(system, *variables))
    assert len(rows) == 1
    return tuple(rows[0])


def assert_values(actual, expected):
    assert len(actual) == len(expected)
    assert all((left-right).expand() == 0 for left, right in zip(actual, expected))


def assert_family(a, b, values, variables, expected, free):
    assert_values(values, expected)
    rhs = b.T if b.rows == 1 and b.cols == a.rows else b
    residual = a*Matrix(values)-rhs
    assert all(value.expand() == 0 for value in residual)
    assert all(values[column] is variables[column] for column in free)


@pytest.mark.parametrize("left_class", MATRIX_CLASSES)
@pytest.mark.parametrize("right_class", MATRIX_CLASSES)
@pytest.mark.parametrize("form", ("positional", "list", "tuple"))
def test_rank_deficient_polynomial_pair_preserves_every_free_coordinate(
    left_class, right_class, form,
):
    x, y, z = symbols("poly_linsolve_x poly_linsolve_y poly_linsolve_z")
    t, u = symbols("poly_linsolve_t poly_linsolve_u")
    p = (t+u)**3 + I*t*u/3
    a = left_class([[I, 1, 2], [2*I, 2, 4], [0, 0, 0]])
    b = right_class([p, 2*p, 0])
    before_a, before_b = a.copy(), b.copy()
    variables = (x, y, z)
    args = variables if form == "positional" else (list(variables) if form == "list" else variables,)
    values = solution((a, b), *args)
    assert_family(a, b, values, variables, (-I*p+I*y+2*I*z, y, z), (1, 2))
    assert a == before_a and b == before_b
    for assignment in ({y: 0, z: 1, t: 2, u: -3},
                       {y: I, z: Rational(2, 7), t: -1, u: 3}):
        residual = a*Matrix(values).subs(assignment)-b.subs(assignment)
        assert all(value.expand() == 0 for value in residual)


def test_tall_system_keeps_skipped_free_axes_in_the_supplied_order():
    variables = symbols("poly_linsolve_tall0:4")
    t = Symbol("poly_linsolve_tall_parameter")
    p, q = (t+1)**3, t*t-I*t+Rational(2, 5)
    a = ImmutableSparseMatrix([[0, I, 1, 0], [0, 2*I, 2, 0], [0, 0, 0, 1],
                               [0, I, 1, 2], [0, 0, 0, 0]])
    b = Matrix([p, 2*p, q, p+2*q, 0])
    values = solution((a, b), variables)
    assert_family(a, b, values, variables,
                  (variables[0], -I*p+I*variables[2], variables[2], q), (0, 2))


@pytest.mark.parametrize("left_class", MATRIX_CLASSES)
def test_unique_rectangular_polynomial_solution_is_exact(left_class):
    x, y, t = symbols("poly_linsolve_unique_x poly_linsolve_unique_y poly_linsolve_unique_t")
    p, q = t*t+I*t+Rational(1, 3), (t-1)**3-I
    a = left_class([[I, 1], [0, I], [I, 1+I]])
    b = ImmutableSparseMatrix([I*p+q, I*q, I*p+(1+I)*q])
    values = solution((a, b), x, y)
    assert_family(a, b, values, (x, y), (p, q), ())


def test_constant_complex_rhs_uses_requested_free_atom_without_tau_names():
    x, y = symbols("poly_linsolve_constant_x poly_linsolve_constant_y")
    a, b = SparseMatrix([[I, 1], [2*I, 2]]), ImmutableMatrix([1+I, 2+2*I])
    values = solution((a, b), x, y)
    assert_family(a, b, values, (x, y), (1-I+I*y, y), (1,))
    assert set().union(*(value.free_symbols for value in values)) == {y}


def test_rational_coefficients_and_polynomial_rhs_keep_the_full_family():
    x, y, t = symbols("poly_linsolve_rational_x poly_linsolve_rational_y poly_linsolve_rational_t")
    p = (t-1)**4+Rational(2, 7)*t
    a, b = Matrix([[1, 2], [2, 4]]), SparseMatrix([p, 2*p])
    values = solution((a, b), x, y)
    assert_family(a, b, values, (x, y), (p-2*y, y), (1,))


def test_tiny_nonzero_complex_pivot_cannot_become_a_free_coordinate():
    x, y, t = symbols("poly_linsolve_tiny_x poly_linsolve_tiny_y poly_linsolve_tiny_t")
    epsilon = Rational(1, 10**90)
    a = Matrix([[I*epsilon, 1], [0, I]])
    b = Matrix([I*epsilon*t*t+t+1, I*(t+1)])
    values = solution((a, b), x, y)
    assert_family(a, b, values, (x, y), (t*t, t+1), ())


@pytest.mark.parametrize("right_class", MATRIX_CLASSES)
def test_polynomial_row_rhs_keeps_existing_linsolve_normalization(right_class):
    x, y, t = symbols("poly_linsolve_row_x poly_linsolve_row_y poly_linsolve_row_t")
    a = SparseMatrix([[I, 1], [2*I, 2], [0, 0]])
    b = right_class([[t*t, 2*t*t, 0]])
    before = b.copy()
    values = solution((a, b), x, y)
    assert_family(a, b, values, (x, y), (-I*t*t+I*y, y), (1,))
    assert b == before


@pytest.mark.parametrize("kind", ("assumptions", "dummy"))
def test_same_printed_names_keep_distinct_rhs_and_free_coordinate_owners(kind):
    if kind == "assumptions":
        pivot = Symbol("poly_linsolve_typed", positive=True)
        free = Symbol("poly_linsolve_typed", negative=True)
        parameter = Symbol("poly_linsolve_typed")
    else:
        pivot, free, parameter = (Dummy("poly_linsolve_dummy") for _ in range(3))
    a, b = Matrix([[I, 1]]), Matrix([[parameter**3+I]])
    values = solution((a, b), pivot, free)
    assert_family(a, b, values, (pivot, free), (1-I*parameter**3+I*free, free), (1,))
    atoms = set().union(*(value.free_symbols for value in values))
    assert atoms == {free, parameter}
    assert any(atom is free for atom in atoms)
    assert any(atom is parameter for atom in atoms)


def test_constant_contradiction_returns_empty_set():
    x, y, t = symbols("poly_linsolve_empty_x poly_linsolve_empty_y poly_linsolve_empty_t")
    a = Matrix([[I, 1], [2*I, 2]])
    assert linsolve((a, Matrix([t*t, 2*t*t+1])), x, y) == S.EmptySet


def test_later_constant_contradiction_dominates_a_conditional_zero_row():
    x, y, t = symbols("poly_linsolve_contradiction_x poly_linsolve_contradiction_y poly_linsolve_contradiction_t")
    a = Matrix([[I, 1], [0, 0], [0, 0]])
    assert linsolve((a, Matrix([t*t, t, 1])), x, y) == S.EmptySet


def test_zero_equations_and_automatic_rational_parameter_policy_stay_unchanged():
    x, y = symbols("poly_linsolve_empty_pair_x poly_linsolve_empty_pair_y")
    assert solution((zeros(0, 2), zeros(0, 1)), x, y) == (x, y)
    assert linsolve([], x, y) == S.EmptySet
    values = solution((Matrix([[0, 1, 0]]), Matrix([2])))
    assert values == (Symbol("tau0"), 2, Symbol("tau1"))


@native_only
def test_polynomial_linsolve_never_uses_symbol_printers():
    x, y = symbols("poly_linsolve_printer_x poly_linsolve_printer_y")
    parameter = Dummy("poly_linsolve_printer_parameter")
    a, b = Matrix([[I, 1]]), Matrix([parameter**3+I])
    with patch.object(Symbol, "__str__", side_effect=AssertionError("symbol printer used")):
        values = solution((a, b), x, y)
    assert_values(values, (1-I*parameter**3+I*y, y))
    assert values[1] is y


@native_only
@pytest.mark.parametrize("right_class", MATRIX_CLASSES)
def test_row_rhs_is_bound_before_adaptation_without_public_transpose(right_class, monkeypatch):
    x, y, t = symbols("poly_linsolve_native_row_x poly_linsolve_native_row_y poly_linsolve_native_row_t")
    a, b = SparseMatrix([[I, 1], [2*I, 2]]), right_class([[t*t, 2*t*t]])
    monkeypatch.setattr(right_class, "T", property(lambda self: pytest.fail("public RHS transpose used")))
    values = solution((a, b), x, y)
    assert_values(values, (-I*t*t+I*y, y))
    assert values[1] is y


@native_only
@pytest.mark.parametrize("obstruction", ("linear", "factored", "no_real_root"))
def test_nonconstant_obstruction_is_terminal_unsupported_not_empty(obstruction, monkeypatch):
    import sympy.solvers.solvers as module

    x, y, t = symbols("poly_linsolve_condition_x poly_linsolve_condition_y poly_linsolve_condition_t")
    value = t if obstruction == "linear" else t*(t-1) if obstruction == "factored" else t*t+1
    a, b = Matrix([[I, 1], [0, 0]]), Matrix([t*t, value])
    monkeypatch.setattr(module, "_solve_augmented_matrix_to_set",
                        lambda *args, **kwargs: pytest.fail("generic retry after checked admission"))
    with pytest.raises(NotImplementedError):
        linsolve((a, b), x, y)


@native_only
@pytest.mark.parametrize("form", ("present", "cancelled"))
def test_original_rhs_coordinate_overlap_is_refused_even_when_cancelled(form):
    x, y = symbols("poly_linsolve_overlap_x poly_linsolve_overlap_y")
    value = x*x if form == "present" else Add(x, -x, evaluate=False)
    with pytest.raises(NotImplementedError):
        linsolve((Matrix([[I, 1]]), Matrix([value])), x, y)


@native_only
def test_reconstructed_dummy_keeps_the_requested_free_owner_and_original_registry():
    from sympy.core import _surface_symbols
    from sympy.solvers._sparse_linear import _binding_key

    first = Dummy("poly_linsolve_reconstructed")
    copied = Dummy("poly_linsolve_reconstructed", dummy_index=first.dummy_index)
    pivot = Dummy("poly_linsolve_reconstructed_pivot")
    parameter = Symbol("poly_linsolve_reconstructed_parameter")
    key = _binding_key(first._value)
    assert _surface_symbols[key] is first
    values = solution((Matrix([[I, 1]]), Matrix([parameter**2])), pivot, copied)
    assert_values(values, (-I*parameter**2+I*copied, copied))
    assert values[1] is copied
    assert _surface_symbols[key] is first


@native_only
@pytest.mark.parametrize("system_kind", ("unique", "inconsistent"))
@pytest.mark.parametrize("invalid", ("short", "long", "duplicate", "constant", "expression"))
def test_every_coordinate_is_admitted_before_unique_or_inconsistent_return(system_kind, invalid):
    from sympy.polys.polyerrors import GeneratorsError

    x, y, t = symbols("poly_linsolve_invalid_x poly_linsolve_invalid_y poly_linsolve_invalid_t")
    if system_kind == "unique":
        a, b = Matrix([[I, 0], [0, 1]]), Matrix([t*t, t+1])
    else:
        a, b = Matrix([[I, 1], [0, 0]]), Matrix([t*t, 1])
    variables = {"short": (x,), "long": (x, y, t), "duplicate": (x, x),
                 "constant": (x, 1), "expression": (x, y+1)}[invalid]
    expected = GeneratorsError if invalid == "duplicate" else (
        TypeError if invalid in ("constant", "expression") else ValueError)
    with pytest.raises(expected):
        linsolve((a, b), *variables)


@native_only
def test_held_polynomial_sources_keep_original_storage_and_children():
    x, y, t = symbols("poly_linsolve_held_x poly_linsolve_held_y poly_linsolve_held_t")
    coefficient = Pow(Add(1, I, evaluate=False), -1, evaluate=False)
    value = Mul(Rational(1, 3), Pow(Add(t, 1, evaluate=False), 3, evaluate=False), evaluate=False)
    a, b = Matrix([[coefficient, 1]]), ImmutableSparseMatrix([value])
    retained = a._surface, b._surface, coefficient.args, value.args
    values = solution((a, b), x, y)
    assert_values(values, ((1+I)*((t+1)**3/3-y), y))
    assert values[1] is y
    assert a._surface is retained[0] and b._surface is retained[1]
    assert coefficient.args is retained[2] and value.args is retained[3]


@native_only
@pytest.mark.parametrize("form", ("zero_product", "zero_power"))
def test_hidden_undefined_rhs_is_checked_before_polynomial_cancellation(form):
    x, y, t = symbols("poly_linsolve_pole_x poly_linsolve_pole_y poly_linsolve_pole_t")
    pole = Pow(Add(I, -I, evaluate=False), -1, evaluate=False)
    hidden = Mul(0, pole, evaluate=False) if form == "zero_product" else Pow(pole, 0, evaluate=False)
    value = Add(t*t, hidden, evaluate=False)
    b = Matrix([value])
    retained = b._surface
    with pytest.raises(ValueError, match="division by zero"):
        linsolve((Matrix([[I, 1]]), b), x, y)
    assert b._surface is retained and b[0, 0] is value


@native_only
def test_stale_rhs_scalar_cannot_be_rebound_to_its_new_native_value(monkeypatch):
    x, y, t = symbols("poly_linsolve_stale_x poly_linsolve_stale_y poly_linsolve_stale_t")
    scalar = Rational(31, 19)
    value = Mul(scalar, Pow(t, 2, evaluate=False), evaluate=False)
    a, b = Matrix([[I, 1]]), Matrix([value])
    monkeypatch.setattr(scalar, "_value", Integer(7)._value)
    with pytest.raises(RuntimeError, match="retained|differ|mutated"):
        linsolve((a, b), x, y)


def _mutate_original(kind, a, b, free, parameter, monkeypatch):
    if kind == "coefficients":
        a[0, 0] = 2*I
    elif kind == "rhs":
        b[0, 0] = parameter*parameter+1
    elif kind == "coordinate":
        from sympy.core import _SYMBOL_CACHE, _surface_symbols
        from sympy.solvers._sparse_linear import _binding_key

        # Rebind all fields and new cache owners consistently. Re-admitting
        # this atom after a callback would succeed, so the operation must
        # compare the coordinate with its original ingress snapshot.
        replacement = Symbol("poly_linsolve_rebound_coordinate", positive=True)
        facts = tuple(sorted(replacement._assumptions.items()))
        key = _binding_key(replacement._value)
        monkeypatch.setattr(free, "_value", replacement._value)
        monkeypatch.setattr(free, "_assumptions", replacement._assumptions)
        monkeypatch.setitem(_SYMBOL_CACHE, (key[0], facts), free)
        monkeypatch.setitem(_surface_symbols, key, free)
    else:
        monkeypatch.setitem(parameter._assumptions, "negative", True)


@native_only
@pytest.mark.parametrize("matrix_class", (Matrix, SparseMatrix))
@pytest.mark.parametrize("kind", ("coefficients", "rhs", "coordinate", "rhs_symbol"))
def test_binding_rechecks_original_matrices_and_typed_atoms(matrix_class, kind, monkeypatch):
    from sympy.matrices import _definiteness

    x, y, t = symbols("poly_linsolve_bind_x poly_linsolve_bind_y poly_linsolve_bind_t")
    a, b = matrix_class([[I, 1]]), matrix_class([t*t])
    original = _definiteness._bind_gaussian
    calls = [0]

    def mutate_after_binding(*args, **kwargs):
        result = original(*args, **kwargs)
        if calls[0] == 0:
            _mutate_original(kind, a, b, y, t, monkeypatch)
        calls[0] += 1
        return result

    monkeypatch.setattr(_definiteness, "_bind_gaussian", mutate_after_binding)
    with pytest.raises(RuntimeError):
        linsolve((a, b), x, y)
    assert calls[0] > 0


@native_only
@pytest.mark.parametrize("matrix_class", (Matrix, SparseMatrix))
@pytest.mark.parametrize("kind", ("coefficients", "rhs", "coordinate", "rhs_symbol"))
def test_first_request_charge_cannot_rebase_original_inputs(matrix_class, kind, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse
    from sympy.solvers import _polynomial_linear

    x, y, t = symbols("poly_linsolve_ingress_x poly_linsolve_ingress_y poly_linsolve_ingress_t")
    a, b = matrix_class([[I, 1]]), matrix_class([t*t])
    calls = [0]

    def mutate_on_first_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == 1:
            _mutate_original(kind, a, b, y, t, monkeypatch)
        return result

    for module in (_pseudoinverse, _polynomial_linear):
        monkeypatch.setattr(module, "_charge_nested_if_active", mutate_on_first_charge)
    with pytest.raises(RuntimeError):
        linsolve((a, b), x, y)
    assert calls[0] > 0


@native_only
@pytest.mark.parametrize("kind", ("coefficients", "rhs", "coordinate", "rhs_symbol"))
def test_last_publication_charge_rechecks_all_original_owners(kind, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse
    from sympy.solvers import _polynomial_linear

    x, y, t = symbols("poly_linsolve_final_x poly_linsolve_final_y poly_linsolve_final_t")
    a, b = Matrix([[I, 1]]), Matrix([t*t])
    calls = [0]

    def count(*args, **kwargs):
        calls[0] += 1
        return _charge_nested_if_active(*args, **kwargs)

    for module in (_pseudoinverse, _polynomial_linear):
        monkeypatch.setattr(module, "_charge_nested_if_active", count)
    solution((a, b), x, y)
    last_charge = calls[0]
    assert last_charge > 0
    calls[0] = 0

    def mutate_at_last_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == last_charge:
            _mutate_original(kind, a, b, y, t, monkeypatch)
        return result

    for module in (_pseudoinverse, _polynomial_linear):
        monkeypatch.setattr(module, "_charge_nested_if_active", mutate_at_last_charge)
    with pytest.raises(RuntimeError):
        linsolve((a, b), x, y)
    assert calls[0] == last_charge


@native_only
@pytest.mark.parametrize("kind", ("coordinate", "rhs_symbol"))
def test_set_publication_cannot_replace_an_original_symbol_owner(kind, monkeypatch):
    from sympy.solvers import _sparse_linear

    x, y, t = symbols("poly_linsolve_set_x poly_linsolve_set_y poly_linsolve_set_t")
    a, b = Matrix([[I, 1]]), Matrix([t*t])
    original = _sparse_linear._solution_set

    def mutate_after_set(*args, **kwargs):
        result = original(*args, **kwargs)
        _mutate_original(kind, a, b, y, t, monkeypatch)
        return result

    monkeypatch.setattr(_sparse_linear, "_solution_set", mutate_after_set)
    with pytest.raises(RuntimeError):
        linsolve((a, b), x, y)


@native_only
@pytest.mark.parametrize("cancelled", (False, True))
def test_terminal_request_stops_before_any_native_source_binding(cancelled, monkeypatch):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    from sympy.matrices import _definiteness

    x, y, t = symbols("poly_linsolve_terminal_x poly_linsolve_terminal_y poly_linsolve_terminal_t")
    a, b = Matrix([[I, 1]]), Matrix([t*t])
    session = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS if cancelled else 0)
    if cancelled:
        session.cancel()
    monkeypatch.setattr(_definiteness, "_bind_gaussian",
                        lambda *args, **kwargs: pytest.fail("terminal request bound matrix cells"))
    with supervised_callback_session(session):
        with pytest.raises(RuntimeError if cancelled else ValueError,
                           match="cancelled|tainted|budget exhausted"):
            linsolve((a, b), x, y)


@native_only
def test_repeated_linsolve_calls_share_one_cumulative_request():
    from sympy.core import SupervisedCallbackSession, supervised_callback_session

    x, y, t = symbols("poly_linsolve_budget_x poly_linsolve_budget_y poly_linsolve_budget_t")
    a, b = Matrix([[I, 1]]), Matrix([t*t+1])
    measured = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS)
    with supervised_callback_session(measured):
        solution((a, b), x, y)
    cost = measured.consumed_nested_steps
    assert cost > 0
    limited = SupervisedCallbackSession(max_nested_steps=2*cost-1)
    with supervised_callback_session(limited):
        solution((a, b), x, y)
        with pytest.raises(ValueError, match="budget exhausted"):
            linsolve((a, b), x, y)
        spent = limited.consumed_nested_steps
        assert cost <= spent <= limited.max_nested_steps
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            linsolve((a, b), x, y)
        assert limited.consumed_nested_steps == spent


@native_only
def test_large_rational_sparse_pair_keeps_the_existing_nondense_route(monkeypatch):
    x, y = symbols("poly_linsolve_large_x poly_linsolve_large_y")
    a = SparseMatrix(1000, 2, {(0, 0): 1, (1, 1): 1, (999, 0): 1, (999, 1): 1})
    b = SparseMatrix(1000, 1, {(0, 0): 2, (1, 0): 3, (999, 0): 5})

    def forbidden(*args, **kwargs):
        raise AssertionError("large rational linsolve used dense conversion")

    monkeypatch.setattr(SparseMatrix, "to_dense", forbidden)
    monkeypatch.setattr(Matrix, "__init__", forbidden)
    monkeypatch.setattr(SparseMatrix, "row_join", forbidden)
    assert solution((a, b), x, y) == (2, 3)


@native_only
@pytest.mark.parametrize("container", ("list", "tuple"))
def test_empty_explicit_coordinates_preserve_automatic_normalization(container, monkeypatch):
    from sympy.solvers import _polynomial_linear, _sparse_linear

    # Constant Q(i) data already use the existing automatic-parameter path.
    # No automatic polynomial-RHS capability is assumed by this regression.
    a, b = Matrix([[I, 1]]), Matrix([1+I])
    tau = Symbol("tau0")
    expected = (1-I+I*tau, tau)
    assert_values(solution((a, b)), expected)
    original = _polynomial_linear.checked_linsolve
    admissions = []

    def record_admission(system, supplied):
        result = original(system, supplied)
        admissions.append(result)
        return result

    monkeypatch.setattr(_polynomial_linear, "checked_linsolve", record_admission)
    empty = [] if container == "list" else ()
    values = solution((a, b), empty)
    assert len(admissions) == 1 and admissions[0] is _sparse_linear.UNSUPPORTED
    assert_values(values, expected)
    assert values[1] is tau


@native_only
@pytest.mark.parametrize("side", ("coefficients", "rhs"))
@pytest.mark.parametrize("replacement_kind", ("builtin", "subclass"))
def test_final_charge_rejects_original_matrix_instance_class_changes(
    side, replacement_kind, monkeypatch,
):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse
    from sympy.solvers import _polynomial_linear

    class CompatibleMatrix(Matrix):
        __slots__ = ()

    replacement = ImmutableMatrix if replacement_kind == "builtin" else CompatibleMatrix
    probe = Matrix([[1]])
    try:
        object.__setattr__(probe, "__class__", replacement)
    except TypeError:
        pytest.skip("this runtime rejects the compatible matrix class reassignment")

    x, y, t = symbols("poly_linsolve_class_x poly_linsolve_class_y poly_linsolve_class_t")
    a, b = Matrix([[I, 1]]), Matrix([t*t])
    target = a if side == "coefficients" else b
    calls = [0]

    def count(*args, **kwargs):
        calls[0] += 1
        return _charge_nested_if_active(*args, **kwargs)

    for module in (_pseudoinverse, _polynomial_linear):
        monkeypatch.setattr(module, "_charge_nested_if_active", count)
    solution((a, b), x, y)
    last_charge = calls[0]
    assert last_charge > 0
    calls[0] = 0

    def change_class_at_last_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == last_charge:
            object.__setattr__(target, "__class__", replacement)
        return result

    for module in (_pseudoinverse, _polynomial_linear):
        monkeypatch.setattr(module, "_charge_nested_if_active", change_class_at_last_charge)
    with pytest.raises(RuntimeError, match="matrix classes mutated"):
        linsolve((a, b), x, y)
    assert calls[0] == last_charge
    assert type(target) is replacement


@native_only
@pytest.mark.parametrize("matrix_class", (Matrix, SparseMatrix))
@pytest.mark.parametrize("reject_binding", (False, True))
def test_typed_binding_rechecks_rhs_ingress_before_another_effect(
    matrix_class, reject_binding, monkeypatch,
):
    from sympy.assumptions import _query
    from sympy.matrices import _definiteness

    x, y, t = symbols("poly_linsolve_typed_x poly_linsolve_typed_y poly_linsolve_typed_t")
    a, b = matrix_class([[I, 1]]), matrix_class([t*t])
    original = _query.typed_symbol
    calls = [0]

    def mutate_during_typed_binding(value):
        calls[0] += 1
        result = original(value)
        monkeypatch.setitem(t._assumptions, "negative", True)
        if reject_binding:
            raise ValueError("borrowed typed binding rejected changed input")
        return result

    monkeypatch.setattr(_query, "typed_symbol", mutate_during_typed_binding)
    monkeypatch.setattr(
        _definiteness, "_bind_gaussian",
        lambda *args, **kwargs: pytest.fail("changed original RHS reached native source binding"),
    )
    with pytest.raises(RuntimeError, match="mutated"):
        linsolve((a, b), x, y)
    assert calls[0] == 1


@native_only
@pytest.mark.parametrize("matrix_class", (Matrix, SparseMatrix))
def test_preexisting_invalid_rhs_declarations_keep_their_input_error(matrix_class, monkeypatch):
    x, y, t = symbols("poly_linsolve_invalid_x poly_linsolve_invalid_y poly_linsolve_invalid_t")
    a, b = matrix_class([[I, 1]]), matrix_class([t*t])
    monkeypatch.setitem(t._assumptions, "negative", True)

    with pytest.raises(ValueError):
        linsolve((a, b), x, y)

