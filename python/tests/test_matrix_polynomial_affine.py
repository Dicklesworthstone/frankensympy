"""Complete affine families for constant Q(i) matrices and polynomial RHS.

Ordinary fixtures assert exact original equations and every free coordinate.
Native-only fixtures exercise the distinction between conditional consistency
and proved inconsistency, retained source identities and terminal requests.
"""

import pytest

from sympy import (
    Add, Dummy, Float, I, ImmutableMatrix, ImmutableSparseMatrix, Integer,
    Matrix, Mul, Pow, Rational, SparseMatrix, Symbol, sin, symbols, zeros,
)


CLASSES = (Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix)
CANDIDATE = hasattr(Matrix([[1]]), "_native_storage")
native_only = pytest.mark.skipif(not CANDIDATE, reason="native source and request contract")
AMPLE_STEPS = 20_000_000


def assert_exact(actual, expected):
    assert actual.shape == expected.shape
    assert all((left-right).expand() == 0 for left, right in zip(actual, expected))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("rhs_cls", CLASSES)
def test_complex_rank_deficient_polynomial_families_keep_every_rhs_and_free_axis(cls, rhs_cls):
    x, y = symbols("poly_affine_multiple_x poly_affine_multiple_y")
    p, q = (x+y)**3 + I*x*y, x*x - Rational(2, 3)*I*y
    source = cls([[I, 1, 0], [2*I, 2, 0]])
    rhs = rhs_cls([[p, q], [2*p, 2*q]])
    before_source, before_rhs = source.copy(), rhs.copy()
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert type(solution) is type(parameters) is cls
    assert solution.shape == (3, 2) and parameters.shape == (2, 2)
    assert free == [1, 2]
    a, b, c, d = list(parameters)
    assert len({a, b, c, d}) == 4
    assert parameters.free_symbols.isdisjoint(rhs.free_symbols)
    assert_exact(solution, Matrix([[-I*p+I*a, -I*q+I*b], [a, b], [c, d]]))
    assert_exact(source*solution, rhs)
    for row, column in enumerate(free):
        for right_column in range(2):
            assert solution[column, right_column] == parameters[row, right_column]
    for values in ((0, 1, -2, 3), (I, -I, Rational(1, 3), 2+I)):
        assert_exact(source*solution.subs(dict(zip((a, b, c, d), values))), rhs)
    assert source == before_source and rhs == before_rhs
    assert len(source.gauss_jordan_solve(rhs)) == 2


@pytest.mark.parametrize("cls", CLASSES)
def test_tall_polynomial_family_preserves_nonleading_free_columns(cls):
    x, y = symbols("poly_affine_tall_x poly_affine_tall_y")
    p, q = x*x+y**3, I*x*y-Rational(1, 5)
    source = cls([[0, I, 1, 0], [0, 2*I, 2, 0],
                  [0, 0, 0, 1], [0, I, 1, 2], [0, 0, 0, 0]])
    rhs = Matrix([p, 2*p, q, p+2*q, 0])
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert free == [0, 2] and parameters.shape == (2, 1)
    first, second = list(parameters)
    assert_exact(solution, Matrix([first, -I*p+I*second, second, q]))
    assert_exact(source*solution, rhs)
    assert_exact(source*solution.subs({first: x+y, second: y*y}), rhs)


@pytest.mark.parametrize("cls", CLASSES)
def test_rational_coefficients_select_polynomial_families_without_complex_entries(cls):
    x = Symbol("poly_affine_rational")
    source = cls([[1, 2], [2, 4]])
    rhs = cls([x*x, 2*x*x])
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert free == [1] and parameters.shape == (1, 1)
    tau = parameters[0, 0]
    assert_exact(solution, Matrix([x*x-2*tau, tau]))
    assert_exact(source*solution, rhs)


def test_unique_tall_polynomial_system_has_no_spurious_parameters():
    x, y = symbols("poly_affine_unique_x poly_affine_unique_y")
    source = Matrix([[I, 1], [0, I], [I, 1+I]])
    expected = Matrix([[x*x+I*y, x*y], [y**3, x-I]])
    rhs = source*expected
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert parameters.shape == (0, 2) and free == []
    assert_exact(solution, expected)
    assert_exact(source*solution, rhs)


def test_tiny_complex_pivot_keeps_exact_polynomial_and_parameter_coefficients():
    x = Symbol("poly_affine_tiny")
    tiny = Rational(1, 10**400)
    source, rhs = Matrix([[I*tiny, 1]]), Matrix([x*x])
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert free == [1] and parameters.shape == (1, 1)
    tau = parameters[0, 0]
    assert_exact(solution, Matrix([-I*(x*x-tau)/tiny, tau]))
    assert_exact(source*solution, rhs)


@pytest.mark.parametrize("cls", CLASSES)
def test_constant_consistency_obstruction_proves_no_solution(cls):
    x = Symbol("poly_affine_constant_obstruction")
    source = cls([[1, 2], [2, 4]])
    with pytest.raises(ValueError, match="no solution"):
        source.gauss_jordan_solve(Matrix([x*x, 2*x*x+I]))


@native_only
@pytest.mark.parametrize("residual", [
    lambda x: x,
    lambda x: x*(x-1),
    lambda x: x*x+1,
])
def test_nonconstant_obstruction_is_conditional_not_an_empty_solution_set(residual):
    x = Symbol("poly_affine_conditional")
    source = Matrix([[1, 2], [2, 4]])
    rhs = Matrix([x*x, 2*x*x+residual(x)])
    # Even x**2+1 has complex specializations; no variable domain is assumed.
    with pytest.raises(NotImplementedError):
        source.gauss_jordan_solve(rhs)


@native_only
def test_later_constant_obstruction_decides_a_family_with_other_conditional_rows():
    x = Symbol("poly_affine_mixed_obstructions")
    source = Matrix([[1, 0], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="no solution"):
        source.gauss_jordan_solve(Matrix([x*x, x, 1]))


@native_only
def test_conditional_later_rhs_rejects_the_whole_multiple_rhs_family():
    x = Symbol("poly_affine_later_rhs")
    source = Matrix([[1, 0], [0, 0]])
    rhs = Matrix([[x*x, x], [0, x*(x-1)]])
    with pytest.raises(NotImplementedError):
        source.gauss_jordan_solve(rhs, freevar=True)


@native_only
def test_rank_zero_retains_all_unknowns_when_polynomial_rhs_cancels_exactly():
    x = Symbol("poly_affine_zero_rank")
    cancelled = Add(x*x, Mul(-1, x*x, evaluate=False), evaluate=False)
    source, rhs = Matrix([[0, 0, 0], [0, 0, 0]]), Matrix([cancelled, 0])
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert free == [0, 1, 2] and parameters.shape == (3, 1)
    assert solution == parameters
    assert_exact(source*solution, zeros(2, 1))
    assert rhs[0, 0] is cancelled


@native_only
def test_zero_unknowns_do_not_turn_parameter_constraints_into_no_solution():
    x = Symbol("poly_affine_zero_unknowns")
    source = Matrix(2, 0, [])
    with pytest.raises(NotImplementedError):
        source.gauss_jordan_solve(Matrix([x, 0]))
    with pytest.raises(ValueError, match="no solution"):
        source.gauss_jordan_solve(Matrix([x, I]))


@native_only
def test_same_name_assumptions_and_dummy_owners_survive_affine_publication():
    positive = Symbol("poly_affine_owner", positive=True)
    negative = Symbol("poly_affine_owner", negative=True)
    first, second = Dummy("poly_affine_owner"), Dummy("poly_affine_owner")
    rhs_value = positive**2 + negative*first + I*second
    source = Matrix([[1, 1]])
    solution, parameters = source.gauss_jordan_solve(Matrix([rhs_value]))
    tau = parameters[0, 0]
    assert_exact(solution, Matrix([rhs_value-tau, tau]))
    owners = solution.free_symbols
    assert len(owners) == 5
    assert all(any(owner is original for owner in owners)
               for original in (positive, negative, first, second))
    assert tau not in {positive, negative, first, second}


@pytest.mark.parametrize("cls", CLASSES)
def test_existing_tau_names_are_data_and_cannot_capture_free_parameters(cls):
    tau0, tau1 = symbols("tau0 tau1")
    source = cls([[I, 1, 0]])
    rhs = Matrix([tau0*tau0+I*tau1])
    solution, parameters, free = source.gauss_jordan_solve(rhs, freevar=True)
    assert free == [1, 2] and parameters.shape == (2, 1)
    assert parameters.free_symbols.isdisjoint({tau0, tau1})
    assert len(parameters.free_symbols) == 2
    assert {tau0, tau1}.issubset(solution.free_symbols)
    assert_exact(source*solution, rhs)
    particular = solution.subs({parameter: 0 for parameter in parameters})
    assert_exact(particular, Matrix([-I*tau0*tau0+tau1, 0, 0]))
    assert any(owner is tau0 for owner in particular.free_symbols)
    assert any(owner is tau1 for owner in particular.free_symbols)


@native_only
def test_defined_held_sources_preserve_original_cells_and_arguments():
    x = Symbol("poly_affine_held")
    coefficient = Pow(Add(1, I, evaluate=False), -1, evaluate=False)
    value = Mul(Rational(1, 3), Pow(Add(x, 1, evaluate=False), 3, evaluate=False),
                evaluate=False)
    source, rhs = Matrix([[coefficient, 1]]), ImmutableSparseMatrix([[value]])
    retained = source._surface, rhs._surface, coefficient.args, value.args
    solution, parameters = source.gauss_jordan_solve(rhs)
    tau = parameters[0, 0]
    assert_exact(solution, Matrix([(1+I)*((x+1)**3/3-tau), tau]))
    assert source._surface is retained[0] and rhs._surface is retained[1]
    assert coefficient.args is retained[2] and value.args is retained[3]


@native_only
@pytest.mark.parametrize("form", ("zero_product", "zero_power"))
def test_hidden_undefined_rhs_is_checked_before_affine_cancellation(form):
    x = Symbol("poly_affine_hidden_pole")
    pole = Pow(Add(I, -I, evaluate=False), -1, evaluate=False)
    erased = Mul(0, pole, evaluate=False) if form == "zero_product" else Pow(pole, 0, evaluate=False)
    value = Add(x*x, erased, evaluate=False)
    rhs = Matrix([value])
    retained = rhs._surface
    with pytest.raises(ValueError, match="division by zero"):
        Matrix([[1, 1]]).gauss_jordan_solve(rhs)
    assert rhs._surface is retained and rhs[0, 0] is value


@native_only
@pytest.mark.parametrize("kind", ("float", "function", "symbolic_coefficient"))
def test_nonpolynomial_or_nonconstant_sources_do_not_enter_the_new_lane(kind):
    x = Symbol("poly_affine_outside_grammar")
    coefficient = x if kind == "symbolic_coefficient" else I
    value = x+Float("0.5") if kind == "float" else sin(x) if kind == "function" else x*x
    with pytest.raises((ValueError, NotImplementedError)):
        Matrix([[coefficient, 1]]).gauss_jordan_solve(Matrix([value]))


@native_only
def test_stale_retained_rhs_scalar_cannot_publish_a_family(monkeypatch):
    x = Symbol("poly_affine_stale_scalar")
    scalar = Rational(31, 19)
    value = Mul(scalar, Pow(x, 2, evaluate=False), evaluate=False)
    rhs = Matrix([value])
    monkeypatch.setattr(scalar, "_value", Integer(7)._value)
    with pytest.raises((ValueError, RuntimeError), match="retained|differ|mutated"):
        Matrix([[I, 1]]).gauss_jordan_solve(rhs)


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("side", ("coefficients", "rhs"))
def test_binding_mutation_of_either_original_matrix_prevents_publication(cls, side, monkeypatch):
    from sympy.matrices import _definiteness

    x = Symbol("poly_affine_bind_mutation")
    source, rhs = cls([[I, 1]]), cls([[x*x]])
    original = _definiteness._bind_gaussian

    def mutate_after_binding(*args, **kwargs):
        result = original(*args, **kwargs)
        if side == "coefficients":
            source[0, 0] = 2*I
        else:
            rhs[0, 0] = x*x+1
        return result

    monkeypatch.setattr(_definiteness, "_bind_gaussian", mutate_after_binding)
    with pytest.raises(RuntimeError, match="mutated"):
        source.gauss_jordan_solve(rhs)


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("side", ("coefficients", "rhs"))
def test_first_request_charge_cannot_rebase_an_original_input(cls, side, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse, _row_reduction

    x = Symbol("poly_affine_ingress")
    source, rhs = cls([[I, 1]]), cls([[x*x]])
    calls = [0]

    def mutate_on_first_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == 1:
            if side == "coefficients":
                source[0, 0] = 2*I
            else:
                rhs[0, 0] = x*x+1
        return result

    monkeypatch.setattr(_pseudoinverse, "_charge_nested_if_active", mutate_on_first_charge)
    monkeypatch.setattr(_row_reduction, "_charge_nested_if_active", mutate_on_first_charge)
    with pytest.raises(RuntimeError, match="mutated"):
        source.gauss_jordan_solve(rhs)
    assert calls[0] == 1


@native_only
@pytest.mark.parametrize("mutation", ("matrix", "assumptions"))
def test_last_publication_charge_rechecks_original_rhs_owners(mutation, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse, _row_reduction

    x = Symbol("poly_affine_final_charge_" + mutation)
    source, rhs = Matrix([[I, 1]]), Matrix([[x*x]])
    calls = [0]

    def count(*args, **kwargs):
        calls[0] += 1
        return _charge_nested_if_active(*args, **kwargs)

    for module in (_pseudoinverse, _row_reduction):
        monkeypatch.setattr(module, "_charge_nested_if_active", count)
    source.gauss_jordan_solve(rhs)
    last_charge = calls[0]
    assert last_charge > 0
    calls[0] = 0

    def mutate_at_last_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == last_charge:
            if mutation == "matrix":
                rhs[0, 0] = x*x+1
            else:
                monkeypatch.setitem(x._assumptions, "positive", True)
        return result

    for module in (_pseudoinverse, _row_reduction):
        monkeypatch.setattr(module, "_charge_nested_if_active", mutate_at_last_charge)
    with pytest.raises(RuntimeError, match="mutated"):
        source.gauss_jordan_solve(rhs)
    assert calls[0] == last_charge


@native_only
@pytest.mark.parametrize("cancelled", (False, True))
def test_terminal_request_stops_before_any_polynomial_source_copy(cancelled, monkeypatch):
    from sympy.core import SupervisedCallbackSession, supervised_callback_session
    from sympy.matrices import _definiteness

    x = Symbol("poly_affine_terminal")
    source, rhs = Matrix([[I, 1]]), Matrix([[x*x]])
    session = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS if cancelled else 0)
    if cancelled:
        session.cancel()

    def forbidden(*args, **kwargs):
        raise AssertionError("terminal affine request copied or bound source cells")

    monkeypatch.setattr(_definiteness, "_bind_gaussian", forbidden)
    with supervised_callback_session(session):
        with pytest.raises(RuntimeError if cancelled else ValueError,
                           match="cancelled|tainted|budget exhausted"):
            source.gauss_jordan_solve(rhs)


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("slot", ("_struct_args", "_surface_args"))
def test_cached_affine_parameter_requires_atomic_storage(cls, slot, monkeypatch):
    x = Symbol("poly_affine_cached_parameter_storage")
    source, rhs = cls([[I, 1]]), cls([[x*x]])
    parameter = Symbol("tau0")
    monkeypatch.setattr(parameter, slot, (Integer(7),), raising=False)
    with pytest.raises(RuntimeError, match="non-atomic"):
        source.gauss_jordan_solve(rhs)


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("slot", ("_struct_args", "_surface_args"))
def test_last_publication_charge_rechecks_parameter_atomic_storage(cls, slot, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse, _row_reduction

    x = Symbol("poly_affine_final_parameter_storage")
    source, rhs = cls([[I, 1]]), cls([[x*x]])
    parameter = Symbol("tau0")
    calls = [0]

    def count(*args, **kwargs):
        calls[0] += 1
        return _charge_nested_if_active(*args, **kwargs)

    for module in (_pseudoinverse, _row_reduction):
        monkeypatch.setattr(module, "_charge_nested_if_active", count)
    source.gauss_jordan_solve(rhs)
    last_charge = calls[0]
    assert last_charge > 0
    calls[0] = 0

    def mutate_at_last_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == last_charge:
            monkeypatch.setattr(parameter, slot, (Integer(7),), raising=False)
        return result

    for module in (_pseudoinverse, _row_reduction):
        monkeypatch.setattr(module, "_charge_nested_if_active", mutate_at_last_charge)
    with pytest.raises(RuntimeError, match="non-atomic"):
        source.gauss_jordan_solve(rhs)
    assert calls[0] == last_charge


@native_only
def test_repeated_affine_solves_share_one_cumulative_request():
    from sympy.core import SupervisedCallbackSession, supervised_callback_session

    x = Symbol("poly_affine_cumulative")
    source, rhs = Matrix([[I, 1]]), Matrix([[x*x+1]])
    measured = SupervisedCallbackSession(max_nested_steps=AMPLE_STEPS)
    with supervised_callback_session(measured):
        source.gauss_jordan_solve(rhs)
    cost = measured.consumed_nested_steps
    assert cost > 0
    limited = SupervisedCallbackSession(max_nested_steps=2*cost-1)
    with supervised_callback_session(limited):
        source.gauss_jordan_solve(rhs)
        with pytest.raises(ValueError, match="budget exhausted"):
            source.gauss_jordan_solve(rhs)
        spent = limited.consumed_nested_steps
        assert cost <= spent <= limited.max_nested_steps
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            source.gauss_jordan_solve(rhs)
        assert limited.consumed_nested_steps == spent


@native_only
@pytest.mark.parametrize("cls", (Matrix, SparseMatrix))
@pytest.mark.parametrize("mutation", ("declarations", "native_handle", "held_children", "dummy_identity"))
def test_first_charge_retains_the_complete_original_rhs_scalar_forest(cls, mutation, monkeypatch):
    from sympy.core import _charge_nested_if_active
    from sympy.matrices import _pseudoinverse, _row_reduction

    owner = (Dummy("poly_affine_scalar_ingress") if mutation == "dummy_identity"
             else Symbol("poly_affine_scalar_ingress_" + mutation))
    square = owner*owner
    expression = Add(square, Integer(1), evaluate=False)
    source, rhs = cls([[I, 1]]), cls([expression])
    replacement = Symbol("poly_affine_scalar_replacement")
    replacement_children = (square, Integer(2))
    calls = [0]

    def mutate_on_first_charge(*args, **kwargs):
        calls[0] += 1
        result = _charge_nested_if_active(*args, **kwargs)
        if calls[0] == 1:
            if mutation == "declarations":
                monkeypatch.setitem(owner._assumptions, "negative", True)
            elif mutation == "native_handle":
                monkeypatch.setattr(owner, "_value", replacement._value)
            elif mutation == "held_children":
                monkeypatch.setattr(expression, "_args", replacement_children)
            else:
                monkeypatch.setattr(owner, "_dummy_number", owner._dummy_number + 1)
        return result

    for module in (_pseudoinverse, _row_reduction):
        monkeypatch.setattr(module, "_charge_nested_if_active", mutate_on_first_charge)
    with pytest.raises(RuntimeError, match="mutated"):
        source.gauss_jordan_solve(rhs)
    assert calls[0] == 1

