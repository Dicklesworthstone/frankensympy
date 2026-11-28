"""Checked nonlinear solve families and their public output contracts.

The shared cases pin exact values, parameter choices and result shapes to
isolated SymPy 1.14.0. Native-only tests exercise bounded refusals, source
ownership and sticky failures; they are not oracle compatibility evidence.
"""

import importlib

import pytest
import sympy as s


def native_only():
    from sympy import core
    if not hasattr(core, "_native"):
        pytest.skip("native checked-family boundary")
    return core


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("sequence", [False, True])
def test_parabola_restores_requested_coordinates_and_omits_free_assignments(reverse, sequence):
    x, y = s.symbols("x y")
    axes = (y, x) if reverse else (x, y)
    arguments = (list(axes),) if sequence else axes
    point = (y, y*y) if reverse else (y*y, y)
    source = [x-y*y]
    assert s.solve(source, *arguments) == [point]
    assert s.solve(source, *arguments, dict=True) == [{x: y*y}]
    returned, values = s.solve(source, *arguments, set=True)
    assert returned == list(axes) and all(a is b for a, b in zip(returned, axes))
    assert values == {point}


def test_inferred_symbols_return_partial_mappings_and_only_assigned_set_coordinates():
    x, y = s.symbols("x y")
    source = [3*x-2*y**3-1]
    # The profile keeps the common rational content outside the polynomial.
    value = s.Mul(s.Rational(1, 3), 2*y**3+1, evaluate=False)
    assert s.solve(source) == [{x: value}]
    assert s.solve(source, dict=True) == [{x: value}]
    assert s.solve(source, set=True) == ([x], {(value,)})
    assert s.solve(source, x, y) == [(value, y)]


@pytest.mark.parametrize("reverse", [False, True])
def test_hyperbola_uses_canonical_parameter_independent_of_requested_order(reverse):
    x, y = s.symbols("x y")
    axes = (y, x) if reverse else (x, y)
    point = (y, 1/y) if reverse else (1/y, y)
    assert s.solve([x*y-1], *axes) == [point]
    assert s.solve([x*y-1], *axes, dict=True) == [{x: 1/y}]
    assert s.solve([x*y-1]) == [{x: 1/y}]


def test_nonlinear_rational_coordinate_retains_its_complex_parameter_poles():
    x, y = s.symbols("x y")
    source = [x*(y*y+1)-1]
    answer = s.solve(source, x, y)
    assert answer == [(1/(y*y+1), y)]
    inverse = answer[0][0]
    assert inverse.is_Pow and inverse.args == (y*y+1, -1)
    assert inverse.args[0].subs(y, s.I) == 0
    assert inverse.args[0].subs(y, -s.I) == 0
    for value in [-3, -1, 0, 2]:
        assert inverse.subs(y, value) * (value*value+1) == 1


def test_unchecked_rational_coordinate_still_retains_the_native_family_domain():
    x, y = s.symbols("x y")
    result = s.solve([x*(y*y+1)-1], x, y, check=False)
    assert result == [(1/(y*y+1), y)]
    assert result[0][0].args == (y*y+1, -1)


@pytest.mark.parametrize("case", ["content", "mixed_denominators", "square", "split"])
def test_polynomial_coordinate_presentation_matches_the_factored_profile(case):
    x, y = s.symbols("x y")
    value, expected = {
        "content": (2*y*y+2*y+2, s.Mul(2, y*y+y+1, evaluate=False)),
        "mixed_denominators": (y*y/2+s.Rational(1, 3),
                               s.Mul(s.Rational(1, 6), 3*y*y+2, evaluate=False)),
        "square": (y*y+2*y+1, (y+1)**2),
        "split": (y*y-1, (y-1)*(y+1)),
    }[case]
    assert s.solve([x-value], x, y) == [(expected, y)]


@pytest.mark.parametrize("reverse", [False, True])
def test_coordinate_axes_return_both_intersecting_components_in_mapping_order(reverse):
    x, y = s.symbols("x y")
    axes = (y, x) if reverse else (x, y)
    expected = [(y, 0), (0, x)] if reverse else [(0, y), (x, 0)]
    assert s.solve([x*y], *axes) == expected
    assert s.solve([x*y], *axes, dict=True) == [{x: 0}, {y: 0}]
    assert s.solve([x*y]) == [{x: 0}, {y: 0}]
    assert s.solve([x*y], set=True) == ([x, y], {(0, y), (x, 0)})


@pytest.mark.parametrize("factored", [False, True])
def test_two_parabolas_remain_two_complete_families_even_where_they_overlap(factored):
    x, y = s.symbols("x y")
    source = (x-y*y)*(x+y*y) if factored else x*x-y**4
    assert s.solve([source], x, y) == [(-y*y, y), (y*y, y)]
    assert s.solve([source], dict=True) == [{x: -y*y}, {x: y*y}]
    # Both branches pass through the origin, but neither whole curve contains
    # the other. A shared point cannot justify dropping one component.
    assert len(s.solve([source], x, y)) == 2


def test_crossing_graphs_and_repeated_factors_do_not_change_component_count():
    x, y = s.symbols("x y")
    source = [(x-y)**2*(x-y*y)**3]
    assert s.solve(source, x, y) == [(y, y), (y*y, y)]
    assert s.solve([(x-y*y)**4], x, y) == [(y*y, y)]


def test_rational_component_and_exceptional_axis_are_both_preserved():
    x, y = s.symbols("x y")
    assert s.solve([x*(x*y-1)], x, y) == [(0, y), (1/y, y)]
    assert s.solve([x*(x*y-1)], dict=True) == [{x: 0}, {x: 1/y}]
    # y=0 remains allowed on the axis branch; the reciprocal branch retains
    # its own exclusion rather than imposing it on the entire union.
    assert s.solve([x*(x*y-1)], x, y)[0][0] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_larger_polynomial_graph_solves_all_dependent_coordinates(reverse):
    x, y, z = s.symbols("x y z")
    source = [x-z*z, y-z**3]
    axes = (z, y, x) if reverse else (x, y, z)
    point = (z, z**3, z*z) if reverse else (z*z, z**3, z)
    assert s.solve(source, *axes) == [point]
    assert s.solve(source, *axes, dict=True) == [{x: z*z, y: z**3}]
    assert s.solve(source) == [{x: z*z, y: z**3}]
    assert s.solve(source, set=True) == ([x, y], {(z*z, z**3)})


def test_factor_signs_do_not_change_when_two_free_coordinates_are_reversed():
    x, y, z = s.symbols("x y z")
    expected = (y-z)*(y+z)
    source = [x-y*y+z*z]
    assert s.solve(source, x, y, z) == [(expected, y, z)]
    assert s.solve(source, z, y, x) == [(z, y, expected)]
    assert s.solve(source, z, y, x, dict=True) == [{x: expected}]


def test_coupled_graph_union_keeps_the_same_free_parameter_in_every_branch():
    x, y, z = s.symbols("x y z")
    source = [x*x-z**4, y-z**3]
    expected = [(-z*z, z**3, z), (z*z, z**3, z)]
    assert s.solve(source, x, y, z) == expected
    assert s.solve(source[::-1], x, y, z) == expected
    assert s.solve(source, dict=True) == [
        {x: -z*z, y: z**3}, {x: z*z, y: z**3},
    ]


def test_disconnected_equations_cross_each_complete_component():
    x, y, z = s.symbols("x y z")
    source = [x*y, z-1]
    assert s.solve(source, x, y, z) == [(0, y, 1), (x, 0, 1)]
    assert s.solve(source, z, y, x) == [(1, y, 0), (1, 0, x)]
    assert s.solve(source, dict=True) == [{x: 0, z: 1}, {y: 0, z: 1}]


def test_finite_algebraic_cylinder_preserves_the_unused_original_coordinate():
    x, y = s.symbols("x y")
    expected = [(-s.sqrt(2), y), (s.sqrt(2), y)]
    result = s.solve([x*x-2], x, y)
    assert result == expected
    assert all(row[1] is y for row in result)
    assert s.solve([x*x-2], x, y, dict=True) == [{x: -s.sqrt(2)}, {x: s.sqrt(2)}]


def test_independent_finite_subsystems_keep_the_full_product_with_a_free_axis():
    x, y, z = s.symbols("x y z")
    source = [x*x-2, z*z-3]
    expected = {(a, y, b) for a in (-s.sqrt(2), s.sqrt(2))
                for b in (-s.sqrt(3), s.sqrt(3))}
    assert s.solve(source, x, y, z, set=True) == ([x, y, z], expected)


def test_held_equality_keeps_source_sides_and_typed_unused_parameters():
    x, y, z = s.symbols("x y z")
    source = [s.Eq(x, y*y, evaluate=False)]
    result = s.solve(source, x, y, z)
    assert result == [(y*y, y, z)]
    assert result[0][1] is y and result[0][2] is z
    assert s.solve(source, x, y, z, dict=True) == [{x: y*y}]


def test_family_assumption_filter_keeps_check_false_and_unknown_declarations():
    x, y = s.symbols("x y", positive=True)
    source = [x+y*y]
    assert s.solve(source, x, y) == []
    assert s.solve(source, x, y, dict=True) == []
    assert s.solve(source, x, y, set=True) == ([x, y], set())
    assert s.solve(source, x, y, check=False) == [(-y*y, y)]
    assert s.solve(source, x, y, check=False, dict=True) == [{x: -y*y}]
    free = s.Symbol("z")
    assert s.solve([x-free*free], x, free) == [(free*free, free)]


@pytest.mark.parametrize("case", ["reverse_chart", "chain", "coupled_axes", "generic_chart"])
def test_nonmatching_public_parameterizations_refuse_instead_of_changing_the_answer(case):
    native_only()
    x, y, z = s.symbols("x y z")
    source, axes = {
        "reverse_chart": ([y-x*x], (x, y)),
        "chain": ([x-y*y, z-x*y], (x, y, z)),
        "coupled_axes": ([x*y, x*z], (x, y, z)),
        "generic_chart": ([x*y-z], (x, y, z)),
    }[case]
    with pytest.raises(NotImplementedError, match="parameterization"):
        s.solve(source, *axes)


def test_transitive_original_supports_do_not_hide_a_coupled_union():
    native_only()
    a, b, c, d = s.symbols("a b c d")
    # The third equation connects two previously disjoint equation groups.
    for source in ([a*b, c*d, b*c], [c*d, a*b, b*c], [b*c, a*b, c*d]):
        with pytest.raises(NotImplementedError, match="coupled union"):
            s.solve(source, a, b, c, d)


@pytest.mark.parametrize("guard", ["quotient", "cancelled_equality", "held_zero"])
def test_original_denominator_guards_cannot_be_lost_in_a_polynomial_family(guard):
    native_only()
    x, y = s.symbols("x y")
    inverse = s.Pow(y, -1, evaluate=False)
    if guard == "quotient":
        source = s.Mul(x-y*y, inverse, evaluate=False)
    elif guard == "cancelled_equality":
        source = s.Eq(inverse, s.Add(inverse, x-y*y, evaluate=False), evaluate=False)
    else:
        source = s.Add(x-y*y, s.Mul(0, inverse, evaluate=False), evaluate=False)
    for checked in (True, False):
        with pytest.raises((ValueError, NotImplementedError)):
            s.solve([source], x, y, check=checked)


@pytest.mark.parametrize("power", [-1, 0])
def test_undefined_held_sources_are_admitted_before_any_family_or_empty_result(power):
    native_only()
    x, y, z = s.symbols("x y z")
    undefined = s.Mul(0, s.Pow(0, power, evaluate=False), evaluate=False)
    for source in ([x-y*y, undefined], [1, undefined]):
        for checked in (True, False):
            with pytest.raises(ValueError):
                s.solve(source, x, y, z, check=checked)
    for source in ([undefined], [1, undefined]):
        with pytest.raises(ValueError, match="undefined original power"):
            s.linsolve(source, x, y, z)


@pytest.mark.parametrize("change", ["collection", "arithmetic", "equation", "assumptions"])
def test_native_generation_cannot_rebind_original_sources_or_free_coordinates(change, monkeypatch):
    core = native_only()
    x, y = s.symbols("x y")
    arithmetic = s.Add(x, -y*y, evaluate=False)
    equation = s.Eq(x, y*y, evaluate=False)
    source = [equation if change == "equation" else arithmetic]
    original = core._native.polynomial_system_solutions_native
    calls = []

    def mutate(*args, **kwargs):
        calls.append(True)
        result = original(*args, **kwargs)
        if change == "collection":
            source.append(x-1)
        elif change == "arithmetic":
            arithmetic._args = (x, -y)
        elif change == "equation":
            equation._relational_sides = (x, y)
        else:
            y._assumptions["real"] = True
        return result

    monkeypatch.setattr(core._native, "polynomial_system_solutions_native", mutate)
    old_assumptions = dict(y._assumptions)
    try:
        with pytest.raises((RuntimeError, ValueError), match="changed|mutated|identity|assumptions"):
            s.solve(source, x, y)
        assert len(calls) == 1
    finally:
        y._assumptions.clear()
        y._assumptions.update(old_assumptions)


def test_source_ownership_is_rechecked_after_public_assumption_admission(monkeypatch):
    native_only()
    x, y = s.symbols("x y")
    source = [x-y*y]
    original = s._filter_solve_system_assumptions

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        source.append(x-1)
        return result

    monkeypatch.setattr(s, "_filter_solve_system_assumptions", mutate)
    with pytest.raises(RuntimeError, match="source collection changed"):
        s.solve(source, x, y, dict=True)


def test_native_resource_failure_is_terminal_and_never_restarts_finite_solving(monkeypatch):
    core = native_only()
    x, y = s.symbols("x y")
    failure = ValueError("complete polynomial family generator exhausted")
    calls = []

    def exhausted(*args, **kwargs):
        calls.append(True)
        raise failure

    monkeypatch.setattr(core._native, "polynomial_system_solutions_native", exhausted)
    with pytest.raises(ValueError) as caught:
        s.solve([x-y*y], x, y)
    assert caught.value is failure and len(calls) == 1


def test_presentation_exhaustion_precedes_the_native_family_dispatch(monkeypatch):
    core = native_only()
    families = importlib.import_module("sympy.solvers._solve_families")
    x, y = s.symbols("x y")
    monkeypatch.setattr(families, "_MAX_WORK", 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("exhausted presentation must not launch a native family request")

    monkeypatch.setattr(core._native, "polynomial_system_solutions_native", forbidden)
    with pytest.raises(ValueError, match="cumulative work limit"):
        s.solve([x-y*y], x, y)


def test_factored_coordinate_is_rejected_if_its_product_changes_a_coefficient(monkeypatch):
    core = native_only()
    x, y = s.symbols("x y")
    families = importlib.import_module("sympy.solvers._solve_families")
    original = families._factor_proposal

    def wrong_scale(*args, **kwargs):
        # Mutate only the candidate after executing the real, guarded native
        # generator. The independent coefficient check must reject it.
        _, factors = original(*args, **kwargs)
        return core._native_expr(s.Integer(2)), factors

    monkeypatch.setattr(families, "_factor_proposal", wrong_scale)
    with pytest.raises(ValueError, match="original coefficient"):
        s.solve([x-y*y-1], x, y)


def test_coordinate_factor_failure_is_terminal_without_an_unfactored_retry(monkeypatch):
    native_only()
    families = importlib.import_module("sympy.solvers._solve_families")
    x, y = s.symbols("x y")
    failure = ValueError("coordinate factor budget exhausted")
    calls = []

    def exhausted(*args, **kwargs):
        calls.append(True)
        raise failure

    monkeypatch.setattr(families, "_factor_proposal", exhausted)
    with pytest.raises(ValueError) as caught:
        s.solve([x-y*y-1], x, y)
    assert caught.value is failure and len(calls) == 1


def test_replaced_native_factor_function_is_rejected_before_python_callback(monkeypatch):
    core = native_only()
    importlib.import_module("sympy.solvers._solve_families")
    x, y = s.symbols("x y")
    calls = []

    def trapped(*args, **kwargs):
        calls.append(True)
        raise AssertionError("native family factoring must not invoke a replaced callback")

    monkeypatch.setattr(core._native, "poly_factor_multivariate_native", trapped)
    with pytest.raises(TypeError, match="original native factor interface"):
        s.solve([x-y*y-1], x, y)
    assert not calls


def test_active_callback_session_cannot_launch_an_unaccounted_family_generator(monkeypatch):
    core = native_only()
    from sympy.solvers.polysys import _solve_source_system
    x, y = s.symbols("x y")

    def forbidden(*args, **kwargs):
        raise AssertionError("an active callback must not launch standalone family work")

    monkeypatch.setattr(core._native, "polynomial_system_solutions_native", forbidden)
    with core.supervised_callback_session():
        with pytest.raises(NotImplementedError, match="standalone"):
            _solve_source_system([x-y*y], x, y, allow_families=True)


def test_ambiguous_same_name_parameter_choices_do_not_merge_typed_coordinates():
    native_only()
    plain = s.Symbol("same")
    assumed = s.Symbol("same", real=True)
    with pytest.raises(NotImplementedError, match="canonical order"):
        s.solve([plain-assumed*assumed], plain, assumed)
    # The explicitly mathematical API still preserves the complete chart.
    point = tuple(next(iter(s.nonlinsolve([plain-assumed*assumed], plain, assumed))))
    assert point[1] is assumed and point[0].free_symbols == {assumed}
