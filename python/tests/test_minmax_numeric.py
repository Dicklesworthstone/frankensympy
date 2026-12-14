"""Extrema retain source domains across compiled and certified consumers."""

import math
from fractions import Fraction

import pytest
import sympy as s

from sympy.core import _native, _native_expr


@pytest.mark.parametrize("constructor, expected", [(s.Min, -3), (s.Max, 5)])
@pytest.mark.parametrize("form", ["shell", "native", "generic"])
def test_variadic_extrema_reach_both_numeric_backends(constructor, expected, form):
    x, y, z = s.symbols("extrema_x extrema_y extrema_z")
    source = constructor(x, y, z, evaluate=False)
    if form == "native":
        source = _native_expr(source)
    elif form == "generic":
        source = s.Expr(_native_expr(source))
    for modules in ("math", "frankensympy"):
        program = s.lambdify((x, y, z), source, modules=modules)
        assert program(2, -3, 5) == expected
    scalar = s.compile_numeric((x, y, z), source)
    assert scalar.evaluate_batch([[2, -3, 5], [2, -3, 5]]) == [expected, expected]


def test_nested_clipping_preserves_matrix_layout_and_switch_values():
    x = s.Symbol("extrema_clip")
    source = s.Min(s.Max(x, 0, evaluate=False), 1, evaluate=False)
    program = s.compile_numeric(x, s.Matrix([[source, -source]]))
    for point, expected in ((-2, 0), (0, 0), (0.25, 0.25), (1, 1), (3, 1)):
        assert program(point) == [[expected, -expected]]


@pytest.mark.parametrize("constructor", [s.Min, s.Max])
def test_direct_extrema_do_not_overflow_or_assume_two_operands(constructor):
    x, y = s.symbols("extrema_large_x extrema_large_y")
    source = constructor(x, y, evaluate=False)
    program = s.compile_numeric((x, y), source)
    huge = float.fromhex("0x1.fffffffffffffp+1023")
    expected = min if constructor is s.Min else max
    for point in ((huge, huge), (-huge, -huge), (huge, -huge)):
        assert program(*point) == expected(point)
    singleton = constructor(x, evaluate=False)
    for modules in ("math", "frankensympy"):
        assert s.lambdify(x, singleton, modules=modules)(3) == 3
        with pytest.raises(ValueError):
            s.lambdify(x, constructor(evaluate=False), modules=modules)
    for point in ((math.nan, 1), (1, math.nan), (math.inf, 1), (1, -math.inf)):
        with pytest.raises(ValueError):
            program(*point)


@pytest.mark.parametrize("constructor", [s.Min, s.Max])
def test_math_extrema_keep_exact_integer_values(constructor):
    x, y = s.symbols("extrema_integer_x extrema_integer_y")
    program = s.lambdify((x, y), constructor(x, y, evaluate=False), modules="math")
    huge = 2**500
    result = program(huge, huge + 1)
    assert type(result) is int
    assert result == (huge if constructor is s.Min else huge + 1)


@pytest.mark.parametrize("point,value,gradient,hessian", [
    ((2, 1), 6, [4, 2], [[2, 0], [0, 0]]),
    ((1, -1), 4, [-2, -2], [[-2, 0], [0, 0]]),
])
def test_strict_winner_jets_and_directional_products(point, value, gradient, hessian):
    x, y = s.symbols("extrema_chain_x extrema_chain_y")
    branch = x*x + 2*y
    source = s.Max(branch, 3-branch, evaluate=False)
    residual = s.compile_residual_system(source, (x, y))
    objective = s.compile_objective(source, (x, y))
    assert residual.evaluate(*point) == ([value], [gradient])
    assert objective.evaluate(*point) == (value, gradient, hessian)
    assert residual.jacobian_vector_product([3, -2], *point) == [3*gradient[0]-2*gradient[1]]
    assert residual.jacobian_transpose_vector_product([5], *point) == [5*g for g in gradient]
    assert objective.hessian_vector_product([3, -2], *point) == [3*hessian[0][0], 0]


@pytest.mark.parametrize("form", ["direct", "zero_product", "zero_power", "nested_loser"])
def test_switches_survive_zero_derivatives_and_held_arithmetic(form):
    x = s.Symbol("extrema_switch")
    primitive = s.Max(x, 0, evaluate=False)
    source = {
        "direct": primitive,
        "zero_product": s.Mul(0, primitive, evaluate=False),
        "zero_power": s.Pow(primitive, 0, evaluate=False),
        "nested_loser": s.Max(primitive, 10, evaluate=False),
    }[form]
    residual = s.compile_residual_system(source, x)
    objective = s.compile_objective(source, x)
    for point in (0.0, -0.0):
        for operation in (
            lambda: residual.evaluate(point),
            lambda: residual.jacobian_vector_product([0], point),
            lambda: residual.jacobian_transpose_vector_product([0], point),
            lambda: objective.evaluate(point),
            lambda: objective.hessian_vector_product([0], point),
        ):
            with pytest.raises(ValueError):
                operation()


@pytest.mark.parametrize("form", ["reciprocal", "held_zero", "log"])
def test_losing_operands_cannot_hide_original_domain_failures(form):
    x = s.Symbol("extrema_original_domain")
    invalid = {
        "reciprocal": s.Pow(x, -1, evaluate=False),
        "held_zero": s.Mul(0, s.Pow(x, -1, evaluate=False), evaluate=False),
        "log": s.log(x, evaluate=False),
    }[form]
    source = s.Max(100, invalid, evaluate=False)
    with pytest.raises(ValueError):
        s.compile_numeric(x, source)(0)
    for constructor in (s.compile_residual_system, s.compile_objective):
        program = constructor(source, x)
        program.evaluate(2)
        with pytest.raises(ValueError):
            program.evaluate(0)
    for enclose in (s.enclose_residual_system, s.enclose_objective):
        with pytest.raises(ValueError):
            enclose(source, x, [(0, 1)])
    with pytest.raises(ValueError):
        s.optimize_box_certified(source, x, [(-1, 1)], max_leaves=8)


def test_direct_source_certificates_do_not_call_compilers(monkeypatch):
    x = s.Symbol("extrema_independent")
    source = s.Max(x*x, -1, evaluate=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("source verification cannot compile derivative programs")

    monkeypatch.setattr(_native, "VerifiedResidualSystem", forbidden)
    monkeypatch.setattr(_native, "VerifiedObjective", forbidden)
    residual = s.enclose_residual_system(source, x, [(2, 2)])
    objective = s.enclose_objective(source, x, [(2, 2)])
    assert residual.residual_values == ((4, 4),)
    assert residual.jacobian == (((4, 4),),)
    assert objective.value == (4, 4)
    assert objective.gradient == ((4, 4),)
    assert objective.hessian == (((2, 2),),)


def test_smooth_root_and_stationary_certificates_retain_extrema_sources():
    x = s.Symbol("extrema_claims")
    residual = s.Max(x, 0, evaluate=False) - 2
    root = s.compile_residual_system(residual, x).certify_root_box([(1, 3)])
    assert root.residuals == (residual,)
    assert root.root_enclosure == ((2, 2),)
    objective = residual**2
    minimum = s.compile_objective(objective, x).certify_stationary_point([(1, 3)])
    assert minimum.objective == objective
    assert minimum.kind == "strict_minimum"
    assert minimum.stationary_enclosure == ((2, 2),)
    assert minimum.hessian_enclosure == (((2, 2),),)


@pytest.mark.parametrize("constructor,kind", [(s.Max, "minimum"), (s.Min, "maximum")])
def test_global_values_cross_switches_without_claiming_smoothness(constructor, kind):
    x = s.Symbol("extrema_global")
    source = constructor(x, 0, evaluate=False)
    for result in (
        s.optimize_box_certified(source, x, [(-1, 1)], kind=kind, max_leaves=1),
        s.compile_objective(source, x).optimize_box_certified(
            [(-1, 1)], kind=kind, max_leaves=1,
        ),
    ):
        assert result.objective == source
        assert result.value == result.point_value == (0, 0)
        assert result.gap == 0
        assert not hasattr(result, "gradient")
    for enclose in (s.enclose_residual_system, s.enclose_objective):
        with pytest.raises(ValueError):
            enclose(source, x, [(-1, 1)])


def test_certified_integral_spans_a_switch_with_an_honest_error_bound():
    x = s.Symbol("extrema_integral", real=True)
    source = s.Max(x, 0, evaluate=False)
    result = s.certified_integral(
        source, (x, -1, 1), tolerance=Fraction(1, 64), max_intervals=128,
    )
    lower, upper = result.bounds
    assert lower <= s.Rational(1, 2) <= upper
    assert upper-lower <= s.Rational(1, 64)
    assert result.integrand == source


def test_saved_programs_replay_branches_and_refuse_forged_extrema():
    x = s.Symbol("extrema_transport", real=True)
    source = s.Max(x, 0, evaluate=False)
    for constructor, loader, portable_loader in (
        (s.compile_residual_system, s.load_residual_system, s.load_portable_residual_system),
        (s.compile_objective, s.load_objective, s.load_portable_objective),
    ):
        program = constructor(source, x)
        sources = {"residuals" if constructor is s.compile_residual_system else "objective": source,
                   "args": x}
        for restored in (loader(program.to_bytes(), **sources),
                         portable_loader(program.to_portable_bytes(), **sources)):
            for point in (-2, 2):
                assert restored.evaluate(point) == program.evaluate(point)
            with pytest.raises(ValueError):
                restored.evaluate(0)
        encoded = program.to_bytes()
        assert b'"Max"' in encoded and b'"MaxSelect"' in encoded
        for old, new in ((b'"Max"', b'"Min"'), (b'"MaxSelect"', b'"MinSelect"')):
            with pytest.raises(ValueError):
                loader(encoded.replace(old, new), **sources)


@pytest.mark.parametrize("name", ["Min", "Max", "_fsym_min_select", "_fsym_max_select"])
def test_opaque_names_do_not_gain_extrema_capabilities(name):
    x = s.Symbol("extrema_opaque")
    source = s.Function(name)(x, 0)
    for operation in (
        lambda: s.compile_numeric(x, source),
        lambda: s.lambdify(x, source, modules="math"),
        lambda: s.compile_residual_system(source, x),
        lambda: s.enclose_objective(source, x, [(1, 2)]),
    ):
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            operation()


def test_extrema_respect_cumulative_budgets_and_cancellation():
    x = s.Symbol("extrema_budget")
    source = s.Max(x, 0, evaluate=False)
    for constructor in (s.compile_residual_system, s.compile_objective):
        with pytest.raises(s.EvaluationBudgetExceeded):
            constructor(source, x, budget=s.EvaluationBudget(max_steps=0))
        program = constructor(source, x)
        with pytest.raises(s.EvaluationBudgetExceeded):
            program.evaluate(2, budget=s.EvaluationBudget(max_steps=0))
        cancelled = s.EvaluationBudget()
        cancelled.cancel()
        with pytest.raises(s.EvaluationCancelled):
            program.evaluate(2, budget=cancelled)


@pytest.mark.parametrize("constructor, changed_direction", [(s.Min, True), (s.Max, False)])
@pytest.mark.parametrize("form", ["shell", "native", "generic"])
def test_changed_extrema_direction_invalidates_captured_sources(
    monkeypatch, constructor, changed_direction, form,
):
    x = s.Symbol("extrema_changed_direction")
    source = constructor(x, 0, evaluate=False)
    if form == "native":
        source = _native_expr(source)
    elif form == "generic":
        source = s.Expr(_native_expr(source))

    # The descriptor and function body have not changed, but this class
    # attribute reverses the meaning of _MinMaxBase.eval. Previously captured
    # native trees must undergo the same capability check as shell objects.
    monkeypatch.setattr(constructor, "_pick_greater", changed_direction)
    for operation in (
        lambda: s.lambdify(x, source, modules="math"),
        lambda: s.lambdify(x, source, modules="frankensympy"),
        lambda: s.compile_numeric(x, source),
        lambda: s.compile_residual_system(source, x),
        lambda: s.compile_objective(source, x),
        lambda: s.enclose_residual_system(source, x, [(1, 2)]),
        lambda: s.enclose_objective(source, x, [(1, 2)]),
    ):
        with pytest.raises(NotImplementedError, match="(modified|custom or opaque)"):
            operation()


@pytest.mark.parametrize("enclose", [s.enclose_residual_system, s.enclose_objective])
def test_nested_variadic_extrema_reach_direct_source_certification(enclose):
    x = s.Symbol("extrema_nested_source")
    source = s.Min(s.Max(x, -3, 0, evaluate=False), 5, 7, evaluate=False)
    receipt = enclose(source, x, [(2, 2)])
    if enclose is s.enclose_residual_system:
        assert receipt.residual_values == ((2, 2),)
        assert receipt.jacobian == (((1, 1),),)
    else:
        assert receipt.value == (2, 2)
        assert receipt.gradient == ((1, 1),)
        assert receipt.hessian == (((0, 0),),)
    with pytest.raises(ValueError):
        enclose(source, x, [(-1, 1)])


@pytest.mark.parametrize("enclose", [s.enclose_residual_system, s.enclose_objective])
def test_direct_extrema_admission_checks_losing_operand_bindings(enclose):
    x, unbound = s.symbols("extrema_bound_source extrema_unbound_source")
    source = s.Max(x, -100, unbound, evaluate=False)
    with pytest.raises(ValueError, match="unbound"):
        enclose(source, x, [(1, 2)])
