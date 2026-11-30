"""Hybrid least-squares fitting with original unit weights and supervised observations."""

import pytest

import sympy as s
from sympy.core import supervised_callback_session


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_inconsistent_fit_uses_original_units_and_one_callback_pair_per_observation(solver):
    x = s.Symbol("hybrid_fit_x")
    law, slope = s.Function("fit_law"), s.Function("fit_slope")
    effects = []

    def value(v):
        effects.append(("value", v))
        return 10*v-30

    def derivative(v):
        effects.append(("derivative", v))
        return 10

    program = s.compile_hybrid_residual_system(
        [x-1, law(x)], x, jacobian={1: [slope(x)]}, callbacks={law: value, slope: derivative})
    with supervised_callback_session() as session:
        candidate = program.solve_least_squares(0, linear_solver=solver, session=session)
        assert session.invocations == 2*candidate.evaluations
    assert candidate.point == pytest.approx([301/101])
    assert candidate.residuals == pytest.approx([200/101, -20/101])
    assert candidate.cost == pytest.approx(200/101)
    assert candidate.gradient_norm <= 1e-10
    assert candidate.iterations == 1 and candidate.evaluations == 2
    assert candidate.evidence == "approximate"
    assert [kind for kind, _ in effects] == ["value", "derivative"] * 2
    assert effects[0][1] == effects[1][1] == 0
    assert effects[2][1] == effects[3][1] == candidate.point[0]


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_dominant_constant_residual_cannot_hide_increases_in_nonlinear_merit(solver):
    x = s.Symbol("hybrid_dominant_x")
    law = s.Function("fit_square")
    points = []
    program = s.compile_hybrid_residual_system(
        [10**18, law(x)], x, jacobian={1: [2*x]},
        callbacks={law: lambda v: points.append(v) or v*v-1})
    candidate = program.solve_least_squares(0.1, linear_solver=solver)
    assert points[:4] == pytest.approx([0.1, 5.05, 2.575, 1.3375])
    assert len(points) == candidate.evaluations
    assert candidate.point == pytest.approx([1]) and candidate.cost == pytest.approx(5e35)
    assert candidate.gradient_norm <= 1e-10


def test_rank_and_stationarity_use_original_coordinates_and_compensated_gradient():
    x, y = s.symbols("hybrid_fit_rank_x hybrid_fit_rank_y")
    stationary = s.compile_hybrid_residual_system([x-1, x+1], x, callbacks={})
    result = stationary.solve_least_squares(0, maxiter=0)
    assert result.point == (0,) and result.iterations == 0 and result.residuals == (-1, 1)
    rank_one = s.compile_hybrid_residual_system([x+y-1, 2*x+2*y-2], (x, y), callbacks={})
    with pytest.raises(ValueError, match="rank-deficient"):
        rank_one.solve_least_squares([0, 0])
    cancellation = s.compile_hybrid_residual_system(
        [x+10**16, x+1, x-10**16], x, callbacks={})
    assert cancellation.linearize(0).least_squares_value_gradient()[1] == [1]
    with pytest.raises(ValueError, match="iteration limit"):
        cancellation.solve_least_squares(0, maxiter=0)


def test_step_limit_clips_before_merit_and_last_accepted_sample_can_terminate():
    x = s.Symbol("hybrid_fit_cap_x")
    law = s.Function("fit_cap")
    seen = []
    model = s.compile_hybrid_residual_system(
        law(x), x, jacobian=[[1]], callbacks={law: lambda v: seen.append(v) or v-1e12})
    with pytest.raises(ValueError, match="iteration limit"):
        model.solve_least_squares(0, maxiter=1, max_step_norm=1e6)
    assert seen == [0, 1e6]
    single = s.compile_hybrid_residual_system(x-3, x, callbacks={})
    assert single.solve_least_squares(0, maxiter=1).point == pytest.approx([3])


def test_callback_failure_is_terminal_and_shape_or_budget_refusals_precede_effects():
    x, y = s.symbols("hybrid_fit_effect_x hybrid_fit_effect_y")
    law = s.Function("fit_failure")
    seen = []

    def callback(value):
        seen.append(value)
        if len(seen) == 2:
            raise ArithmeticError("trial callback failed")
        return value-1

    program = s.compile_hybrid_residual_system(law(x), x, jacobian=[[1]], callbacks={law: callback})
    with pytest.raises(s.EvaluationBudgetExceeded):
        program.solve_least_squares(0, budget=s.EvaluationBudget(max_steps=0))
    with pytest.raises(ValueError, match="linear_solver"):
        program.solve_least_squares(0, linear_solver="unknown")
    wide = s.compile_hybrid_residual_system(law(x), (x, y), jacobian=[[1, 0]], callbacks={law: callback})
    with pytest.raises(ValueError, match="as many residuals"):
        wide.solve_least_squares([0, 0])
    assert seen == []
    with pytest.raises(ArithmeticError, match="trial callback failed"):
        program.solve_least_squares(0)
    assert seen == [0, 1]


def test_block_fit_exceeds_dense_output_limit_without_dense_jacobian(monkeypatch):
    n = 60
    axes = [s.Symbol(f"hybrid_fit_block_{i}") for i in range(n)]
    rows = n + 12
    residuals = [axes[i % n] - (i % n + 1) for i in range(rows)]
    jacobian = s.SparseMatrix(rows, n, {(i, i % n): 1 for i in range(rows)})
    model = s.compile_hybrid_residual_system(residuals, axes, jacobian=jacobian, callbacks={})

    def dense_forbidden(*args):
        raise AssertionError("block QR constructed a dense Jacobian")

    monkeypatch.setattr(type(model), "_dense_jacobian", dense_forbidden)
    with pytest.raises(ValueError, match="dense entry"):
        model.solve_least_squares([0]*n)
    candidate = model.solve_least_squares([0]*n, linear_solver="block_qr")
    assert candidate.backend == "hybrid_block_qr"
    assert candidate.point == pytest.approx(list(range(1, n+1)))
    assert candidate.gradient_norm <= 1e-10


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_finite_objective_survives_a_directional_derivative_above_float_max(solver):
    x = s.Symbol("large_finite_fit")
    law = s.Function("fit_scaled_linear")
    model = s.compile_hybrid_residual_system(law(x), x, jacobian=[[1e154]],
                                             callbacks={law: lambda v: 1e154*v})
    candidate = model.solve_least_squares(1.5, linear_solver=solver, maxiter=3)
    assert candidate.point == pytest.approx([0]) and candidate.gradient_norm <= 1e-10


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_minimum_norm_fit_uses_physical_coordinates_and_preserves_nullspace(solver):
    x, y, z = s.symbols("fit_min_x fit_min_y fit_min_z")
    law = s.Function("fit_min_law")
    calls = []
    model = s.compile_hybrid_residual_system(
        law(x, y), (x, y, z), jacobian=[[1, 2, 0]],
        callbacks={law: lambda a, b: calls.append((a, b)) or a+2*b-5})
    result = model.solve_least_squares([0, 0, 9], linear_solver=solver, rank_policy="minimum_norm")
    assert result.point == pytest.approx([1, 2, 9])
    assert result.gradient_norm <= 1e-10 and len(calls) == result.evaluations
    shifted = model.solve_least_squares([4, -2, 7], linear_solver=solver, rank_policy="minimum_norm")
    assert shifted.point == pytest.approx([5, 0, 7])


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_minimum_norm_fit_on_dependent_inconsistent_rows(solver):
    x, y = s.symbols("fit_def_x fit_def_y")
    model = s.compile_hybrid_residual_system([x+2*y-1, 2*x+4*y-4], (x, y), callbacks={})
    result = model.solve_least_squares([0, 0], rank_policy="minimum_norm", linear_solver=solver)
    assert result.point == pytest.approx([9/25, 18/25])
    assert result.residuals == pytest.approx([.8, -.4])
    assert result.cost == pytest.approx(.4)
    with pytest.raises(ValueError, match="rank_policy"):
        model.solve_least_squares([0, 0], rank_policy="unknown")


@pytest.mark.parametrize("solver", ["dense", "block_qr"])
def test_hybrid_fit_freezes_interleaved_parameters_and_observes_their_derivatives(solver):
    x, p, y = s.symbols("fit_unknown_x fit_parameter fit_unknown_y")
    law, dp = s.Function("fit_param_law"), s.Function("fit_param_derivative")
    fixed, calls = {p: 3}, []

    def value(a, b, c):
        calls.append(("value", b))
        fixed[p] = -99
        return a+2*c-b

    def parameter_slope(b):
        calls.append(("parameter_derivative", b))
        return -1

    model = s.compile_hybrid_residual_system(
        [law(x, p, y), x-y], (x, p, y), jacobian={0: [1, dp(p), 2]},
        callbacks={law: value, dp: parameter_slope})
    result = model.solve_least_squares([0, 0], parameters=fixed, linear_solver=solver)
    assert result.variables == (x, y) and result.point == pytest.approx([1, 1])
    assert result.gradient_norm <= 1e-10 and fixed[p] == -99
    assert calls == [("value", 3), ("parameter_derivative", 3)] * result.evaluations


def test_parameter_fit_stationarity_ignores_fixed_sensitivities_after_capture():
    x, p = s.symbols("fit_free_x fit_fixed_p")
    f = s.Function("large_fixed_sensitivity")
    program = s.compile_hybrid_residual_system(
        [x, f(p)], (x, p), jacobian={1: [0, 1e308]}, callbacks={f: lambda v: 2})
    result = program.solve_least_squares(0, parameters={p: 1}, maxiter=0)
    assert result.point == (0,) and result.cost == 2 and result.gradient_norm == 0
    with pytest.raises(ValueError, match="unbound"):
        program.solve_least_squares([], parameters={p: 1, x: 0})


def test_box_constrained_stationarity_retains_nonzero_gradient_and_feasible_effects():
    x, y = s.symbols("box_fit_x box_fit_y")
    law = s.Function("box_fit_law")
    points = []
    model = s.compile_hybrid_residual_system(
        [law(x, y), x+y-3], (x, y), jacobian={0: [1, 0]},
        callbacks={law: lambda a, b: points.append((a, b)) or a-4})
    bounds = [[0, 1], [None, None]]
    result = model.solve_bounded_least_squares([0, 0], bounds)
    bounds[0][1] = 100
    assert result.point == pytest.approx([1, 2])
    assert result.bounds == ((0, 1), (-float("inf"), float("inf")))
    assert result.gradient == pytest.approx([-3, 0], abs=1e-12)
    assert result.gradient_norm == pytest.approx(3)
    assert result.projected_gradient_norm <= 1e-10
    assert result.cost == pytest.approx(4.5) and result.evidence == "approximate"
    assert len(points) == result.evaluations and all(0 <= a <= 1 for a, _ in points)


def test_box_with_fixed_parameter_and_equal_endpoints_preserves_coordinate_order():
    x, p, y = s.symbols("mixed_box_x mixed_box_p mixed_box_y")
    model = s.compile_hybrid_residual_system([x+y-p, x-y], (x, p, y), callbacks={})
    result = model.solve_bounded_least_squares([0, 1], [(0, 3), (1, 1)], parameters={p: 6})
    assert result.variables == (x, y) and result.point == pytest.approx([3, 1])
    assert result.gradient == pytest.approx([0, -4], abs=1e-12)
    assert result.projected_gradient_norm <= 1e-10


def test_box_keeps_underdetermined_minimum_norm_steps_and_releases_inward_coordinates():
    x, y, z = s.symbols("box_free_x box_free_y box_free_z")
    model = s.compile_hybrid_residual_system(x+2*y-5, (x, y, z), callbacks={})
    result = model.solve_bounded_least_squares([0, 0, 8], [(0, 2), (0, 1), (8, 8)])
    assert result.point == pytest.approx([2, 1, 8])
    assert result.gradient == pytest.approx([-1, -2, 0])
    assert result.projected_gradient == (0, 0, 0)


def test_bad_box_refuses_before_any_callback_and_derivative_errors_remain_terminal():
    x = s.Symbol("box_bad_x")
    law, slope = s.Function("box_bad_law"), s.Function("box_bad_slope")
    effects = []

    def derivative(value):
        effects.append(("slope", value))
        if value > 0:
            raise ArithmeticError("invalid trial derivative")
        return 1

    model = s.compile_hybrid_residual_system(law(x), x, jacobian=[[slope(x)]],
        callbacks={law: lambda v: effects.append(("value", v)) or v-2, slope: derivative})
    for box in ([(1, 2)], [(2, 1)], [(0, float("nan"))], [(False, 2)], []):
        with pytest.raises((TypeError, ValueError)):
            model.solve_bounded_least_squares(0, box)
    assert effects == []
    with pytest.raises(ArithmeticError, match="invalid trial derivative"):
        model.solve_bounded_least_squares(0, [(0, 1)])
    assert effects == [("value", 0), ("slope", 0), ("value", 1), ("slope", 1)]


def test_nearly_active_corner_is_reached_despite_rounding_of_the_merit():
    x, y, z = s.symbols("corner_x corner_y corner_z")
    model = s.compile_hybrid_residual_system(
        [x-s.Rational(29, 24), -2*x+2*y, 2*x+3*y+3*z-s.Rational(197, 24)],
        (x, y, z), callbacks={})
    fit = model.solve_bounded_least_squares([0, 0, 0], [(-1, 1)]*3)
    assert fit.point == (1, 1, 1)
    assert fit.gradient == pytest.approx([-.625]*3)
    assert fit.projected_gradient_norm == 0


def test_box_accepts_the_first_blocking_face_when_projected_gradient_components_tie():
    x, y, z, w = s.symbols("tied_box_x tied_box_y tied_box_z tied_box_w")
    model = s.compile_hybrid_residual_system(6-x-y+z-2*w, (x, y, z, w), callbacks={})
    result = model.solve_bounded_least_squares([.5, .5, .5, 1], [(-1, 1)]*4)
    assert result.point == (1, 1, -1, 1)
    assert result.cost == pytest.approx(.5)
    assert result.gradient == pytest.approx([-1, -1, 1, -2])
    assert result.projected_gradient_norm == 0
