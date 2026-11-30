"""A sampled hybrid Jacobian supplies a consistent linear operator for repeated products."""

import pytest

import sympy as s
from sympy.core import supervised_callback_session


def test_linearization_reuses_observed_callback_values_in_both_directions():
    x, y = s.symbols("sample_x sample_y")
    law = s.Function("sample_law")
    calls = []

    def changing(value):
        calls.append(value)
        return value + len(calls)

    program = s.compile_hybrid_residual_system(
        [law(x), y], ((x, y),), jacobian=[[law(x), 0], [1, law(y)]],
        callbacks={law: changing},
    )
    with supervised_callback_session() as session:
        sample = program.linearize([2, 3], session=session)
        assert calls == [2, 2, 3]
        assert sample.point == (2, 3) and sample.residuals == (3, 3)
        assert sample.jacobian_pattern == ((0, 0), (1, 0), (1, 1))
        assert sample.jacobian_values == (4, 1, 6)
        assert sample.jacobian_vector_product([2, -1], session=session) == [8, -4]
        assert sample.jacobian_transpose_vector_product([2, -1], session=session) == [7, -6]
        assert sample.jacobian_vector_product([0, 0], session=session) == [0, 0]
        assert session.invocations == 3
    assert sample.jacobian_evidence == "user_supplied"
    with pytest.raises(AttributeError):
        sample.point = (7, 8)
    assert program.linearize([2, 3]).jacobian_values != sample.jacobian_values
    assert sample.jacobian_values == (4, 1, 6)


def test_snapshot_preserves_domains_and_checks_each_product_budget():
    x = s.Symbol("sample_domain")
    law = s.Function("sample_derivative")
    calls = []

    def derivative(value):
        calls.append(value)
        return value

    program = s.compile_hybrid_residual_system(
        [s.log(x)], [x], jacobian=[[law(x)]], callbacks={law: derivative})
    with pytest.raises(ValueError):
        program.linearize(-1)
    assert calls == []
    sampled = program.linearize(2)
    with pytest.raises(s.EvaluationBudgetExceeded):
        sampled.jacobian_vector_product([1], budget=s.EvaluationBudget(max_steps=0))
    with pytest.raises(ValueError, match="finite"):
        sampled.jacobian_transpose_vector_product([float("inf")])
    assert calls == [2]


def test_least_squares_model_keeps_one_observation_for_gradient_and_normal_products():
    x, y = s.symbols("ls_sample_x ls_sample_y")
    law = s.Function("ls_sample_law")
    effects = []
    callbacks = {law: lambda v: effects.append(v) or v + len(effects)}
    program = s.compile_hybrid_residual_system(
        [law(x), x*y, y-3], (x, y), jacobian={0: [law(x), -1]}, callbacks=callbacks)
    with supervised_callback_session() as session:
        sample = program.linearize(2, 1, session=session)
        assert sample.residuals == (3, 2, -2)
        # Sampled J = [[4, -1], [1, 2], [0, 1]].
        cost, gradient = sample.least_squares_value_gradient(session=session)
        assert cost == pytest.approx(8.5)
        assert gradient == [14, -1]
        assert sample.gauss_newton_product([2, -3], session=session) == [40, -22]
        assert sample.gauss_newton_product([0, 0], session=session) == [0, 0]
        assert session.invocations == 2 and effects == [2, 2]


def test_least_squares_bounds_and_refusals_apply_to_the_complete_sparse_operation():
    x = s.Symbol("ls_sample_range_x")
    program = s.compile_hybrid_residual_system(x, x, jacobian=[[0]], callbacks={})
    sample = program.linearize(1.5e154)
    cost, gradient = sample.least_squares_value_gradient()
    assert cost == pytest.approx(1.125e308) and gradient == [0]
    with pytest.raises(ValueError, match="cost"):
        program.linearize(1.5e155).least_squares_value_gradient()
    with pytest.raises(s.EvaluationBudgetExceeded):
        sample.least_squares_value_gradient(budget=s.EvaluationBudget(max_steps=0))
    with pytest.raises(TypeError, match="direction"):
        sample.gauss_newton_product([])
    with pytest.raises(s.EvaluationBudgetExceeded):
        sample.gauss_newton_product([1], budget=s.EvaluationBudget(max_steps=0))
    enormous = s.compile_hybrid_residual_system(x, x, jacobian=[[1.5e154]],
                                                callbacks={}).linearize(1)
    with pytest.raises(ValueError, match="finite"):
        enormous.gauss_newton_product([1])
