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
