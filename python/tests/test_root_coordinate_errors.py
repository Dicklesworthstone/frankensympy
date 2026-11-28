from fractions import Fraction

import pytest
import sympy as s


def test_proposal_error_uses_exact_binary_value_and_accepts_external_points():
    x, y = s.symbols("error_x error_y")
    program = s.compile_residual_system([x-1, y+2], [x, y])
    proof = program.certify_root_box([(0, 2), (-3, -1)])
    delta = 1 - Fraction.from_float(0.1)
    assert proof.coordinate_error_bounds([0.1, -4]) == ((delta, delta), (2, 2))
    with pytest.raises(ValueError, match="finite"):
        proof.coordinate_error_bounds([float("nan"), 0])
    with pytest.raises(TypeError):
        proof.coordinate_error_bounds([1])
    with pytest.raises(s.EvaluationBudgetExceeded):
        proof.coordinate_error_bounds([1, -2], budget=s.EvaluationBudget(max_steps=0))
