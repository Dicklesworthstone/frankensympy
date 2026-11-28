"""Block Newton must preserve globally ordered callbacks, domains and line search."""

import pytest

import sympy as s
from sympy.core import supervised_callback_session


def test_wide_system_solves_with_block_qr_above_the_dense_cap():
    axes = [s.Symbol(f"x{i}") for i in range(64)]
    law = s.Function("block_law")
    entries = {(i, i): 1 for i in range(64)}
    jacobian = s.SparseMatrix(64, 64, entries)
    targets = [1 << (i % 4) for i in range(64)]
    residuals = [s.Add(law(x), -target, evaluate=False) for x, target in zip(axes, targets)]
    calls = []

    def identity(value):
        calls.append(value)
        return value

    program = s.compile_hybrid_residual_system(residuals, axes, jacobian=jacobian,
                                               callbacks={law: identity})
    with pytest.raises(ValueError, match="dense"):
        program.solve([0]*64)
    assert not calls
    with supervised_callback_session(max_invocations=512, max_nested_steps=100000,
                                     max_wall_time_ms=120000) as session:
        answer = program.solve([0]*64, linear_solver="block_qr", session=session)
    assert [float(answer[i, 0]) for i in range(64)] == targets
    # Initial residuals, complete linearization, then a single global trial.
    assert calls == [0.0]*128 + targets


def test_parameter_projection_keeps_all_callback_effects():
    x, p, y = s.symbols("x p y")
    law = s.Function("fixed_derivative")
    trace = []

    def slope(value):
        trace.append(value)
        return 1.0

    program = s.compile_hybrid_residual_system(
        [x+p-5, y-p-4, 2*x+2*p-10], [x, p, y],
        jacobian=[[1, law(x), 0], [0, law(y), 1], [2, 2, 0]],
        callbacks={law: slope},
    )
    root = program.solve([0, 0], parameters={p: 1}, linear_solver="block_qr")
    assert [float(root[i, 0]) for i in range(2)] == pytest.approx([4, 5])
    assert trace[:2] == [0, 0] and len(trace) % 2 == 0


def test_structural_and_numerical_rank_refusals():
    x, y = s.symbols("x y")
    for jacobian in ([[1, 1], [0, 0]], [[1, 1], [2, 2]]):
        program = s.compile_hybrid_residual_system(
            [x+y+1, 2*x+2*y+2], [x, y], jacobian=jacobian, callbacks={})
        with pytest.raises(ValueError, match="rank-deficient"):
            program.solve([0, 0], linear_solver="block_qr")
