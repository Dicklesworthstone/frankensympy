"""Directional parameter derivatives use the captured hybrid Jacobian."""

import pytest
import sympy as s
from sympy.core import supervised_callback_session


def test_mixed_tangent_preserves_parameter_identity_and_callback_sample():
    p = s.Symbol("tangent_axis", positive=True)
    x = s.Symbol("tangent_axis")
    y, q = s.symbols("tangent_y tangent_q")
    law = s.Function("tangent_slope")
    calls = []
    # F = (x**2 + p*y - q, 3*x - y + 2*p). At (x,y,p,q)=(2,1,3,7),
    # J_unknown=[[4,3],[3,-1]]. Parameter columns are [1,2] and [-1,0].
    program = s.compile_hybrid_residual_system(
        [x**2 + p*y - q, 3*x - y + 2*p], [p, x, q, y],
        jacobian={0: [y, law(x), -1, p]},
        callbacks={law: lambda v: calls.append(v) or 2*v},
    )
    with supervised_callback_session() as session:
        sample = program.linearize(3, 2, 7, 1, session=session)
        assert sample.jacobian_evidence == "mixed"
        for direction in ({q: 5, p: 1}, {p: 0, q: 13}, {q: 0, p: 0}):
            dp, dq = direction[p], direction[q]
            dx, dy = sample.implicit_parameter_tangent(direction, session=session)
            assert 4*dx + 3*dy == pytest.approx(dq - dp)
            assert 3*dx - dy == pytest.approx(-2*dp)
        assert calls == [2] and session.invocations == 1
        with pytest.raises(ValueError, match="captured typed"):
            sample.implicit_parameter_tangent({s.Symbol("tangent_axis", negative=True): 1, q: 1})


def test_implicit_tangent_refuses_rank_shape_nonfinite_and_exhaustion():
    x, p, q = s.symbols("tangent_x tangent_p tangent_q2")
    sample = s.compile_hybrid_residual_system(
        [x*x+p, x+q], (x, p, q), callbacks={}).linearize(0, 1, 2)
    with pytest.raises(ValueError, match="rank-deficient"):
        sample.implicit_parameter_tangent({p: 0})
    with pytest.raises(ValueError, match="square"):
        sample.implicit_parameter_tangent({p: 1, q: 2})
    with pytest.raises(ValueError, match="finite"):
        sample.implicit_parameter_tangent({q: float("inf")})
    with pytest.raises(TypeError, match="nonempty exact dict"):
        sample.implicit_parameter_tangent({})
    with pytest.raises(s.EvaluationBudgetExceeded):
        sample.implicit_parameter_tangent({q: 1}, budget=s.EvaluationBudget(max_steps=0))


def test_implicit_adjoint_weights_all_parameters_with_one_callback_sample():
    x = s.Symbol("adjoint_axis")
    p = s.Symbol("adjoint_axis", positive=True)
    y, q = s.symbols("adjoint_y adjoint_q")
    law = s.Function("adjoint_slope")
    calls = []
    # Unknowns in captured order are [y,x]. Their Jacobian is nonsymmetric
    # [[3,4],[-1,2]]. Parameters [p,q] have columns [1,2] and [-1,0].
    program = s.compile_hybrid_residual_system(
        [x**2 + p*y - q, 2*x - y + 2*p], [q, y, p, x],
        jacobian={0: [-1, p, y, law(x)]},
        callbacks={law: lambda v: calls.append(v) or 2*v},
    )
    with supervised_callback_session() as session:
        sample = program.linearize(7, 1, 3, 2, session=session)
        for wy, wx in ((1, 0), (0, 1), (3, -2), (0, 0)):
            # Solve 3*u-v=wy, 4*u+2*v=wx.
            u = (wx+2*wy)/10
            v = 3*u-wy
            gradient = sample.implicit_parameter_adjoint([q, p], [wy, wx], session=session)
            assert gradient == pytest.approx([u, -u-2*v])
            assert sample.implicit_parameter_adjoint((p, q), [wy, wx], session=session) == pytest.approx(gradient[::-1])
            dy, dx = sample.implicit_parameter_tangent({p: -4, q: 5}, session=session)
            assert wy*dy + wx*dx == pytest.approx(5*gradient[0] - 4*gradient[1])
        assert sample.jacobian_evidence == "mixed"
        assert calls == [2] and session.invocations == 1
        with pytest.raises(ValueError, match="captured typed"):
            sample.implicit_parameter_adjoint([q, s.Symbol("adjoint_axis", negative=True)], [0, 1])
        with pytest.raises(ValueError, match="duplicate"):
            sample.implicit_parameter_adjoint([p, p], [0, 0])


def test_implicit_adjoint_refuses_rank_shape_weights_and_exhaustion():
    x, p, q = s.symbols("adjoint_x adjoint_p adjoint_q")
    sample = s.compile_hybrid_residual_system(
        [x*x + p, x + q], (x, p, q), callbacks={}).linearize(0, 1, 2)
    with pytest.raises(ValueError, match="rank-deficient"):
        sample.implicit_parameter_adjoint([p], [0, 0])
    with pytest.raises(ValueError, match="square"):
        sample.implicit_parameter_adjoint([p, q], [1])
    with pytest.raises(TypeError, match="nonempty exact"):
        sample.implicit_parameter_adjoint([], [1, 2])
    with pytest.raises(TypeError, match="unknown weights"):
        sample.implicit_parameter_adjoint([q], [1])
    with pytest.raises(ValueError, match="finite"):
        sample.implicit_parameter_adjoint([q], [1, float("nan")])
    with pytest.raises(s.EvaluationBudgetExceeded):
        sample.implicit_parameter_adjoint([q], [0, 0], budget=s.EvaluationBudget(max_steps=0))
