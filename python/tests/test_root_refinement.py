"""A requested coordinate width is a verified property of the returned enclosure."""

from fractions import Fraction

import pytest

import sympy as s
from sympy.solvers.numerical import RootSearchError


def fraction(value):
    return Fraction(value.p, value.q)


def test_nonlinear_refinement_beyond_machine_precision_and_independent_replay():
    x, y = s.symbols("x y", real=True)
    program = s.compile_residual_system([x*x - 2, y - 4], [x, y])
    initial = program.certify_root_box([(1, 2), (3, 5)])
    width = Fraction(1, 10**35)
    refined = program.refine_root_certificate(initial.to_bytes(), max_width=width)
    (left, right), fixed = refined.root_enclosure
    lo, hi = fraction(left), fraction(right)
    assert lo * lo <= 2 <= hi * hi and hi - lo <= width
    assert fixed == (4, 4)
    assert refined.domain[1][0] < 4 < refined.domain[1][1]
    for (a, b), (c, d) in zip(initial.domain, refined.domain, strict=True):
        assert a <= c < d <= b
    restored = program.replay_root_certificate(refined.to_bytes())
    assert restored.root_enclosure == refined.root_enclosure


def test_low_precision_transcendental_proof_refines_to_30_decimal_places():
    x = s.Symbol("refine_exp_x", positive=True)
    program = s.compile_residual_system(s.exp(x) - 2, x)
    initial = program.certify_root_box([(Fraction(1, 2), 1)], precision=8)
    width = Fraction(1, 10**30)
    refined = program.refine_root_certificate(initial, max_width=width)
    lo, hi = map(fraction, refined.root_enclosure[0])
    # ln(2) rounded down and up to 36 decimal places.
    prefix = 693147180559945309417232121458176568
    assert lo <= Fraction(prefix + 1, 10**36) and Fraction(prefix, 10**36) <= hi
    assert hi - lo <= width


def test_tolerance_shortcut_cannot_rebind_a_foreign_or_damaged_proof():
    x = s.Symbol("refine_identity")
    program = s.compile_residual_system(x - 1, x)
    other = s.compile_residual_system(x - 2, x)
    proof = program.certify_root_box([(0, 3)])
    assert program.refine_root_certificate(proof, max_width=1, max_steps=0).root_enclosure == ((1, 1),)
    with pytest.raises(ValueError):
        other.refine_root_certificate(proof, max_width=10, max_steps=0)
    with pytest.raises(ValueError):
        program.refine_root_certificate(proof.to_bytes()[:-1], max_width=10, max_steps=0)


def test_refinement_limits_and_cancellation_publish_no_unmet_width():
    x = s.Symbol("refine_limits")
    program = s.compile_residual_system(x*x - 2, x)
    proof = program.certify_root_box([(1, 2)])
    with pytest.raises(RootSearchError) as ex:
        program.refine_root_certificate(proof, max_width=Fraction(1, 10**80), max_steps=1)
    assert ex.value.stage == "refinement" and ex.value.attempts == 1
    for invalid in (0, -1, 0.1, True):
        with pytest.raises((TypeError, ValueError)):
            program.refine_root_certificate(proof, max_width=invalid)
    for steps in (-1, 33, False):
        with pytest.raises(ValueError):
            program.refine_root_certificate(proof, max_width=1, max_steps=steps)
    with pytest.raises(s.EvaluationBudgetExceeded):
        program.refine_root_certificate(proof, max_width=1, budget=s.EvaluationBudget(max_steps=0))
    budget = s.EvaluationBudget(max_steps=1000000)
    budget.cancel()
    with pytest.raises(s.EvaluationCancelled):
        program.refine_root_certificate(proof, max_width=1, budget=budget)


@pytest.mark.parametrize("entry,backend", [
    ("source", "python"), ("compiled", "frankennumpy"), ("compiled", "frankenscipy"),
])
def test_normal_solver_paths_return_verified_coordinate_accuracy(entry, backend):
    x = s.Symbol("solve_width_x", positive=True)
    source = x*x - 2
    program = s.compile_residual_system(source, x)
    width = Fraction(1, 10**40)
    if entry == "source":
        proof = s.nsolve_certified(source, x, 1.4, backend=backend, max_width=width)
    else:
        proof = program.solve_certified(1.4, backend=backend, max_width=width)
    restored = program.replay_root_certificate(proof.to_bytes())
    lo, hi = map(fraction, restored.root_enclosure[0])
    assert hi - lo <= width and lo*lo <= 2 <= hi*hi


def test_invalid_solve_width_refuses_before_numerical_candidate(monkeypatch):
    x = s.Symbol("bad_width_x")
    program = s.compile_residual_system(x*x - 2, x)
    def unexpected(*args, **kwargs):
        pytest.fail("numeric candidate was requested for an invalid width")
    monkeypatch.setattr(type(program), "solve_candidate", unexpected)
    with pytest.raises(TypeError):
        program.solve_certified(1.4, backend="frankennumpy", max_width=0.01)
