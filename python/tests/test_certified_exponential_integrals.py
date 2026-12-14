"""Original-source infinite integrals with independently checked exponential tails."""

from fractions import Fraction
from math import factorial, isqrt

import pytest
import sympy as s
from sympy.core import _symbol_binding


def _fraction(value):
    return Fraction(value.p, value.q)


def _sqrt_pi_bounds():
    def arctangent(n):
        lower = sum((Fraction((-1)**k, (2*k + 1)*n**(2*k + 1))
                     for k in range(24)), Fraction(0))
        return lower, lower + Fraction(1, 49*n**49)

    a, b = arctangent(5), arctangent(239)
    pi_lower, pi_upper = 16*a[0] - 4*b[1], 16*a[1] - 4*b[0]
    scale = 10**30
    lower = isqrt(pi_lower.numerator*scale*scale // pi_lower.denominator)
    upper = isqrt(pi_upper.numerator*scale*scale // pi_upper.denominator) + 1
    return Fraction(lower, scale), Fraction(upper, scale)


def _check(receipt, reference, tolerance):
    lower, upper = map(_fraction, receipt.bounds)
    assert lower <= reference[0] <= reference[1] <= upper
    assert upper - lower <= tolerance
    assert _fraction(receipt.midpoint) - _fraction(receipt.error_bound) == lower
    assert _fraction(receipt.midpoint) + _fraction(receipt.error_bound) == upper
    assert 0 <= _fraction(receipt.error_bound) <= tolerance/2


@pytest.mark.parametrize("degree,rate", [(0, 1), (1, 2), (2, 1), (4, 2)])
def test_exponential_moments_enclose_exact_factorial_values(degree, rate):
    x = s.Symbol("checked_exponential_moment")
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        x**degree*s.exp(-rate*x), (x, 0, s.oo),
        tolerance=tolerance, precision=16,
    )
    expected = Fraction(factorial(degree), rate**(degree + 1))
    _check(receipt, (expected, expected), tolerance)
    assert receipt.piece_count == 1 and 1 <= receipt.interval_count <= 512


@pytest.mark.parametrize("whole_line,reverse", [(False, False), (True, False), (True, True)])
def test_gaussian_integral_contains_independent_machin_and_integer_sqrt_bounds(whole_line, reverse):
    x = s.Symbol("checked_gaussian_tail")
    lower = -s.oo if whole_line else 0
    limits = (x, s.oo, lower) if reverse else (x, lower, s.oo)
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        s.exp(-x*x), limits, tolerance=tolerance, precision=16,
    )
    reference = _sqrt_pi_bounds()
    if not whole_line:
        reference = reference[0]/2, reference[1]/2
    if reverse:
        reference = -reference[1], -reference[0]
    _check(receipt, reference, tolerance)
    assert receipt.interval == limits[1:]
    assert receipt.piece_count == (2 if whole_line else 1)


def test_polynomial_weighted_gaussian_retains_the_complete_source():
    x = s.Dummy("weighted_gaussian")
    source = x*x*s.exp(-x*x)
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        source, (x, 0, s.oo), tolerance=tolerance, precision=16,
    )
    reference = _sqrt_pi_bounds()
    _check(receipt, (reference[0]/4, reference[1]/4), tolerance)
    assert receipt.integrand == source
    assert receipt.variable.identity_hex == _symbol_binding(x).identity_hex


@pytest.mark.parametrize("gaussian", [False, True])
def test_rationally_weighted_tails_match_independent_derivative_identities(gaussian):
    x = s.Symbol("rational_exponential_weight")
    # Negative derivatives of exp(-x)/(1+x) and exp(-x*x)/(1+x*x),
    # respectively: finite value one at zero, zero at positive infinity.
    source = (2*x*(x*x+2)/(1+x*x)**2*s.exp(-x*x) if gaussian
              else (x+2)/(x+1)**2*s.exp(-x))
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        source, (x, 0, s.oo), tolerance=tolerance, precision=16,
    )
    _check(receipt, (Fraction(1), Fraction(1)), tolerance)


def test_left_tail_orientation_and_finite_anchor_are_checked():
    x = s.Symbol("left_exponential_moment")
    tolerance = Fraction(1, 1000)
    left = s.certified_improper_integral(
        x*x*s.exp(x), (x, -s.oo, 0), tolerance=tolerance, precision=16,
    )
    _check(left, (Fraction(2), Fraction(2)), tolerance)
    anchored = s.certified_improper_integral(
        s.exp(3-x), (x, 3, s.oo), tolerance=tolerance, precision=16,
    )
    _check(anchored, (Fraction(1), Fraction(1)), tolerance)


def test_higher_degree_polynomial_exponent_has_a_proved_tail():
    x = s.Symbol("quartic_exponential_tail")
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        4*x**3*s.exp(-x**4), (x, 0, s.oo), tolerance=tolerance, precision=16,
    )
    _check(receipt, (Fraction(1), Fraction(1)), tolerance)


@pytest.mark.parametrize("location", ["amplitude", "exponent", "zero_amplitude"])
def test_cancelled_held_poles_remain_obligations_of_every_original_factor(location):
    x = s.Symbol("held_exponential_pole")
    hole = s.Mul(x-2, s.Pow(x-2, -1, evaluate=False), evaluate=False)
    if location == "exponent":
        source = s.exp(s.Add(-x, hole, evaluate=False), evaluate=False)
    elif location == "zero_amplitude":
        source = s.Mul(0, hole, s.exp(-x), evaluate=False)
    else:
        source = s.Mul(hole, s.exp(-x), evaluate=False)
    with pytest.raises(ValueError):
        s.certified_improper_integral(source, (x, 0, s.oo))


@pytest.mark.parametrize("kind", ["growing", "wrong_infinity", "odd_whole_line", "rational_exponent"])
def test_unproved_decay_and_unsupported_exponents_never_publish_a_receipt(kind):
    x = s.Symbol("unsupported_exponential_tail")
    source, limits = {
        "growing": (s.exp(x*x), (x, 0, s.oo)),
        "wrong_infinity": (s.exp(-x), (x, -s.oo, 0)),
        "odd_whole_line": (s.exp(-x**3), (x, -s.oo, s.oo)),
        "rational_exponent": (s.exp(-1/x)/(1+x*x), (x, 1, s.oo)),
    }[kind]
    with pytest.raises(ValueError):
        s.certified_improper_integral(source, limits)


def test_exponential_accuracy_failure_cannot_become_an_accepted_tail():
    x = s.Symbol("exponential_accuracy_refusal")
    with pytest.raises(ValueError):
        s.certified_improper_integral(
            s.exp(-x*x), (x, 0, s.oo), tolerance=Fraction(1, 10**30),
            max_intervals=1,
        )


def test_undefined_function_named_exp_cannot_acquire_the_builtin_tail_proof():
    x = s.Symbol("closed_exponential_tail")
    with pytest.raises(NotImplementedError):
        s.certified_improper_integral(s.Function("exp")(-x), (x, 0, s.oo))


@pytest.mark.parametrize("limit", ["max_steps", "max_memory_bytes", "max_allocations"])
def test_exponential_requests_observe_the_callers_original_budget(limit):
    x = s.Symbol("exponential_budget_refusal")
    options = dict(max_steps=1 << 45, max_memory_bytes=1 << 40, max_allocations=1 << 30)
    options[limit] = 0
    with pytest.raises(s.EvaluationBudgetExceeded):
        s.certified_improper_integral(s.exp(-x*x), (x, 0, s.oo), budget=s.EvaluationBudget(**options))


def test_precancelled_exponential_request_cannot_publish():
    x = s.Symbol("exponential_cancellation")
    budget = s.EvaluationBudget()
    budget.cancel()
    with pytest.raises(s.EvaluationCancelled):
        s.certified_improper_integral(s.exp(-x*x), (x, 0, s.oo), budget=budget)
