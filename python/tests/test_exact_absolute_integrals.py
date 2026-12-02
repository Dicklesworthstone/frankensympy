"""Exact finite real integrals of polynomially weighted absolute values."""

import pytest
import sympy as s


@pytest.mark.parametrize("reverse", [False, True])
def test_irrational_corners_through_integrate_and_integral(reverse):
    x = s.Symbol("absolute_quadratic_coordinate", real=True)
    bounds = (x, 2, -2) if reverse else (x, -2, 2)
    # There are two interior roots; the signed integral alone is -8/3.
    expected = (16 * s.sqrt(2) - 8) / 3
    if reverse:
        expected = -expected
    source = s.Abs(x**2 - 2)
    for result in (s.integrate(source, bounds), s.Integral(source, bounds).doit()):
        assert s.simplify(s.expand(result - expected)) == 0


def test_linear_combination_and_negative_polynomial_weight():
    x = s.Symbol("absolute_weight_coordinate", real=True)
    source = x**2 + s.Abs(x - 1) - 2*x*s.Abs(x)
    assert s.integrate(source, (x, -1, 2)) == s.Rational(5, 6)
