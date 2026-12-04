"""Polynomial-weighted Gaussian Fourier integrals through the actual native path."""

import math

import pytest
import sympy as s


def equal(actual, expected):
    assert s.simplify(s.expand(actual - expected)) == 0


def operation(inverse):
    return s.inverse_fourier_transform if inverse else s.fourier_transform


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_first_four_exact_gaussian_moments(degree, inverse):
    x, k = s.symbols("weighted_fourier_x weighted_fourier_k")
    z = -k if inverse else k
    coefficients = {
        1: -s.I*s.pi*z,
        2: s.Rational(1, 2)-s.pi**2*z**2,
        3: s.I*s.pi**3*z**3-3*s.I*s.pi*z/2,
        4: s.pi**4*z**4-3*s.pi**2*z**2+s.Rational(3, 4),
    }
    expected = coefficients[degree]*s.sqrt(s.pi)*s.exp(-s.pi**2*k**2)
    equal(operation(inverse)(x**degree*s.exp(-x*x), x, k), expected)


@pytest.mark.parametrize("inverse", [False, True])
def test_translated_mixed_weight_retains_complex_cross_moments(inverse):
    x, k = s.symbols("weighted_translated_x weighted_translated_k")
    sign = 1 if inverse else -1
    source = (x*x+2*x-1)*s.exp(-2*x*x+3*x+1)
    expected = (
        (s.Rational(21, 16)+sign*7*s.I*s.pi*k/4-s.pi**2*k*k/4)
        * s.sqrt(s.pi/2)
        * s.exp(s.Rational(17, 8)-s.pi**2*k*k/2)
        * s.exp(sign*3*s.I*s.pi*k/2)
    )
    equal(operation(inverse)(source, x, k), expected)


@pytest.mark.parametrize("degree", [0, 1, 2, 5, 8, 13, 16])
def test_full_degree_envelope_has_exact_centered_masses(degree):
    x, k = s.symbols("weighted_mass_x weighted_mass_k")
    numerator = math.prod(range(1, degree, 2)) if degree % 2 == 0 else 0
    expected = s.Rational(numerator, 4**(degree//2))*s.sqrt(s.pi/2)
    actual = s.fourier_transform(x**degree*s.exp(-2*x*x), x, k)
    equal(actual.subs(k, 0), expected)


@pytest.mark.parametrize("inverse", [False, True])
def test_held_nested_factors_and_finite_linearity(inverse):
    x, k = s.symbols("weighted_held_x weighted_held_k")
    source = s.Mul(
        2,
        s.Mul(x+1, s.Mul(3*x-2, s.exp(-x*x), evaluate=False), evaluate=False),
        evaluate=False,
    )
    call = operation(inverse)
    expected = call((6*x*x+2*x-4)*s.exp(-x*x), x, k)
    equal(call(source, x, k), expected)
    total = call(x*x*s.exp(-x*x)+3*s.exp(-s.Abs(x)), x, k)
    equal(total, call(x*x*s.exp(-x*x), x, k)+3*call(s.exp(-s.Abs(x)), x, k))


@pytest.mark.parametrize("inverse", [False, True])
def test_frequency_derivative_uses_the_requested_kernel(inverse):
    x, k = s.symbols("weighted_derivative_x weighted_derivative_k")
    call = operation(inverse)
    sign = 1 if inverse else -1
    first = call(x*s.exp(-2*x*x+3*x+1), x, k)
    second = call(x*x*s.exp(-2*x*x+3*x+1), x, k)
    equal(s.diff(first, k), sign*2*s.pi*s.I*second)


@pytest.mark.parametrize("inverse", [False, True])
def test_output_reuses_distinct_same_name_coordinate_owners(inverse):
    x = s.Dummy("weighted_same")
    k = s.Dummy("weighted_same")
    value = operation(inverse)((x*x+x)*s.exp(-x*x), x, k)
    assert value.free_symbols == {k}
    assert next(iter(value.free_symbols)) is k


@pytest.mark.parametrize("inverse", [False, True])
def test_gaussian_continuation_needs_no_real_frequency_condition(inverse):
    x = s.Symbol("weighted_entire_x")
    k = s.Symbol("weighted_entire_k", imaginary=True)
    value, condition = operation(inverse)(x*s.exp(-x*x), x, k, noconds=False)
    sign = 1 if inverse else -1
    equal(value, sign*s.I*s.pi*k*s.sqrt(s.pi)*s.exp(-s.pi**2*k*k))
    assert condition is True


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("kind", ["growing", "parameter", "pole", "oscillatory", "absolute"])
def test_outside_weight_grammar_keeps_the_original_source(kind, inverse):
    x, k, a = s.symbols("weighted_refused_x weighted_refused_k weighted_refused_a")
    source = {
        "growing": x*s.exp(x*x),
        "parameter": (x+a)*s.exp(-x*x),
        "pole": s.Mul(x, s.Pow(x, -1, evaluate=False), s.exp(-x*x), evaluate=False),
        "oscillatory": s.sin(x)*s.exp(-x*x),
        "absolute": s.Abs(x)*s.exp(-x*x),
    }[kind]
    result = operation(inverse)(source, x, k)
    expected_type = s.InverseFourierTransform if inverse else s.FourierTransform
    assert type(result) is expected_type
    assert result.args[0] is source


@pytest.mark.parametrize("inverse", [False, True])
def test_held_zero_weight_preserves_original_domain_and_decay(inverse):
    x, k = s.symbols("weighted_zero_x weighted_zero_k")
    call = operation(inverse)
    source = s.Mul(0, x, s.exp(x*x), evaluate=False)
    result = call(source, x, k)
    expected_type = s.InverseFourierTransform if inverse else s.FourierTransform
    assert type(result) is expected_type
    assert result.args[0] is source
    invalid = s.Mul(0, s.Pow(0, -1, evaluate=False), x, s.exp(-x*x), evaluate=False)
    with pytest.raises(ValueError):
        call(invalid, x, k)
    valid = s.Mul(0, x, s.exp(-x*x), evaluate=False)
    assert call(valid, x, k) == 0


@pytest.mark.parametrize("inverse", [False, True])
def test_large_original_power_is_a_terminal_refusal(inverse):
    x, k = s.symbols("weighted_bound_x weighted_bound_k")
    source = s.Mul(s.Pow(x, 17, evaluate=False), s.exp(-x*x), evaluate=False)
    with pytest.raises(ValueError):
        operation(inverse)(source, x, k)

