"""Exact higher-degree complex roots assembled from independently checked factors.

Decimal radical identities supply reference values independently of the native
factorizer, RUR construction and component rounding algorithms.
"""

from decimal import Decimal, localcontext

import pytest
import sympy as s
from sympy.core import _ExactDecimalFloat, _native, _native_expr


def components(root):
    return tuple(Decimal(str(value)) for value in root.as_real_imag())


def quadratic_reference(exponents, digits):
    with localcontext() as context:
        context.prec = digits
        magnitudes = [Decimal(value).sqrt() for value in (1, 2, 3)]
    return [
        (Decimal(0), magnitude.copy_negate() if negative else magnitude)
        for negative, order in ((True, (2, 1, 0)), (False, (0, 1, 2)))
        for index in order
        for magnitude in [magnitudes[index]]
        for _ in range(exponents[index])
    ]


@pytest.mark.parametrize("digits", [30, 70])
@pytest.mark.parametrize("method", [False, True])
def test_six_nonreal_roots_have_independently_rounded_components(digits, method):
    x = s.Symbol("six_nonreal_roots")
    polynomial = s.Poly((x*x+1)*(x*x+2)*(x*x+3), x)
    roots = polynomial.nroots(n=digits) if method else s.nroots(polynomial, n=digits)
    assert [components(root) for root in roots] == quadratic_reference((1, 1, 1), digits)
    for root in roots:
        real, imaginary = root.as_real_imag()
        assert real is s.S.Zero
        assert type(imaginary) is _ExactDecimalFloat
        assert imaginary.dps == digits


@pytest.mark.parametrize("exponents", [(2, 3, 2), (16, 8, 8)])
@pytest.mark.parametrize("cleanup", [False, True])
def test_all_original_multiplicities_survive_factorwise_degree_64(exponents, cleanup):
    x = s.Dummy("factorwise_multiplicities")
    a, b, c = exponents
    source = (x*x+1)**a * (x*x+2)**b * (x*x+3)**c
    roots = s.PurePoly(source, x).nroots(n=40, cleanup=cleanup)
    assert len(roots) == 2*sum(exponents)
    assert [components(root) for root in roots] == quadratic_reference(exponents, 40)


def test_reducible_quintic_has_all_five_roots_at_requested_precision():
    x = s.Symbol("reducible_quintic")
    roots = s.nroots((x-2)*(x*x+1)*(x*x+2), n=40)
    with localcontext() as context:
        context.prec = 40
        magnitude = Decimal(2).sqrt()
    assert [components(root) for root in roots] == [
        (Decimal(2), Decimal(0)),
        (Decimal(0), magnitude.copy_negate()),
        (Decimal(0), Decimal(-1)), (Decimal(0), Decimal(1)),
        (Decimal(0), magnitude),
    ]


def test_factorwise_nested_rur_budget_failure_publishes_no_partial_roots(monkeypatch):
    import sympy.core as core

    x = s.Symbol("factorwise_rur_bound")

    def forbidden(*args, **kwargs):
        raise AssertionError("a failed factor published partial decimal roots")

    monkeypatch.setattr(core, "_format_decimal", forbidden)
    # The cyclotomic quartic reaches the existing FGLM limit. Preserve that
    # bounded refusal even though the full input now factors into small pieces.
    with pytest.raises(ValueError, match="budget exhausted"):
        s.nroots(x**5+1, n=40)


def test_real_linear_root_precedes_quartic_conjugates():
    x = s.Symbol("mixed_factorwise_roots")
    roots = s.nroots((x-2)*(x**4+1), n=40)
    with localcontext() as context:
        context.prec = 80
        magnitude = Decimal(2).sqrt()/2
        context.prec = 40
        magnitude = +magnitude
    negative = magnitude.copy_negate()
    assert [components(root) for root in roots] == [
        (Decimal(2), Decimal(0)),
        (negative, negative), (negative, magnitude),
        (magnitude, negative), (magnitude, magnitude),
    ]


def test_nonmonic_rational_input_keeps_distinct_factor_scales():
    x = s.Symbol("nonmonic_factorwise_roots")
    source = -(3*x*x+1)*(2*x*x+1)*(x*x+1)/7
    roots = s.Poly(source, x, domain="QQ").nroots(n=40)
    with localcontext() as context:
        context.prec = 80
        magnitudes = [Decimal(1), 1/Decimal(2).sqrt(), 1/Decimal(3).sqrt()]
        context.prec = 40
        magnitudes = [+value for value in magnitudes]
    expected = [(Decimal(0), value.copy_negate()) for value in magnitudes]
    expected.extend((Decimal(0), value) for value in reversed(magnitudes))
    assert [components(root) for root in roots] == expected


def test_factorwise_nroots_does_not_select_binary64_fallback(monkeypatch):
    x = s.Symbol("exact_factorwise_only")

    def forbidden(*args, **kwargs):
        raise AssertionError("factorwise complex roots selected binary64")

    monkeypatch.setattr(s, "_numeric_poly_roots", forbidden)
    monkeypatch.setattr(s, "_nroots_coefficients", forbidden)
    roots = s.nroots((x*x+1)*(x*x+2)*(x*x+3), n=45)
    assert [components(root) for root in roots] == quadratic_reference((1, 1, 1), 45)


def test_factorwise_coefficient_admission_retains_the_wider_unsplit_lane():
    scale = 1 << 2048
    values = [_native_expr(s.Integer(scale*value)) for value in (6, 0, 11, 0, 6, 0, 1)]
    with pytest.raises(ValueError, match="factorwise input coefficient exceeds 2048 bits"):
        _native.complex_roots_decimal_native(values, 30)
    quadratic = [_native_expr(s.Integer(scale*value)) for value in (1, 0, 1)]
    result = _native.complex_roots_decimal_native(quadratic, 30)
    assert [(Decimal(real), Decimal(imaginary), multiplicity)
            for real, imaginary, multiplicity in result] == [
        (Decimal(0), Decimal(-1), 1), (Decimal(0), Decimal(1), 1),
    ]
