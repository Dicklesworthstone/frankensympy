"""Complete high-degree root decimals, including independently checked multiplicity.

The main oracle is a Decimal Newton recurrence and exact fifth-root-of-unity
radical identities. It does not call another polynomial solver or the native
generator/verifier whose answers it checks.
"""

from decimal import Decimal, localcontext

import pytest
import sympy as s
import sympy.core as core
from sympy.core import _ExactDecimalFloat, _native, _native_expr


def _components(value):
    return tuple(Decimal(str(part)) for part in value.as_real_imag())


def _quintic_reference(digits, *, shift=0, divisor=1, multiplicity=1):
    with localcontext() as context:
        context.prec = digits + 50
        radius = Decimal(1)
        for _ in range(20):
            radius = (4 * radius + 2 / radius**4) / 5
        root_five = Decimal(5).sqrt()
        small_real = -radius * (1 + root_five) / 4
        large_real = radius * (root_five - 1) / 4
        small_imaginary = radius * (10 - 2 * root_five).sqrt() / 4
        large_imaginary = radius * (10 + 2 * root_five).sqrt() / 4
        values = [
            (radius, Decimal(0)),
            (small_real, -small_imaginary), (small_real, small_imaginary),
            (large_real, -large_imaginary), (large_real, large_imaginary),
        ]
        values = [((real + shift) / divisor, imaginary / divisor)
                  for real, imaginary in values]
        context.prec = digits
        return [(+real, +imaginary) for real, imaginary in values
                for _ in range(multiplicity)]


@pytest.mark.parametrize("digits", [30, 70])
@pytest.mark.parametrize("method", [False, True])
def test_irreducible_quintic_has_all_five_correctly_rounded_roots(digits, method):
    x = s.Symbol("higher_degree_quintic")
    polynomial = s.Poly(x**5 - 2, x)
    roots = polynomial.nroots(n=digits) if method else s.nroots(polynomial, n=digits)
    assert [_components(root) for root in roots] == _quintic_reference(digits)
    assert type(roots[0]) is _ExactDecimalFloat
    assert roots[0].dps == digits
    for root in roots[1:]:
        real, imaginary = root.as_real_imag()
        assert type(real) is type(imaginary) is _ExactDecimalFloat
        assert real.dps == imaginary.dps == digits


def test_shifted_nonmonic_rational_quintic_preserves_source_coefficients():
    x = s.Dummy("translated_quintic")
    source = s.PurePoly(((3*x - 2)**5 - 2)/7, x, domain="QQ")
    roots = source.nroots(n=45)
    assert [_components(root) for root in roots] == _quintic_reference(
        45, shift=2, divisor=3,
    )


@pytest.mark.parametrize("cleanup", [False, True])
def test_repeated_irreducible_roots_retain_all_original_multiplicities(cleanup):
    x = s.Symbol("repeated_irreducible_quintic")
    roots = s.nroots((x**5 - 2)**2, n=35, cleanup=cleanup)
    assert len(roots) == 10
    assert [_components(root) for root in roots] == _quintic_reference(35, multiplicity=2)


def test_mixed_multiplicities_preserve_exact_imaginary_axes_and_display_order():
    x = s.Symbol("mixed_higher_degree_multiplicity")
    roots = s.nroots((x**5 - 2)**2 * (x*x + 1)**3, n=35)
    expected = _quintic_reference(35, multiplicity=2)
    expected += [(Decimal(0), Decimal(sign)) for sign in (-1, 1) for _ in range(3)]
    expected.sort(key=lambda pair: (pair[1] != 0, pair[0], pair[1]))
    assert [_components(root) for root in roots] == expected
    assert sum(root.as_real_imag()[0] is s.S.Zero for root in roots) == 6


def test_native_higher_degree_decimals_cover_the_original_source_degree():
    values = [_native_expr(s.Integer(value)) for value in (-2, 0, 0, 0, 0, 1)]
    rows = _native.complex_roots_decimal_native(values, 40)
    assert sum(multiplicity for _, _, multiplicity in rows) == 5
    assert [(Decimal(real), Decimal(imaginary))
            for real, imaginary, multiplicity in rows for _ in range(multiplicity)] == (
        _quintic_reference(40)
    )


def test_higher_degree_values_do_not_use_binary64_output_or_cleanup(monkeypatch):
    x = s.Symbol("checked_higher_degree_only")

    def forbidden(*args, **kwargs):
        raise AssertionError("high-precision roots selected binary64 output")

    monkeypatch.setattr(s, "_numeric_poly_roots", forbidden)
    monkeypatch.setattr(s, "_nroots_coefficients", forbidden)
    roots = s.nroots(x**5 - 2, n=40, cleanup=False)
    assert [_components(root) for root in roots] == _quintic_reference(40)


def test_higher_degree_native_interface_replacement_refuses_before_execution(monkeypatch):
    x = s.Symbol("higher_degree_closed_native_owner")
    calls = []

    def replaced(*args, **kwargs):
        calls.append(True)
        raise AssertionError("replaced native root implementation ran")

    monkeypatch.setattr(_native, "complex_roots_decimal_native", replaced)
    with pytest.raises(TypeError, match="original native root interfaces"):
        s.nroots(x**5 - 2, n=40)
    assert calls == []


def test_higher_degree_decimal_assembly_owner_is_checked_before_publication(monkeypatch):
    x = s.Symbol("higher_degree_closed_decimal_owner")

    def forbidden(*args, **kwargs):
        raise AssertionError("replaced decimal assembler ran")

    monkeypatch.setattr(core, "_assemble_decimal_pair", forbidden)
    with pytest.raises(TypeError, match="original complex decimal assembly"):
        s.nroots(x**5 - 2, n=40)
