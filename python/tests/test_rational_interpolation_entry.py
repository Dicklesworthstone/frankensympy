"""Public rational interpolation profiles, aliases, and dispatch behavior."""

import pytest
import sympy as sp
from sympy.polys.polyerrors import OptionError

NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked rational interpolation")
x = sp.Symbol("rational_sample_axis")
CASES = (
    ([(0, 1), (1, sp.Rational(1, 2)), (2, sp.Rational(1, 3))], 0, 1/(x + 1)),
    ([(0, 0), (1, sp.Rational(1, 2)), (2, sp.Rational(2, 3))], 1, x/(x + 1)),
    ([(0, 0), (1, 1), (2, 4)], 1, -2*x/(x - 3)),
    ([(0, sp.Rational(1, 3)), (1, sp.Rational(5, 12)), (2, sp.Rational(4, 9))],
     1, (x/2 + sp.Rational(1, 3))/(x + 1)),
    ([(0, 0), (1, 1), (2, 4)], 2, x**2),
    ([(0, 3), (1, 3), (2, 3)], 0, sp.Integer(3)),
    ([(0, 0), (1, 0), (2, 0)], 0, sp.Integer(0)),
    ([(0, -2)], 0, sp.Integer(-2)),
    ([(1, -210), (2, -35), (3, 105), (4, 231), (5, 350), (6, 465)],
     2, (105*x**2 - 525)/(x + 1)),
)


def equivalent(left, right):
    a, b = left.as_numer_denom()
    c, d = right.as_numer_denom()
    return sp.expand(a*d - b*c) == 0


@pytest.mark.parametrize("data,degree,expected", CASES)
@pytest.mark.parametrize("container", (list, tuple))
@pytest.mark.parametrize("row_type", (list, tuple))
def test_profile_exact_function_and_every_original_sample(data, degree, expected, container, row_type):
    samples = container(row_type(row) for row in data)
    result = sp.rational_interpolate(samples, degree, x)
    assert isinstance(result, sp.Expr)
    assert equivalent(result, expected)
    numerator, denominator = result.as_numer_denom()
    for node, value in data:
        assert denominator.subs(x, node) != 0
        assert sp.cancel(result.subs(x, node) - value) == 0


@pytest.mark.parametrize("target", (sp.Symbol("rational_sample_other"),
    sp.Symbol("rational_sample_assumed", positive=True), sp.Dummy("rational_sample_dummy")))
@pytest.mark.parametrize("style", ("positional", "keyword"))
def test_profile_target_identity_and_call_styles(target, style):
    data = [(0, 1), (1, sp.Rational(1, 2)), (2, sp.Rational(1, 3))]
    result = (sp.rational_interpolate(data, 0, target) if style == "positional"
              else sp.rational_interpolate(data=data, degnum=0, X=target))
    assert result.free_symbols == {target}
    assert equivalent(result, 1/(target + 1))


def test_profile_default_symbol_matches_standard_signature():
    result = sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)
    assert equivalent(result, 1/(sp.Symbol("x") + 1))


@pytest.mark.parametrize("degree", (2, 3, 20))
def test_profile_too_few_values_has_standard_option_error(degree):
    with pytest.raises(OptionError):
        sp.rational_interpolate([(0, 1), (1, 2)], degree, x)


def test_profile_public_aliases_and_option_error_identity():
    from sympy.polys import rational_interpolate
    from sympy.polys.polyfuncs import rational_interpolate as implementation
    from sympy.polys import OptionError as polys_error
    assert sp.rational_interpolate is rational_interpolate is implementation
    assert sp.OptionError is polys_error is OptionError


@native_only
def test_public_wrapper_propagates_checked_failure_without_retry(monkeypatch):
    from sympy.polys import _rational_interpolation
    error = RuntimeError("rational interpolation verification refused")
    calls = []

    def refuse(*args, **kwargs):
        calls.append((args, kwargs))
        raise error

    monkeypatch.setattr(_rational_interpolation, "rational_interpolate_entry", refuse)
    data = [(0, 1), (1, 2)]
    with pytest.raises(RuntimeError) as caught:
        sp.rational_interpolate(data, 0, x)
    assert caught.value is error
    assert len(calls) == 1 and calls[0][0][0] is data
