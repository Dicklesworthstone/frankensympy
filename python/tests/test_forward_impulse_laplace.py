"""Unilateral distribution pairing, ordinary tails, and exact support boundaries."""

import pytest
import sympy as sp


def assert_equal(actual, expected):
    assert sp.expand(actual - expected) == 0


@pytest.mark.parametrize("order", [0, 1, 2, 5, 16, 32])
def test_delayed_impulses_round_trip_through_both_public_transforms(order):
    t, s = sp.symbols("impulse_t impulse_s")
    for delay in (0, sp.Rational(3, 2)):
        expected = s**order * sp.exp(-delay*s)
        impulse = sp.inverse_laplace_transform(expected, s, t)
        transform, abscissa, condition = sp.laplace_transform(impulse, t, s)
        assert_equal(transform, expected)
        assert abscissa == -sp.oo and condition is True
        assert_equal(sp.LaplaceTransform(impulse, t, s).doit(), expected)


@pytest.mark.parametrize("slope", [-3, -1, sp.Rational(2, 3), 2])
@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_weighted_affine_impulses_agree_with_test_function_pairing(slope, order):
    t, s = sp.symbols("weighted_impulse_t weighted_impulse_s")
    b = sp.Rational(1, 2)
    weight = t**3 - 2*t + 4
    impulse = sp.DiracDelta(slope*(t-b), order)
    expected = ((-1)**order * sp.diff(weight*sp.exp(-s*t), t, order).subs(t, b)
                / (abs(slope) * slope**order))
    assert_equal(sp.laplace_transform(weight*impulse, t, s, noconds=True), expected)


def test_negative_support_zero_order_boundary_and_ordinary_growth():
    t, s = sp.symbols("unilateral_t unilateral_s")
    assert sp.laplace_transform((t-3)*sp.DiracDelta(t+2, 2), t, s) == (0, -sp.oo, True)
    assert sp.laplace_transform(t*sp.DiracDelta(t, 1), t, s) == (-1, -sp.oo, True)
    source = sp.exp(-2*t) + sp.DiracDelta(t, 1) + sp.DiracDelta(t-1)
    result, abscissa, condition = sp.laplace_transform(source, t, s)
    assert_equal(result, 1/(s+2) + s + sp.exp(-s))
    assert abscissa == -2 and condition is True


def test_unsupported_products_and_singular_weights_remain_unevaluated():
    t, s = sp.symbols("original_impulse_t original_impulse_s")
    for source in (sp.DiracDelta(t-1)*sp.DiracDelta(t-2),
                   sp.DiracDelta(t-1)/(t-1), sp.DiracDelta(t**2-1)):
        result = sp.laplace_transform(source, t, s, noconds=True)
        assert isinstance(result, sp.LaplaceTransform)
        assert result.args == (source, t, s)


def test_identity_and_order_limits_at_public_entry():
    t = sp.Dummy("axis")
    s = sp.Dummy("axis")
    result = sp.laplace_transform(sp.DiracDelta(t-1, 3), t, s, noconds=True)
    assert result.free_symbols == {s}
    assert_equal(result, sp.exp(-s)*s**3)
    with pytest.raises(ValueError, match="order"):
        sp.laplace_transform(sp.DiracDelta(t-1, 33), t, s)
