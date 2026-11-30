"""The unilateral lower limit clips activations before zero. Table inputs are typed."""

import pytest
import sympy as sp


@pytest.mark.parametrize("slope,cut", [(1, -3), (2, -1), (3, 0), (2, 3), (sp.Rational(1, 2), 2)])
def test_affine_lower_steps_clip_the_time_ray(slope, cut):
    t, s = sp.symbols("step_t step_s")
    start = max(cut, 0)
    source = sp.Heaviside(slope*(t-cut))*(t+1)
    expected = sp.exp(-start*s)*((start+1)/s+1/s**2)
    value, abscissa, condition = sp.laplace_transform(source, t, s)
    assert sp.expand(value - expected) == 0
    assert abscissa == 0 and condition is True


def test_multiple_lower_gates_start_at_the_last_activation():
    t, s = sp.symbols("two_gates_t two_gates_s")
    gates = sp.Heaviside(2*t+1)*sp.Heaviside(t-1)*sp.Heaviside(3*t-6)
    assert sp.laplace_transform(gates, t, s) == (sp.exp(-2*s)/s, 0, True)


def test_unknown_shift_preserves_the_whole_source():
    t, s, a = sp.symbols("conditional_t conditional_s conditional_a", real=True)
    source = 1 + sp.Heaviside(t-a)
    result = sp.laplace_transform(source, t, s, noconds=True)
    assert type(result) is sp.LaplaceTransform
    assert result.args == (source, t, s)


def test_table_keeps_distinct_typed_variables_and_parameters():
    t = sp.Dummy("same")
    s = sp.Dummy("same")
    a = sp.Symbol("same", positive=True)
    value = sp.laplace_transform(sp.exp(a*t), t, s, noconds=True)
    assert value.free_symbols == {s, a}
    assert sp.expand((s - a)*value) == 1
    with pytest.raises(ValueError, match="transform variable"):
        sp.laplace_transform(sp.exp(s*t), t, s)


def test_improper_delayed_inverse_round_trips_with_its_regular_tail():
    t, s = sp.symbols("mixed_time mixed_frequency")
    source = sp.exp(-s)*s**2/(s+1)
    inverse = sp.inverse_laplace_transform(source, s, t)
    assert inverse.has(sp.DiracDelta) and inverse.has(sp.Heaviside)
    restored, abscissa, condition = sp.laplace_transform(inverse, t, s)
    assert sp.expand((s+1)*restored - sp.exp(-s)*s**2) == 0
    assert (abscissa, condition) == (-1, True)


def test_jump_value_cannot_be_discarded_on_impulse_support():
    t, s = sp.symbols("jump_t jump_s")
    source = sp.Heaviside(t-1)*sp.DiracDelta(t-1)
    result = sp.laplace_transform(source, t, s, noconds=True)
    assert type(result) is sp.LaplaceTransform and result.args == (source, t, s)
