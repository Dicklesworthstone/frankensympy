"""Exact radial Hankel profiles through the actual native extension.

The defining base integral is DLMF 10.22.51, with measure r dr and angular
kernel J_n(k*r). Complete finite polynomial/Gaussian coefficient maps are
compared below; sampled values and generic simplify/expand are not the
identity oracle. Independent exact inverse round trips cover both bounds.
"""

from fractions import Fraction

import pytest
import sympy as s
from sympy.core import Basic, _native, _native_expr, _symbol_binding, _wrap
from sympy.integrals import transforms as transform_module
from sympy.integrals.transforms import IntegralTransformError


DIRECTIONS = [
    (s.hankel_transform, s.HankelTransform),
    (s.inverse_hankel_transform, s.InverseHankelTransform),
]


def _add(target, key, value):
    value += target.get(key, Fraction(0))
    if value:
        target[key] = value
    else:
        target.pop(key, None)


def _multiply(left, right):
    result = {}
    for (a, p), first in left.items():
        for (b, q), second in right.items():
            _add(result, (a + b, p + q), first * second)
    return result


def _profile(expression, coordinate):
    """Interpret an entire polynomial/Gaussian result over QQ exactly."""
    if isinstance(expression, (s.Integer, s.Rational)):
        value = Fraction(int(expression.p), int(expression.q))
        return {(Fraction(0), 0): value} if value else {}
    if expression == coordinate:
        return {(Fraction(0), 1): Fraction(1)}
    if type(expression) is s.Add:
        result = {}
        for child in expression.args:
            for key, value in _profile(child, coordinate).items():
                _add(result, key, value)
        return result
    if type(expression) is s.Mul:
        result = {(Fraction(0), 0): Fraction(1)}
        for child in expression.args:
            result = _multiply(result, _profile(child, coordinate))
        return result
    if type(expression) is s.Pow:
        base, exponent = expression.args
        assert isinstance(exponent, s.Integer)
        power = int(exponent)
        base = _profile(base, coordinate)
        if power < 0:
            assert set(base) == {(Fraction(0), 0)}
            return {(Fraction(0), 0): base[(Fraction(0), 0)] ** power}
        result = {(Fraction(0), 0): Fraction(1)}
        for _ in range(power):
            result = _multiply(result, base)
        return result
    if type(expression) is s.exp:
        argument = _profile(expression.args[0], coordinate)
        assert all(a == 0 and p == 2 for a, p in argument)
        decay = -argument.get((Fraction(0), 2), Fraction(0))
        return {(decay, 0): Fraction(1)}
    raise AssertionError(f"unexpected generated expression class: {type(expression)}")


def equal(actual, expected, coordinate):
    assert _profile(actual, coordinate) == _profile(expected, coordinate)


@pytest.mark.parametrize("transform,held", DIRECTIONS)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 8, 16])
@pytest.mark.parametrize("rate", [s.Integer(1), s.Integer(2), s.Rational(1, 3)])
def test_base_gaussians_fix_order_measure_and_angular_normalization(transform, held, order, rate):
    r, k = s.symbols("hankel_base_r hankel_base_k")
    source = r**order * s.exp(-rate*r*r)
    actual = transform(source, r, k, order)
    expected = k**order * s.exp(-k*k/(4*rate)) / (2*rate)**(order+1)
    assert type(actual) is not held
    equal(actual, expected, k)
    assert actual.free_symbols == {k}
    assert next(iter(actual.free_symbols)) is k


@pytest.mark.parametrize("transform,held", DIRECTIONS)
@pytest.mark.parametrize("order,moment", [(0, 1), (0, 2), (1, 1), (2, 1)])
def test_radial_moments_have_independent_closed_coefficients(transform, held, order, moment):
    r, k = s.symbols("hankel_moment_r hankel_moment_k")
    source = r**(order+2*moment) * s.exp(-2*r*r)
    formulas = {
        (0, 1): (8-k*k)/64,
        (0, 2): (128-32*k*k+k**4)/1024,
        (1, 1): k*(16-k*k)/256,
        (2, 1): k*k*(24-k*k)/1024,
    }
    equal(transform(source, r, k, order), formulas[order, moment]*s.exp(-k*k/8), k)


@pytest.mark.parametrize("order,moment,rate", [
    (0, 0, 1), (0, 4, 2), (1, 3, s.Rational(1, 3)),
    (3, 5, s.Rational(3, 2)), (8, 8, 1),
    (16, 0, 2), (0, 16, 1), (16, 16, 1),
])
def test_exact_inverse_round_trips_include_both_envelope_bounds(order, moment, rate):
    r, k = s.symbols("hankel_roundtrip_r hankel_roundtrip_k")
    source = r**(order+2*moment) * s.exp(-rate*r*r)
    forward = s.hankel_transform(source, r, k, order)
    inverse = s.inverse_hankel_transform(forward, k, r, order)
    equal(inverse, source, r)
    reverse_first = s.inverse_hankel_transform(source, r, k, order)
    equal(s.hankel_transform(reverse_first, k, r, order), source, r)


def test_finite_linearity_and_factored_products_preserve_every_gaussian():
    r, k = s.symbols("hankel_linear_r hankel_linear_k")
    source = ((2*r*r-3*r**4+s.Rational(5, 7)*r**10)*s.exp(-s.Rational(3, 2)*r*r)
              + r*r*s.exp(-r*r/3))
    actual = s.hankel_transform(source, r, k, 2)
    equal(s.inverse_hankel_transform(actual, k, r, 2), source, r)
    held = s.Mul((1+r*r)*(1-2*r*r), r**3, s.exp(-r*r), s.exp(-2*r*r), evaluate=False)
    expanded_source = (r**3-r**5-2*r**7)*s.exp(-3*r*r)
    equal(s.hankel_transform(held, r, k, 3),
          s.hankel_transform(expanded_source, r, k, 3), k)


@pytest.mark.parametrize("transform,held", DIRECTIONS)
@pytest.mark.parametrize("imaginary", [False, True])
def test_conditions_hints_and_held_doit_keep_entire_outputs(transform, held, imaginary):
    r = s.Symbol("hankel_conditions_r")
    k = (s.Symbol("hankel_conditions_k", imaginary=True) if imaginary
         else s.Symbol("hankel_conditions_k"))
    source = r*r*s.exp(-r*r)
    result = transform(source, r, k, 2, noconds=False)
    assert type(result) is tuple and len(result) == 2 and result[1] is s.true
    equal(result[0], k*k*s.exp(-k*k/4)/8, k)
    equal(transform(source, r, k, 2, simplify=False), result[0], k)
    equal(held(source, r, k, 2).doit(), result[0], k)
    assert transform(0, r, k, 2, noconds=False) == (s.Integer(0), s.true)


@pytest.mark.parametrize("transform,held", DIRECTIONS)
def test_unsupported_inputs_preserve_original_transform_without_false_conditions(transform, held):
    r, k, a = s.symbols("hankel_unsupported_r hankel_unsupported_k hankel_unsupported_a")
    sources = [
        (s.Integer(1), 0), (s.exp(r*r), 0), (s.exp(-a*r*r), 0),
        (s.exp(-r*r+r), 0), (r*s.exp(-r*r), 0), (s.exp(-r*r), 1),
        (r**34*s.exp(-r*r), 0), (s.exp(-r*r), -1),
        (s.exp(-r*r), s.Rational(1, 2)), (r**17*s.exp(-r*r), 17),
        (s.exp(-r*r)+s.sin(r), 0), (s.Float("0.125"), 0),
        (s.exp(-r*r), s.Float("0.0")), (s.exp(-r*r), a),
    ]
    for source, order in sources:
        for noconds in [False, True]:
            result = transform(source, r, k, order, noconds=noconds)
            assert type(result) is held
            assert result.args[0] is source
            assert result.args[1] is r and result.args[2] is k
        with pytest.raises(IntegralTransformError):
            transform(source, r, k, order, needeval=True)
    formal = held(s.exp(-a*r*r), r, k, a)
    assert formal.free_symbols == {a, k}


@pytest.mark.parametrize("transform,held", DIRECTIONS)
@pytest.mark.parametrize("power", [-1, 0])
def test_undefined_original_powers_are_not_hidden_by_zero(transform, held, power):
    r, k = s.symbols("hankel_pole_r hankel_pole_k")
    source = s.Mul(0, s.Pow(0, power, evaluate=False), s.exp(-r*r), evaluate=False)
    with pytest.raises(ValueError):
        transform(source, r, k, 0)
    zero = s.Mul(0, r, evaluate=False)
    source = s.Mul(s.Pow(zero, 0, evaluate=False), s.exp(-r*r), evaluate=False)
    with pytest.raises(ValueError):
        transform(source, r, k, 0)
    hidden_pole = s.Mul(0, s.Pow(r, -1, evaluate=False), s.exp(-r*r), evaluate=False)
    result = transform(hidden_pole, r, k, 0)
    assert type(result) is held and result.args[0] is hidden_pole


@pytest.mark.parametrize("dummy", [False, True])
def test_same_printed_names_keep_typed_coordinate_identity(dummy):
    if dummy:
        r, k = s.Dummy("hankel_same"), s.Dummy("hankel_same")
    else:
        r, k = s.Symbol("hankel_same"), s.Symbol("hankel_same", real=True)
    result = s.hankel_transform(s.exp(-r*r), r, k, 0)
    assert result.free_symbols == {k}
    assert next(iter(result.free_symbols)) is k
    with pytest.raises(ValueError, match="distinct"):
        s.hankel_transform(s.exp(-r*r), r, r, 0)
    source = s.Add(s.exp(-r*r), s.Mul(0, k, evaluate=False), evaluate=False)
    with pytest.raises(ValueError, match="frequency"):
        s.hankel_transform(source, r, k, 0)


def test_native_only_sources_and_tiny_exact_decay_are_admitted():
    r, k = s.symbols("hankel_native_r hankel_native_k")
    rate = s.Rational(1, 1 << 200)
    source = s.exp(-rate*r*r)
    native_source = _wrap(_native_expr(source))
    equal(s.hankel_transform(native_source, r, k, 0),
          s.exp(-k*k/(4*rate))/(2*rate), k)


@pytest.mark.parametrize("target", ["source", "order", "frequency"])
def test_late_source_field_changes_are_rejected(monkeypatch, target):
    r, k = s.symbols("hankel_changed_r hankel_changed_k")
    source = r*s.exp(-r*r)
    order = s.Integer(1)
    node = {"source": source, "order": order, "frequency": k}[target]
    descriptor = Basic.__dict__["_value"]
    original = descriptor.__get__(node, Basic)
    lift = transform_module._lift_native_result

    def changed(*args):
        # Fault injection after the genuine native transform, at publication.
        value = lift(*args)
        descriptor.__set__(node, _native_expr(s.Integer(7)))
        return value

    monkeypatch.setattr(transform_module, "_lift_native_result", changed)
    try:
        with pytest.raises(RuntimeError, match="mutated"):
            s.hankel_transform(source, r, k, order)
    finally:
        descriptor.__set__(node, original)


def test_late_function_owner_changes_are_rejected(monkeypatch):
    r, k = s.symbols("hankel_owner_r hankel_owner_k")
    source = s.exp(-r*r)
    lift = transform_module._lift_native_result
    calls = []

    def hook(*args):
        calls.append("hook")
        raise AssertionError("unexpected function callback")

    def changed(*args):
        value = lift(*args)
        monkeypatch.setattr(s.exp, "_eval_is_real", hook, raising=False)
        return value

    monkeypatch.setattr(transform_module, "_lift_native_result", changed)
    with pytest.raises(NotImplementedError):
        s.hankel_transform(source, r, k, 0)
    assert calls == []


def test_replaced_native_interface_cannot_publish_a_bogus_transform(monkeypatch):
    r, k = s.symbols("hankel_native_owner_r hankel_native_owner_k")
    calls = []

    def forged(*args):
        calls.append("forged native interface")
        return _native_expr(s.Integer(42))

    monkeypatch.setattr(_native, "hankel_transform_native", forged)
    with pytest.raises(NotImplementedError, match="original native"):
        s.hankel_transform(s.exp(-r*r), r, k, 0)
    assert calls == []


def test_late_native_interface_replacement_is_rejected_at_publication(monkeypatch):
    r, k = s.symbols("hankel_late_native_r hankel_late_native_k")
    lift = transform_module._lift_native_result

    def changed(*args):
        result = lift(*args)
        monkeypatch.setattr(_native, "hankel_transform_native", lambda *args: None)
        return result

    monkeypatch.setattr(transform_module, "_lift_native_result", changed)
    with pytest.raises(NotImplementedError, match="original native"):
        s.hankel_transform(s.exp(-r*r), r, k, 0)


def test_forged_retained_arguments_cannot_change_source_or_order():
    r, k = s.symbols("hankel_retained_r hankel_retained_k")
    source = s.exp(-r*r, evaluate=False)
    source._args = (s.Integer(3),)
    with pytest.raises(ValueError, match="retained"):
        s.hankel_transform(source, r, k, 0)
    source = s.exp(-r*r)
    record = [(_native_expr(source), "exp", (_native_expr(s.Integer(3)),))]
    with pytest.raises(ValueError, match="retained"):
        _native.hankel_transform_native(
            _native_expr(source), _symbol_binding(r), _symbol_binding(k),
            _native_expr(s.Integer(0)), record,
        )


@pytest.mark.parametrize("failure", [
    ValueError("Hankel budget exhausted"), RuntimeError("Hankel cancelled"),
])
def test_publication_failures_propagate_without_fallback(monkeypatch, failure):
    r, k = s.symbols("hankel_failure_r hankel_failure_k")

    def failed(*args):
        raise failure

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected general integration fallback")

    monkeypatch.setattr(transform_module, "_lift_native_result", failed)
    monkeypatch.setattr(s, "integrate", forbidden)
    with pytest.raises(type(failure)) as observed:
        s.hankel_transform(s.exp(-r*r), r, k, 0)
    assert observed.value is failure


def test_source_hints_and_bounds_do_not_invoke_custom_python_protocols(monkeypatch):
    r, k = s.symbols("hankel_callbacks_r hankel_callbacks_k")
    calls = []

    class Convertible:
        def _sympy_(self):
            calls.append("converter")
            raise AssertionError("custom conversion")

    class Truthy:
        def __bool__(self):
            calls.append("truth")
            raise AssertionError("custom truth conversion")

    for source, order in [(Convertible(), 0), (s.exp(-r*r), Convertible())]:
        with pytest.raises(TypeError):
            s.hankel_transform(source, r, k, order)
    for options in [{"noconds": Truthy()}, {"needeval": Truthy()},
                    {"simplify": Truthy()}, {"unknown": True}]:
        with pytest.raises(TypeError):
            s.hankel_transform(s.exp(-r*r), r, k, 0, **options)
    with pytest.raises(ValueError, match="4096"):
        s.hankel_transform(1 << 4097, r, k, 0)
    with pytest.raises(ValueError, match="4096"):
        s.hankel_transform(s.exp(-r*r), r, k, 1 << 4097)
    huge = s.Pow(r, 10**9, evaluate=False)
    with pytest.raises(ValueError, match="power"):
        s.hankel_transform(huge, r, k, 0)
    noncommuting = s.Symbol("hankel_noncommuting", commutative=False)
    with pytest.raises(NotImplementedError):
        s.hankel_transform(s.exp(-r*r), r, noncommuting, 0)
    assert calls == []
