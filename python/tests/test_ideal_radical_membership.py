"""Radical membership through complete saturation in the original coefficient field."""

import pytest

import sympy as s
from sympy.core import _native
from sympy.polys.polytools import GroebnerBasis


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"domain": "ZZ"}, {"modulus": 3}])
def test_repeated_component_meeting_a_reduced_component(options):
    x, y = s.symbols("membership_x membership_y")
    ideal = s.groebner([x**2 * y], x, y, order="grevlex", **options)
    assert not ideal.contains(x*y)
    assert ideal.radical_contains(x*y) is True
    for factor in (x, y, x+y):
        assert ideal.radical_contains(factor) is False


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 5, "polys": True}])
def test_nonmonomial_curve_and_current_generator_list(options):
    x, y = s.symbols("membership_curve_x membership_curve_y")
    curve = y - x**2
    ideal = s.groebner([x], x, y, **options)
    ideal.exprs[:] = [curve**2 + x*curve**2, x*curve**2]
    assert ideal.radical_contains(curve) is True
    assert ideal.radical_contains(y) is False
    assert ideal.radical_contains(1) is False


def test_finite_field_uses_geometric_points_and_the_actual_characteristic():
    x, y = s.symbols("membership_field_x membership_field_y")
    # This curve has no F_3 points, but two components over its algebraic closure.
    ideal = s.groebner([(x**2 + 1)**2], x, y, modulus=3)
    assert ideal.radical_contains(x**2 + 1) is True
    assert ideal.radical_contains(3*y) is True
    assert ideal.radical_contains(x**3 - x) is False
    assert ideal.radical_contains(1) is False


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 2}])
def test_zero_and_unit_ideals(options):
    x = s.Symbol("membership_edge_x")
    zero = s.groebner([], x, **options)
    unit = s.groebner([1], x, **options)
    assert zero.radical_contains(0) is True
    assert zero.radical_contains(x) is False
    assert unit.radical_contains(x) is True
    assert unit.radical_contains(0) is True


def test_undeclared_variable_and_held_pole_cannot_be_hidden_by_a_unit():
    x, y = s.symbols("membership_input_x membership_input_y")
    ideal = GroebnerBasis([1], (x,), "QQ", "lex")
    for factor in (y, s.Mul(x, s.Pow(x, -1, evaluate=False), evaluate=False)):
        with pytest.raises((ValueError, NotImplementedError)):
            ideal.radical_contains(factor)


@pytest.mark.parametrize("options,native_name", [
    ({"domain": "QQ"}, "ideal_saturation_native"),
    ({"modulus": 3}, "prime_field_ideal_saturation_native"),
])
def test_source_changes_during_saturation_prevent_a_membership_decision(
        monkeypatch, options, native_name):
    x = s.Symbol("membership_snapshot_x")
    ideal = s.groebner([x**2], x, **options)
    native = getattr(_native, native_name)

    def mutate(*args):
        result = native(*args)
        ideal.exprs.clear()
        return result

    monkeypatch.setattr(_native, native_name, mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        ideal.radical_contains(x)


def test_resource_failure_propagates(monkeypatch):
    x = s.Symbol("membership_failure_x")
    ideal = s.groebner([x**2], x, domain="QQ")

    def exhausted(*args):
        raise ValueError("saturation budget exhausted")

    monkeypatch.setattr(_native, "ideal_saturation_native", exhausted)
    with pytest.raises(ValueError, match="budget exhausted"):
        ideal.radical_contains(x)
