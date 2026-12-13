"""Real-extension exact interpolation, source identity and shared request tests."""

from fractions import Fraction
from itertools import permutations

import pytest
import sympy as sp
from sympy.core import _native, supervised_callback_session


def rational(value):
    value = Fraction(value)
    return sp.Rational(value.numerator, value.denominator)


@pytest.mark.parametrize("data,coefficients", [
    ([1, 4, 9, 16], [0, 0, 1]),
    ([4, 1, 0, 1], [9, -6, 1]),
    ([7], [7]),
    ([0, 0, 0, 0], [0]),
    ([], [0]),
    ([(0, 3), (2, 7), (-2, 7)], [3, 0, 1]),
    ({-1: 2, 1: 2, 2: 5}, [1, 0, 1]),
])
def test_exact_data_formats_and_lower_degree_results(data, coefficients):
    x = sp.Symbol("interpolation_x")
    expected = sum((rational(c) * x**i for i, c in enumerate(coefficients)), sp.Integer(0))
    assert sp.interpolate(data, x) == expected


def test_fractional_samples_match_independently_chosen_coefficients():
    x = sp.Symbol("fractional_interpolation_x")
    coefficients = [Fraction(1, 11), Fraction(-2, 5), Fraction(0), Fraction(3, 7)]
    nodes = [Fraction(-2), Fraction(-1, 3), Fraction(0), Fraction(3, 2), Fraction(5)]
    values = [sum(c * node**i for i, c in enumerate(coefficients)) for node in nodes]
    points = [(rational(node), rational(value)) for node, value in zip(nodes, values)]
    expected = sum((rational(c) * x**i for i, c in enumerate(coefficients)), sp.Integer(0))
    actual = sp.interpolate(points, x)
    assert actual == expected
    for node, value in points:
        assert actual.subs(x, node) == value


def test_permuting_original_points_preserves_the_exact_polynomial():
    x = sp.Symbol("permuted_interpolation_x")
    points = [(-2, -5), (0, 1), (1, 1), (3, 25)]
    expected = x**3 - x + 1
    for ordering in permutations(points):
        assert sp.interpolate(ordering, x) == expected


def test_full_node_envelope_recovers_a_low_degree_polynomial():
    x = sp.Symbol("maximum_interpolation_x")
    points = [(i, i**3 - 2*i + 3) for i in range(-32, 32)]
    assert sp.interpolate(points, x) == x**3 - 2*x + 3


@pytest.mark.parametrize("factory", [
    lambda: sp.Symbol("same", positive=True),
    lambda: sp.Symbol("same", real=True),
    lambda: sp.Dummy("same"),
])
def test_target_preserves_original_typed_symbol_owner(factory):
    target = factory()
    result = sp.interpolate([1, 4, 9], target)
    assert result == target**2
    assert any(value is target for value in result.free_symbols)
    other = sp.Symbol("same")
    assert other not in result.free_symbols


def test_general_target_and_symbolic_data_keep_existing_surface_behavior():
    x, y, a, b = sp.symbols("x y a b")
    assert sp.interpolate([1, 4, 9], 5) == 25
    assert sp.interpolate([1, 4, 9], x + y) == x**2 + 2*x*y + y**2
    expected = sp.expand((b - a)*x + 2*a - b)
    assert sp.interpolate([a, b], x) == expected


def test_large_exact_literals_do_not_round_through_binary64():
    x = sp.Symbol("large_interpolation_x")
    scale = (1 << 1024) + 37
    assert sp.interpolate([(0, scale), (1, scale + 1), (2, scale + 4)], x) == x**2 + scale


def test_selected_exact_lane_refuses_duplicate_nodes_and_oversized_sources():
    x = sp.Symbol("invalid_interpolation_x")
    with pytest.raises(ValueError, match="distinct|duplicate"):
        sp.interpolate([(sp.Rational(1, 2), 1), (sp.Rational(2, 4), 2)], x)
    with pytest.raises(ValueError, match="64"):
        sp.interpolate(list(range(65)), x)
    with pytest.raises((ValueError, RuntimeError), match="4096"):
        sp.interpolate([(0, 1 << 4096)], x)


def test_native_coefficient_vector_is_bound_to_the_complete_original_data():
    points = tuple((sp.Integer(x)._value, sp.Integer(y)._value)
                   for x, y in [(0, 3), (1, 6), (2, 11)])
    raw = _native.polynomial_interpolate_native(points)
    from sympy.core import _lift_native_result
    assert [_lift_native_result(value) for value in raw] == [3, 2, 1]
    with pytest.raises(TypeError):
        _native.polynomial_interpolate_native(list(points))
    with pytest.raises(TypeError):
        _native.polynomial_interpolate_native(((sp.Symbol("x")._value, sp.Integer(1)._value),))


def test_exact_and_one_less_cumulative_request_budgets():
    x = sp.Symbol("budget_interpolation_x")
    points = [(0, 3), (1, 6), (2, 11)]
    with supervised_callback_session(max_nested_steps=10_000_000) as session:
        result = sp.interpolate(points, x)
        used = session.consumed_nested_steps
    assert result == x**2 + 2*x + 3 and used > 0
    with supervised_callback_session(max_nested_steps=used) as session:
        result = sp.interpolate(points, x)
        assert session.consumed_nested_steps == used
    assert result == x**2 + 2*x + 3
    with supervised_callback_session(max_nested_steps=used - 1) as session:
        with pytest.raises((ValueError, RuntimeError), match="budget|cancelled|exhaust"):
            sp.interpolate(points, x)
        assert session.cancelled
        assert session.consumed_nested_steps <= used - 1
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            sp.interpolate(points, x)
    with supervised_callback_session(max_nested_steps=2*used - 1) as session:
        sp.interpolate(points, x)
        with pytest.raises((ValueError, RuntimeError), match="budget|cancelled|exhaust"):
            sp.interpolate(points, x)
        assert session.cancelled


def test_replaced_native_entry_is_refused_without_execution(monkeypatch):
    calls = []
    def replacement(*args, **kwargs):
        calls.append(True)
        raise AssertionError("replacement ran")
    monkeypatch.setattr(_native, "polynomial_interpolate_native", replacement)
    with pytest.raises(TypeError, match="original checked native"):
        sp.interpolate([1, 4, 9], sp.Symbol("entry_interpolation_x"))
    assert not calls


def _ownership_probes(points, target):
    import threading
    original = threading.get_ident
    calls = []
    def counted():
        calls.append(True)
        return original()
    with supervised_callback_session(max_nested_steps=10_000_000):
        threading.get_ident = counted
        try:
            sp.interpolate(points, target)
        finally:
            threading.get_ident = original
    return len(calls)


@pytest.mark.parametrize("kind", ["row", "mapping", "scalar", "target"])
@pytest.mark.parametrize("phase", ["first", "publication"])
def test_original_sources_are_retained_through_publication(kind, phase):
    import threading
    target = sp.Symbol("retained_interpolation_x", positive=True)
    scalar = sp.Rational(1, 3)
    points = [[0, scalar], [1, 2], [2, 5]]
    if kind == "mapping":
        points = {0: scalar, 1: 2, 2: 5}
    cut = 1 if phase == "first" else _ownership_probes(points, target)
    assert cut > 0
    original_ident = threading.get_ident
    original_value = scalar._value
    original_assumptions = dict(target._assumptions)
    calls = 0

    def changed_ident():
        nonlocal calls
        calls += 1
        if calls == cut:
            if kind == "row":
                points[0][1] = 99
            elif kind == "mapping":
                points[0] = 99
            elif kind == "scalar":
                scalar._value = sp.Integer(7)._value
            else:
                target._assumptions["positive"] = False
        return original_ident()

    with supervised_callback_session(max_nested_steps=10_000_000):
        threading.get_ident = changed_ident
        try:
            with pytest.raises((RuntimeError, ValueError), match="mutat|identity|assumption"):
                sp.interpolate(points, target)
        finally:
            threading.get_ident = original_ident
            scalar._value = original_value
            target._assumptions.clear()
            target._assumptions.update(original_assumptions)


@pytest.mark.parametrize("phase", ["first", "middle", "publication"])
def test_cancellation_during_native_work_and_publication_is_terminal(phase):
    import threading
    target = sp.Symbol("cancelled_interpolation_x")
    points = [(0, 3), (1, 6), (2, 11)]
    total = _ownership_probes(points, target)
    cut = {"first": 1, "middle": max(1, total // 2), "publication": total}[phase]
    original_ident = threading.get_ident
    calls = 0
    armed = True
    with supervised_callback_session(max_nested_steps=10_000_000) as session:
        def cancelled_ident():
            nonlocal calls, armed
            calls += 1
            if armed and calls == cut:
                armed = False
                session.cancel()
            return original_ident()
        threading.get_ident = cancelled_ident
        try:
            with pytest.raises(RuntimeError, match="cancelled|tainted"):
                sp.interpolate(points, target)
        finally:
            threading.get_ident = original_ident
        assert session.cancelled
        used = session.consumed_nested_steps
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            sp.interpolate(points, target)
        assert session.consumed_nested_steps == used


def test_output_atoms_remain_bound_through_the_final_charge(monkeypatch):
    import threading
    from sympy.polys import _interpolation

    target = sp.Symbol("output_interpolation_x")
    points = [(0, 3), (1, 6), (2, 11)]
    cut = _ownership_probes(points, target)
    original_ident = threading.get_ident
    original_lift = _interpolation._lift_native_result
    replacement = sp.Integer(123)._value
    lifted = []
    changed = []
    calls = 0

    def retain_output(raw):
        result = original_lift(raw)
        lifted.append(result)
        return result

    def changed_ident():
        nonlocal calls
        calls += 1
        if calls == cut:
            assert lifted
            atom = lifted[0]
            changed.append((atom, atom._value))
            atom._value = replacement
        return original_ident()

    monkeypatch.setattr(_interpolation, "_lift_native_result", retain_output)
    with supervised_callback_session(max_nested_steps=10_000_000):
        threading.get_ident = changed_ident
        try:
            with pytest.raises(RuntimeError, match="mutat"):
                sp.interpolate(points, target)
        finally:
            threading.get_ident = original_ident
            for atom, original in changed:
                atom._value = original
    assert changed


@pytest.mark.parametrize("format", ["values", "pairs", "mapping"])
def test_symbolic_data_beyond_exact_bound_keeps_preselected_route(format):
    from sympy.polys import _interpolation

    x, a = sp.symbols("large_route_x large_route_a")
    values = [0] * 64 + [a]
    if format == "pairs":
        values = [(i, value) for i, value in enumerate(values)]
    elif format == "mapping":
        values = dict(enumerate(values))
    assert _interpolation.interpolate_entry(values, x) is NotImplemented


@pytest.mark.parametrize("factory", [sp.Symbol, sp.Dummy])
def test_oversized_target_is_refused_before_binding_copy(factory):
    target = factory("x" * 65_537)
    with pytest.raises(ValueError, match="65536|names"):
        sp.interpolate([1, 4, 9], target)


def test_replaced_target_admission_is_refused_without_execution(monkeypatch):
    calls = []

    def replacement(*args, **kwargs):
        calls.append(True)
        raise AssertionError("replacement ran")

    monkeypatch.setattr(_native, "ideal_source_preflight_native", replacement)
    with pytest.raises(TypeError, match="original native source admission"):
        sp.interpolate([1, 4, 9], sp.Symbol("admission_interpolation_x"))
    assert not calls


def test_literal_with_forged_public_children_is_refused():
    scalar = sp.Rational(10, 13)
    target = sp.Symbol("forged_literal_interpolation_x")
    missing = object()
    previous = getattr(scalar, "_struct_args", missing)
    scalar._struct_args = (sp.Integer(7),)
    try:
        with pytest.raises(ValueError, match="unexpected retained children"):
            sp.interpolate([(0, scalar), (1, 2)], target)
    finally:
        if previous is missing:
            del scalar._struct_args
        else:
            scalar._struct_args = previous


def test_verified_output_can_exceed_the_original_source_bit_bound():
    target = sp.Symbol("wider_output_interpolation_x")
    q = (1 << 2050) - 1
    points = [(0, 0), (sp.Rational(1, q), 0), (sp.Rational(2, q), 1)]
    expected = sp.Rational(q*q, 2)*target**2 - sp.Rational(q, 2)*target
    assert sp.interpolate(points, target) == expected


def test_standalone_request_captures_inputs_before_ownership_lookup():
    import threading

    target = sp.Symbol("standalone_capture_interpolation_x")
    points = [[0, 3], [1, 6], [2, 11]]
    original_ident = threading.get_ident
    armed = True

    def changed_ident():
        nonlocal armed
        if armed:
            armed = False
            points[0][1] = 99
        return original_ident()

    threading.get_ident = changed_ident
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            sp.interpolate(points, target)
    finally:
        threading.get_ident = original_ident
    assert not armed


def test_replaced_output_validator_is_refused_without_execution(monkeypatch):
    calls = []

    def replacement(*args, **kwargs):
        calls.append(True)
        raise AssertionError("replacement ran")

    monkeypatch.setattr(_native, "polynomial_interpolation_arguments_native", replacement)
    with pytest.raises(TypeError, match="original native argument validation"):
        sp.interpolate([1, 4, 9], sp.Symbol("output_validator_interpolation_x"))
    assert not calls


def test_native_output_guard_checks_raw_arithmetic_arguments():
    target = sp.Symbol("native_guard_interpolation_x")
    power = target**2
    two = sp.Integer(2)._value
    check = _native.polynomial_interpolation_arguments_native
    check(power._value, "pow", (target._value, two))
    check(power._value, "native", ())
    with pytest.raises(ValueError, match="disagree"):
        check(power._value, "pow", (two, target._value))
    with pytest.raises(ValueError, match="disagree"):
        check(power._value, "", ())
    with pytest.raises(ValueError, match="disagree"):
        check(power._value, "native", (target._value,))
    with pytest.raises(ValueError, match="disagree"):
        check(two, "", (two,))
    with pytest.raises(TypeError, match="tuple"):
        check(power._value, "pow", [target._value, two])


def test_native_output_guard_accepts_verified_wide_coefficients():
    q = (1 << 2050) - 1
    coefficient = sp.Rational(q*q, 2)
    _native.polynomial_interpolation_arguments_native(coefficient._value, "", ())


def test_native_output_guard_observes_cancelled_request_without_spending():
    raw = sp.Integer(1)._value
    with supervised_callback_session(max_nested_steps=10_000) as session:
        session.cancel()
        used = session.consumed_nested_steps
        with pytest.raises(RuntimeError, match="cancelled"):
            _native.polynomial_interpolation_arguments_native(raw, "", (), session=session)
        assert session.consumed_nested_steps == used
