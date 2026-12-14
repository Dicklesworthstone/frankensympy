"""Pinned no-generator scalar contracts and retained exact verification."""

from fractions import Fraction

import pytest
import sympy as sp
from sympy.polys.polyerrors import NotInvertible

NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy scalar extended GCD")
OPERATIONS = ("gcdex", "half_gcdex", "invert")
INTEGER_CASES = (
    (0, 0, (0, 0, 0)), (0, 7, (0, 1, 7)), (7, 0, (1, 0, 7)),
    (0, -7, (0, -1, 7)), (-7, 0, (-1, 0, 7)),
    (2, 3, (-1, 1, 1)), (-2, 3, (1, 1, 1)),
    (2, -3, (-1, -1, 1)), (-2, -3, (1, -1, 1)),
    (10, 12, (-1, 1, 2)), (100, 2004, (-20, 1, 4)),
    (5, 2, (1, -2, 1)), (2, 5, (-2, 1, 1)),
    (4, 2, (0, 1, 2)), (2, 4, (1, 0, 2)),
    (1, 1, (0, 1, 1)), (-1, -1, (0, -1, 1)),
    (1, 0, (1, 0, 1)), (-1, 0, (-1, 0, 1)),
    (0, 1, (0, 1, 1)), (0, -1, (0, -1, 1)),
    (3, 11, (4, -1, 1)), (3, -11, (4, 1, 1)),
    (-3, 11, (-4, -1, 1)), (-3, -11, (-4, 1, 1)),
    (6, 10, (2, -1, 2)),
)


@pytest.mark.parametrize("left,right,expected", INTEGER_CASES)
@pytest.mark.parametrize("owners", ("python", "integer", "mixed"))
def test_profile_integer_bezout_coefficients_and_zero_conventions(left, right, expected, owners):
    if owners != "python":
        left = sp.Integer(left)
    if owners == "integer":
        right = sp.Integer(right)
    actual = sp.gcdex(left, right)
    assert actual == expected
    assert all(isinstance(value, sp.Integer) for value in actual)
    assert actual[0]*left + actual[1]*right == actual[2]
    assert sp.half_gcdex(left, right) == (expected[0], expected[2])


@pytest.mark.parametrize("left,right,expected", (
    ((1, 2), (1, 3), ((1, 3), (0, 1), (1, 6))),
    ((-1, 2), (1, 3), ((-1, 3), (0, 1), (1, 6))),
    ((2, 3), (4, 9), ((1, 3), (0, 1), (2, 9))),
    ((0, 1), (-2, 3), ((0, 1), (-1, 1), (2, 3))),
    ((-2, 3), (0, 1), ((-1, 1), (0, 1), (2, 3))),
    ((2, 1), (1, 3), ((1, 6), (0, 1), (1, 3))),
    ((1, 3), (2, 1), ((1, 1), (0, 1), (1, 3))),
))
def test_profile_rational_gcd_is_content_with_canonical_field_coefficients(left, right, expected):
    left, right = sp.Rational(*left), sp.Rational(*right)
    expected = tuple(sp.Rational(*value) for value in expected)
    assert sp.gcdex(left, right) == expected
    assert sp.half_gcdex(left, right) == (expected[0], expected[2])
    assert expected[0]*left + expected[1]*right == expected[2]
    with pytest.raises(NotInvertible):
        sp.invert(left, right)


@pytest.mark.parametrize("left,right,expected", (
    (2, 3, 2), (-2, 3, 1), (2, -3, -1), (-2, -3, -2),
    (3, 11, 4), (3, -11, -7), (-3, 11, 7), (-3, -11, -4),
    (5, 2, 1), (2, 5, 3),
))
@pytest.mark.parametrize("symbolic", (False, True))
def test_profile_scalar_inverse_uses_the_modulus_sign(left, right, expected, symbolic):
    if symbolic:
        left, right = sp.Integer(left), sp.Integer(right)
    result = sp.invert(left, right)
    assert result == expected
    assert isinstance(result, sp.Integer)
    assert (left*result-1) % right == 0


@pytest.mark.parametrize("left", (-17, -1, 0, 1, 17))
@pytest.mark.parametrize("modulus", (-1, 1))
def test_profile_unit_modulus_has_zero_residue_even_for_zero_input(left, modulus):
    assert sp.invert(left, modulus) == 0


@pytest.mark.parametrize("left,right", ((0, 0), (0, 7), (7, 0), (-7, 0), (6, 10), (2, -4)))
def test_profile_nonunits_have_no_scalar_inverse(left, right):
    with pytest.raises(NotInvertible):
        sp.invert(left, right)


@pytest.mark.parametrize("left", (-1, 1))
def test_profile_unit_input_with_zero_modulus_keeps_division_error(left):
    with pytest.raises(ZeroDivisionError):
        sp.invert(left, 0)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_explicit_generator_selects_polynomial_constants(operation):
    x = sp.Symbol("scalar_or_polynomial_axis")
    expected = {"gcdex": (0, sp.Rational(1, 3), 1),
                "half_gcdex": (0, 1), "invert": 0}[operation]
    assert getattr(sp, operation)(2, 3, x) == expected


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_nonexact_owners_are_preselected_without_coercion(monkeypatch, operation):
    from sympy.polys import _scalar_gcdex

    class ForeignInteger(int):
        def __int__(self):
            raise AssertionError("nonexact scalar coercion ran")

    def forbidden(*args, **kwargs):
        raise AssertionError("nonexact source reached scalar generation")

    monkeypatch.setattr(_scalar_gcdex, "_generate", forbidden)
    for value in (True, ForeignInteger(2), 0.5, sp.Float("0.5"), sp.Symbol("scalar_parameter"), "2"):
        assert _scalar_gcdex.scalar_entry(value, 3, operation=operation) is NotImplemented
        assert _scalar_gcdex.scalar_entry(3, value, operation=operation) is NotImplemented


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_scalar_literals_are_bounded_before_generation(monkeypatch, operation):
    from sympy.polys import _scalar_gcdex

    def forbidden(*args, **kwargs):
        raise AssertionError("oversized scalar reached generation")

    monkeypatch.setattr(_scalar_gcdex, "_generate", forbidden)
    with pytest.raises(ValueError, match="4096"):
        _scalar_gcdex.scalar_entry(1 << 4096, 3, operation=operation)


@native_only
@pytest.mark.parametrize("singleton", ("Zero", "One", "NegativeOne", "Half"))
def test_fixed_numeric_owners_cannot_be_reinterpreted(singleton):
    from sympy.core import _native
    from sympy.polys import _scalar_gcdex
    value = getattr(sp.S, singleton)
    original = value._value
    try:
        value._value = _native.py_integer(7)
        with pytest.raises(ValueError, match="singleton"):
            _scalar_gcdex.scalar_entry(value, 13, operation="gcdex")
    finally:
        value._value = original


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_original_scalar_is_retained_before_request_creation(monkeypatch, operation):
    from sympy.core import _native
    from sympy.polys import _scalar_gcdex
    left = sp.Integer(13)
    original = left._value
    manager = _scalar_gcdex.supervised_callback_session

    def mutate(**kwargs):
        left._value = _native.py_integer(17)
        return manager(**kwargs)

    monkeypatch.setattr(_scalar_gcdex, "supervised_callback_session", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            _scalar_gcdex.scalar_entry(left, 19, operation=operation)
    finally:
        left._value = original


@native_only
def test_mutable_empty_generator_container_survives_scalar_dispatch(monkeypatch):
    from sympy.polys import _coefficient_queries, _finitefield, _scalar_gcdex
    container = []
    original = _finitefield._Retained([], (), containers=(container,))
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            container.append(sp.Integer(1))
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="container.*mutat"):
        _scalar_gcdex.scalar_entry(2, 3, operation="gcdex", _originals=(original,))
    assert changed


@native_only
@pytest.mark.parametrize("left,right,operation,candidate", (
    (2, 3, "gcdex", (2, -1, 1)),
    (6, 10, "gcdex", (1, 0, 6)),
    (0, 0, "gcdex", (0, 1, 0)),
    (sp.Rational(1, 2), sp.Rational(1, 3), "gcdex", (1, -1, Fraction(1, 6))),
    (sp.Rational(1, 2), sp.Rational(1, 3), "gcdex", (Fraction(1, 6), 0, Fraction(1, 12))),
    (sp.Rational(1, 2), sp.Rational(1, 3), "half_gcdex", (Fraction(-1, 3), 0, Fraction(-1, 6))),
    (3, 11, "invert", (4, -1, 1, 15)),
    (3, 11, "invert", (4, -1, 1, 5)),
    (0, 0, "invert", (0, 0, 0, 0)),
    (2, 3, "invert", (-1, 1, 1, None)),
    (2, 3, "invert", (0, 0, 2, None)),
))
def test_checker_rejects_invalid_noncanonical_and_false_negative_candidates(
        monkeypatch, left, right, operation, candidate):
    from sympy.polys import _scalar_gcdex
    monkeypatch.setattr(_scalar_gcdex, "_generate", lambda *args, **kwargs:
                        tuple(None if value is None else Fraction(value) for value in candidate))
    with pytest.raises(RuntimeError):
        _scalar_gcdex.scalar_entry(left, right, operation=operation)


@native_only
def test_faulty_euclidean_divisor_cannot_publish_false_not_invertible(monkeypatch):
    from sympy.polys import _scalar_gcdex
    monkeypatch.setattr(_scalar_gcdex, "_integer_bezout", lambda *args: (0, 0, 2))
    with pytest.raises(RuntimeError, match="identity"):
        _scalar_gcdex.scalar_entry(2, 3, operation="invert")


@native_only
def test_actual_published_atom_is_checked_instead_of_candidate_table(monkeypatch):
    from sympy.polys import _scalar_gcdex
    rational = _scalar_gcdex.Rational
    calls = 0

    def forge(*args):
        nonlocal calls
        calls += 1
        return rational(123) if calls == 1 else rational(*args)

    monkeypatch.setattr(_scalar_gcdex, "Rational", forge)
    with pytest.raises(RuntimeError, match="identity"):
        _scalar_gcdex.scalar_entry(2, 3, operation="gcdex")


@native_only
def test_integer_output_owner_cannot_carry_correct_rational_payload(monkeypatch):
    from sympy.core import _native_expr
    from sympy.polys import _scalar_gcdex
    left, right = sp.Rational(1, 2), sp.Rational(1, 3)
    forged = sp.Integer(99)
    original = forged._value
    rational = _scalar_gcdex.Rational
    calls = 0

    def forge(*args):
        nonlocal calls
        calls += 1
        return forged if calls == 1 else rational(*args)

    monkeypatch.setattr(_scalar_gcdex, "Rational", forge)
    try:
        forged._value = _native_expr(right)
        with pytest.raises(ValueError, match="integer owner"):
            _scalar_gcdex.scalar_entry(left, right, operation="gcdex")
    finally:
        forged._value = original


@native_only
def test_candidate_fraction_is_captured_before_the_lifting_charge(monkeypatch):
    from sympy.polys import _coefficient_queries, _scalar_gcdex
    generate, charge = _scalar_gcdex._generate, _coefficient_queries._charge
    candidates = []
    changed = False

    def capture(*args, **kwargs):
        result = generate(*args, **kwargs)
        candidates.extend(result)
        return result

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if candidates and not changed:
            changed = True
            candidates[0]._numerator = 1 << 4096
        return result

    monkeypatch.setattr(_scalar_gcdex, "_generate", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    assert _scalar_gcdex.scalar_entry(2, 3, operation="gcdex") == (-1, 1, 1)
    assert changed


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("cancelled", (False, True))
def test_empty_or_cancelled_request_never_reaches_generation(monkeypatch, operation, cancelled):
    from sympy.core import supervised_callback_session
    from sympy.polys import _scalar_gcdex

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled scalar request reached generation")

    monkeypatch.setattr(_scalar_gcdex, "_generate", forbidden)
    with supervised_callback_session(max_nested_steps=1_000_000 if cancelled else 0) as session:
        if cancelled:
            session.cancel()
        with pytest.raises((RuntimeError, ValueError)):
            _scalar_gcdex.scalar_entry(101, 1009, operation=operation)


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_exact_one_less_and_shared_request_budgets(operation):
    from sympy.core import supervised_callback_session
    from sympy.polys import _scalar_gcdex
    call = lambda: _scalar_gcdex.scalar_entry(101, 1009, operation=operation)
    expected = call()
    with supervised_callback_session(max_nested_steps=50_000_000) as measured:
        result = call()
        cost = measured.consumed_nested_steps
    assert result == expected and cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        result = call()
        assert exact.consumed_nested_steps == cost
    assert result == expected
    with supervised_callback_session(max_nested_steps=cost-1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            call()
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost-1) as shared:
        result = call()
        with pytest.raises((RuntimeError, ValueError)):
            call()
        assert shared.cancelled or shared.unknown_effect_tainted
    assert result == expected


@native_only
@pytest.mark.parametrize("left,right,error", (
    (0, 0, NotInvertible), (6, 10, NotInvertible), (1, 0, ZeroDivisionError),
    (sp.Rational(1, 2), sp.Rational(1, 3), NotInvertible),
))
def test_negative_inversion_results_require_the_complete_verified_request(left, right, error):
    from sympy.core import supervised_callback_session
    from sympy.polys import _scalar_gcdex
    call = lambda: _scalar_gcdex.scalar_entry(left, right, operation="invert")
    with supervised_callback_session(max_nested_steps=50_000_000) as measured:
        with pytest.raises(error):
            call()
        cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        with pytest.raises(error):
            call()
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost-1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            call()
        assert short.cancelled or short.unknown_effect_tainted


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_visible_and_hidden_output_atoms_are_frozen_until_publication(monkeypatch, operation):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries, _scalar_gcdex
    charge, rational = _coefficient_queries._charge, _scalar_gcdex.Rational
    calls, outputs = [], []

    def observe(*args, **kwargs):
        calls.append(None)
        return charge(*args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_charge", observe)
    _scalar_gcdex.scalar_entry(101, 1009, operation=operation)
    final = len(calls)
    calls.clear()

    def capture(*args):
        value = rational(*args)
        outputs.append((value, value._value))
        return value

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        calls.append(None)
        if len(calls) == final:
            outputs[1][0]._value = _native.py_integer(99)
        return result

    monkeypatch.setattr(_scalar_gcdex, "Rational", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            _scalar_gcdex.scalar_entry(101, 1009, operation=operation)
    finally:
        for value, original in outputs:
            value._value = original
    assert len(calls) == final


@native_only
def test_final_guard_work_is_included_in_the_phase_allowance(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _finitefield, _scalar_gcdex
    retained_source = _finitefield._Retained([], ())
    armed = False
    session = None

    class Guard:
        snapshot = retained_source.snapshot

        def unchanged(self):
            retained_source.unchanged()
            if armed:
                session.charge_nested_steps_atomic(_scalar_gcdex._PHASE_STEPS)

    original = Guard()
    charge = _coefficient_queries._charge
    calls = []

    def observe(*args, **kwargs):
        calls.append(None)
        return charge(*args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_charge", observe)
    _scalar_gcdex.scalar_entry(2, 3, operation="gcdex", _originals=(original,))
    final = len(calls)
    calls.clear()

    def arm(*args, **kwargs):
        nonlocal armed
        result = charge(*args, **kwargs)
        calls.append(None)
        if len(calls) == final:
            armed = True
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", arm)
    with supervised_callback_session(max_nested_steps=64_000_000) as session:
        with pytest.raises(ValueError, match="phase"):
            _scalar_gcdex.scalar_entry(2, 3, operation="gcdex", _originals=(original,))
        assert session.cancelled
        assert session.consumed_nested_steps < 64_000_000


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_generation_failure_is_not_changed_into_a_dispatch_retry(monkeypatch, operation):
    from sympy.polys import _scalar_gcdex
    error = RuntimeError("bounded scalar generation refused")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(_scalar_gcdex, "_generate", fail)
    with pytest.raises(RuntimeError) as caught:
        _scalar_gcdex.scalar_entry(2, 3, operation=operation)
    assert caught.value is error


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("style", ("positional", "keyword"))
def test_public_scalar_dispatch_retains_empty_generator_containers(monkeypatch, operation, style):
    from sympy.polys import _coefficient_queries
    generators = []
    added = sp.Symbol("scalar_dispatch_added_axis")
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            generators.append(added)
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="container.*mutat"):
        if style == "positional":
            getattr(sp, operation)(2, 3, generators)
        else:
            getattr(sp, operation)(2, 3, gens=generators)
    assert changed


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("options", ({}, {"auto": False, "domain": "ZZ", "polys": True}))
def test_public_scalar_checked_failure_never_retries_polynomial_dispatch(monkeypatch, operation, options):
    from sympy.polys import _extended_gcd, _scalar_gcdex
    error = RuntimeError("public scalar generation refused")

    def refuse(*args, **kwargs):
        raise error

    def polynomial_retry(*args, **kwargs):
        raise AssertionError("checked scalar failure retried as polynomial arithmetic")

    monkeypatch.setattr(_scalar_gcdex, "_generate", refuse)
    monkeypatch.setattr(_extended_gcd, "extended_gcd", polynomial_retry)
    with pytest.raises(RuntimeError) as caught:
        getattr(sp, operation)(2, 3, **options)
    assert caught.value is error


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_public_polynomial_constants_do_not_enter_scalar_dispatch(monkeypatch, operation):
    from sympy.polys import _scalar_gcdex
    x = sp.Symbol("scalar_dispatch_polynomial_axis")
    expected = {"gcdex": (0, sp.Rational(1, 3), 1),
                "half_gcdex": (0, 1), "invert": (0,)}[operation]

    def scalar_retry(*args, **kwargs):
        raise AssertionError("polynomial constants entered the scalar overload")

    monkeypatch.setattr(_scalar_gcdex, "scalar_entry", scalar_retry)
    named = getattr(sp, operation)(2, 3, x)
    assert ((named,) if operation == "invert" else named) == expected
    left = sp.PurePoly(2, x, domain="ZZ")
    right = sp.Poly(3, x, domain="QQ")
    result = getattr(sp, operation)(left, right)
    values = (result,) if operation == "invert" else result
    for value, expression in zip(values, expected):
        assert type(value) is sp.PurePoly
        assert value.gens == (x,) and str(value.domain) == "QQ"
        assert value.as_expr() == expression
