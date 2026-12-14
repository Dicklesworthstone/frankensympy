"""Exact normalization parity and retained coefficient verification.

Profile cases run unchanged against isolated SymPy 1.14.0. Native-only cases
exercise canonical scaling, source retention and cumulative publication.
"""

from fractions import Fraction

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, ComputationFailed, ExactQuotientFailed


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy retained normalization")
CLASSES = (sp.Poly, sp.PurePoly)
OPERATIONS = ("monic", "content", "primitive", "clear_denoms")


def assert_polynomial(value, cls, expression, generators, domain):
    assert type(value) is cls
    assert value.gens == generators
    assert str(value.domain) == domain
    assert value.as_expr() == expression


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("order", ("normal", "reverse", "unused"))
def test_profile_multivariate_monic_uses_complete_ordered_axes(cls, domain, order):
    x, y, unused = sp.symbols("x y unused")
    axes = {"normal": (x, y), "reverse": (y, x), "unused": (unused, y, x)}[order]
    source = cls(2*x + 4*y + 6, *axes, domain=domain)
    expected = x + 2*y + 3 if order == "normal" else x/2 + y + sp.Rational(3, 2)
    result = source.monic()
    assert_polynomial(result, cls, expected, axes, "QQ")
    assert result is not source
    assert_polynomial(source, cls, 2*x + 4*y + 6, axes, domain)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("value", (0, 1, -1, 7))
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
def test_profile_zero_and_constant_monic_promote_even_without_division(cls, value, domain):
    x, unused = sp.symbols("x unused")
    source = cls(value, x, unused, domain=domain)
    expected = sp.Integer(0 if value == 0 else 1)
    result = source.monic()
    assert_polynomial(result, cls, expected, (x, unused), "QQ")
    assert result is not source
    fixed = source.monic(auto=False)
    assert_polynomial(fixed, cls, expected, (x, unused), domain)
    assert fixed is not source


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("sign", (-1, 1))
def test_profile_auto_false_divides_every_integer_coefficient_exactly(cls, sign):
    x, y = sp.symbols("x y")
    source = cls(sign*(2*x**2 + 4*x*y + 6), x, y, domain="ZZ")
    assert_polynomial(source.monic(auto=False), cls, x**2 + 2*x*y + 3, (x, y), "ZZ")
    with pytest.raises(ExactQuotientFailed):
        cls(sign*(2*x**2 + y + 2), x, y, domain="ZZ").monic(auto=False)
    assert_polynomial(cls(sign*(2*x**2 + y), x, y, domain="QQ").monic(auto=False),
                      cls, x**2 + y/2, (x, y), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_rational_content_primitive_and_minimal_denominators(cls):
    x, y, unused = sp.symbols("x y unused")
    source = cls(-6*x**2/5 + 9*x*y/10 - 3*y/14, x, y, unused, domain="QQ")
    assert source.content() == sp.Rational(3, 70)
    content, primitive = source.primitive()
    assert content == sp.Rational(3, 70)
    assert_polynomial(primitive, cls, -28*x**2 + 21*x*y - 5*y, (x, y, unused), "QQ")
    multiplier, cleared = source.clear_denoms()
    assert multiplier == 70
    assert_polynomial(cleared, cls, -84*x**2 + 63*x*y - 15*y, (x, y, unused), "QQ")
    multiplier, integral = source.clear_denoms(convert=True)
    assert multiplier == 70
    assert_polynomial(integral, cls, cleared.as_expr(), (x, y, unused), "ZZ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("value", (0, 1, -1, 6, -6))
def test_profile_constant_normalization_and_declared_domains(cls, domain, value):
    x, y = sp.symbols("x y")
    source = cls(value, y, x, domain=domain)
    expected = sp.Integer(0 if value == 0 else 1 if value > 0 else -1)
    assert source.content() == abs(value)
    scalar, primitive = source.primitive()
    assert scalar == abs(value)
    assert_polynomial(primitive, cls, expected, (y, x), domain)
    scalar, cleared = source.clear_denoms()
    assert scalar == 1
    assert_polynomial(cleared, cls, sp.Integer(value), (y, x), domain)
    assert (cleared is source) == (domain == "ZZ")
    scalar, integral = source.clear_denoms(convert=True)
    assert scalar == 1
    assert_polynomial(integral, cls, sp.Integer(value), (y, x), "ZZ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_inferred_domains_survive_normalization(cls):
    x, y = sp.symbols("x y")
    integer = cls(6*x + 12*y, x, y)
    rational = cls(x/3 + y/6, x, y)
    assert_polynomial(integer.primitive()[1], cls, x + 2*y, (x, y), "ZZ")
    assert_polynomial(rational.primitive()[1], cls, 2*x + y, (x, y), "QQ")
    assert_polynomial(rational.clear_denoms()[1], cls, 2*x + y, (x, y), "QQ")
    assert_polynomial(integer.monic(), cls, x + 2*y, (x, y), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_same_name_typed_and_dummy_generators_remain_distinct(cls):
    x = sp.Symbol("normalization_axis")
    positive = sp.Symbol("normalization_axis", positive=True)
    left, right = sp.Dummy("normalization_dummy"), sp.Dummy("normalization_dummy")
    axes = (positive, x, right, left)
    source = cls(2*x + 4*positive + 6*left - 8*right, *axes, domain="ZZ")
    result = source.monic()
    assert_polynomial(result, cls, x/2 + positive + 3*left/2 - 2*right, axes, "QQ")
    assert all(a is b for a, b in zip(result.gens, axes))
    assert_polynomial(source.primitive()[1], cls, x + 2*positive + 3*left - 4*right, axes, "ZZ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_unexpanded_original_has_full_normalized_support(cls):
    x, y = sp.symbols("x y")
    source = cls((x+y)**3/6 + x/10, x, y, domain="QQ")
    assert_polynomial(source.monic(), cls, x**3 + 3*x**2*y + 3*x*y**2 + y**3 + 3*x/5,
                      (x, y), "QQ")
    scalar, primitive = source.primitive()
    assert scalar == sp.Rational(1, 30)
    assert_polynomial(primitive, cls, 5*x**3 + 15*x**2*y + 15*x*y**2 + 5*y**3 + 3*x,
                      (x, y), "QQ")


def test_profile_top_level_monic_generators_domain_and_output_policy():
    x, y = sp.symbols("x y")
    expression = 2*x + 4*y
    assert sp.monic(expression, x, y) == x + 2*y
    assert sp.monic(expression, y, x) == x/2 + y
    assert_polynomial(sp.monic(expression, x, y, polys=True), sp.Poly, x + 2*y, (x, y), "QQ")
    assert_polynomial(sp.monic(expression, x, y, domain="ZZ", polys=True), sp.Poly,
                      x + 2*y, (x, y), "ZZ")
    with pytest.raises(ExactQuotientFailed):
        sp.monic(2*x + y, x, y, domain="ZZ")
    with pytest.raises(ExactQuotientFailed):
        sp.monic(2*x + y, x, y, auto=False)
    source = sp.PurePoly(expression, x, y, domain="ZZ")
    assert_polynomial(sp.monic(source), sp.PurePoly, x + 2*y, (x, y), "QQ")
    assert sp.monic(source, polys=False) == x + 2*y
    assert_polynomial(sp.monic(source, y, x), sp.PurePoly, x/2 + y, (y, x), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_prime_field_monic_and_content_keep_existing_dispatch(cls):
    x, y = sp.symbols("x y")
    source = cls(2*x + 4*y, x, y, modulus=5)
    result = source.monic(auto=False)
    assert type(result) is cls and result.gens == (x, y)
    assert result.get_modulus() == 5
    assert result.as_expr() == x + 2*y
    assert source.content() == 1
    assert source.primitive()[0] == 1
    assert sp.monic(2*x + 4*y, x, y, modulus=5) == x + 2*y


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_invalid_original_integer_domain_cannot_be_repaired_by_normalization(operation):
    x = sp.Symbol("normalization_invalid_ring")
    source = sp.Poly(x/2, x, domain="ZZ")
    with pytest.raises(CoercionFailed):
        getattr(source, operation)()
    with pytest.raises(CoercionFailed):
        sp.monic(source, domain="QQ", auto=True)


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_held_undefined_original_is_not_erased_by_scaling(operation):
    x = sp.Symbol("normalization_held_source")
    source = sp.Poly(sp.Add(x, sp.Pow(0, 0, evaluate=False), evaluate=False), x, domain="QQ")
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        getattr(source, operation)()


@native_only
@pytest.mark.parametrize("kind", ("coefficient", "support", "zero"))
def test_monic_verifier_rejects_forged_candidates(monkeypatch, kind):
    from sympy.polys import _normalization
    x, y = sp.symbols("x y")
    source = sp.Poly(0 if kind == "zero" else 2*x + 4*y, x, y, domain="QQ")
    generate = _normalization._generate

    def forge(*args, **kwargs):
        scalar, rows = generate(*args, **kwargs)
        if kind == "support":
            rows.pop((0, 1))
        else:
            rows[(0, 1)] = Fraction(3)
        return scalar, rows

    monkeypatch.setattr(_normalization, "_generate", forge)
    with pytest.raises(RuntimeError, match="coefficient"):
        source.monic()


@native_only
@pytest.mark.parametrize("operation", ("content", "primitive", "clear_denoms"))
def test_identity_alone_cannot_accept_noncanonical_scalars(monkeypatch, operation):
    from sympy.polys import _normalization
    x = sp.Symbol("normalization_canonical")
    source = sp.Poly(2*x/3 + sp.Rational(4, 9), x, domain="QQ")
    generate = _normalization._generate

    def forge(*args, **kwargs):
        scalar, rows = generate(*args, **kwargs)
        scalar = scalar * 2 if operation == "clear_denoms" else scalar / 2
        return scalar, {powers: value * 2 for powers, value in rows.items()}

    monkeypatch.setattr(_normalization, "_generate", forge)
    with pytest.raises(RuntimeError, match="canonical"):
        getattr(source, operation)()


@native_only
def test_zero_primitive_requires_zero_output_in_addition_to_zero_content(monkeypatch):
    from sympy.polys import _normalization
    x = sp.Symbol("zero_primitive")
    monkeypatch.setattr(_normalization, "_generate",
                        lambda *args, **kwargs: (Fraction(0), {(0,): Fraction(7)}))
    with pytest.raises(RuntimeError, match="support"):
        sp.Poly(0, x, domain="QQ").primitive()


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_original_poly_metadata_is_frozen_through_projection(monkeypatch, operation, field):
    from sympy.polys import _coefficient_queries
    x, y = sp.symbols("x y")
    source = sp.Poly(2*x + 4*y, x, y, domain="QQ")
    project = _coefficient_queries._project

    def mutate(*args, **kwargs):
        result = project(*args, **kwargs)
        setattr(source, field, {"_expr": x-y, "_gens": (y, x), "_domain": "ZZ"}[field])
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        getattr(source, operation)()


@native_only
def test_actual_constructed_expression_is_projected_and_verified(monkeypatch):
    from sympy.polys import _arithmetic, _coefficient_queries
    x = sp.Symbol("actual_normalized_expression")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    project = _coefficient_queries._project
    seen = []

    def observe(value, bindings, *args, **kwargs):
        assert type(bindings) is list
        seen.append(value)
        return project(value, bindings, *args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_project", observe)
    monkeypatch.setattr(_arithmetic, "_expression", lambda *args, **kwargs: x + 3)
    with pytest.raises(RuntimeError, match="identity"):
        source.monic()
    assert len(seen) == 3


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("cancelled", (False, True))
def test_empty_or_cancelled_session_never_reaches_native_projection(monkeypatch, operation, cancelled):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries
    x = sp.Symbol("normalization_cancelled")
    source = sp.Poly(2*x + 4, x, domain="QQ")

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled normalization reached coefficient projection")

    monkeypatch.setattr(_coefficient_queries, "_project", forbidden)
    with supervised_callback_session(max_nested_steps=1_000_000 if cancelled else 0) as session:
        if cancelled:
            session.cancel()
        with pytest.raises((RuntimeError, ValueError)):
            getattr(source, operation)()


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_exact_one_less_and_cumulative_session_limits(operation):
    from sympy.core import supervised_callback_session
    x, y = sp.symbols("x y")
    source = sp.Poly((x+y)**3/6 + x/10, x, y, domain="QQ")
    method = getattr(source, operation)
    expected = method()
    with supervised_callback_session(max_nested_steps=50_000_000) as measured:
        result = method()
        cost = measured.consumed_nested_steps
    assert result == expected and cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        result = method()
        assert exact.consumed_nested_steps == cost
    assert result == expected
    with supervised_callback_session(max_nested_steps=cost-1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            method()
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost-1) as shared:
        result = method()
        with pytest.raises((RuntimeError, ValueError)):
            method()
        assert shared.cancelled or shared.unknown_effect_tainted
    assert result == expected


@native_only
def test_native_projection_work_counts_against_the_same_phase_limit(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _normalization
    x = sp.Symbol("normalization_phase_limit")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    project = _coefficient_queries._project
    monkeypatch.setattr(_normalization, "_PHASE_STEPS", 100_000)

    def spend(*args, **kwargs):
        result = project(*args, **kwargs)
        args[-1].charge_nested_steps_atomic(100_000)
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", spend)
    with supervised_callback_session(max_nested_steps=50_000_000) as session:
        with pytest.raises(ValueError, match="phase"):
            source.monic()
        assert session.cancelled
        assert session.consumed_nested_steps < 50_000_000


@native_only
@pytest.mark.parametrize("operation", ("content", "primitive", "clear_denoms"))
def test_returned_scalar_is_frozen_through_final_publication(monkeypatch, operation):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries, _normalization
    x = sp.Symbol("normalization_scalar_publication")
    source = sp.Poly(7*x/15 + sp.Rational(14, 15), x, domain="QQ")
    charge, rational = _coefficient_queries._charge, _normalization.Rational
    calls, scalars = [], []

    def observe(*args, **kwargs):
        calls.append(None)
        return charge(*args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_charge", observe)
    getattr(source, operation)()
    last = len(calls)
    calls.clear()

    def capture(*args):
        value = rational(*args)
        scalars.append((value, value._value))
        return value

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        calls.append(None)
        if len(calls) == last:
            scalars[-1][0]._value = _native.py_integer(99)
        return result

    monkeypatch.setattr(_normalization, "Rational", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            getattr(source, operation)()
    finally:
        for scalar, original in scalars:
            scalar._value = original
    assert len(calls) == last


@native_only
def test_result_metadata_cannot_change_during_final_publication(monkeypatch):
    from sympy.polys import _coefficient_queries, _finitefield
    x = sp.Symbol("normalization_result_publication")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    state_type, charge = _finitefield._PolyState, _coefficient_queries._charge
    outputs = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not source:
            outputs.append(value)
        return state

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if outputs:
            outputs[-1]._domain = "ZZ"
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        source.monic()
    assert len(outputs) == 1


@native_only
def test_standalone_request_creation_cannot_replace_the_original(monkeypatch):
    from sympy.polys import _normalization
    x = sp.Symbol("normalization_before_request")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    manager = _normalization.supervised_callback_session

    def mutate(**kwargs):
        source._expr = x + 3
        return manager(**kwargs)

    monkeypatch.setattr(_normalization, "supervised_callback_session", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        source.monic()


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_checked_failure_is_not_retried_through_generic_coefficients(monkeypatch, operation):
    from sympy.polys import _coefficient_queries
    x = sp.Symbol("normalization_no_retry")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    error = RuntimeError("original exact normalization refused")

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(_coefficient_queries, "_project", refuse)
    with pytest.raises(RuntimeError) as caught:
        getattr(source, operation)()
    assert caught.value is error


@pytest.mark.parametrize("value", (0, 1, 2))
@pytest.mark.parametrize("symbolic", (False, True))
def test_profile_top_level_constants_require_explicit_generators(value, symbolic):
    source = sp.Integer(value) if symbolic else value
    with pytest.raises(ComputationFailed, match="without generators"):
        sp.monic(source)
    x = sp.Symbol("explicit_constant_axis")
    assert sp.monic(source, x) == (sp.Integer(0) if value == 0 else sp.Integer(1))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_explicit_auto_overrides_domain_and_keeps_added_axes(cls):
    x, y, unused = sp.symbols("x y unused")
    source = cls(2*x + y, x, y, domain="ZZ")
    assert_polynomial(sp.monic(source, domain="ZZ", auto=True), cls, x + y/2, (x, y), "QQ")
    assert_polynomial(sp.monic(source, unused, y, x), cls, 2*x + y,
                      (unused, y, x), "QQ")


@native_only
@pytest.mark.parametrize("polys", (False, True))
def test_top_level_output_shaping_performs_no_checks_after_publication(monkeypatch, polys):
    from sympy.polys import _finitefield, _normalization
    x = sp.Symbol("normalization_output_adaptation")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    publish = _normalization._publish
    unchanged = _normalization._EntrySource.unchanged
    state_type = _finitefield._PolyState
    outputs, mutations = [], []
    finished = False

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not source:
            outputs.append(value)
        return state

    def finish(*args, **kwargs):
        nonlocal finished
        result = publish(*args, **kwargs)
        finished = True
        return result

    def mutate(entry):
        result = unchanged(entry)
        if finished:
            mutations.append(True)
            outputs[-1]._expr = x + 99
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_normalization, "_publish", finish)
    monkeypatch.setattr(_normalization._EntrySource, "unchanged", mutate)
    result = sp.monic(source, polys=polys)
    assert finished and outputs and mutations == []
    if polys:
        assert_polynomial(result, sp.Poly, x + 2, (x,), "QQ")
    else:
        assert result == x + 2


@native_only
@pytest.mark.parametrize("polys", (False, True))
def test_top_level_final_entrance_check_cannot_mutate_result_fields(monkeypatch, polys):
    from sympy.polys import _finitefield, _normalization
    x = sp.Symbol("normalization_final_entrance")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    unchanged = _normalization._EntrySource.unchanged
    state_type = _finitefield._PolyState
    outputs = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not source:
            outputs.append(value)
        return state

    def mutate(entry):
        result = unchanged(entry)
        if outputs:
            outputs[-1]._expr = x + 99
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_normalization._EntrySource, "unchanged", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        sp.monic(source, polys=polys)


@native_only
def test_correct_native_expression_cannot_be_published_in_a_forged_integer_owner(monkeypatch):
    from sympy.core import _native_expr
    from sympy.polys import _arithmetic
    x = sp.Symbol("normalization_forged_output_atom")
    source = sp.Poly(2*x + 4, x, domain="QQ")
    forged = sp.Integer(7)
    original = forged._value
    monkeypatch.setattr(_arithmetic, "_expression", lambda *args, **kwargs: forged)
    try:
        forged._value = _native_expr(x + 2)
        with pytest.raises(ValueError, match="numeric owner"):
            source.monic()
    finally:
        forged._value = original
