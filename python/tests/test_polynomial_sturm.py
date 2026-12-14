"""Exact Sturm profiles and independent normalization/remainder checks."""

from fractions import Fraction

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, DomainError


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked Sturm sequences")
CLASSES = (sp.Poly, sp.PurePoly)


def assert_sequence(result, cls, expected, generator):
    assert type(result) is list and len(result) == len(expected)
    for value, expression in zip(result, expected):
        assert type(value) is cls
        assert value.gens == (generator,) and value.gens[0] is generator
        assert str(value.domain) == "QQ"
        assert value.as_expr() == expression


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", range(11))
def test_profile_monic_square_free_start_and_exact_remainders(cls, index):
    x = sp.Symbol("x")
    source, expected = (
        (0, [0]),
        (7, [1]),
        (-sp.Rational(3, 5), [1]),
        (3*x + 6, [x + 2, 1]),
        (2*(x**2 - 1)**2, [x**2 - 1, 2*x, 1]),
        (-(x - 1)**3*(x + 2)**2, [x**2 + x - 2, 2*x + 1, sp.Rational(9, 4)]),
        (x**3 - 2*x - 5, [x**3 - 2*x - 5, 3*x**2 - 2, 4*x/3 + 5, -sp.Rational(643, 16)]),
        (x**4 + 1, [x**4 + 1, 4*x**3, -1]),
        (x**2 + 1, [x**2 + 1, 2*x, -1]),
        ((2*x + 2)**2*(3*x - 1),
         [x**2 + 2*x/3 - sp.Rational(1, 3), 2*x + sp.Rational(2, 3), sp.Rational(4, 9)]),
        (2*x**3/3 + 5*x/7 + 1,
         [x**3 + 15*x/14 + sp.Rational(3, 2), 3*x**2 + sp.Rational(15, 14),
          -5*x/7 - sp.Rational(3, 2), -sp.Rational(10011, 700)]),
    )[index]
    assert_sequence(cls(source, x, domain="QQ").sturm(), cls, expected, x)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("index", range(3))
def test_profile_auto_promotion_requires_a_field_even_for_zero_and_constants(cls, domain, index):
    x = sp.Symbol("x")
    expression, expected = ((0, [0]), (-3, [1]), (2*(x - 1)**2, [x - 1, 1]))[index]
    source = cls(expression, x, domain=domain)
    assert_sequence(source.sturm(), cls, expected, x)
    if domain == "ZZ":
        with pytest.raises(DomainError):
            source.sturm(auto=False)
    else:
        assert_sequence(source.sturm(auto=False), cls, expected, x)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", range(3))
def test_profile_original_typed_axis_is_preserved_in_every_member(cls, index):
    x = (sp.Symbol("axis", positive=True), sp.Symbol("axis", negative=True), sp.Dummy("axis"))[index]
    source = cls(2*(x**2 - 1)**2, x, domain="ZZ")
    assert_sequence(source.sturm(), cls, [x**2 - 1, 2*x, 1], x)


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_unused_axes_still_define_a_multivariate_ring(cls):
    x, y = sp.symbols("x y")
    with pytest.raises(ValueError, match="univariate"):
        cls(x + 1, x, y).sturm()


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_degree_64_source_can_have_a_short_square_free_sequence(cls):
    x = sp.Symbol("x")
    assert_sequence(cls(3*x**64, x).sturm(), cls, [x, 1], x)


@pytest.mark.parametrize("cls", (None,) + CLASSES)
@pytest.mark.parametrize("polys", (None, True, False))
def test_profile_module_function_preserves_the_public_output_shape(cls, polys):
    x = sp.Symbol("x")
    expression = 2*(x**2 - 1)**2
    source = expression if cls is None else cls(expression, x)
    options = {} if polys is None else {"polys": polys}
    result = sp.sturm(source, x, **options)
    wants_polys = cls is not None if polys is None else polys
    if wants_polys:
        assert_sequence(result, sp.Poly if cls is None else cls, [x**2 - 1, 2*x, 1], x)
    else:
        assert type(result) is list and result == [x**2 - 1, 2*x, 1]


@native_only
def test_original_declared_ring_is_admitted_before_promotion():
    x = sp.Symbol("x")
    with pytest.raises(CoercionFailed):
        sp.Poly(x/2 + 1, x, domain="ZZ").sturm()


@native_only
def test_reconstructed_operand_cannot_erase_an_original_declared_ring():
    from sympy.polys import _finitefield, _sturm

    x = sp.Symbol("x")
    original = sp.Poly(x/2 + 1, x, domain="ZZ")
    state = _finitefield._PolyState(original, require_field=False)
    source = _finitefield._Retained([state.expression], state.gens, (state,))
    converted = sp.Poly(x/2 + 1, x, domain="QQ")
    with pytest.raises(CoercionFailed):
        _sturm.polynomial_sturm(converted, _states=(original,), _originals=(source,))


@native_only
@pytest.mark.parametrize("member", ("derivative", "s", "t", "h", "left_quotient", "right_quotient"))
def test_complete_square_free_certificate_rejects_each_forged_member(monkeypatch, member):
    from sympy.polys import _sturm

    x = sp.Symbol("x")
    generate = _sturm._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        rows = candidate[member] if member == "derivative" else candidate["gcd"][member]
        rows[0] = Fraction(97)
        return candidate

    monkeypatch.setattr(_sturm, "_generate", forge)
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly((x**2 - 1)**2, x).sturm()


@native_only
@pytest.mark.parametrize("mutation", ("first", "derivative", "remainder", "quotient", "terminal", "truncated"))
def test_every_signed_remainder_and_terminal_zero_are_verified(monkeypatch, mutation):
    from sympy.polys import _sturm

    x = sp.Symbol("x")
    generate = _sturm._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        if mutation in ("first", "derivative", "remainder"):
            index = {"first": 0, "derivative": 1, "remainder": 2}[mutation]
            candidate["sequence"][index][0] = Fraction(97)
        elif mutation in ("quotient", "terminal"):
            candidate["quotients"][0 if mutation == "quotient" else -1][0] = Fraction(97)
        else:
            candidate["sequence"].pop()
            candidate["quotients"].pop()
        return candidate

    monkeypatch.setattr(_sturm, "_generate", forge)
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly(x**3 - 2*x - 5, x).sturm()


@native_only
def test_checker_does_not_reuse_the_division_generator(monkeypatch):
    from sympy.polys import _extended_gcd, _sturm

    x = sp.Symbol("x")
    generate = _sturm._generate

    def stop(*args, **kwargs):
        raise AssertionError("verification must not perform generator division")

    def finish_generation(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        monkeypatch.setattr(_extended_gcd, "_divide", stop)
        return candidate

    monkeypatch.setattr(_sturm, "_generate", finish_generation)
    assert_sequence(sp.Poly((x**2 - 1)**2, x).sturm(), sp.Poly, [x**2 - 1, 2*x, 1], x)


@native_only
@pytest.mark.parametrize("member", range(4))
def test_every_actual_public_expression_is_reprojected(monkeypatch, member):
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    build, calls = _arithmetic._expression, 0

    def substitute(*args, **kwargs):
        nonlocal calls
        expression = build(*args, **kwargs)
        index = calls
        calls += 1
        return expression + 1 if index == member else expression

    monkeypatch.setattr(_arithmetic, "_expression", substitute)
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly(x**3 - 2*x - 5, x).sturm()


@native_only
def test_output_numeric_owner_is_checked_even_when_native_value_is_correct(monkeypatch):
    from sympy.core import Basic
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    polynomial = sp.Poly((x - 1)**3*(x + 2)**2, x)
    forged = sp.Integer(1019)
    value = Basic.__dict__["_value"]
    monkeypatch.setattr(forged, "_value", value.__get__(sp.Rational(9, 4), Basic))
    build, calls = _arithmetic._expression, 0

    def substitute(*args, **kwargs):
        nonlocal calls
        expression = build(*args, **kwargs)
        calls += 1
        return forged if calls == 3 else expression

    monkeypatch.setattr(_arithmetic, "_expression", substitute)
    with pytest.raises(ValueError, match="integer owner"):
        polynomial.sturm()


@native_only
def test_source_mutation_during_session_creation_is_refused(monkeypatch):
    import threading

    x = sp.Symbol("x")
    polynomial = sp.Poly(x**2 - 1, x)
    replacement = x**2 + 1
    identify, changed = threading.get_ident, False
    owner = identify()

    def mutate():
        nonlocal changed
        current = identify()
        if current == owner and not changed:
            changed = True
            polynomial._expr = replacement
        return current

    monkeypatch.setattr(threading, "get_ident", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        polynomial.sturm()
    assert changed


@native_only
@pytest.mark.parametrize("polys", (True, False))
@pytest.mark.parametrize("mutation", ("append", "reverse", "replace", "remove"))
def test_the_actual_public_list_is_retained_through_final_charge(monkeypatch, polys, mutation):
    from sympy.polys import _coefficient_queries, _finitefield, _sturm

    x = sp.Symbol("x")
    source = sp.Poly(x**2 - 1, x)
    retain, charge = _finitefield._Retained, _coefficient_queries._charge
    public, changed = None, False

    def capture(expressions, gens, states=(), containers=()):
        nonlocal public
        result = retain(expressions, gens, states, containers)
        if len(containers) == 2:
            public = containers[1]
        return result

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if public is not None and not changed:
            changed = True
            if mutation == "append":
                public.append(public[0])
            elif mutation == "reverse":
                public.reverse()
            elif mutation == "replace":
                public[0] = public[-1]
            else:
                public.pop()
        return result

    monkeypatch.setattr(_finitefield, "_Retained", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        _sturm.polynomial_sturm(source, _polys=polys)
    assert changed


@native_only
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_every_polynomial_member_is_retained_through_publication(monkeypatch, field):
    from sympy.polys import _coefficient_queries, _finitefield

    x, y = sp.symbols("x y")
    source = sp.Poly(x**2 - 1, x)
    replacement = {"_expr": x + 99, "_gens": (y,), "_domain": "ZZ"}[field]
    state_type, charge = _finitefield._PolyState, _coefficient_queries._charge
    results = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not source:
            results.append(value)
        return state

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if len(results) == 3:
            setattr(results[0], field, replacement)
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        source.sturm()
    assert len(results) == 3


@native_only
@pytest.mark.parametrize("failure", ("cancel", "owner"))
def test_final_retention_callback_cannot_cancel_or_replace_native_owners(monkeypatch, failure):
    from sympy.core import _native, supervised_callback_session
    from sympy.polys import _coefficient_queries, _finitefield

    x = sp.Symbol("x")
    source = sp.Poly(x**2 - 1, x)
    retain = _finitefield._Retained
    unchanged = retain.unchanged
    publication, changed = None, False

    def capture(expressions, gens, states=(), containers=()):
        nonlocal publication
        result = retain(expressions, gens, states, containers)
        if len(containers) == 2:
            publication = result
        return result

    def mutate(self):
        nonlocal changed
        result = unchanged(self)
        if self is publication and not changed:
            changed = True
            if failure == "cancel":
                _coefficient_queries._SESSION_CANCEL(request)
            else:
                monkeypatch.setattr(_native, "prime_field_source_preflight_native", lambda *args: True)
        return result

    monkeypatch.setattr(retain, "unchanged", mutate)
    monkeypatch.setattr(_finitefield, "_Retained", capture)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(RuntimeError if failure == "cancel" else TypeError):
            source.sturm()
    assert changed


@native_only
def test_one_request_budget_covers_the_complete_sequence_and_is_cumulative():
    from sympy.core import supervised_callback_session

    x = sp.Symbol("x")
    source = sp.Poly((x**2 - 1)**2, x)
    with supervised_callback_session(max_nested_steps=64_000_000) as measured:
        source.sturm()
        cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        source.sturm()
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            source.sturm()
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost - 1) as shared:
        source.sturm()
        with pytest.raises((RuntimeError, ValueError)):
            source.sturm()
        assert shared.cancelled or shared.unknown_effect_tainted


@native_only
@pytest.mark.parametrize("projection_index", (1, 2))
def test_native_projection_costs_are_included_in_the_phase_cap(monkeypatch, projection_index):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _sturm

    x = sp.Symbol("x")
    source = sp.Poly(x**2 - 1, x)
    project, calls = _coefficient_queries._project, 0

    def spend(source, bindings, domain, order, session):
        nonlocal calls
        result = project(source, bindings, domain, order, session)
        calls += 1
        if calls == projection_index:
            _coefficient_queries._charge(session, _sturm._PHASE_STEPS)
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", spend)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            source.sturm()
        assert request.cancelled
        assert request.consumed_nested_steps < request.max_nested_steps
    assert calls == projection_index


@native_only
def test_checked_projection_failure_propagates_without_restarting(monkeypatch):
    from sympy.polys import _coefficient_queries, _sturm

    x = sp.Symbol("x")
    source = sp.Poly(x**2 - 1, x)
    failure = RuntimeError("stopped original exact Sturm request")
    calls = []

    def stop(*args, **kwargs):
        calls.append(True)
        raise failure

    monkeypatch.setattr(_coefficient_queries, "_project", stop)
    with pytest.raises(RuntimeError) as error:
        _sturm.polynomial_sturm(source)
    assert error.value is failure and calls == [True]


@native_only
def test_degree_bound_and_generic_route_are_selected_explicitly():
    from sympy.polys import _sturm

    x, a = sp.symbols("x a")
    with pytest.raises(ValueError, match="degree 64"):
        sp.Poly(x**65 + 1, x).sturm()
    assert _sturm.polynomial_sturm(sp.Poly(x + a, x, domain="QQ[a]")) is NotImplemented
