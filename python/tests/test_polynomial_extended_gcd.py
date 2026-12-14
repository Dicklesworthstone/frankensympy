"""Extended polynomial Euclid profiles and independent certificate checks."""

from fractions import Fraction

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, DomainError, NotInvertible, UnificationFailed


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked extended GCD")
CLASSES = (sp.Poly, sp.PurePoly)
OPERATIONS = ("gcdex", "half_gcdex", "invert")


def assert_polynomial(value, cls, expression, generators):
    assert type(value) is cls
    assert value.gens == generators
    assert str(value.domain) == "QQ"
    assert value.as_expr() == expression


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", range(6))
def test_profile_complete_bezout_and_half_normalization(cls, index):
    x = sp.Symbol("x")
    f, g, a, b, h = (
        (2*x**2 - 2, 3*x**2 - 6*x + 3, sp.Rational(1, 4), -sp.Rational(1, 6), x - 1),
        (x**4 - 1, x**3 - 1, 1, -x, x - 1),
        (x/2 + 1, x/3 + 1, -2, 3, 1),
        (0, 3*x + 3, 0, sp.Rational(1, 3), x + 1),
        (2, 3, 0, sp.Rational(1, 3), 1),
        (-2*x - 3, -5*x - 7, -5, 2, 1),
    )[index]
    left, right = cls(f, x, domain="QQ"), cls(g, x, domain="QQ")
    result = left.gcdex(right)
    assert type(result) is tuple and len(result) == 3
    for value, expected in zip(result, (a, b, h)):
        assert_polynomial(value, cls, expected, (x,))
    half = left.half_gcdex(right)
    assert type(half) is tuple and len(half) == 2
    for value, expected in zip(half, (a, h)):
        assert_polynomial(value, cls, expected, (x,))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", range(6))
def test_profile_inverse_reduced_representatives(cls, index):
    x = sp.Symbol("x")
    f, g, inverse = (
        (x**2 - 1, 2*x - 1, -sp.Rational(4, 3)),
        (2*x + 3, 5*x + 7, 5),
        (x, x**2 + 1, -x),
        (x + 1, x**3 - 2, x**2/3 - x/3 + sp.Rational(1, 3)),
        (0, 3, 0),
        (2, 3*x + 3, sp.Rational(1, 2)),
    )[index]
    result = cls(f, x, domain="ZZ").invert(cls(g, x, domain="ZZ"))
    assert_polynomial(result, cls, inverse, (x,))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_complete_identity_keeps_cancelled_high_degree_terms(cls):
    x = sp.Symbol("x")
    left, right = cls(x**256, x, domain="QQ"), cls(x**255 + 1, x, domain="QQ")
    for value, expected in zip(left.gcdex(right), (x**254, 1 - x**255, 1)):
        assert_polynomial(value, cls, expected, (x,))
    assert_polynomial(left.invert(right), cls, x**254, (x,))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("domains", (("ZZ", "ZZ"), ("ZZ", "QQ"), ("QQ", "ZZ")))
def test_profile_domain_promotion_and_auto_false(cls, operation, domains):
    x = sp.Symbol("x")
    left, right = cls(x**2 - 1, x, domain=domains[0]), cls(x - 2, x, domain=domains[1])
    result = getattr(left, operation)(right)
    for value in result if type(result) is tuple else (result,):
        assert type(value) is cls and str(value.domain) == "QQ"
    if domains == ("ZZ", "ZZ"):
        with pytest.raises(DomainError):
            getattr(left, operation)(right, auto=False)
    else:
        assert getattr(left, operation)(right, auto=False) == result


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("left_cls", CLASSES)
@pytest.mark.parametrize("right_cls", CLASSES)
def test_profile_left_class_selects_named_or_ordinal_ring(operation, left_cls, right_cls):
    x, y = sp.Symbol("axis", positive=True), sp.Dummy("axis")
    left, right = left_cls(x**2 - 1, x, domain="QQ"), right_cls(y - 2, y, domain="ZZ")
    if left_cls is sp.Poly:
        with pytest.raises(ValueError, match="univariate"):
            getattr(left, operation)(right)
        return
    result = getattr(left, operation)(right)
    expected = {"gcdex": (sp.Rational(1, 3), -x/3 - sp.Rational(2, 3), 1),
                "half_gcdex": (sp.Rational(1, 3), 1), "invert": (sp.Rational(1, 3),)}[operation]
    for value, expression in zip(result if type(result) is tuple else (result,), expected):
        assert_polynomial(value, sp.PurePoly, expression, (x,))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_methods_require_existing_ground_scalars(cls, operation):
    x = sp.Symbol("x")
    integer, rational = cls(x + 1, x, domain="ZZ"), cls(x + 1, x, domain="QQ")
    with pytest.raises(UnificationFailed):
        getattr(integer, operation)(sp.Rational(1, 2))
    for polynomial in (integer, rational):
        with pytest.raises(UnificationFailed):
            getattr(polynomial, operation)(x - 2)
    if cls is sp.PurePoly:
        # The pinned upstream scalar bug is characterized separately below.
        return
    result = getattr(rational, operation)(sp.Rational(1, 2))
    expected = {"gcdex": (0, 2, 1), "half_gcdex": (0, 1), "invert": (0,)}[operation]
    for value, expression in zip(result if type(result) is tuple else (result,), expected):
        assert_polynomial(value, cls, expression, (x,))


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_unused_axes_still_make_a_multivariate_ring(cls, operation):
    x, y = sp.symbols("x y")
    with pytest.raises(ValueError, match="univariate"):
        getattr(cls(x + 1, x, y), operation)(cls(x + 2, x, y))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_zero_modulus_distinguishes_full_half_and_inverse(cls):
    x = sp.Symbol("x")
    zero = cls(0, x, domain="QQ")
    for expression in (0, 2, 2*x + 2):
        polynomial = cls(expression, x, domain="QQ")
        with pytest.raises(ZeroDivisionError):
            polynomial.gcdex(zero)
        if expression == 0:
            with pytest.raises(ZeroDivisionError):
                polynomial.half_gcdex(zero)
        else:
            s, h = polynomial.half_gcdex(zero)
            assert_polynomial(s, cls, sp.Rational(1, 2), (x,))
            assert_polynomial(h, cls, 1 if expression == 2 else x + 1, (x,))
        with pytest.raises(NotInvertible if expression == 2*x + 2 else ZeroDivisionError):
            polynomial.invert(zero)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", (0, 1, 2))
def test_profile_nonunits_are_refused(cls, index):
    x = sp.Symbol("x")
    source = (0, x + 1, x**2 - 1)[index]
    with pytest.raises(NotInvertible):
        cls(source, x, domain="QQ").invert(cls(x + 1, x, domain="QQ"))


def test_profile_module_functions_and_poly_output():
    x = sp.Symbol("x")
    f, g = x**2 - 1, x - 2
    assert sp.gcdex(f, g, x) == (sp.Rational(1, 3), -x/3 - sp.Rational(2, 3), 1)
    assert sp.half_gcdex(f, g, x) == (sp.Rational(1, 3), 1)
    assert sp.invert(f, g, x) == sp.Rational(1, 3)
    for operation in OPERATIONS:
        result = getattr(sp, operation)(f, g, x, polys=True)
        for value in result if type(result) is tuple else (result,):
            assert type(value) is sp.Poly and str(value.domain) == "QQ"


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_original_declaration_is_admitted_before_promotion(operation):
    x = sp.Symbol("x")
    invalid, valid = sp.Poly(x/2, x, domain="ZZ"), sp.Poly(x + 1, x, domain="QQ")
    with pytest.raises(CoercionFailed):
        getattr(invalid, operation)(valid)
    with pytest.raises(CoercionFailed):
        getattr(valid, operation)(invalid)


@native_only
@pytest.mark.parametrize("operation,member", (
    ("gcdex", "s"), ("gcdex", "t"), ("gcdex", "h"),
    ("half_gcdex", "left_quotient"), ("half_gcdex", "right_quotient"),
    ("invert", "inverse"), ("invert", "inverse_quotient"),
))
def test_independent_checker_rejects_forged_certificate_members(monkeypatch, operation, member):
    from sympy.polys import _extended_gcd

    x = sp.Symbol("x")
    generate = _extended_gcd._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        candidate[member][0] = Fraction(97)
        return candidate

    monkeypatch.setattr(_extended_gcd, "_generate", forge)
    with pytest.raises(RuntimeError, match="verification"):
        getattr(sp.Poly(x**2 - 1, x), operation)(sp.Poly(x - 2, x))


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_bezout_alone_cannot_certify_a_false_common_divisor(monkeypatch, operation):
    from sympy.polys import _extended_gcd

    x = sp.Symbol("x")
    generate = _extended_gcd._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        # This is a true monic Bezout identity, but f does not divide g.
        candidate.update(s={0: Fraction(1)}, t={}, h={1: Fraction(1), 0: Fraction(1)},
                         left_quotient={0: Fraction(1)}, right_quotient={})
        return candidate

    monkeypatch.setattr(_extended_gcd, "_generate", forge)
    with pytest.raises(RuntimeError, match="right divisibility"):
        getattr(sp.Poly(x + 1, x), operation)(sp.Poly(x**2 + 1, x))


@native_only
def test_common_divisibility_alone_cannot_certify_a_false_bezout_tuple(monkeypatch):
    from sympy.polys import _extended_gcd

    x = sp.Symbol("x")
    generate = _extended_gcd._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        candidate["s"], candidate["t"] = {}, {}
        return candidate

    monkeypatch.setattr(_extended_gcd, "_generate", forge)
    with pytest.raises(RuntimeError, match="Bezout identity"):
        sp.Poly(x**2 - 1, x).gcdex(sp.Poly(x - 2, x))


@native_only
def test_valid_but_noncanonical_bezout_coefficients_are_refused(monkeypatch):
    from sympy.polys import _extended_gcd

    x = sp.Symbol("x")
    generate = _extended_gcd._generate

    def forge(*args, **kwargs):
        candidate = generate(*args, **kwargs)
        candidate["s"] = {1: Fraction(1), 0: Fraction(-5, 3)}
        candidate["t"] = {2: Fraction(-1), 1: Fraction(-1, 3), 0: Fraction(1, 3)}
        return candidate

    monkeypatch.setattr(_extended_gcd, "_generate", forge)
    with pytest.raises(RuntimeError, match="Bezout degree"):
        sp.Poly(x**2 - 1, x).gcdex(sp.Poly(x - 2, x))


@native_only
@pytest.mark.parametrize("member", (0, 1, 2))
def test_every_actual_public_expression_is_projected_again(monkeypatch, member):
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
        sp.Poly(x**2 - 1, x).gcdex(sp.Poly(x - 2, x))


@native_only
def test_output_numeric_owners_must_match_their_native_kind(monkeypatch):
    from sympy.core import Basic
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    forged = sp.Integer(1019)
    value = Basic.__dict__["_value"]
    monkeypatch.setattr(forged, "_value", value.__get__(sp.Rational(1, 3), Basic))
    build, calls = _arithmetic._expression, 0

    def substitute(*args, **kwargs):
        nonlocal calls
        expression = build(*args, **kwargs)
        calls += 1
        return forged if calls == 1 else expression

    monkeypatch.setattr(_arithmetic, "_expression", substitute)
    with pytest.raises(ValueError, match="integer owner"):
        left.gcdex(right)


@native_only
def test_source_mutation_during_session_creation_is_refused(monkeypatch):
    import threading

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    replacement = x - 3
    identify, changed = threading.get_ident, False
    owner = identify()

    def mutate():
        nonlocal changed
        current = identify()
        if current == owner and not changed:
            changed = True
            right._expr = replacement
        return current

    monkeypatch.setattr(threading, "get_ident", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        left.gcdex(right)
    assert changed


@native_only
@pytest.mark.parametrize("operation,count", (("gcdex", 3), ("half_gcdex", 2), ("invert", 1)))
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_tuple_and_all_members_survive_final_publication(monkeypatch, operation, count, field):
    from sympy.polys import _coefficient_queries, _finitefield

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    replacement = {"_expr": x + 99, "_gens": (y,), "_domain": "ZZ"}[field]
    state_type, charge = _finitefield._PolyState, _coefficient_queries._charge
    results = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not left and value is not right:
            results.append(value)
        return state

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if len(results) == count:
            setattr(results[0], field, replacement)
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        getattr(left, operation)(right)
    assert len(results) == count


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_expression_conversion_occurs_inside_retained_publication(monkeypatch, operation):
    from sympy.core import Basic
    from sympy.polys import _coefficient_queries, _extended_gcd, _finitefield

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    retain, charge = _finitefield._Retained, _coefficient_queries._charge
    publication = None
    replacement = Basic.__dict__["_value"].__get__(sp.Integer(99), Basic)

    def capture(expressions, gens, states=(), containers=()):
        nonlocal publication
        result = retain(expressions, gens, states, containers)
        if len(containers) == 2:
            publication = containers[1]
        return result

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if publication is not None:
            monkeypatch.setattr(publication[0], "_value", replacement)
        return result

    monkeypatch.setattr(_finitefield, "_Retained", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        _extended_gcd.extended_gcd(left, right, operation=operation, _polys=False)
    assert publication is not None


@native_only
def test_reconstructed_operands_cannot_erase_an_original_declared_ring():
    from sympy.polys import _extended_gcd, _finitefield

    x = sp.Symbol("x")
    original = sp.Poly(x/2, x, domain="ZZ")
    state = _finitefield._PolyState(original, require_field=False)
    source = _finitefield._Retained([state.expression], state.gens, (state,))
    converted, other = sp.Poly(x/2, x, domain="QQ"), sp.Poly(x + 1, x, domain="QQ")
    with pytest.raises(CoercionFailed):
        _extended_gcd.extended_gcd(converted, other, operation="gcdex",
                                  _states=(original,), _originals=(source,))


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_exact_shared_request_budget_is_cumulative(operation):
    from sympy.core import supervised_callback_session

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    with supervised_callback_session(max_nested_steps=64_000_000) as measured:
        getattr(left, operation)(right)
        cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        getattr(left, operation)(right)
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            getattr(left, operation)(right)
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost - 1) as shared:
        getattr(left, operation)(right)
        with pytest.raises((RuntimeError, ValueError)):
            getattr(left, operation)(right)
        assert shared.cancelled or shared.unknown_effect_tainted


@native_only
def test_phase_work_limit_cancels_the_original_request(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _extended_gcd

    x = sp.Symbol("x")
    left, right = sp.Poly(x + 1, x), sp.Poly(x + 2, x)
    monkeypatch.setattr(_extended_gcd, "_PHASE_STEPS", 1)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            left.gcdex(right)
        assert request.cancelled


@native_only
def test_projection_failure_never_retries_legacy_euclid(monkeypatch):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    left, right = sp.Poly(x + 1, x), sp.Poly(x + 2, x)
    failure = RuntimeError("stopped original exact Euclidean request")
    legacy_calls = []

    def stop(*args, **kwargs):
        raise failure

    def legacy(*args, **kwargs):
        legacy_calls.append(True)
        raise AssertionError("legacy Euclid must not run after checked entry")

    monkeypatch.setattr(_coefficient_queries, "_project", stop)
    monkeypatch.setattr(_native, "poly_gcdex_native", legacy)
    with pytest.raises(RuntimeError) as error:
        left.gcdex(right)
    assert error.value is failure and legacy_calls == []


@native_only
def test_degree_bounds_and_preselected_generic_domains():
    from sympy.polys import _extended_gcd

    x, a = sp.symbols("x a")
    with pytest.raises(ValueError, match="256|degree"):
        sp.Poly(x**257 + 1, x).gcdex(sp.Poly(x + 1, x))
    generic = sp.Poly(x + a, x, domain="QQ[a]")
    assert _extended_gcd.extended_gcd(generic, generic, operation="gcdex") is NotImplemented


@pytest.mark.skipif(NATIVE, reason="Known SymPy 1.14 PurePoly scalar representation bug")
@pytest.mark.parametrize("operation", OPERATIONS)
def test_oracle_discrepancy_purepoly_nonzero_ground_scalar_bug(operation):
    x = sp.Symbol("x")
    with pytest.raises(TypeError, match="has no len"):
        getattr(sp.PurePoly(x + 1, x, domain="QQ"), operation)(sp.Rational(1, 2))


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("domain,ratio", (("QQ", (1, 2)), ("ZZ", (2, 1))))
def test_purepoly_ground_scalar_extension_preserves_exact_field_results(operation, domain, ratio):
    x = sp.Symbol("x")
    scalar = sp.Rational(*ratio)
    result = getattr(sp.PurePoly(x + 1, x, domain=domain), operation)(scalar)
    expected = {"gcdex": (0, 1/scalar, 1), "half_gcdex": (0, 1), "invert": (0,)}[operation]
    for value, expression in zip(result if type(result) is tuple else (result,), expected):
        assert_polynomial(value, sp.PurePoly, expression, (x,))


@native_only
@pytest.mark.parametrize("projection_index", (1, 3))
def test_native_projection_charges_count_toward_the_phase_limit(monkeypatch, projection_index):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _extended_gcd

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 - 1, x), sp.Poly(x - 2, x)
    project, calls = _coefficient_queries._project, 0

    def spend_native_budget(source, bindings, domain, order, session):
        nonlocal calls
        result = project(source, bindings, domain, order, session)
        calls += 1
        if calls == projection_index:
            _coefficient_queries._charge(session, _extended_gcd._PHASE_STEPS)
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", spend_native_budget)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            left.gcdex(right)
        assert request.cancelled
        assert request.consumed_nested_steps < request.max_nested_steps
    assert calls == projection_index
