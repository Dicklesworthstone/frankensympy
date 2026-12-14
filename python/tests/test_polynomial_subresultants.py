"""Subresultant PRS profiles and complete independent identity checks."""

from fractions import Fraction

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, UnificationFailed


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked subresultants")
CLASSES = (sp.Poly, sp.PurePoly)


def assert_sequence(actual, expected, cls, generators, domain):
    assert type(actual) is list and len(actual) == len(expected)
    for value, expression in zip(actual, expected):
        assert type(value) is cls
        assert value.gens == generators
        assert str(value.domain) == domain
        assert value.as_expr() == expression


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("index", range(6))
def test_profile_complete_brown_sequences(cls, domain, index):
    x = sp.Symbol("x")
    left, right, tail = (
        (x**2 + 1, x**2 - 1, [-2]),
        (x**2 - 1, x**2 + 1, [2]),
        (2*x**2 + 3, 4*x**2 + 5, [-2]),
        (x**4 + x + 1, x**3 - 1, [2*x + 1, 9]),
        (6*x**3 + 6*x**2 + 2*x + 2, 10*x**2 + 14*x + 4, [296*x + 296]),
        (2*x**8 + 3*x**3 + 1, 3*x**5 + 2,
         [135*x**3 + 81, 2025*x**2 - 2250, 6750*x + 3645, -18439]),
    )[index]
    result = cls(left, x, domain=domain).subresultants(cls(right, x, domain=domain))
    assert_sequence(result, [left, right, *tail], cls, (x,), domain)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("reverse", (False, True))
def test_profile_rational_coefficients_and_degree_swapping(cls, reverse):
    x = sp.Symbol("x")
    left, right = x**3/2 + x/3 + sp.Rational(1, 5), x**2/3 + sp.Rational(2, 7)
    operands = (right, left) if reverse else (left, right)
    result = cls(operands[0], x, domain="QQ").subresultants(cls(operands[1], x, domain="QQ"))
    expected = [left, right, sp.Rational(1, 45) - 2*x/189, sp.Rational(1229, 694575)]
    assert_sequence(result, expected, cls, (x,), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_sparse_degree_bound_and_abnormal_descent(cls):
    x = sp.Symbol("x")
    result = cls(x**256, x, domain="ZZ").subresultants(cls(x**255 + 1, x, domain="ZZ"))
    assert_sequence(result, [x**256, x**255 + 1, -x, 1], cls, (x,), "ZZ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("index", range(9))
def test_profile_zero_constants_equal_inputs_and_exact_divisibility(cls, index):
    x = sp.Symbol("x")
    left, right, expected = (
        (0, 0, []),
        (0, 2*x + 2, [2*x + 2]),
        (2*x + 2, 0, [2*x + 2]),
        (0, -3, [-3]),
        (2, 3, [2, 3]),
        (3, 2, [3, 2]),
        (-3, 2*x + 2, [2*x + 2, -3]),
        (2*x + 2, 2*x + 2, [2*x + 2, 2*x + 2]),
        (2*x**3 - 2, x - 1, [2*x**3 - 2, x - 1]),
    )[index]
    result = cls(left, x, domain="ZZ").subresultants(cls(right, x, domain="ZZ"))
    assert_sequence(result, expected, cls, (x,), "ZZ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domains", (("ZZ", "ZZ"), ("ZZ", "QQ"), ("QQ", "ZZ"), ("QQ", "QQ")))
def test_profile_unified_domain_does_not_monic_normalize(cls, domains):
    x = sp.Symbol("x")
    left, right = cls(2*x**2 + 3, x, domain=domains[0]), cls(4*x**2 + 5, x, domain=domains[1])
    domain = "QQ" if "QQ" in domains else "ZZ"
    assert_sequence(left.subresultants(right), [2*x**2 + 3, 4*x**2 + 5, -2], cls, (x,), domain)


@pytest.mark.parametrize("left_cls", CLASSES)
@pytest.mark.parametrize("right_cls", CLASSES)
def test_profile_left_class_survives_swapped_degrees(left_cls, right_cls):
    x = sp.Symbol("x")
    left, right = left_cls(x - 2, x, domain="ZZ"), right_cls(x**2 - 1, x, domain="QQ")
    assert_sequence(left.subresultants(right), [x**2 - 1, x - 2, 3], left_cls, (x,), "QQ")


@pytest.mark.parametrize("right_cls", CLASSES)
def test_profile_purepoly_uses_ordinal_axes(right_cls):
    x, y = sp.Symbol("axis", positive=True), sp.Dummy("axis")
    left = sp.PurePoly(x**2 - 1, x, domain="QQ")
    right = right_cls(y - 2, y, domain="ZZ")
    assert_sequence(left.subresultants(right), [x**2 - 1, x - 2, 3], sp.PurePoly, (x,), "QQ")


@pytest.mark.parametrize("domain,scalar", (("ZZ", 2), ("QQ", sp.Rational(1, 2))))
def test_profile_poly_ground_scalar_keeps_the_existing_domain(domain, scalar):
    x = sp.Symbol("x")
    result = sp.Poly(x + 1, x, domain=domain).subresultants(scalar)
    assert_sequence(result, [x + 1, scalar], sp.Poly, (x,), domain)


def test_profile_ground_scalar_must_already_belong_to_the_ring():
    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x, domain="ZZ")
    with pytest.raises(UnificationFailed):
        polynomial.subresultants(sp.Rational(1, 2))
    with pytest.raises(UnificationFailed):
        polynomial.subresultants(x - 1)


@native_only
@pytest.mark.parametrize("domain,scalar", (("ZZ", 2), ("QQ", sp.Rational(1, 2))))
def test_purepoly_ground_scalar_extension_preserves_ordinal_class(domain, scalar):
    x = sp.Symbol("x")
    result = sp.PurePoly(x + 1, x, domain=domain).subresultants(scalar)
    assert_sequence(result, [x + 1, scalar], sp.PurePoly, (x,), domain)


@native_only
@pytest.mark.parametrize("side", (0, 1))
def test_original_zz_declarations_are_admitted_before_unification(side):
    x = sp.Symbol("x")
    operands = [sp.Poly(x + 1, x, domain="QQ"), sp.Poly(x/2, x, domain="ZZ")]
    if side == 0:
        operands.reverse()
    with pytest.raises(CoercionFailed):
        operands[0].subresultants(operands[1])


@native_only
@pytest.mark.parametrize("member,index", (("sequence", 0), ("sequence", 1), ("sequence", 2),
                                          ("sequence", 3), ("quotients", 0), ("quotients", 2)))
def test_each_sequence_member_and_quotient_is_independently_checked(monkeypatch, member, index):
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    generate = _subresultants._generate

    def forge(*args, **kwargs):
        proof = generate(*args, **kwargs)
        proof[member][index][0] = Fraction(97)
        return proof

    monkeypatch.setattr(_subresultants, "_generate", forge)
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly(x**4 + x + 1, x).subresultants(sp.Poly(x**3 - 1, x))


@native_only
@pytest.mark.parametrize("mode", ("truncate", "rescale", "omit_terminal", "false_zero"))
def test_complete_canonical_prs_is_stronger_than_a_last_remainder(monkeypatch, mode):
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    generate = _subresultants._generate

    def forge(*args, **kwargs):
        proof = generate(*args, **kwargs)
        if mode == "truncate":
            proof["sequence"].pop()
            proof["quotients"].pop()
        elif mode == "rescale":
            proof["sequence"][2] = {degree: 2*value for degree, value in proof["sequence"][2].items()}
        elif mode == "omit_terminal":
            proof["quotients"].pop()
        else:
            proof["sequence"], proof["quotients"] = [], []
        return proof

    monkeypatch.setattr(_subresultants, "_generate", forge)
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly(x**4 + x + 1, x).subresultants(sp.Poly(x**3 - 1, x))


@native_only
@pytest.mark.parametrize("left,right,sequence", ((0, 0, [{}]), (0, 2, []), (2, 0, [{0: Fraction(3)}])))
def test_zero_input_shortcuts_are_verified(monkeypatch, left, right, sequence):
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    monkeypatch.setattr(_subresultants, "_generate", lambda *args: {"sequence": sequence, "quotients": []})
    with pytest.raises(RuntimeError, match="verification"):
        sp.Poly(left, x).subresultants(sp.Poly(right, x))


@native_only
@pytest.mark.parametrize("member", range(4))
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
        sp.Poly(x**4 + x + 1, x).subresultants(sp.Poly(x**3 - 1, x))


@native_only
def test_numeric_output_owner_cannot_hide_a_polynomial(monkeypatch):
    from sympy.core import Basic
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    forged = sp.Integer(1019)
    value = Basic.__dict__["_value"]
    monkeypatch.setattr(forged, "_value", value.__get__(x**2 + 1, Basic))
    build, calls = _arithmetic._expression, 0

    def substitute(*args, **kwargs):
        nonlocal calls
        expression = build(*args, **kwargs)
        calls += 1
        return forged if calls == 1 else expression

    monkeypatch.setattr(_arithmetic, "_expression", substitute)
    with pytest.raises(ValueError, match="numeric owner"):
        left.subresultants(right)


@native_only
@pytest.mark.parametrize("mode", ("append", "remove", "replace", "reverse"))
def test_complete_public_list_is_retained_through_the_last_charge(monkeypatch, mode):
    from sympy.polys import _coefficient_queries, _subresultants

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    retain, charge = _subresultants._Publication, _coefficient_queries._charge
    publication = None

    def capture(value):
        nonlocal publication
        result = retain(value)
        publication = value
        return result

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if publication is not None:
            if mode == "append":
                publication.append(left)
            elif mode == "remove":
                publication.pop()
            elif mode == "replace":
                publication[0] = left
            else:
                publication.reverse()
        return result

    monkeypatch.setattr(_subresultants, "_Publication", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        left.subresultants(right)
    assert publication is not None


@native_only
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_all_poly_members_survive_final_publication(monkeypatch, field):
    from sympy.polys import _coefficient_queries, _finitefield

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    replacement = {"_expr": x + 99, "_gens": (y,), "_domain": "QQ"}[field]
    state_type, charge = _finitefield._PolyState, _coefficient_queries._charge
    results = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not left and value is not right:
            results.append(value)
        return state

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if len(results) == 3:
            setattr(results[-1], field, replacement)
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        left.subresultants(right)
    assert len(results) == 3


@native_only
def test_expression_output_is_retained_inside_publication(monkeypatch):
    from sympy.core import Basic
    from sympy.polys import _coefficient_queries, _subresultants

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    retain, charge = _subresultants._Publication, _coefficient_queries._charge
    publication = None
    replacement = Basic.__dict__["_value"].__get__(sp.Integer(99), Basic)

    def capture(value):
        nonlocal publication
        result = retain(value)
        publication = value
        return result

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if publication is not None:
            monkeypatch.setattr(publication[0], "_value", replacement)
        return result

    monkeypatch.setattr(_subresultants, "_Publication", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        _subresultants.polynomial_subresultants(left, right, _polys=False)
    assert publication is not None


@native_only
def test_source_mutation_during_session_creation_is_refused(monkeypatch):
    import threading

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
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
        left.subresultants(right)
    assert changed


@native_only
def test_reconstructed_sources_cannot_erase_an_original_declared_domain():
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    original = sp.Poly(x/2, x, domain="ZZ")
    converted, other = sp.Poly(x/2, x, domain="QQ"), sp.Poly(x + 1, x, domain="QQ")
    with pytest.raises(CoercionFailed):
        _subresultants.polynomial_subresultants(converted, other, _states=(original,))


@native_only
def test_exact_shared_request_budget_is_cumulative():
    from sympy.core import supervised_callback_session

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    with supervised_callback_session(max_nested_steps=64_000_000) as measured:
        left.subresultants(right)
        cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        left.subresultants(right)
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            left.subresultants(right)
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost - 1) as shared:
        left.subresultants(right)
        with pytest.raises((RuntimeError, ValueError)):
            left.subresultants(right)
        assert shared.cancelled or shared.unknown_effect_tainted


@native_only
def test_phase_limit_cancels_the_original_request(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    monkeypatch.setattr(_subresultants, "_PHASE_STEPS", 1)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            sp.Poly(x + 1, x).subresultants(sp.Poly(x + 2, x))
        assert request.cancelled


@native_only
@pytest.mark.parametrize("projection_index", (1, 3))
def test_native_projection_work_counts_toward_each_phase(monkeypatch, projection_index):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _subresultants

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    project, calls = _coefficient_queries._project, 0

    def spend(source, bindings, domain, order, session):
        nonlocal calls
        result = project(source, bindings, domain, order, session)
        calls += 1
        if calls == projection_index:
            _coefficient_queries._charge(session, _subresultants._PHASE_STEPS)
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", spend)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            left.subresultants(right)
        assert request.cancelled and request.consumed_nested_steps < request.max_nested_steps
    assert calls == projection_index


@native_only
def test_reentrant_guard_work_is_included_in_final_phase_charge(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _subresultants

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    unchanged = _subresultants._Publication.unchanged
    spent = False
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        def spend(publication):
            nonlocal spent
            unchanged(publication)
            if not spent:
                spent = True
                _coefficient_queries._charge(request, _subresultants._PHASE_STEPS)

        monkeypatch.setattr(_subresultants._Publication, "unchanged", spend)
        with pytest.raises(ValueError, match="bounded phase"):
            left.subresultants(right)
        assert spent and request.cancelled


@native_only
def test_original_projection_failure_is_propagated_without_retry(monkeypatch):
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    failure = RuntimeError("stopped original exact subresultant request")

    def stop(*args, **kwargs):
        raise failure

    monkeypatch.setattr(_coefficient_queries, "_project", stop)
    with pytest.raises(RuntimeError) as caught:
        left.subresultants(right)
    assert caught.value is failure


@native_only
def test_degree_and_certificate_bounds_are_explicit(monkeypatch):
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="256|degree"):
        sp.Poly(x**257 + 1, x).subresultants(sp.Poly(x + 1, x))
    monkeypatch.setattr(_subresultants, "_MAX_CERTIFICATE_TERMS", 1)
    with pytest.raises(ValueError, match="certificate terms"):
        sp.Poly(x**2 + 1, x).subresultants(sp.Poly(x**2 - 1, x))


@native_only
def test_unused_or_distinct_named_axes_are_outside_the_univariate_slice():
    x, y = sp.symbols("x y")
    with pytest.raises(ValueError, match="univariate"):
        sp.Poly(x + 1, x, y).subresultants(sp.Poly(x + 2, x, y))
    with pytest.raises(ValueError, match="univariate"):
        sp.Poly(x + 1, x).subresultants(sp.Poly(y + 2, y))


@native_only
def test_generic_coefficient_families_are_preselected_before_checked_work():
    from sympy.polys import _subresultants

    x, a = sp.symbols("x a")
    generic = sp.Poly(x + a, x, domain="QQ[a]")
    assert _subresultants.polynomial_subresultants(generic, generic) is NotImplemented
    finite = sp.Poly(x + 1, x, modulus=5)
    assert _subresultants.polynomial_subresultants(finite, finite) is NotImplemented


@native_only
def test_candidate_fraction_storage_is_captured_before_reentrant_charge():
    from sympy.polys import _subresultants

    coefficient = Fraction(3, 7)
    candidate = {"sequence": [{0: coefficient}], "quotients": []}

    class Work:
        def integers(self, *values):
            coefficient._numerator = 1 << 5000

    assert _subresultants._freeze(candidate, Work())["sequence"] == [{(0,): (3, 7)}]


@native_only
def test_long_sequence_list_retention_does_not_inherit_short_container_caps():
    from sympy.polys import _subresultants

    members = list(range(70))
    snapshot = _subresultants._Publication(members)
    snapshot.unchanged()
    members[-1] = -1
    with pytest.raises(RuntimeError, match="mutat"):
        snapshot.unchanged()


@native_only
@pytest.mark.parametrize("action", ("cancel", "native_owner", "polynomial_owner"))
def test_final_publication_callback_cannot_cancel_or_change_interface_owners(monkeypatch, action):
    from sympy.core import _native, supervised_callback_session
    from sympy.polys import _coefficient_queries, _subresultants

    x = sp.Symbol("x")
    left, right = sp.Poly(x**2 + 1, x), sp.Poly(x**2 - 1, x)
    unchanged = _subresultants._Publication.unchanged
    changed = False
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        def mutate(publication):
            nonlocal changed
            unchanged(publication)
            if not changed:
                changed = True
                if action == "cancel":
                    _coefficient_queries._SESSION_CANCEL(request)
                elif action == "native_owner":
                    monkeypatch.setattr(_native, "polynomial_terms_native", lambda *args: [])
                else:
                    monkeypatch.setattr(sp.Poly, "as_expr", lambda self: sp.Integer(99))

        monkeypatch.setattr(_subresultants._Publication, "unchanged", mutate)
        error = RuntimeError if action == "cancel" else TypeError
        with pytest.raises(error, match="cancelled|original"):
            left.subresultants(right)
        assert changed


@native_only
@pytest.mark.parametrize("cls, owner, mutation", (
    (sp.Poly, sp.Poly, "replacement"),
    (sp.Poly, sp.Poly, "code"),
    (sp.PurePoly, sp.Poly, "replacement"),
    (sp.PurePoly, sp.Poly, "code"),
    (sp.PurePoly, sp.PurePoly, "replacement"),
    (sp.PurePoly, sp.PurePoly, "same_function"),
))
def test_final_publication_retains_expression_projection_owner_and_body(
        monkeypatch, cls, owner, mutation):
    from sympy.polys import _subresultants

    x = sp.Symbol("x")
    left, right = cls(x**2 + 1, x), cls(x**2 - 1, x)
    projection = sp.Poly.__dict__["as_expr"]
    unchanged = _subresultants._Publication.unchanged
    changed = False

    def replacement(self):
        return 99

    def mutate(publication):
        nonlocal changed
        unchanged(publication)
        if not changed:
            changed = True
            if mutation == "code":
                monkeypatch.setattr(projection, "__code__", replacement.__code__)
                assert sp.Poly.__dict__["as_expr"] is projection
            elif mutation == "same_function":
                # Identical function identity still changes inherited MRO ownership.
                monkeypatch.setattr(owner, "as_expr", projection)
                assert owner.__dict__["as_expr"] is projection
            else:
                monkeypatch.setattr(owner, "as_expr", replacement)

    monkeypatch.setattr(_subresultants._Publication, "unchanged", mutate)
    with pytest.raises(TypeError, match="original.*polynomial owners"):
        left.subresultants(right)
    assert changed


@native_only
@pytest.mark.parametrize("cls", CLASSES)
def test_polynomial_expression_projection_admission_never_invokes_descriptors(monkeypatch, cls):
    x = sp.Symbol("x")
    polynomial = cls(x**2 + 1, x)
    calls = []

    class ForbiddenProjection:
        def __get__(self, instance, owner):
            calls.append(True)
            raise AssertionError("projection descriptor executed during owner admission")

    monkeypatch.setattr(cls, "as_expr", ForbiddenProjection())
    with pytest.raises(TypeError, match="original.*polynomial owners"):
        polynomial.coeffs()
    assert calls == []
