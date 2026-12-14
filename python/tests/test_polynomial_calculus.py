"""Polynomial axis/order semantics and checked exact calculus publication.

Profile cases also run unchanged against isolated SymPy 1.14.0. Native-only
cases exercise retained owners, independent coefficient checks and one request.
Oracle-discrepancy cases record upstream integer-division loss; they are not
parity cases or a reason to accept mathematically invalid native primitives.
"""

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, ExactQuotientFailed, PolynomialError


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy retained polynomial calculus")
oracle_only = pytest.mark.skipif(NATIVE, reason="Pinned upstream discrepancy, not native parity")
CLASSES = (sp.Poly, sp.PurePoly)


def assert_polynomial(value, cls, expression, generators, domain):
    assert type(value) is cls
    assert value.gens == generators
    assert str(value.domain) == domain
    assert value.as_expr() == expression


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("specs", ("mixed", "indices", "negative", "tuple"))
def test_profile_adjacent_axis_selectors_are_not_scalar_derivative_counts(cls, domain, specs):
    x, y = sp.symbols("x y")
    polynomial = cls(x*y**2 + x, x, y, domain=domain)
    arguments = {
        "mixed": (x, 1),
        "indices": (0, 1),
        "negative": (0, -1),
        "tuple": ((x, 1), (1, 1)),
    }[specs]
    assert_polynomial(polynomial.diff(*arguments), cls, 2*y, (x, y), domain)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("selector", ("default", "symbol", "index", "negative", "string"))
def test_profile_derivatives_preserve_ordered_unused_axes_class_and_domain(cls, domain, selector):
    x, y, unused = sp.symbols("x y unused")
    polynomial = cls(x**3*y**2 + 2*x*y + 5, x, y, unused, domain=domain)
    arguments = {
        "default": (), "symbol": (x,), "index": (0,),
        "negative": (-3,), "string": ("x",),
    }[selector]
    assert_polynomial(polynomial.diff(*arguments), cls, 3*x**2*y**2 + 2*y,
                      (x, y, unused), domain)
    assert_polynomial(polynomial.diff((0, 2), (y, 1)), cls, 12*x*y,
                      (x, y, unused), domain)
    assert_polynomial(polynomial.diff(x, x, y), cls, 12*x*y,
                      (x, y, unused), domain)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ", "QQ"))
@pytest.mark.parametrize("order", (0, -1, -17))
def test_profile_nonpositive_polynomial_orders_are_noops(cls, domain, order):
    x, unused = sp.symbols("x unused")
    polynomial = cls(2*x + 3, x, unused, domain=domain)
    assert_polynomial(polynomial.diff((0, order)), cls, 2*x + 3, (x, unused), domain)
    assert_polynomial(polynomial.integrate((0, order)), cls, 2*x + 3,
                      (x, unused), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_derivative_beyond_degree_keeps_the_original_qq_ring(cls):
    x, y = sp.symbols("x y")
    polynomial = cls(x**4*y**3 + 1, y, x, domain="QQ")
    assert_polynomial(polynomial.diff((x, 100)), cls, sp.Integer(0), (y, x), "QQ")
    assert_polynomial(polynomial.diff((y, sp.Integer(4))), cls, sp.Integer(0), (y, x), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("specs", ("tuple_symbol", "tuple_index", "repeat"))
def test_profile_repeated_primitive_specs_are_not_scalar_integral_limits(cls, specs):
    x, y = sp.symbols("x y")
    polynomial = cls(x*y + 1, x, y, domain="ZZ")
    arguments = {"tuple_symbol": ((x, 2),), "tuple_index": ((0, 2),), "repeat": (x, x)}[specs]
    assert_polynomial(polynomial.integrate(*arguments), cls, x**3*y/6 + x**2/2, (x, y), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("specs", ("mixed", "indices", "negative", "tuple"))
def test_profile_mixed_primitives_use_each_declared_axis(cls, specs):
    x, y, unused = sp.symbols("x y unused")
    polynomial = cls(x*y + 1, x, y, unused, domain="ZZ")
    arguments = {
        "mixed": (x, 1), "indices": (0, 1), "negative": (-3, -2),
        "tuple": ((x, 1), (y, 1), (unused, 0)),
    }[specs]
    assert_polynomial(polynomial.integrate(*arguments), cls, x**2*y**2/4 + x*y,
                      (x, y, unused), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("value", (0, 1, 2))
def test_profile_primitive_promotes_zz_even_for_zero_and_integral_results(cls, value):
    x, unused = sp.symbols("x unused")
    polynomial = cls(value*x, x, unused, domain="ZZ")
    assert_polynomial(polynomial.integrate(), cls, sp.Rational(value, 2)*x**2,
                      (x, unused), "QQ")
    assert_polynomial(polynomial.integrate((unused, 0)), cls, value*x, (x, unused), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_auto_false_keeps_exact_integer_quotients_and_refuses_fractions(cls):
    x, y = sp.symbols("x y")
    polynomial = cls(6*x**2 + 2*y, x, y, domain="ZZ")
    assert_polynomial(polynomial.integrate(0, auto=False), cls, 2*x**3 + 2*x*y, (x, y), "ZZ")
    assert_polynomial(polynomial.integrate((0, 0), auto=False), cls,
                      6*x**2 + 2*y, (x, y), "ZZ")
    assert_polynomial(cls(12*x**2 + 2*y, x, y, domain="ZZ").integrate((x, 2), auto=False),
                      cls, x**4 + x**2*y, (x, y), "ZZ")
    with pytest.raises(ExactQuotientFailed):
        cls(x, x, domain="ZZ").integrate(x, auto=False)
    with pytest.raises(ExactQuotientFailed):
        cls(x + y, x, y, domain="ZZ").integrate(y, auto=False)
    assert_polynomial(cls(x/2, x, y, domain="QQ").integrate(auto=False), cls,
                      x**2/4, (x, y), "QQ")


# Open sympy-1.14.0-cpython discrepancy. At upstream source commit
# 16fa855354eb7bcabd3fe10993841e03b1382692, densetools.dup_integrate uses
# K.exquo, but dmp_integrate uses dmp_quo_ground for non-innermost axes.
# densearith.dup_quo_ground then floor-divides ZZ coefficients with //.
# Preserve both the observed upstream result and the failed primitive identity;
# matching the result would violate the native exact-calculus contract.
@oracle_only
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("order", (1, 2))
def test_oracle_discrepancy_auto_false_floors_outer_axis_integer_coefficients(cls, sign, order):
    assert sp.__version__ == "1.14.0"
    x, y = sp.symbols("x y")
    polynomial = cls(sign*(x + y), x, y, domain="ZZ")
    expected, residual = {
        (1, 1): (x*y, -x),
        (-1, 1): (-x**2 - x*y, -x),
        (1, 2): (sp.Integer(0), -x - y),
        (-1, 2): (-x**3 - x**2*y, -5*x - y),
    }[sign, order]
    primitive = polynomial.integrate((x, order), auto=False)
    assert_polynomial(primitive, cls, expected, (x, y), "ZZ")
    assert sp.expand(primitive.diff((x, order)).as_expr() - polynomial.as_expr()) == residual
    assert residual != 0

    # Field promotion is the exact control, independent of ZZ floor division.
    promoted = polynomial.integrate((x, order))
    assert type(promoted) is cls and promoted.gens == (x, y)
    assert str(promoted.domain) == "QQ"
    assert sp.expand(promoted.diff((x, order)).as_expr() - polynomial.as_expr()) == 0


@oracle_only
@pytest.mark.parametrize("cls", CLASSES)
def test_oracle_discrepancy_auto_false_refusal_depends_on_declared_axis_order(cls):
    assert sp.__version__ == "1.14.0"
    x, y = sp.symbols("x y")
    # Even an unused trailing generator selects the lossy dense recurrence.
    assert_polynomial(cls(x, x, y, domain="ZZ").integrate(x, auto=False),
                      cls, sp.Integer(0), (x, y), "ZZ")
    with pytest.raises(ExactQuotientFailed):
        cls(x, y, x, domain="ZZ").integrate(x, auto=False)

    polynomial = cls(x*y, x, y, domain="ZZ")
    lost = polynomial.integrate(x, y, auto=False)
    assert_polynomial(lost, cls, sp.Integer(0), (x, y), "ZZ")
    assert sp.expand(lost.diff(x, y).as_expr() - polynomial.as_expr()) == -x*y
    with pytest.raises(ExactQuotientFailed):
        polynomial.integrate(y, x, auto=False)


@native_only
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("order", (1, 2))
@pytest.mark.parametrize("position", ("outer", "middle"))
def test_auto_false_refuses_inexact_integer_primitives_on_outer_and_middle_axes(cls, sign, order, position):
    x, y, unused = sp.symbols("x y unused")
    generators = (x, y) if position == "outer" else (unused, x, y)
    polynomial = cls(sign*(x + y), *generators, domain="ZZ")
    with pytest.raises(ExactQuotientFailed):
        polynomial.integrate((x, order), auto=False)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("operation", ("diff", "integrate"))
@pytest.mark.parametrize("selector", ("missing_symbol", "upper", "lower"))
def test_profile_invalid_generator_is_rejected_even_for_zero_order(cls, operation, selector):
    x, y, absent = sp.symbols("x y absent")
    polynomial = cls(x + y, x, y)
    variable = {"missing_symbol": absent, "upper": 2, "lower": -3}[selector]
    with pytest.raises(PolynomialError):
        getattr(polynomial, operation)((variable, 0))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_same_name_typed_axes_and_distinct_dummies_remain_separate(cls):
    x = sp.Symbol("calculus_coordinate")
    positive = sp.Symbol("calculus_coordinate", positive=True)
    left, right = sp.Dummy("calculus_dummy"), sp.Dummy("calculus_dummy")
    axes = (x, positive, left, right)
    polynomial = cls(x**2*positive**3 + left*right, *axes, domain="QQ")
    result = polynomial.diff(1, -2)
    assert_polynomial(result, cls, sp.Integer(0), axes, "QQ")
    assert_polynomial(polynomial.diff(1), cls, 3*x**2*positive**2, axes, "QQ")
    primitive = polynomial.integrate((right, 2))
    expected = x**2*positive**3*right**2/2 + left*right**3/6
    assert_polynomial(primitive, cls, expected, axes, "QQ")
    assert all(actual is original for actual, original in zip(primitive.gens, axes))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_unexpanded_exact_source_and_rational_coefficients(cls):
    x, y = sp.symbols("x y")
    polynomial = cls((x + y)**3/7 + x/5, x, y, domain="QQ")
    derivative = polynomial.diff(x, 1)
    assert_polynomial(derivative, cls, 6*x/7 + 6*y/7, (x, y), "QQ")
    primitive = polynomial.integrate((x, 2))
    expected = x**5/140 + x**4*y/28 + x**3*y**2/14 + x**2*y**3/14 + x**3/30
    assert_polynomial(primitive, cls, expected, (x, y), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_generic_parameter_coefficients_keep_their_declared_ring(cls):
    x, a = sp.symbols("x a")
    polynomial = cls(a*x**2 + x, x, domain="ZZ[a]")
    assert_polynomial(polynomial.diff(x), cls, 2*a*x + 1, (x,), "ZZ[a]")
    assert_polynomial(polynomial.integrate((x, 2)), cls, a*x**4/12 + x**3/6,
                      (x,), "ZZ(a)")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("order", (0, 1, 2))
def test_profile_gaussian_integer_primitives_promote_before_any_order(cls, order):
    x = sp.Symbol("gaussian_coordinate")
    polynomial = cls(sp.I*x + 1, x, domain="ZZ_I")
    expected = (sp.I*x + 1, sp.I*x**2/2 + x, sp.I*x**3/6 + x**2/2)[order]
    assert_polynomial(polynomial.integrate((x, order)), cls, expected, (x,), "QQ_I")
    assert str(polynomial.domain) == "ZZ_I"


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("order", (0, 1, 2))
@pytest.mark.parametrize("domain", ("QQ[a]", "ZZ(a)", "ZZ_I", "QQ_I", "EX"))
def test_profile_generic_derivatives_retain_declared_domains_after_coefficients_vanish(cls, order, domain):
    x, a = sp.symbols("x a")
    coefficient = {
        "QQ[a]": a/2, "ZZ(a)": 1/a, "ZZ_I": sp.I,
        "QQ_I": sp.I/2, "EX": sp.sqrt(2),
    }[domain]
    polynomial = cls(coefficient*x, x, domain=domain)
    expected = (coefficient*x, coefficient, sp.Integer(0))[order]
    assert_polynomial(polynomial.diff((x, order)), cls, expected, (x,), domain)
    assert_polynomial(polynomial, cls, coefficient*x, (x,), domain)


@native_only
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("domain", ("ZZ_I", "ZZ[a]"))
def test_generic_integer_ring_primitive_never_silently_promotes_with_auto_false(cls, domain):
    x, a = sp.symbols("x a")
    coefficient = sp.I if domain == "ZZ_I" else a
    polynomial = cls(coefficient*x, x, domain=domain)
    # This generic route has no exact coefficient-ring quotient verifier.
    # Keep its explicit refusal instead of publishing a fractional ring value.
    with pytest.raises(NotImplementedError, match="auto=False"):
        polynomial.integrate(x, auto=False)
    assert_polynomial(polynomial, cls, coefficient*x, (x,), domain)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_profile_list_is_not_a_polynomial_axis_order_specification(cls, operation):
    x = sp.Symbol("list_selector")
    polynomial = cls(x**2 + 1, x, domain="QQ")
    with pytest.raises(PolynomialError):
        getattr(polynomial, operation)([x, 2])


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_original_false_integer_declaration_is_not_hidden_by_a_noop(operation):
    x = sp.Symbol("x")
    polynomial = sp.Poly(x/2, x, domain="ZZ")
    with pytest.raises(CoercionFailed):
        getattr(polynomial, operation)((x, 0))


@native_only
def test_enormous_derivative_order_returns_zero_after_source_admission():
    x = sp.Symbol("x")
    polynomial = sp.PurePoly(x**7 + 1, x, domain="QQ")
    assert_polynomial(polynomial.diff((0, 10**100)), sp.PurePoly, sp.Integer(0), (x,), "QQ")


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_held_undefined_source_is_retained_for_zero_order(operation):
    x = sp.Symbol("x")
    invalid = sp.Pow(0, 0, evaluate=False)
    polynomial = sp.Poly(sp.Add(x, invalid, evaluate=False), x, domain="QQ")
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        getattr(polynomial, operation)((x, 0))


@native_only
def test_calculus_limits_refuse_coefficient_and_primitive_degree_growth():
    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="4096"):
        sp.Poly((1 << 4095)*x**2, x, domain="ZZ").diff()
    with pytest.raises(ValueError, match="256"):
        sp.Poly(x**256, x, domain="ZZ").integrate()
    with pytest.raises(ValueError, match="256"):
        sp.Poly(x + 1, x, domain="QQ").integrate((x, 257))


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_source_state_is_retained_through_native_projection(monkeypatch, operation, field):
    from sympy.polys import _coefficient_queries

    x, y = sp.symbols("x y")
    polynomial = sp.Poly(x*y + x, x, y, domain="QQ")
    project = _coefficient_queries._project

    def mutate(*args, **kwargs):
        result = project(*args, **kwargs)
        setattr(polynomial, field, {"_expr": x-y, "_gens": (y, x), "_domain": "ZZ"}[field])
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        getattr(polynomial, operation)(0)


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_order_atom_is_retained_before_the_first_charge(monkeypatch, operation):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries

    x, y = sp.symbols("x y")
    polynomial = sp.Poly(x**3*y + 1, x, y, domain="QQ")
    count = sp.Integer(2)
    original = count._value
    replacement = _native.py_integer(3)
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            count._value = replacement
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            getattr(polynomial, operation)((x, count))
    finally:
        count._value = original
    assert changed


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
@pytest.mark.parametrize("singleton", ("Zero", "One", "NegativeOne"))
def test_forged_singleton_order_is_rejected_before_request_creation(monkeypatch, operation, singleton):
    from sympy.core import _native
    from sympy.polys import _calculus

    x = sp.Symbol("singleton_order_coordinate")
    polynomial = sp.Poly(7*x**4, x, domain="QQ")
    count = getattr(sp.S, singleton)
    original = count._value
    replacement = _native.py_integer(2)
    entered = []

    def forbidden(**kwargs):
        entered.append(True)
        raise AssertionError("forged singleton order reached request creation")

    monkeypatch.setattr(_calculus, "supervised_callback_session", forbidden)
    try:
        count._value = replacement
        with pytest.raises(ValueError, match="singleton"):
            getattr(polynomial, operation)((x, count))
    finally:
        count._value = original
    assert entered == []
    assert_polynomial(polynomial, sp.Poly, 7*x**4, (x,), "QQ")


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_replaced_native_integer_descriptor_is_rejected_without_execution(monkeypatch, operation):
    from sympy.core import _native

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x, domain="QQ")
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        raise AssertionError("replacement integer descriptor executed")

    monkeypatch.setattr(_native.Expr, "exact_numerator", forbidden)
    with pytest.raises((TypeError, NotImplementedError), match="original"):
        getattr(polynomial, operation)((x, sp.Integer(0)))
    assert called == []


@native_only
@pytest.mark.parametrize("kind", ("coefficient", "support", "constant"))
def test_independent_checker_rejects_a_forged_primitive_candidate(monkeypatch, kind):
    from sympy.polys import _calculus

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x, domain="QQ")
    generate = _calculus._generate

    def forge(*args, **kwargs):
        result = generate(*args, **kwargs)
        if kind == "coefficient":
            result[(2,)] = (3, 2)
        elif kind == "support":
            result.pop((1,))
        else:
            result[(0,)] = (1, 1)
        return result

    monkeypatch.setattr(_calculus, "_generate", forge)
    with pytest.raises(RuntimeError, match="coefficient|constant"):
        polynomial.integrate()


@native_only
def test_independent_checker_rejects_a_forged_derivative_candidate(monkeypatch):
    from sympy.polys import _calculus

    x, y = sp.symbols("x y")
    polynomial = sp.Poly(x**2*y + 1, x, y, domain="QQ")
    generate = _calculus._generate

    def forge(*args, **kwargs):
        result = generate(*args, **kwargs)
        result[(1, 1)] = (1, 1)
        return result

    monkeypatch.setattr(_calculus, "_generate", forge)
    with pytest.raises(RuntimeError, match="coefficient"):
        polynomial.diff(x)


@native_only
def test_exact_projection_failure_never_retries_the_generic_route(monkeypatch):
    from sympy.polys import _calculus, _coefficient_queries

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x, domain="QQ")
    error = RuntimeError("cancelled exact polynomial request")

    def fail(*args, **kwargs):
        raise error

    def forbidden(*args, **kwargs):
        raise AssertionError("exact calculus retried through generic scalar arithmetic")

    monkeypatch.setattr(_coefficient_queries, "_project", fail)
    monkeypatch.setattr(_calculus, "_legacy", forbidden)
    with pytest.raises(RuntimeError) as caught:
        polynomial.diff()
    assert caught.value is error


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
@pytest.mark.parametrize("cancelled", (False, True))
def test_empty_or_cancelled_request_cannot_reach_native_projection(monkeypatch, operation, cancelled):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x, domain="QQ")

    def forbidden(*args, **kwargs):
        raise AssertionError("exhausted request reached polynomial projection")

    monkeypatch.setattr(_coefficient_queries, "_project", forbidden)
    with supervised_callback_session(max_nested_steps=1_000_000 if cancelled else 0) as session:
        if cancelled:
            session.cancel()
        with pytest.raises((RuntimeError, ValueError)):
            getattr(polynomial, operation)(0)


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_exact_and_one_less_cumulative_request_budgets(operation):
    from sympy.core import supervised_callback_session

    x, y = sp.symbols("x y")
    polynomial = sp.Poly((x+y)**3 + sp.Rational(1, 7), x, y, domain="QQ")
    method = getattr(polynomial, operation)
    expected = method(0)
    with supervised_callback_session(max_nested_steps=50_000_000) as measured:
        result = method(0)
        cost = measured.consumed_nested_steps
    assert result == expected and cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        exact_result = method(0)
        assert exact.consumed_nested_steps == cost
    assert exact_result == expected
    with supervised_callback_session(max_nested_steps=cost-1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            method(0)
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost-1) as cumulative:
        first = method(0)
        with pytest.raises((RuntimeError, ValueError)):
            method(0)
        assert cumulative.cancelled or cumulative.unknown_effect_tainted
    assert first == expected


@native_only
@pytest.mark.parametrize("mutation", ("source", "cancel"))
def test_final_publication_charge_cannot_publish_after_change(monkeypatch, mutation):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("publication_x")
    polynomial = sp.Poly(x**2 + 1, x, domain="QQ")
    charge = _coefficient_queries._charge
    calls = []

    def observe(*args, **kwargs):
        calls.append(None)
        return charge(*args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_charge", observe)
    polynomial.diff()
    final = len(calls)
    calls.clear()

    def change(session, *args, **kwargs):
        result = charge(session, *args, **kwargs)
        calls.append(None)
        if len(calls) == final:
            if mutation == "source":
                polynomial._expr = x**2 + 2
            else:
                session.cancel()
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", change)
    with supervised_callback_session(max_nested_steps=50_000_000):
        with pytest.raises(RuntimeError, match="mutat|cancel"):
            polynomial.diff()
    assert len(calls) == final


@native_only
def test_standalone_request_creation_cannot_replace_the_original_source(monkeypatch):
    import threading

    x = sp.Symbol("capture_before_request")
    polynomial = sp.Poly(x**2 + 1, x, domain="QQ")
    replacement = x**2 + 2
    original = threading.get_ident
    owner = original()
    changed = False

    def mutate():
        nonlocal changed
        identity = original()
        if identity == owner and not changed:
            changed = True
            polynomial._expr = replacement
        return identity

    monkeypatch.setattr(threading, "get_ident", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        polynomial.diff()
    assert changed


@native_only
def test_output_only_zero_atom_is_retained_through_final_publication(monkeypatch):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("output_only_zero")
    polynomial = sp.Poly(x, x, domain="QQ")
    charge = _coefficient_queries._charge
    calls = []

    def observe(*args, **kwargs):
        calls.append(None)
        return charge(*args, **kwargs)

    monkeypatch.setattr(_coefficient_queries, "_charge", observe)
    polynomial.diff((x, 2))
    final = len(calls)
    calls.clear()
    zero = sp.S.Zero
    original = zero._value
    replacement = _native.py_integer(7)

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        calls.append(None)
        if len(calls) == final:
            zero._value = replacement
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            polynomial.diff((x, 2))
    finally:
        zero._value = original
    assert len(calls) == final


@native_only
def test_result_fields_are_retained_before_final_publication(monkeypatch):
    from sympy.polys import _coefficient_queries, _finitefield

    x = sp.Symbol("output_polynomial")
    polynomial = sp.Poly(x**2 + 1, x, domain="QQ")
    state_type = _finitefield._PolyState
    charge = _coefficient_queries._charge
    outputs = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not polynomial:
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
        polynomial.diff()
    assert len(outputs) == 1


@native_only
def test_constructed_surface_must_match_the_verified_native_expression(monkeypatch):
    from sympy.polys import _calculus

    x = sp.Symbol("constructed_surface")
    polynomial = sp.Poly(x**2 + x, x, domain="QQ")
    build = _calculus._expression

    def forge(*args, **kwargs):
        expression = build(*args, **kwargs)
        assert type(expression) is sp.Add
        expression._args = (sp.Integer(99),)
        return expression

    monkeypatch.setattr(_calculus, "_expression", forge)
    with pytest.raises((RuntimeError, ValueError)):
        polynomial.diff()


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
@pytest.mark.parametrize("field", ("_struct_args", "_surface_args"))
def test_original_order_atom_cannot_hide_retained_children(operation, field):
    x = sp.Symbol("forged_order_atom")
    polynomial = sp.Poly(x**3 + 1, x, domain="QQ")
    count = sp.Integer(2)
    setattr(count, field, (sp.Integer(99),))
    try:
        with pytest.raises(ValueError, match="control atoms.*children"):
            getattr(polynomial, operation)((x, count))
    finally:
        delattr(count, field)


@native_only
@pytest.mark.parametrize("operation", ("diff", "integrate"))
def test_oversized_independent_selector_is_bounded_before_binding_copy(monkeypatch, operation):
    from sympy.polys import _calculus

    x = sp.Symbol("small_calculus_coordinate")
    polynomial = sp.Poly(x**3 + 1, x, domain="QQ")
    selector = sp.Symbol("oversized_calculus_" + "v"*65_537)
    binding = _calculus._symbol_binding
    copied = []

    def observe(value):
        if value is selector:
            copied.append(True)
            raise AssertionError("oversized selector reached binding extraction")
        return binding(value)

    monkeypatch.setattr(_calculus, "_symbol_binding", observe)
    with pytest.raises(ValueError):
        getattr(polynomial, operation)((selector, 0))
    assert copied == []
