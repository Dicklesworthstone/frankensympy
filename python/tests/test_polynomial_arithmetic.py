"""Typed sparse polynomial arithmetic, independent checks, and publication.

Profile tests run unchanged in isolated SymPy 1.14.0. Native-only tests check
original declarations, candidate mutants, bounded work, and retained sources.
"""

import operator
from fractions import Fraction
from math import comb

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, UnificationFailed


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked polynomial arithmetic")
CLASSES = (sp.Poly, sp.PurePoly)
OPERATIONS = (("add", operator.add), ("sub", operator.sub), ("mul", operator.mul))


def assert_polynomial(value, cls, expression, generators, domain):
    assert type(value) is cls
    assert value.gens == generators
    assert str(value.domain) == domain
    assert value.as_expr() == expression


@pytest.mark.parametrize("name,operation", OPERATIONS)
@pytest.mark.parametrize("method", (False, True))
def test_profile_named_rings_merge_before_arithmetic(name, operation, method):
    x, y, z = sp.symbols("x y z")
    left = sp.Poly(x + y, x, y, domain="ZZ")
    right = sp.Poly(z + y, z, y, domain="QQ")
    expected = {
        "add": x + 2*y + z,
        "sub": x - z,
        "mul": x*z + x*y + y*z + y**2,
    }[name]
    result = getattr(left, name)(right) if method else operation(left, right)
    assert_polynomial(result, sp.Poly, expected, (x, z, y), "QQ")
    assert result.degree_list() == ((1, 1, 2) if name == "mul" else
                                    (1, 1, 0) if name == "sub" else (1, 1, 1))


@pytest.mark.parametrize("left_cls", CLASSES)
@pytest.mark.parametrize("right_cls", CLASSES)
@pytest.mark.parametrize("name,operation", OPERATIONS)
@pytest.mark.parametrize("method", (False, True))
def test_profile_left_class_selects_named_or_ordinal_coordinates(left_cls, right_cls,
                                                               name, operation, method):
    x, y = sp.symbols("x y")
    left, right = left_cls(x + 1, x, domain="QQ"), right_cls(2*y + 3, y, domain="ZZ")
    ordinal = left_cls is sp.PurePoly
    expected = {
        "add": 3*x + 4 if ordinal else x + 2*y + 4,
        "sub": -x - 2 if ordinal else x - 2*y - 2,
        "mul": 2*x**2 + 5*x + 3 if ordinal else 2*x*y + 3*x + 2*y + 3,
    }[name]
    result = getattr(left, name)(right) if method else operation(left, right)
    assert_polynomial(result, left_cls, expected, (x,) if ordinal else (x, y), "QQ")


@pytest.mark.parametrize("name,operation", OPERATIONS)
@pytest.mark.parametrize("right_cls", CLASSES)
def test_profile_purepoly_rejects_incompatible_coordinate_counts(name, operation, right_cls):
    x, y = sp.symbols("x y")
    left, right = sp.PurePoly(x, x), right_cls(x, x, y)
    with pytest.raises(UnificationFailed):
        operation(left, right)
    with pytest.raises(UnificationFailed):
        getattr(left, name)(right)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("name,operation", OPERATIONS)
def test_profile_rational_scalars_promote_operators_but_methods_keep_ground_domain(cls, name, operation):
    x, unused = sp.symbols("x unused")
    polynomial = cls(2*x + 1, x, unused, domain="ZZ")
    scalar = sp.Rational(1, 2)
    expected = {"add": 2*x + sp.Rational(3, 2),
                "sub": 2*x + sp.Rational(1, 2),
                "mul": x + sp.Rational(1, 2)}[name]
    assert_polynomial(operation(polynomial, scalar), cls, expected, (x, unused), "QQ")
    with pytest.raises(CoercionFailed):
        getattr(polynomial, name)(scalar)
    rational = cls(2*x + 1, x, unused, domain="QQ")
    assert_polynomial(getattr(rational, name)(scalar), cls, expected, (x, unused), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("name,operation", OPERATIONS)
def test_profile_methods_require_ground_scalars_while_operators_accept_polynomial_expressions(cls, name,
                                                                                           operation):
    x = sp.Symbol("x")
    polynomial = cls(x + 1, x, domain="QQ")
    with pytest.raises(CoercionFailed):
        getattr(polynomial, name)(x)
    expected = {"add": 2*x + 1, "sub": sp.Integer(1), "mul": x**2 + x}[name]
    assert_polynomial(operation(polynomial, x), cls, expected, (x,), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_reverse_scalars_and_negation_preserve_original_ring(cls):
    x, unused = sp.symbols("x unused")
    polynomial = cls(x + 1, unused, x, domain="QQ")
    assert_polynomial(3 + polynomial, cls, x + 4, (unused, x), "QQ")
    assert_polynomial(3 - polynomial, cls, 2 - x, (unused, x), "QQ")
    assert_polynomial(3 * polynomial, cls, 3*x + 3, (unused, x), "QQ")
    assert_polynomial(-polynomial, cls, -x - 1, (unused, x), "QQ")
    assert_polynomial(polynomial.neg(), cls, -x - 1, (unused, x), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_domains_survive_coefficient_cancellation_and_zero_results(cls):
    x = sp.Symbol("x")
    inferred = cls(x + sp.Rational(1, 2), x)
    assert_polynomial(inferred - sp.Rational(1, 2), cls, x, (x,), "QQ")
    assert_polynomial(inferred - inferred, cls, sp.Integer(0), (x,), "QQ")
    assert_polynomial(cls(0, x, domain="QQ") * cls(x, x, domain="ZZ"),
                      cls, sp.Integer(0), (x,), "QQ")
    assert_polynomial(cls(0, x, domain="QQ")**0, cls, sp.Integer(1), (x,), "QQ")


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("exponent", (0, 1, 2, 5, 8))
@pytest.mark.parametrize("symbolic", (False, True))
def test_profile_exact_integer_powers_use_complete_binomial_coefficients(cls, exponent, symbolic):
    x, unused = sp.symbols("x unused")
    polynomial = cls(x + sp.Rational(1, 2), x, unused, domain="QQ")
    value = sp.Integer(exponent) if symbolic else exponent
    expected = {(degree, 0): sp.Rational(comb(exponent, degree), 2**(exponent-degree))
                for degree in range(exponent + 1)}
    for result in (polynomial**value, polynomial.pow(value)):
        assert type(result) is cls
        assert result.gens == (x, unused)
        assert str(result.domain) == "QQ"
        assert result.as_dict() == expected


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("exponent", (True, False, -1, 1.5))
def test_profile_polynomial_power_operator_rejects_unsupported_exponents(cls, exponent):
    x = sp.Symbol("x")
    with pytest.raises(TypeError):
        cls(x + 1, x)**exponent


def test_profile_typed_named_axes_remain_distinct_despite_equal_printed_names():
    plain = sp.Symbol("coordinate")
    positive = sp.Symbol("coordinate", positive=True)
    first, second = sp.Dummy("coordinate"), sp.Dummy("coordinate")
    left = sp.Poly(plain + first, plain, first, domain="QQ")
    right = sp.Poly(positive + second, positive, second, domain="ZZ")
    result = left * right
    assert_polynomial(result, sp.Poly, plain*positive + plain*second + first*positive + first*second,
                      (plain, first, positive, second), "QQ")
    assert all(actual is original for actual, original in zip(result.gens,
                                                              (plain, first, positive, second)))


@pytest.mark.parametrize("cls", CLASSES)
def test_profile_arithmetic_composes_with_exact_division_gcd_and_evaluation(cls):
    x, y = sp.symbols("x y")
    left = cls(x + y, x, y, domain="QQ")
    right = cls(x - y, x, y, domain="ZZ")
    product = left * right
    assert_polynomial(product, cls, x**2 - y**2, (x, y), "QQ")
    quotient, remainder = product.div(left)
    assert_polynomial(quotient, cls, x-y, (x, y), "QQ")
    assert remainder.is_zero
    assert product.gcd(left).as_expr() == x+y
    assert product.eval({x: 3, y: 1}) == 8


@native_only
@pytest.mark.parametrize("operation", (operator.add, operator.sub, operator.mul))
def test_each_original_declaration_is_checked_before_any_ring_unification(operation):
    x, y = sp.symbols("x y")
    for invalid, other in (
        (sp.Poly(x/2, x, domain="ZZ"), sp.Poly(0, y, domain="QQ")),
        (sp.Poly(y, x, domain="QQ"), sp.Poly(y, y, domain="QQ")),
    ):
        with pytest.raises((CoercionFailed, ValueError)):
            operation(invalid, other)
        with pytest.raises((CoercionFailed, ValueError)):
            operation(other, invalid)


@native_only
def test_power_zero_still_admits_the_original_source():
    x = sp.Symbol("x")
    with pytest.raises(CoercionFailed):
        sp.Poly(x/2, x, domain="ZZ")**0
    held = sp.Add(x, sp.Pow(0, 0, evaluate=False), evaluate=False)
    with pytest.raises((TypeError, ValueError, NotImplementedError)):
        sp.Poly(held, x, domain="QQ")**0


@native_only
def test_arithmetic_bounds_refuse_degree_coefficient_and_power_growth():
    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="256"):
        sp.Poly(x**256, x) * sp.Poly(x, x)
    with pytest.raises(ValueError, match="4096"):
        sp.Poly((1 << 4095)*x, x) * 2
    with pytest.raises(ValueError, match="256"):
        sp.Poly(x + 1, x)**257


@native_only
@pytest.mark.parametrize("operation", (operator.add, operator.sub, operator.mul))
def test_right_source_is_retained_before_the_first_charge(monkeypatch, operation):
    from sympy.polys import _coefficient_queries

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x, x), sp.Poly(y, y)
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            right._expr = y + 1
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        operation(left, right)
    assert changed


@native_only
@pytest.mark.parametrize("kind", ("coefficient", "support", "extra"))
@pytest.mark.parametrize("operation", ("add", "sub", "mul", "pow"))
def test_independent_checker_rejects_forged_sparse_candidates(monkeypatch, kind, operation):
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    left, right = sp.Poly(x + 1, x), sp.Poly(2*x, x)
    generate = _arithmetic._generate

    def forge(*args, **kwargs):
        result = generate(*args, **kwargs)
        if kind == "coefficient":
            result[(1,)] = Fraction(97)
        elif kind == "support":
            result.pop(next(iter(result)))
        else:
            result[(7,)] = Fraction(1)
        return result

    monkeypatch.setattr(_arithmetic, "_generate", forge)
    with pytest.raises(RuntimeError, match="coefficient"):
        left**3 if operation == "pow" else getattr(left, operation)(right)


@native_only
def test_independent_checker_rederives_original_coordinate_mapping(monkeypatch):
    from sympy.polys import _arithmetic

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x, x), sp.Poly(2*y, y)
    remap = _arithmetic._remap

    def forge(*args, **kwargs):
        return {powers[::-1]: coefficient for powers, coefficient in remap(*args, **kwargs).items()}

    monkeypatch.setattr(_arithmetic, "_remap", forge)
    with pytest.raises(RuntimeError, match="coefficient"):
        left + right


@native_only
def test_merged_output_coordinates_cannot_change_during_native_verification(monkeypatch):
    import threading
    from sympy.polys import _coefficient_queries

    plain = sp.Symbol("output_coordinate")
    positive = sp.Symbol("output_coordinate", positive=True)
    unused = sp.Dummy("unused_output_coordinate")
    left = sp.Poly(plain + 1, plain, unused, domain="QQ")
    right = sp.Poly(positive + 2, positive, domain="ZZ")
    project, identify = _coefficient_queries._project, threading.get_ident
    owner = identify()
    output_bindings, changed = None, False

    def retain_output_coordinates(source, bindings, *args, **kwargs):
        nonlocal output_bindings
        # Each original uses its own ring; only the constructed output carries
        # the merged three-coordinate ring, including the unused Dummy axis.
        if len(bindings) == 3:
            output_bindings = bindings
        return project(source, bindings, *args, **kwargs)

    def mutate_during_ownership_check():
        nonlocal changed
        current = identify()
        if current == owner and output_bindings is not None and not changed:
            changed = True
            output_bindings[0], output_bindings[-1] = output_bindings[-1], output_bindings[0]
        return current

    monkeypatch.setattr(_coefficient_queries, "_project", retain_output_coordinates)
    monkeypatch.setattr(threading, "get_ident", mutate_during_ownership_check)
    with pytest.raises(RuntimeError, match="coordinates mutated"):
        left + right
    assert changed


@native_only
def test_native_projection_failure_is_terminal_without_generic_retry(monkeypatch):
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    left, right = sp.Poly(x, x), sp.Poly(x + 1, x)
    error = RuntimeError("cancelled checked arithmetic request")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(_coefficient_queries, "_project", fail)
    with pytest.raises(RuntimeError) as caught:
        left + right
    assert caught.value is error


@native_only
@pytest.mark.parametrize("cancelled", (False, True))
def test_empty_or_cancelled_requests_never_reach_native_projection(monkeypatch, cancelled):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled arithmetic reached coefficient projection")

    monkeypatch.setattr(_coefficient_queries, "_project", forbidden)
    with supervised_callback_session(max_nested_steps=1_000_000 if cancelled else 0) as session:
        if cancelled:
            session.cancel()
        with pytest.raises((RuntimeError, ValueError)):
            polynomial * 2


@native_only
def test_exact_one_less_and_shared_request_limits():
    from sympy.core import supervised_callback_session

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x + sp.Rational(1, 7), x), sp.Poly(y + 1, y)
    expected = x*y + x + y/7 + sp.Rational(1, 7)
    with supervised_callback_session(max_nested_steps=50_000_000) as measured:
        result = left * right
        cost = measured.consumed_nested_steps
    assert result.as_expr() == expected and cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        result = left * right
        assert exact.consumed_nested_steps == cost
    assert result.as_expr() == expected
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            left * right
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost - 1) as shared:
        first = left * right
        with pytest.raises((RuntimeError, ValueError)):
            left * right
        assert shared.cancelled or shared.unknown_effect_tainted
    assert first.as_expr() == expected


@native_only
@pytest.mark.parametrize("field", ("_expr", "_gens", "_domain"))
def test_result_storage_is_frozen_before_final_publication(monkeypatch, field):
    from sympy.polys import _coefficient_queries, _finitefield

    x, y = sp.symbols("x y")
    polynomial = sp.Poly(x + 1, x, domain="QQ")
    state_type, charge = _finitefield._PolyState, _coefficient_queries._charge
    results = []

    def capture(value, *args, **kwargs):
        state = state_type(value, *args, **kwargs)
        if value is not polynomial:
            results.append(value)
        return state

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if results:
            setattr(results[-1], field, {"_expr": x + 7, "_gens": (y,), "_domain": "ZZ"}[field])
        return result

    monkeypatch.setattr(_finitefield, "_PolyState", capture)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        polynomial * 2
    assert len(results) == 1


@native_only
def test_actual_output_surface_must_match_the_verified_native_value(monkeypatch):
    from sympy.polys import _arithmetic

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)
    build = _arithmetic._expression

    def forge(*args, **kwargs):
        result = build(*args, **kwargs)
        assert type(result) is sp.Add
        result._args = (sp.Integer(99),)
        return result

    monkeypatch.setattr(_arithmetic, "_expression", forge)
    with pytest.raises((RuntimeError, ValueError)):
        polynomial * 2


@native_only
def test_request_creation_cannot_replace_the_right_source(monkeypatch):
    import threading

    x, y = sp.symbols("x y")
    left, right = sp.Poly(x, x), sp.Poly(y, y)
    replacement = y + 1
    identify = threading.get_ident
    owner, changed = identify(), False

    def mutate():
        nonlocal changed
        current = identify()
        if current == owner and not changed:
            changed = True
            right._expr = replacement
        return current

    monkeypatch.setattr(threading, "get_ident", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        left + right
    assert changed


@native_only
def test_power_control_is_retained_before_any_charge(monkeypatch):
    from sympy.core import _native
    from sympy.polys import _coefficient_queries

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)
    exponent = sp.Integer(3)
    original, replacement = exponent._value, _native.py_integer(4)
    charge, changed = _coefficient_queries._charge, False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            exponent._value = replacement
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutat"):
            polynomial**exponent
    finally:
        exponent._value = original
    assert changed


@native_only
@pytest.mark.parametrize("field", ("_struct_args", "_surface_args"))
def test_control_atoms_cannot_hide_surface_children(field):
    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)
    exponent = sp.Integer(3)
    setattr(exponent, field, (sp.Integer(99),))
    try:
        with pytest.raises(ValueError, match="atoms.*children"):
            polynomial**exponent
    finally:
        delattr(exponent, field)


@native_only
def test_replaced_native_coefficient_descriptor_is_refused_without_execution(monkeypatch):
    from sympy.core import _native

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        raise AssertionError("replacement exact coefficient reader executed")

    monkeypatch.setattr(_native.Expr, "exact_numerator", forbidden)
    with pytest.raises(TypeError, match="original"):
        polynomial + 1
    assert called == []


@native_only
@pytest.mark.parametrize("singleton", ("Zero", "One", "NegativeOne", "Half"))
@pytest.mark.parametrize("position", ("source", "scalar", "exponent"))
def test_forged_numeric_singleton_cannot_change_the_arithmetic_claim(singleton, position):
    from sympy.core import Basic, _native

    x = sp.Symbol("x")
    cls = type({"Zero": sp.S.Zero, "One": sp.S.One,
                "NegativeOne": sp.S.NegativeOne, "Half": sp.S.Half}[singleton])
    forged = object.__new__(cls)
    Basic.__dict__["_value"].__set__(forged, _native.py_integer(2))
    polynomial = sp.Poly(x + 1, x, domain="QQ")
    if position == "source":
        polynomial._expr = forged
    with pytest.raises((ValueError, TypeError), match="singleton|nonnegative exact integer"):
        if position == "source":
            polynomial * 0
        elif position == "scalar":
            polynomial + forged
        else:
            polynomial**forged


@native_only
def test_integer_owner_with_fractional_native_storage_is_refused():
    from sympy.core import Basic, _native_expr

    x = sp.Symbol("x")
    forged = object.__new__(sp.Integer)
    Basic.__dict__["_value"].__set__(forged, _native_expr(sp.Rational(2, 3)))
    polynomial = sp.Poly(x + 1, x)
    with pytest.raises(ValueError, match="integer owner"):
        polynomial + forged


@native_only
def test_replaced_numeric_kind_descriptor_is_refused_without_execution(monkeypatch):
    from sympy.core import _native

    x = sp.Symbol("x")
    polynomial = sp.Poly(x + 1, x)
    called = []

    def forbidden(*args):
        called.append(True)
        raise AssertionError("replacement numeric kind descriptor executed")

    monkeypatch.setattr(_native.Expr, "is_integer", property(forbidden))
    with pytest.raises(TypeError, match="original"):
        polynomial + 1
    assert called == []


@native_only
@pytest.mark.parametrize("method", (False, True))
def test_generic_selection_never_starts_a_fresh_exact_allowance(monkeypatch, method):
    from sympy.polys import _arithmetic

    x, parameter = sp.symbols("x parameter")
    polynomial = sp.Poly(parameter*x + 1, x)

    def forbidden(*args, **kwargs):
        raise AssertionError("generic coefficient selection opened an exact arithmetic session")

    monkeypatch.setattr(_arithmetic, "supervised_callback_session", forbidden)
    result = polynomial.add(1) if method else polynomial + 1
    assert result.as_expr() == parameter*x + 2


@native_only
def test_generic_parameter_scalar_is_selected_before_any_new_allowance(monkeypatch):
    from sympy.polys import _arithmetic

    x, parameter = sp.symbols("x parameter")
    polynomial = sp.Poly(x + 1, x)

    def forbidden(*args, **kwargs):
        raise AssertionError("parameter scalar opened an exact arithmetic session")

    monkeypatch.setattr(_arithmetic, "supervised_callback_session", forbidden)
    assert (polynomial + parameter).as_expr() == x + parameter + 1
    with pytest.raises(CoercionFailed):
        polynomial.add(parameter)
