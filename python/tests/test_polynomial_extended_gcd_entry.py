"""Public ring selection and retained inputs for exact extended polynomial GCD."""

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, DomainError, GeneratorsError


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy retained polynomial entry")
OPERATIONS = ("gcdex", "half_gcdex", "invert")


def members(value, operation):
    return (value,) if operation == "invert" else value


def expected(x, operation):
    return {"gcdex": (-x, sp.Integer(1), sp.Integer(1)),
            "half_gcdex": (-x, sp.Integer(1)), "invert": (-x,)}[operation]


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("polys", (False, True))
def test_profile_expression_entry_explicit_axes_and_output_policy(operation, polys):
    x = sp.Symbol("public_bezout_axis")
    result = getattr(sp, operation)(x, x**2 + 1, x, polys=polys)
    actual = members(result, operation)
    for value, expression in zip(actual, expected(x, operation)):
        if polys:
            assert type(value) is sp.Poly
            assert value.gens == (x,) and str(value.domain) == "QQ"
            assert value.as_expr() == expression
        else:
            assert value == expression and not isinstance(value, sp.Poly)


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
def test_profile_poly_entry_preserves_left_class_and_implicit_result_type(operation, cls):
    x = sp.Symbol("public_bezout_class")
    source = cls(x, x, domain="ZZ")
    right = sp.Poly(x**2 + 1, x, domain="QQ")
    result = members(getattr(sp, operation)(source, right, auto=False), operation)
    for value, expression in zip(result, expected(x, operation)):
        assert type(value) is cls and str(value.domain) == "QQ"
        assert value.gens == (x,) and value.gens[0] is x
        assert value.as_expr() == expression
    assert members(getattr(sp, operation)(source, right, polys=False), operation) == expected(x, operation)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_top_level_declared_integer_ring_and_auto_override(operation):
    x = sp.Symbol("public_bezout_domain")
    with pytest.raises(DomainError):
        getattr(sp, operation)(x, x**2 + 1, x, domain="ZZ")
    with pytest.raises(DomainError):
        getattr(sp, operation)(x, x**2 + 1, x, auto=False)
    assert members(getattr(sp, operation)(x, x**2 + 1, x, domain="ZZ", auto=True), operation) == expected(x, operation)
    assert members(getattr(sp, operation)(x, x**2 + 1, gens=[x], domain="QQ"), operation) == expected(x, operation)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_pure_polynomial_coordinates_align_by_position(operation):
    x, y = sp.symbols("pure_bezout_x pure_bezout_y")
    left, right = sp.PurePoly(x, x), sp.Poly(y**2 + 1, y)
    result = members(getattr(sp, operation)(left, right), operation)
    for value, expression in zip(result, expected(x, operation)):
        assert type(value) is sp.PurePoly and value.gens == (x,)
        assert value.as_expr() == expression


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("poly_position", (0, 1))
def test_profile_mixed_poly_expression_inputs_infer_ordinary_poly_domains(operation, poly_position):
    x = sp.Symbol("mixed_bezout_inference")
    for cls in (sp.Poly, sp.PurePoly):
        sources = [x, x**2 + 1]
        sources[poly_position] = cls(sources[poly_position], x, domain="QQ")
        for generators in ((), (x,)):
            result = members(getattr(sp, operation)(*sources, *generators), operation)
            for value, expression in zip(result, expected(x, operation)):
                assert type(value) is sp.Poly and str(value.domain) == "QQ"
                assert value.as_expr() == expression
            with pytest.raises(DomainError):
                getattr(sp, operation)(*sources, *generators, auto=False)
            explicit = members(getattr(sp, operation)(*sources, *generators, domain="QQ", auto=False), operation)
            assert all(type(value) is sp.Poly and str(value.domain) == "QQ" for value in explicit)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_explicit_generator_selects_polynomial_constant_semantics(operation):
    x = sp.Symbol("constant_bezout_generator")
    wanted = {"gcdex": (0, sp.Rational(1, 3), 1), "half_gcdex": (0, 1), "invert": (0,)}[operation]
    assert members(getattr(sp, operation)(2, 3, x), operation) == wanted


@pytest.mark.parametrize("operation", OPERATIONS)
def test_profile_prime_field_top_level_entry_remains_available(operation):
    x = sp.Symbol("finite_bezout_entry")
    result = members(getattr(sp, operation)(x, x**2 + 1, x, modulus=5, auto=False, polys=True), operation)
    for value, expression in zip(result, expected(x, operation)):
        assert value.get_modulus() == 5 and value.gens == (x,)
        assert value.as_expr() == expression
    for cls in (sp.Poly, sp.PurePoly):
        left, right = cls(x, x, modulus=5), cls(x**2 + 1, x, modulus=5)
        result = members(getattr(left, operation)(right, auto=False), operation)
        for value, expression in zip(result, expected(x, operation)):
            assert type(value) is cls and value.get_modulus() == 5
            assert value.as_expr() == expression


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_explicit_field_cannot_repair_a_false_original_integer_declaration(operation):
    x = sp.Symbol("entry_original_integer_domain")
    source = sp.Poly(x/2, x, domain="ZZ")
    with pytest.raises(CoercionFailed):
        getattr(sp, operation)(source, x**2 + 1, x, domain="QQ")


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_original_generator_cannot_disappear_through_top_level_axis_selection(operation):
    x, unused = sp.symbols("entry_axis entry_unused_axis")
    source = sp.Poly(x, x, unused, domain="QQ")
    with pytest.raises(GeneratorsError):
        getattr(sp, operation)(source, x**2 + 1, x)


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_original_generator_container_is_retained_during_native_admission(monkeypatch, operation):
    from sympy.polys import _coefficient_queries
    x, y = sp.symbols("entry_coordinate_x entry_coordinate_y")
    generators = [x]
    project = _coefficient_queries._project

    def mutate(*args, **kwargs):
        value = project(*args, **kwargs)
        generators[0] = y
        return value

    monkeypatch.setattr(_coefficient_queries, "_project", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        getattr(sp, operation)(x, x**2 + 1, gens=generators)


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_original_held_operand_is_not_replaced_by_constructor_simplification(operation):
    x = sp.Symbol("entry_held_undefined")
    source = sp.Add(x, sp.Pow(0, 0, evaluate=False), evaluate=False)
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        getattr(sp, operation)(source, x**2 + 1, x)


@native_only
@pytest.mark.parametrize("operation", OPERATIONS)
def test_top_level_outputs_are_not_adapted_after_retained_publication(monkeypatch, operation):
    from sympy.polys import _extended_gcd, _finitefield
    x = sp.Symbol("entry_publication_boundary")
    left, right = sp.Poly(x, x), sp.Poly(x**2 + 1, x)
    publish = _extended_gcd._publish
    unchanged = _finitefield._Retained.unchanged
    finished = False

    def finish(*args, **kwargs):
        nonlocal finished
        result = publish(*args, **kwargs)
        finished = True
        return result

    def forbid_after_result(snapshot):
        if finished:
            raise AssertionError("top-level entry reentered after final publication")
        return unchanged(snapshot)

    monkeypatch.setattr(_extended_gcd, "_publish", finish)
    monkeypatch.setattr(_finitefield._Retained, "unchanged", forbid_after_result)
    result = getattr(sp, operation)(left, right, polys=False)
    assert finished
    assert members(result, operation) == expected(x, operation)
