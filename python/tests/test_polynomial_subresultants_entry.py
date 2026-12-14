"""Public subresultant dispatch, exact forms, and retained source boundaries."""

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, ComputationFailed, GeneratorsError


NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked subresultants")
x = sp.Symbol("prs_public_axis")
CASES = (
    (0, 0, []), (0, x, [x]), (x, 0, [x]), (2, 3, [2, 3]),
    (x**2 - 1, x - 1, [x**2 - 1, x - 1]),
    (x - 1, x**3 + 2, [x**3 + 2, x - 1, -3]),
    (2*x**2 + 1, 3*x + 2, [2*x**2 + 1, 3*x + 2, 17]),
    (x**4 + x + 1, x**4 + x**2 + 1,
     [x**4 + x + 1, x**4 + x**2 + 1, x**2 - x, -2*x - 1, 3]),
    (x**5 + 2*x**2 + 1, 3*x**3 - x + 2,
     [x**5 + 2*x**2 + 1, 3*x**3 - x + 2, -36*x**2 - 3*x - 21, 103 - 131*x, -604]),
    (x**3/2 + x + 1, x**2/3 + 1,
     [x**3/2 + x + 1, x**2/3 + 1, sp.Rational(1, 9) - x/18, sp.Rational(7, 108)]),
    (x**4 + 2*x**2 + 1, x**3 + x, [x**4 + 2*x**2 + 1, x**3 + x, x**2 + 1]),
)


@pytest.mark.parametrize("left,right,expected", CASES)
@pytest.mark.parametrize("polys", (False, True))
def test_profile_public_exact_sequence_and_output_form(left, right, expected, polys):
    result = sp.subresultants(left, right, x, polys=polys)
    assert type(result) is list
    if polys:
        assert all(type(value) is sp.Poly for value in result)
        result = [value.as_expr() for value in result]
    assert result == expected


@pytest.mark.parametrize("style", ("inferred", "positional", "positional_list", "keyword", "keyword_list"))
def test_profile_generator_selection(style):
    options, generators = {}, ()
    if style == "positional":
        generators = (x,)
    elif style == "positional_list":
        generators = ([x],)
    elif style == "keyword":
        options["gens"] = x
    elif style == "keyword_list":
        options["gens"] = [x]
    assert sp.subresultants(2*x**2 + 1, 3*x + 2, *generators, **options) == [2*x**2 + 1, 3*x + 2, 17]


@pytest.mark.parametrize("left_class", (sp.Poly, sp.PurePoly))
@pytest.mark.parametrize("right_class", (sp.Poly, sp.PurePoly))
@pytest.mark.parametrize("domains", (("ZZ", "ZZ"), ("ZZ", "QQ"), ("QQ", "ZZ")))
def test_profile_polynomial_classes_and_unified_domain(left_class, right_class, domains):
    left, right = left_class(x**2 - 1, x, domain=domains[0]), right_class(x + 1, x, domain=domains[1])
    result = sp.subresultants(left, right)
    assert [value.as_expr() for value in result] == [x**2 - 1, x + 1]
    for value in result:
        assert type(value) is left_class and value.gens == (x,)
        assert str(value.domain) == ("QQ" if "QQ" in domains else "ZZ")


@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
@pytest.mark.parametrize("polynomial_first", (False, True))
def test_profile_mixed_inputs_reinfer_ordinary_poly_domain(cls, polynomial_first):
    polynomial = cls(x**2 - 1, x, domain="QQ")
    sources = (polynomial, x + 1) if polynomial_first else (x + 1, polynomial)
    result = sp.subresultants(*sources)
    assert [value.as_expr() for value in result] == [x**2 - 1, x + 1]
    assert all(type(value) is sp.Poly and str(value.domain) == "ZZ" for value in result)


@pytest.mark.parametrize("options,domain", (({}, "ZZ"), ({"field": True}, "QQ"),
    ({"field": False}, "ZZ"), ({"domain": "QQ"}, "QQ"), ({"domain": "ZZ"}, "ZZ")))
def test_profile_explicit_domain_options(options, domain):
    result = sp.subresultants(2*x**2 + 1, 3*x + 2, x, polys=True, **options)
    assert all(type(value) is sp.Poly and str(value.domain) == domain for value in result)
    assert [value.as_expr() for value in result] == [2*x**2 + 1, 3*x + 2, 17]


@pytest.mark.parametrize("options", ({}, {"domain": "QQ"}, {"polys": True}, {"gens": []}))
def test_profile_constants_without_generators_refuse(options):
    with pytest.raises(ComputationFailed):
        sp.subresultants(2, 3, **options)


def test_profile_public_aliases_are_identical():
    from sympy.polys import subresultants
    from sympy.polys.polytools import subresultants as implementation
    assert sp.subresultants is subresultants is implementation


def test_profile_pure_polynomial_axes_align_positionally():
    y = sp.Symbol("prs_other_axis")
    result = sp.subresultants(sp.PurePoly(x**2 - 1, x), sp.PurePoly(y + 1, y))
    assert all(type(value) is sp.PurePoly and value.gens == (x,) for value in result)
    assert [value.as_expr() for value in result] == [x**2 - 1, x + 1]


@native_only
@pytest.mark.parametrize("style", ("positional", "keyword"))
def test_original_generator_container_survives_public_dispatch(monkeypatch, style):
    from sympy.polys import _coefficient_queries
    generators = [x]
    other = sp.Symbol("prs_changed_axis")
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            generators[0] = other
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        if style == "positional":
            sp.subresultants(x**2 + 1, x + 1, generators)
        else:
            sp.subresultants(x**2 + 1, x + 1, gens=generators)
    assert changed


@native_only
def test_original_declared_domain_cannot_be_erased_by_public_override():
    source = sp.Poly(x/2 + 1, x, domain="ZZ")
    with pytest.raises(CoercionFailed):
        sp.subresultants(source, x + 1, x, domain="QQ")


@native_only
@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
def test_unused_original_coordinates_cannot_be_discarded(cls):
    y = sp.Symbol("prs_unused_axis")
    source = cls(x**2 - 1, x, y)
    with pytest.raises((ValueError, GeneratorsError)):
        sp.subresultants(source, x + 1, x)


@native_only
def test_checked_failure_propagates_without_dispatch_retry(monkeypatch):
    from sympy.polys import _subresultants
    error = RuntimeError("subresultant verification refused")

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(_subresultants, "polynomial_subresultants", refuse)
    with pytest.raises(RuntimeError) as caught:
        sp.subresultants(x**2 + 1, x + 1, x)
    assert caught.value is error


@native_only
def test_original_polynomial_metadata_is_retained_across_field_selection(monkeypatch):
    from sympy.polys import _coefficient_queries
    source = sp.Poly(x**2 + 1, x, domain="ZZ")
    charge = _coefficient_queries._charge
    changed = False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            source._domain = "QQ"
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        sp.subresultants(source, x + 1, x, field=True)
    assert changed
