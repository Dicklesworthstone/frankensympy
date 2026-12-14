"""Pinned public Sturm semantics and original-source retention."""

import pytest
import sympy as sp
from sympy.polys.polyerrors import CoercionFailed, ComputationFailed, DomainError, GeneratorsError

NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked Sturm sequences")
x = sp.Symbol("sturm_public_axis")
CASES = (
    (0, [0]), (2, [1]), (-3, [1]), (x, [x, 1]),
    (2*x + 2, [x + 1, 1]),
    ((x - 1)**2, [x - 1, 1]),
    (2*x**2 - 2, [x**2 - 1, 2*x, 1]),
    ((x - 1)**2*(x + 2), [x**2 + x - 2, 2*x + 1, sp.Rational(9, 4)]),
    (x**3 - 2*x - 5, [x**3 - 2*x - 5, 3*x**2 - 2, 4*x/3 + 5, -sp.Rational(643, 16)]),
    (x**2/2 - sp.Rational(1, 3), [x**2 - sp.Rational(2, 3), 2*x, sp.Rational(2, 3)]),
)


@pytest.mark.parametrize("source,expected", CASES)
@pytest.mark.parametrize("polys", (None, False, True))
def test_profile_public_squarefree_sequence_and_output_type(source, expected, polys):
    options = {} if polys is None else {"polys": polys}
    result = sp.sturm(source, x, **options)
    assert type(result) is list
    if polys:
        assert all(type(value) is sp.Poly and str(value.domain) == "QQ" for value in result)
        result = [value.as_expr() for value in result]
    else:
        assert all(not isinstance(value, sp.Poly) for value in result)
    assert result == expected


@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
@pytest.mark.parametrize("options", ({}, {"auto": True}, {"domain": "QQ"},
    {"domain": "ZZ", "auto": True}, {"field": True}))
def test_profile_polynomial_class_and_field_are_preserved(cls, options):
    source = cls(2*(x - 1)**2*(x + 2), x, domain="ZZ")
    result = sp.sturm(source, **options)
    assert [value.as_expr() for value in result] == [x**2 + x - 2, 2*x + 1, sp.Rational(9, 4)]
    assert all(type(value) is cls and value.gens == (x,) and str(value.domain) == "QQ" for value in result)


@pytest.mark.parametrize("options", ({"auto": False}, {"domain": "ZZ"}, {"field": False},
    {"domain": "ZZ", "auto": False}))
@pytest.mark.parametrize("source", (0, 2, 2*x + 2))
def test_profile_nonfield_without_promotion_refuses(source, options):
    with pytest.raises(DomainError):
        sp.sturm(source, x, **options)


@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
@pytest.mark.parametrize("options", ({"auto": False}, {"field": False}, {"domain": "QQ"}))
def test_profile_existing_rational_field_needs_no_promotion(cls, options):
    result = sp.sturm(cls(2*x + 2, x, domain="QQ"), **options)
    assert all(type(value) is cls and str(value.domain) == "QQ" for value in result)
    assert [value.as_expr() for value in result] == [x + 1, 1]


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
    assert sp.sturm(2*x**2 - 2, *generators, **options) == [x**2 - 1, 2*x, 1]


@pytest.mark.parametrize("source", (0, 2))
@pytest.mark.parametrize("options", ({}, {"domain": "QQ"}, {"polys": True}))
def test_profile_constant_without_generators_refuses(source, options):
    with pytest.raises(ComputationFailed):
        sp.sturm(source, **options)


def test_profile_public_aliases_are_identical():
    from sympy.polys import sturm
    from sympy.polys.polytools import sturm as implementation
    assert sp.sturm is sturm is implementation


@native_only
@pytest.mark.parametrize("style", ("positional", "keyword"))
def test_original_generator_container_survives_dispatch(monkeypatch, style):
    from sympy.polys import _coefficient_queries
    generators = [x]
    other = sp.Symbol("sturm_changed_axis")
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
            sp.sturm(x**2 + 1, generators)
        else:
            sp.sturm(x**2 + 1, gens=generators)
    assert changed


@native_only
def test_original_declared_domain_cannot_be_erased_by_override():
    source = sp.Poly(x/2 + 1, x, domain="ZZ")
    with pytest.raises(CoercionFailed):
        sp.sturm(source, domain="QQ")


@native_only
@pytest.mark.parametrize("cls", (sp.Poly, sp.PurePoly))
def test_unused_original_coordinates_cannot_be_discarded(cls):
    y = sp.Symbol("sturm_unused_axis")
    source = cls(x**2 - 1, x, y)
    with pytest.raises((ValueError, GeneratorsError)):
        sp.sturm(source, x)


@native_only
def test_checked_failure_propagates_without_dispatch_retry(monkeypatch):
    from sympy.polys import _sturm
    error = RuntimeError("Sturm verification refused")

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(_sturm, "polynomial_sturm", refuse)
    with pytest.raises(RuntimeError) as caught:
        sp.sturm(x**2 + 1, x)
    assert caught.value is error


@native_only
def test_original_domain_metadata_is_retained_across_field_selection(monkeypatch):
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
        sp.sturm(source, field=True)
    assert changed
