"""Complete ideal radicals, with independently derived algebraic expectations."""

import pytest

import sympy as s
from sympy.core import _native, _native_expr
from sympy.polys.polytools import GroebnerBasis


@pytest.mark.parametrize("order", ["lex", "grlex", "grevlex"])
def test_nonreduced_point_ideal_loses_all_nilpotent_directions(order):
    x, y = s.symbols("radical_point_x radical_point_y")
    original = GroebnerBasis([x**2, x*y, y**3], (x, y), "QQ", order)
    result = original.radical()
    assert type(result) is GroebnerBasis
    assert result.exprs == [x, y]
    assert result.gens == (x, y) and result.domain == "QQ" and result.order == "lex"
    assert original.exprs == [x**2, x*y, y**3]
    assert original.is_radical is False and result.is_radical is True
    assert result.radical() == result
    assert not original.contains(x) and not original.contains(y)


@pytest.mark.parametrize("multiplicity", [2, 3, 5])
def test_coupled_irrational_points_are_preserved_without_multiplicity(multiplicity):
    x, y = s.symbols("radical_coupled_x radical_coupled_y")
    original = GroebnerBasis([(x**2-2)**multiplicity, y-x], (x, y), "QQ", "grevlex")
    result = original.radical()
    assert result.exprs == [x-y, y**2-2]
    assert not result.contains(x) and not result.contains(y)
    assert result.contains(x**2-2) and result.contains(y-x)
    assert original.is_radical is False and result.is_radical is True


def test_cartesian_product_keeps_all_four_points():
    x, y = s.symbols("radical_product_x radical_product_y")
    original = GroebnerBasis([(x*x-1)**2, (y*y-1)**3], (x, y), "QQ", "lex")
    result = original.radical()
    assert result.exprs == [x*x-1, y*y-1]
    assert len(result.quotient_basis()) == 4
    assert not result.contains(x-y) and not result.contains(x+y)
    for a in (-1, 1):
        for b in (-1, 1):
            assert all(value.subs({x: a, y: b}) == 0 for value in result.exprs)


def test_complex_points_do_not_become_an_empty_real_solution_ideal():
    x = s.Symbol("radical_complex_x")
    original = GroebnerBasis([(x*x+1)**2], (x,), "QQ", "lex")
    result = original.radical()
    assert result.exprs == [x*x+1]
    assert not result.contains(1) and result.is_radical is True
    assert original.is_radical is False


def test_integer_coefficients_extend_to_QQ_before_radical_computation():
    x = s.Symbol("radical_integer_x")
    original = GroebnerBasis([4*x*x+4*x+1], (x,), "ZZ", "grlex")
    result = original.radical()
    assert result.exprs == [x+s.Rational(1, 2)]
    assert result.domain == "QQ" and original.domain == "ZZ"
    assert original.is_radical is False


def test_current_input_list_is_the_original_ideal_even_when_not_a_basis():
    x, y = s.symbols("radical_current_x radical_current_y")
    original = s.groebner([x], x, y, domain="QQ")
    original.exprs[:] = [0, 2*x*x, x*y, 3*y*y, x*x]
    result = original.radical()
    assert result.exprs == [x, y]
    assert original.exprs == [0, 2*x*x, x*y, 3*y*y, x*x]


def test_typed_generators_and_dummy_owners_survive_publication():
    plain = s.Symbol("radical_typed")
    real = s.Symbol("radical_typed", real=True)
    dummy = s.Dummy("radical_typed")
    generators = (dummy, real, plain)
    original = GroebnerBasis([plain**2, real**3, dummy**2], generators, "QQ", "lex")
    result = original.radical()
    assert all(a is b for a, b in zip(result.gens, generators))
    assert all(a is b for a, b in zip(result.exprs, generators))
    assert original.is_radical is False and result.is_radical is True


@pytest.mark.parametrize("sources", [[1], [0, 2, 0]])
def test_unit_ideal_is_radical_and_admitted_in_its_original_ring(sources):
    x, y = s.symbols("radical_unit_x radical_unit_y")
    original = GroebnerBasis(sources, (x, y), "QQ", "lex")
    assert original.radical().exprs == [1]
    assert original.is_radical is True


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"domain": "ZZ"}, {"modulus": 5}])
def test_monomial_radical_in_positive_dimension(options):
    x, y, z = s.symbols("radical_component_x radical_component_y radical_component_z")
    ideal = s.groebner([x], x, y, z, order="grevlex", **options)
    # Nonminimal presentation; the support xyz is redundant, y*z and x*y are not.
    ideal.exprs[:] = [0, 2*x**4*y**3, x*y*z, 3*y**2*z**2, y**4*z]
    result = ideal.radical()
    assert result.exprs == [x*y, y*z]
    assert result.gens == (x, y, z) and result.order == "lex"
    assert ideal.is_radical is False and result.is_radical is True
    assert result.radical() == result
    assert not result.contains(x) and not result.contains(y)
    assert not result.contains(z) and not result.contains(x*z)


@pytest.mark.parametrize("sources", [[], [0], ["x"], ["xy"]])
def test_zero_and_square_free_monomial_ideals_are_radical(sources):
    x, y = s.symbols("radical_dimension_x radical_dimension_y")
    sources = [x if value == "x" else x*y if value == "xy" else value for value in sources]
    original = GroebnerBasis(sources, (x, y), "QQ", "lex")
    assert original.is_radical is True
    assert original.radical().exprs == [expr for expr in sources if expr != 0]


def test_zero_and_unit_ideals_in_the_rational_constant_ring():
    x = s.Symbol("radical_constant_ring_x")
    for generators in ([x], [1]):
        ideal = s.groebner(generators, x, domain="QQ").eliminate(x)
        assert ideal.radical() == ideal
        assert ideal.is_radical is True


def test_redundant_powers_do_not_change_an_already_radical_ideal():
    x, y = s.symbols("radical_redundant_x radical_redundant_y")
    original = GroebnerBasis([x*y, x**3*y**2, x*y], (x, y), "QQ", "grlex")
    assert original.radical().exprs == [x*y]
    assert original.is_radical is True


def test_redundant_principal_generators_keep_each_hypersurface_once():
    x, y = s.symbols("radical_hypersurface_x radical_hypersurface_y")
    f = (x+y)**2 * (x-y)
    ideal = GroebnerBasis([x*f, (1-x)*f], (x, y), "QQ", "grevlex")
    result = ideal.radical()
    assert result.exprs == [x**2-y**2]
    assert result.gens == (x, y) and result.order == "lex"
    assert ideal.is_radical is False and result.is_radical is True
    assert not result.contains(x+y) and not result.contains(x-y)


def test_principal_square_free_part_is_monic_in_the_rational_extension():
    x, y = s.symbols("radical_content_x radical_content_y")
    ideal = GroebnerBasis([-3*(2*x+y)**2], (x, y), "ZZ", "grlex")
    result = ideal.radical()
    assert result.exprs == [x+s.Rational(1, 2)*y] and result.domain == "QQ"
    assert result.is_radical is True


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 3}])
def test_monomial_ideal_can_be_hidden_by_nonmonomial_generators(options):
    x, y, z = s.symbols("radical_hidden_monomial_x radical_hidden_monomial_y radical_hidden_monomial_z")
    ideal = s.groebner([x], x, y, z, **options)
    a, b = x**2*y, y**2*z
    ideal.exprs[:] = [a+b, b]
    assert ideal.radical().exprs == [x*y, y*z]
    assert ideal.is_radical is False


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 3}])
def test_rank_one_determinantal_ideal_is_radical(options):
    a, b, c, d, e, f = s.symbols("minor_a minor_b minor_c minor_d minor_e minor_f")
    # The three maximal minors of [[a,b,c], [d,e,f]]. Their Lex heads
    # are ae, af, bf. No single minor defines the full rank-one locus.
    minors = [a*e-b*d, a*f-c*d, b*f-c*e]
    original = s.groebner(minors, a, b, c, d, e, f, **options)
    assert original.is_radical is True
    assert original.radical() == original
    assert not original.contains(a) and not original.contains(e)


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 2}, {"modulus": 3}])
def test_repeated_generators_of_a_line_are_removed_together(options):
    x, y, z = s.symbols("radical_line_x radical_line_y radical_line_z")
    original = s.groebner([(x+y)**2, z**2], x, y, z, **options)
    result = original.radical()
    assert result.exprs == [x+y, z]
    assert original.is_radical is False and result.is_radical is True


def test_square_free_generators_without_a_leading_ideal_proof_remain_inconclusive():
    x, y, z = s.symbols("radical_curve_x radical_curve_y radical_curve_z")
    original = GroebnerBasis([x**2-1, y**2-1], (x, y, z), "QQ", "lex")
    with pytest.raises(ValueError, match="square-free initial ideal"):
        original.radical()
    with pytest.raises(ValueError, match="square-free initial ideal"):
        _ = original.is_radical


@pytest.mark.parametrize("options", [{"domain": "QQ"}, {"modulus": 3}])
def test_individually_square_free_generators_can_have_a_nonreduced_intersection(options):
    x, y, z = s.symbols("radical_fiber_x radical_fiber_y radical_fiber_z")
    ideal = s.groebner([x**2-y, y**2-y], x, y, z, **options)
    # At y=0 the fiber satisfies x**2=0. Both input polynomials are square-free.
    h = x*(1-y)
    assert not ideal.contains(h) and ideal.contains(h**2)
    assert ideal.radical_contains(h) is True
    with pytest.raises(ValueError, match="square-free initial ideal"):
        _ = ideal.is_radical


def test_one_square_free_pass_cannot_publish_a_partial_ideal():
    x, y, z, w = s.symbols("radical_chain_x radical_chain_y radical_chain_z radical_chain_w")
    # The free w-axis keeps this positive-dimensional. x**8 vanishes modulo I.
    # Replacing z**2 by z still leaves nilpotents in the quotient.
    original = GroebnerBasis([x**2-y, y**2-z, z**2], (x, y, z, w), "QQ", "lex")
    with pytest.raises(ValueError, match="square-free initial ideal"):
        original.radical()


@pytest.mark.parametrize("kind", ["pole", "held_cancel", "nonfinite", "undeclared"])
def test_unit_generator_cannot_hide_an_invalid_original_source(kind):
    x, y = s.symbols("radical_hidden_x radical_hidden_y")
    if kind == "pole":
        bad = s.Mul(0, s.Pow(0, -1, evaluate=False), evaluate=False)
    elif kind == "held_cancel":
        bad = s.Mul(x, s.Pow(x, -1, evaluate=False), evaluate=False)
    elif kind == "nonfinite":
        bad = s.oo
    else:
        bad = y
    original = GroebnerBasis([1, bad], (x,), "QQ", "lex")
    with pytest.raises((ValueError, NotImplementedError)):
        original.radical()
    with pytest.raises((ValueError, NotImplementedError)):
        _ = original.is_radical


@pytest.mark.parametrize("change", ["list", "generators", "domain", "order", "held", "native", "assumptions"])
def test_source_mutation_during_native_work_prevents_publication(monkeypatch, change):
    x = s.Symbol("radical_mutation_"+change)
    held = s.Pow(x, 2, evaluate=False)
    original = GroebnerBasis([held], (x,), "QQ", "lex")
    native = _native.ideal_radical_native

    def mutate(*args):
        result = native(*args)
        if change == "list":
            original.exprs.append(s.Integer(1))
        elif change == "generators":
            original.gens = ()
        elif change == "domain":
            original.domain = "ZZ"
        elif change == "order":
            original.order = "grlex"
        elif change == "held":
            held._args = (x, s.Integer(3))
        elif change == "native":
            held._value = _native_expr(x)
        else:
            monkeypatch.setitem(x._assumptions, "real", True)
        return result

    monkeypatch.setattr(_native, "ideal_radical_native", mutate)
    with pytest.raises(RuntimeError, match="source mutated"):
        original.radical()


def test_final_result_lifting_is_inside_the_source_snapshot(monkeypatch):
    import sympy.polys.polytools as polytools

    x = s.Symbol("radical_lift_mutation")
    original = GroebnerBasis([x*x], (x,), "QQ", "lex")
    lift = polytools._lift_native_result

    def mutate(*args):
        result = lift(*args)
        original.exprs[:] = [s.Integer(1)]
        return result

    monkeypatch.setattr(polytools, "_lift_native_result", mutate)
    with pytest.raises(RuntimeError, match="source mutated"):
        original.radical()


def test_operational_failure_does_not_become_a_mathematical_answer(monkeypatch):
    x = s.Symbol("radical_operation_failure")
    original = GroebnerBasis([x*x], (x,), "QQ", "lex")

    def exhausted(*args):
        raise ValueError("test resource exhausted")

    monkeypatch.setattr(_native, "ideal_radical_native", exhausted)
    with pytest.raises(ValueError, match="test resource exhausted"):
        original.radical()
    with pytest.raises(ValueError, match="test resource exhausted"):
        _ = original.is_radical


def test_count_height_and_ring_bounds_apply_before_generation():
    x = s.Symbol("radical_limit_x")
    for source in (GroebnerBasis([x]*65, (x,), "QQ", "lex"),
                   GroebnerBasis([s.Integer(1 << 4096)], (x,), "QQ", "lex"),
                   GroebnerBasis([x], (x, x), "QQ", "lex")):
        with pytest.raises(ValueError):
            source.radical()


def test_custom_basis_classes_are_not_silently_lowered():
    class CustomBasis(GroebnerBasis):
        pass

    x = s.Symbol("radical_subclass_x")
    with pytest.raises(TypeError, match="exact GroebnerBasis"):
        CustomBasis([x*x], (x,), "QQ", "lex").radical()
