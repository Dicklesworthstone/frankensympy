"""Degree-filtered invariants through the public Gröbner basis entry point."""
import pytest
from sympy import Dummy, Integer, Rational, Symbol, groebner, symbols
from sympy.polys.polytools import GroebnerBasis


@pytest.mark.parametrize("field", [{"domain": "QQ"}, {"modulus": 5}, {}])
@pytest.mark.parametrize("order", ["lex", "grlex", "grevlex"])
def test_parabola_affine_degree_is_independent_of_basis_order(field, order):
    x, y, t = symbols("x y t")
    basis = groebner([x - y**2], x, y, order=order, **field)
    # In lex the leading monomial is x, whose ideal would give degree 1.
    assert (basis.dimension, basis.degree) == (1, 2)
    assert basis.hilbert_series(t) == (1 + t) / (1 - t)
    assert [basis.hilbert_function(k) for k in range(5)] == [1, 2, 2, 2, 2]
    assert basis.hilbert_function(Integer(1_000_000)) == 2


def test_embedded_component_and_finite_nonreduced_quotient():
    x, y, z = symbols("x y z")
    line = groebner([x*x, x*y], x, y, z, domain="QQ")
    assert (line.dimension, line.degree) == (2, 1)
    assert [line.hilbert_function(k) for k in range(5)] == [1, 3, 4, 5, 6]
    points = groebner([x*x, x*y, y**3], x, y, modulus=7)
    t = Dummy("x")
    assert (points.dimension, points.degree) == (0, 4)
    assert points.hilbert_series(t) == 1 + 2*t + t**2
    assert [points.hilbert_function(k) for k in range(5)] == [1, 2, 1, 0, 0]


def test_characteristic_changes_dimension_and_integer_counts_survive_reduction():
    x, y = symbols("x y")
    inputs = [2*x, y**2]
    finite = groebner(inputs, x, y, modulus=2, polys=True)
    rational = groebner(inputs, x, y, domain="QQ")
    assert (finite.dimension, finite.degree, finite.hilbert_function(4)) == (1, 2, 2)
    assert (rational.dimension, rational.degree, rational.hilbert_function(4)) == (0, 2, 0)


@pytest.mark.parametrize("field", [{"domain": "QQ"}, {"modulus": 3}])
def test_zero_and_unit_ideals_in_declared_ring(field):
    x, y, t = symbols("x y t")
    zero = groebner([], x, y, **field)
    unit = groebner([1], x, y, **field)
    assert (zero.dimension, zero.degree, zero.hilbert_function(30)) == (2, 1, 31)
    assert zero.hilbert_series() == 1/(1-t)**2
    assert (unit.dimension, unit.degree, unit.hilbert_series(t), unit.hilbert_function(0)) == (-1, 0, 0, 0)


def test_constant_ring_and_live_basis_mutation():
    t = Symbol("t")
    basis = GroebnerBasis([], (), "QQ", "lex")
    assert (basis.dimension, basis.degree, basis.hilbert_series(t), basis.hilbert_function(1)) == (0, 1, 1, 0)
    basis.exprs.append(Integer(1))
    assert (basis.dimension, basis.degree, basis.hilbert_series(t)) == (-1, 0, 0)


def test_refuse_invalid_controls_and_nonpolynomial_current_source():
    x = Symbol("x")
    basis = groebner([x], x, domain="QQ")
    for degree in (True, Rational(1, 2), x):
        with pytest.raises(TypeError):
            basis.hilbert_function(degree)
    with pytest.raises(ValueError):
        basis.hilbert_function(-1)
    with pytest.raises(TypeError):
        basis.hilbert_series(x*x)
    basis.exprs.append(1/x)
    with pytest.raises((ValueError, TypeError)):
        basis.hilbert_function(0)
