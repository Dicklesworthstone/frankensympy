"""Exact circle and sphere intersections, including tangencies and irrational endpoint decisions."""

import pytest

from sympy import Rational, Symbol, sqrt
from sympy.geometry import Circle, Line, Point, Polygon, Ray, Segment, Sphere, intersection


def test_circle_secants_tangencies_and_full_circle():
    circle = Circle((0, 0), 5)
    line = Line((8, 3), (2, 3))
    assert intersection(circle, line) == [Point(-4, 3), Point(4, 3)]
    assert line.intersection(circle) == circle.intersection(line)
    assert circle.intersection(Ray((4, 3), (8, 3))) == [Point(4, 3)]
    assert circle.intersection(Segment((0, 3), (4, 3))) == [Point(4, 3)]
    assert circle.intersection(Line((-3, 5), (1, 5))) == [Point(0, 5)]
    assert circle.intersection(Line((-3, 6), (1, 6))) == []
    assert circle.intersection(Circle((6, 0), 5)) == [Point(3, -4), Point(3, 4)]
    assert circle.intersection(Circle((10, 0), 5)) == [Point(5, 0)]
    assert circle.intersection(Circle((0, 0), 4)) == []
    assert circle.intersection(Circle((0, 0), 5)) == [circle]
    assert intersection(circle, line, Ray((0, 3), (1, 3))) == [Point(4, 3)]


def test_irrational_crossings_clipped_nearer_than_one_binary64_ulp():
    circle = Circle((0, 0), 2)
    below = Rational(1732050807568877293, 10**18)
    above = Rational(1732050807568877294, 10**18)
    assert circle.intersection(Segment((below, 1), (above, 1))) == [Point(sqrt(3), 1)]
    assert circle.intersection(Segment((-above, 1), (-below, 1))) == [Point(-sqrt(3), 1)]
    assert circle.intersection(Segment((-below, 1), (below, 1))) == []


def test_actual_spatial_sphere_and_degenerate_points():
    sphere = Sphere((1, 2, 3), 5)
    line = Line((4, 6, 4), (4, 6, 2))
    assert line.intersection(sphere) == [Point(4, 6, 3)]
    assert sphere.intersection(Line((1, 2, 1), (1, 2, -1))) == [Point(1, 2, -2), Point(1, 2, 8)]
    assert sphere.intersection(Ray((1, 2, 3), (1, 2, 2))) == [Point(1, 2, -2)]
    assert Point(4, 6, 3).intersection(sphere) == [Point(4, 6, 3)]
    assert sphere.intersection(Point(1, 2, 3)) == []
    zero = Circle((2, 3), 0)
    assert zero.intersection(zero) == [Point(2, 3)]


def test_unsupported_inputs_remain_explicit():
    circle = Circle((0, 0), 1)
    with pytest.raises(ValueError):
        circle.intersection(Point(0, 0, 0))
    with pytest.raises(ValueError):
        circle.intersection(Line((0, Symbol("a")), (1, Symbol("a"))))
    with pytest.raises(ValueError):
        circle.intersection(Point(2**4096, 0))


def test_radical_outputs_compose_with_radial_membership():
    circle = Circle((0, 0), 2)
    crossing = Line((-2, -1), (1, 2))
    pair = circle.intersection(crossing)
    assert len(pair) == 2
    assert intersection(circle, crossing, circle) == pair
    # The radical axis of these equal-radius circles is y = x + 1.
    reflected = Circle((-1, 1), 2)
    assert intersection(circle, crossing, reflected) == pair
    assert intersection(circle, crossing, Circle((0, 0), 3)) == []
    sphere = Sphere((0, 0, 0), 2)
    for point in pair:
        spatial = Point(point.x, point.y, 0)
        assert spatial.intersection(sphere) == [spatial]


def test_circle_polygon_dispatch_in_either_order():
    circle = Circle((0, 0), 1)
    rectangle = Polygon((-2, 0), (2, 0), (2, 2), (-2, 2))
    expected = {Point(-1, 0), Point(1, 0)}
    assert set(rectangle.intersection(circle)) == expected
    assert set(circle.intersection(rectangle)) == expected
