"""Linear geometry must preserve directed domains through pairwise and n-ary intersections."""

import pytest

from sympy import I, Rational, Symbol, oo
from sympy.geometry import Line, Point, Ray, Segment, intersection


@pytest.mark.parametrize("dimension", [2, 3])
def test_collinear_domains_preserve_unbounded_rays_and_clip_segments(dimension):
    def p(t):
        return Point(*(t * v for v in (2, -3, 5)[:dimension]))

    positive, narrower = Ray(p(0), p(100)), Ray(p(2), p(3))
    assert positive.intersection(narrower) == [narrower]
    assert narrower.intersection(positive) == [narrower]
    opposite = Ray(p(5), p(4))
    assert positive.intersection(opposite) == [Segment(p(0), p(5))]
    assert opposite.intersection(positive) == [Segment(p(5), p(0))]
    assert narrower.intersection(Ray(p(1), p(0))) == []
    assert positive.intersection(Ray(p(0), p(-2))) == [p(0)]
    crossing = Segment(p(-2), p(8))
    assert positive.intersection(crossing) == [Segment(p(0), p(8))]
    reversed_segment = Segment(p(4), p(1))
    assert positive.intersection(reversed_segment) == [reversed_segment]
    assert reversed_segment.intersection(Segment(p(6), p(3))) == [Segment(p(4), p(3))]


def test_projected_meet_is_checked_in_all_three_coordinates():
    a = Segment((0, 0, 1), (0, 2, -1))
    b = Segment((0, 0, -1), (0, 2, 1))
    assert a.intersection(b) == [Point(0, 1, 0)]
    assert a.intersection(Segment((1, 0, -1), (1, 2, 1))) == []
    off_axis = Ray((0, 1, 0), (0, 1, 2))
    assert off_axis.intersection(a) == [off_axis.source]
    assert Ray((0, 1, 1), (0, 1, 2)).intersection(a) == []


def test_distinct_rational_points_do_not_merge_at_binary64_resolution():
    n = 2**80
    p = Point(n, n)
    a = Segment(p, Point(n + 1, n + 1))
    b = Segment(Point(n, n + 1), Point(n + 1, n))
    mid = Rational(2 * n + 1, 2)
    assert a.intersection(b) == [Point(mid, mid)]
    assert Line(*a.points).intersection(Line(*b.points)) == [Point(mid, mid)]


def test_multiple_intersections_clip_intermediate_geometry_to_points():
    axis = Line((0, 0), (1, 0))
    ray = Ray((2, 0), (3, 0))
    span = Segment((0, 0), (6, 0))
    cross = Line((4, -1), (4, 1))
    expected = [Point(4, 0)]
    assert intersection(axis, ray, span, cross) == expected
    assert intersection(span, cross, ray, axis) == expected
    assert intersection(ray, span, Point(7, 0)) == []
    assert intersection(Point(4, 0), axis, cross) == expected
    assert intersection(Point(4, 0), Point(5, 0), cross) == []


def test_undecidable_symbolic_disjointness_remains_explicit():
    shift = Symbol("shift", real=True)
    flat = Line((0, 0), (1, 0))
    translated = Line((0, shift), (1, shift))
    with pytest.raises(ValueError):
        flat.intersection(translated)
    assert flat.intersection(Line((shift, 0), (shift, 1))) == [Point(shift, 0)]


def test_degenerate_segment_intersects_as_a_single_point():
    p = Point(1, 0)
    degenerate = Segment(p, p)
    line = Line((0, 0), (2, 0))
    assert line.intersection(degenerate) == [p]
    assert degenerate.intersection(line) == [p]
    assert degenerate.intersection(Segment((0, 1), (2, 1))) == []
    assert degenerate.intersection(Segment(p, p)) == [p]


def test_invalid_ray_dimension_and_direction_are_reported():
    with pytest.raises(ValueError):
        Ray((0, 0), (1, 2, 3)).intersection(Line((0, 0), (1, 0)))
    with pytest.raises(ValueError):
        Ray((0, 0), (0, 0)).intersection(Line((0, 0), (1, 0)))


@pytest.mark.parametrize("coordinate", [I, oo])
def test_point_intersection_requires_finite_real_coordinates(coordinate):
    with pytest.raises(ValueError):
        Line((0, 0), (1, 0)).intersection(Point(coordinate, 0))
