"""Intersection of affine lines with the closed parameter domains of rays and segments."""

from itertools import combinations

from ..core import Rational, _wrap, simplify
from .line import Line, Line2D, Ray, Segment
from .point import Point, Point2D


def _pivot(values):
    """Choose a proved nonzero coordinate or minor. None denotes a proved zero vector."""
    undecided = False
    for key, value in values:
        zero = value.is_zero
        if zero is False:
            return key
        if zero is None:
            undecided = True
    if undecided:
        raise ValueError("Cannot determine symbolic intersection without additional assumptions")
    return None


def _compare(left, right):
    difference = simplify(left - right)
    if difference.is_zero is True:
        return 0
    if difference.is_positive is True:
        return 1
    if difference.is_negative is True:
        return -1
    raise ValueError("Cannot order symbolic intersection bounds without additional assumptions")


def _allows(entity, t):
    if isinstance(entity, Line):
        return True
    checks = [t.is_nonnegative]
    if isinstance(entity, Segment):
        checks.append(simplify(1 - t).is_nonnegative)
    if False in checks:
        return False
    if None in checks:
        raise ValueError("Cannot decide a symbolic intersection bound without additional assumptions")
    return True


def _check_coordinates(point):
    if any(c.is_real is False or c.is_finite is False for c in point.args):
        raise ValueError("Linear intersections require finite real coordinates")


def _direction(entity):
    if len(entity.p1) != len(entity.p2):
        raise ValueError("Entities must have the same dimension")
    for point in entity.points:
        _check_coordinates(point)
    direction = tuple(simplify(b - a) for a, b in zip(entity.p1.args, entity.p2.args))
    axis = _pivot(enumerate(direction))
    if axis is None and not isinstance(entity, Segment):
        raise ValueError("Coincident points cannot define a line or ray")
    return direction, axis


def point_intersection(entity, point):
    if len(entity.p1) != len(point):
        raise ValueError("Entities must have the same dimension")
    _check_coordinates(point)
    direction, axis = _direction(entity)
    delta = tuple(simplify(b - a) for a, b in zip(entity.p1.args, point.args))
    if axis is None:
        return [point] if _pivot(enumerate(delta)) is None else []
    t = simplify(delta[axis] / direction[axis])
    residuals = ((i, simplify(d - t * v)) for i, (d, v) in enumerate(zip(delta, direction)))
    if _pivot(residuals) is not None:
        return []
    return [point] if _allows(entity, t) else []


def _bounds(entity, start, end):
    # None denotes an end at infinity. Keep the original point with each finite bound.
    start_bound = (start, entity.p1)
    forward = _compare(end, start) > 0
    if isinstance(entity, Ray):
        return (start_bound, None) if forward else (None, start_bound)
    end_bound = (end, entity.p2)
    return (start_bound, end_bound) if forward else (end_bound, start_bound)


def _tighter(a, b, direction):
    if a is None:
        return b
    if b is None:
        return a
    return a if direction * _compare(a[0], b[0]) > 0 else b


def _collinear(left, right, offset, scale):
    if isinstance(left, Line):
        return [right]
    if isinstance(right, Line):
        return [left]
    left_bounds = _bounds(left, Rational(0), Rational(1))
    right_bounds = _bounds(right, offset, simplify(offset + scale))
    lo = _tighter(left_bounds[0], right_bounds[0], 1)
    hi = _tighter(left_bounds[1], right_bounds[1], -1)
    if lo is not None and hi is not None:
        order = _compare(lo[0], hi[0])
        if order > 0:
            return []
        if order == 0:
            return [lo[1]]
    # Retain the original parametrization of a surviving input, especially a
    # ray whose second point is a direction witness rather than an endpoint.
    for bounds, entity in ((right_bounds, right), (left_bounds, left)):
        if all(a is b or (a is not None and b is not None and _compare(a[0], b[0]) == 0)
               for a, b in zip((lo, hi), bounds)):
            return [entity]
    return [Segment(lo[1], hi[1])]


def linear_intersection(left, right):
    """Solve two affine parameter equations, then intersect their parameter domains."""
    dimension = len(left.p1)
    if dimension != len(right.p1):
        raise ValueError("Entities must have the same dimension")
    u, axis = _direction(left)
    v, other_axis = _direction(right)
    if axis is None:
        return point_intersection(right, left.p1)
    if other_axis is None:
        return point_intersection(left, right.p1)
    delta = tuple(simplify(b - a) for a, b in zip(left.p1.args, right.p1.args))

    def minor(a, b, i, j):
        return simplify(a[i] * b[j] - a[j] * b[i])

    coordinates = range(dimension)
    pivot = _pivot(((i, j), minor(u, v, i, j)) for i, j in combinations(coordinates, 2))
    if pivot is None:
        if _pivot((j, minor(u, delta, axis, j)) for j in coordinates if j != axis) is not None:
            return []
        return _collinear(left, right, simplify(delta[axis] / u[axis]),
                          simplify(v[axis] / u[axis]))

    i, j = pivot
    det = minor(u, v, i, j)
    if type(left) is Line2D and type(right) is Line2D and isinstance(det, Rational):
        point = left._native_line.intersection(right._native_line)
        return [Point2D(_wrap(point.x), _wrap(point.y))]
    t = simplify(minor(delta, v, i, j) / det)
    s = simplify(minor(delta, u, i, j) / det)
    # A projected intersection of two spatial lines can be skew. Check the
    # unused coordinate against the original equations before publishing it.
    residuals = ((k, simplify(t * u[k] - s * v[k] - delta[k]))
                 for k in coordinates if k not in pivot)
    if _pivot(residuals) is not None or not (_allows(left, t) and _allows(right, s)):
        return []
    return [Point(*(simplify(a + t * d) for a, d in zip(left.p1.args, u)))]
