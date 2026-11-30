"""Ellipses and circles for FrankenSymPy geometry."""

from __future__ import annotations

from typing import Any

from ..core import Basic, Expr, _native, _native_expr, _wrap, simplify
from .point import Point, Point2D


def _point_intersection(center, radius, point):
    """Check the squared distance in the existing bounded multiquadratic field."""
    from ..polys.numberfields import _Field, _Source, _Work, _require_original

    if len(point) != len(center):
        raise ValueError("Entities must have the same dimension")
    _require_original()
    field = _Field(_Work())
    source = _Source(field)
    try:
        center_values = [source.read(c) for c in center.args]
        point_values = [source.read(c) for c in point.args]
        r = source.read(radius)
    except NotImplementedError as exc:
        raise ValueError("Radial membership requires exact multiquadratic coordinates") from exc
    if any(q < 0 for q in field.radicands):
        raise ValueError("Radial membership requires real square roots")
    def negate(value):
        return {mask: -coefficient for mask, coefficient in value.items()}

    residual = negate(field.mul(r, r))
    for origin, coordinate in zip(center_values, point_values):
        delta = field.add(coordinate, negate(origin))
        residual = field.add(residual, field.mul(delta, delta))
    source.unchanged()
    return [] if residual else [point]


def _linear_intersection(native, dimension, other):
    from .line import Line, Ray, Segment
    if not isinstance(other, (Line, Ray, Segment)):
        raise TypeError(f"intersection with {type(other).__name__} is not implemented")
    p, q = other.points
    kind = "line" if isinstance(other, Line) else "ray" if isinstance(other, Ray) else "segment"
    if len(p) != dimension or len(q) != dimension:
        raise ValueError("Entities must have the same dimension")
    points = native.intersect_linear(p._native_pt, q._native_pt, kind)
    return [Point(*(_wrap(point[i]) for i in range(dimension))) for point in points]


class Ellipse(Basic):
    """Base class for ellipses and circles."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class Circle(Ellipse):
    """A 2D geometric circle."""

    __slots__ = ("_native_circle", "_center", "_radius")

    def __new__(cls, center: Any, radius: Any):
        c_pt = Point(center) if not isinstance(center, Point) else center
        if not isinstance(c_pt, Point2D):
            raise TypeError("Circle center must be a 2D Point")
        obj = object.__new__(cls)
        obj._center = c_pt
        obj._radius = _wrap(_native_expr(radius))
        obj._native_circle = _native.Circle(c_pt._native_pt, _native_expr(radius))
        return obj

    @property
    def center(self) -> Point2D:
        return self._center

    @property
    def radius(self) -> Expr:
        return self._radius

    @property
    def hradius(self) -> Expr:
        return self._radius

    @property
    def vradius(self) -> Expr:
        return self._radius

    @property
    def area(self) -> Expr:
        return _wrap(self._native_circle.area())

    @property
    def circumference(self) -> Expr:
        return _wrap(self._native_circle.circumference())

    def intersection(self, other: Any) -> list[Any]:
        if isinstance(other, Point):
            return _point_intersection(self.center, self.radius, other)
        if isinstance(other, Circle):
            points = self._native_circle.intersect_circle(other._native_circle)
            if points is None:
                return [self]
            return [Point2D(_wrap(p.x), _wrap(p.y)) for p in points]
        from .polygon import Polygon
        if isinstance(other, Polygon):
            return other.intersection(self)
        return _linear_intersection(self._native_circle, 2, other)

    def contains(self, other: Any) -> bool:
        if isinstance(other, Point):
            d2 = self.center.distance(other) ** 2
            r2 = self.radius ** 2
            return simplify(d2 - r2) == 0
        return False

    @property
    def args(self) -> tuple[Any, ...]:
        return (self.center, self.radius)

    def __eq__(self, other: Any) -> bool:
        if type(self) is not type(other):
            return False
        return self.args == other.args

    def __hash__(self) -> int:
        return hash((type(self), self.args))

    def __repr__(self) -> str:
        return f"Circle({self.center}, {self.radius})"

    def __str__(self) -> str:
        return f"Circle({self.center}, {self.radius})"


class Sphere(Basic):
    """A 3D geometric sphere."""

    __slots__ = ("_center", "_native_sphere", "_radius")

    def __new__(cls, center: Any, radius: Any):
        from .point import Point3D
        c_pt = Point(center) if not isinstance(center, Point) else center
        if not isinstance(c_pt, Point3D):
            raise TypeError("Sphere center must be a 3D Point")
        obj = object.__new__(cls)
        obj._center = c_pt
        obj._radius = _wrap(_native_expr(radius))
        obj._native_sphere = _native.Sphere(c_pt._native_pt, _native_expr(radius))
        return obj

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @property
    def center(self) -> Any:
        return self._center

    @property
    def radius(self) -> Expr:
        return self._radius

    @property
    def volume(self) -> Expr:
        return _wrap(self._native_sphere.volume())

    @property
    def surface_area(self) -> Expr:
        return _wrap(self._native_sphere.surface_area())

    @property
    def area(self) -> Expr:
        return self.surface_area

    def intersection(self, other: Any) -> list[Any]:
        if isinstance(other, Point):
            return _point_intersection(self.center, self.radius, other)
        return _linear_intersection(self._native_sphere, 3, other)

    def contains(self, other: Any) -> bool:
        if isinstance(other, Point):
            d2 = self.center.distance(other) ** 2
            r2 = self.radius ** 2
            return simplify(d2 - r2) == 0
        return False

    @property
    def args(self) -> tuple[Any, ...]:
        return (self.center, self.radius)

    def __eq__(self, other: Any) -> bool:
        if type(self) is not type(other):
            return False
        return self.args == other.args

    def __hash__(self) -> int:
        return hash((type(self), self.args))

    def __repr__(self) -> str:
        return f"Sphere({self.center}, {self.radius})"

    def __str__(self) -> str:
        return f"Sphere({self.center}, {self.radius})"


__all__ = [
    "Circle",
    "Ellipse",
    "Sphere",
]
