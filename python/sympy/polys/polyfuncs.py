"""Polynomial interpolation helpers for FrankenSymPy."""

from ..core import Symbol
from . import _rational_interpolation
from .polytools import interpolate


def rational_interpolate(data, degnum, X=Symbol("x")):
    """Fit a checked exact rational function to a bounded set of samples.

    ``degnum`` bounds the numerator degree. For N distinct sample nodes,
    the denominator degree is at most N - degnum - 1. Every original sample
    is verified, and a denominator that vanishes at a sample is refused.
    The first exact profile accepts rational values and a Symbol or Dummy
    target; unsupported coefficient families are explicitly rejected.

    Examples
    ========
    >>> from sympy import Rational, rational_interpolate, symbols
    >>> x = symbols("x")
    >>> rational_interpolate([(0, 1), (1, Rational(1, 2)),
    ...                       (2, Rational(1, 3))], 0, x)
    1/(x + 1)
    """
    return _rational_interpolation.rational_interpolate_entry(data, degnum, X)


__all__ = ["interpolate", "rational_interpolate"]
