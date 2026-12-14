"""Complete simple polynomial roots in independently checked complex disks."""

from fractions import Fraction

from ..core import _native, _wrap
from ..utilities._certified_numeric import (
    _charge_exact_work, _native_number, _rational, _sequence,
)
from ..utilities.lambdify import _check_evaluation_budget
from ..utilities.source_certification import _source_budget

__all__ = [
    "PolynomialRootDiskReceipt", "certified_polynomial_roots",
    "verify_polynomial_root_disks",
]


def _statement(coefficients, tolerance, budget, maximum_degree):
    if type(coefficients) not in (list, tuple):
        raise TypeError("polynomial coefficients must be an exact list or tuple")
    count = len(coefficients)
    if not 2 <= count <= maximum_degree + 1:
        raise ValueError(f"polynomial degree must be between 1 and {maximum_degree}")
    values = _sequence(coefficients, count, "polynomial coefficients")
    exact = tuple(_rational(value, budget) for value in values)
    if exact[0] == 0:
        raise ValueError("the leading polynomial coefficient must be nonzero")
    tolerance = _rational(tolerance, budget)
    _charge_exact_work(budget, *exact, tolerance, operations=count + 1)
    if tolerance <= 0:
        raise ValueError("root disk tolerance must be positive")
    # Python follows Poly.all_coeffs(): highest degree first. The native
    # source and independent verifier use their existing ascending convention.
    return (
        [_native_number(value, budget) for value in reversed(exact)],
        _native_number(tolerance, budget),
    )


class PolynomialRootDiskReceipt:
    """Immutable complete enclosure of distinct simple complex roots.

    Each ``(real_center, imaginary_center, radius)`` in ``disks`` contains
    exactly one root. The disks are disjoint, their count is ``degree``, and
    every radius is at most ``absolute_tolerance``. Thus no root is omitted.
    Rational centers are approximations with an exact Euclidean error bound;
    they do not assert component rounding or a CRootOf index order.
    """

    __slots__ = ("_receipt",)

    def __init__(self, receipt):
        if hasattr(self, "_receipt"):
            raise AttributeError("accepted root receipts are immutable")
        if type(receipt) is not _native.PolynomialRootDiskReceipt:
            raise TypeError("an accepted native polynomial-root receipt is required")
        object.__setattr__(self, "_receipt", receipt)

    def __setattr__(self, name, value):
        raise AttributeError("accepted root receipts are immutable")

    def __delattr__(self, name):
        raise AttributeError("accepted root receipts are immutable")

    @property
    def coefficients(self):
        """Original exact coefficients, in descending degree order."""
        return tuple(_wrap(value) for value in reversed(self._receipt.coefficients))

    @property
    def disks(self):
        return tuple(tuple(_wrap(value) for value in disk) for disk in self._receipt.disks)

    @property
    def absolute_tolerance(self):
        return _wrap(self._receipt.absolute_tolerance)

    @property
    def degree(self):
        return self._receipt.degree

    def __repr__(self):
        return (f"PolynomialRootDiskReceipt(degree={self.degree}, "
                f"absolute_tolerance={self.absolute_tolerance!r})")


def certified_polynomial_roots(
    coefficients, *, tolerance=Fraction(1, 10**12), max_iterations=128, budget=None,
):
    """Certify every simple root of an exact rational polynomial of degree 1..32.

    ``coefficients`` is an exact list/tuple in descending degree order, as
    returned by ``Poly.all_coeffs()``. Coefficients and tolerance accept exact
    int, Rational and Fraction values. No floating approximation is admitted
    as an exact source. Candidate iteration is bounded at 1..1024 steps.

    Floating seeds and rational refinement only propose centers. An independent
    exact checker proves one root per disk by strict Rouché dominance, proves
    all disks disjoint, and checks complete degree coverage. Failed iteration,
    repeated roots, overlapping disks or exhausted work never publish a partial
    result. A failed search does not assert that the polynomial has no roots.

    Preparation, proposal and verification share one cumulative EvaluationBudget;
    cancellation raises EvaluationCancelled. This API returns exact disk error
    bounds, separately from nroots decimal rounding and CRootOf indexing.
    """
    budget = _source_budget(budget)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 1024:
        raise ValueError("max_iterations must be an exact integer from 1 through 1024")
    values, tolerance = _statement(coefficients, tolerance, budget, 32)
    receipt = _native.certified_polynomial_root_disks_native(
        values, tolerance, max_iterations, budget=budget,
    )
    result = PolynomialRootDiskReceipt(receipt)
    _check_evaluation_budget(budget)
    return result


def verify_polynomial_root_disks(
    coefficients, disks, *, tolerance=Fraction(1, 10**12), budget=None,
):
    """Independently check exact candidate disks against the supplied source.

    This path does not run root generation. It accepts degree 1..64 and exactly
    one three-element disk per polynomial degree. A receipt's ``disks`` can be
    replayed against its original coefficients and tolerance; changed or forged
    statements must independently satisfy every mathematical check again.
    """
    budget = _source_budget(budget)
    values, tolerance = _statement(coefficients, tolerance, budget, 64)
    rows = _sequence(disks, len(values) - 1, "root disks")
    # Freeze every row before preparation can charge a caller-owned ledger.
    rows = tuple(_sequence(row, 3, "root disk") for row in rows)
    native_disks = [tuple(_native_number(_rational(value, budget), budget)
                          for value in row) for row in rows]
    receipt = _native.verify_polynomial_root_disks_native(
        values, native_disks, tolerance, budget=budget,
    )
    result = PolynomialRootDiskReceipt(receipt)
    _check_evaluation_budget(budget)
    return result
