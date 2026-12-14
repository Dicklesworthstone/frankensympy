"""Certified rational and exponentially decaying improper real integrals."""

from fractions import Fraction

from ..core import Basic, Expr, _native, _wrap
from ..utilities._certified_numeric import (
    _charge_exact_work, _check_assumptions, _native_number, _rational, _sequence,
    bound_assumptions,
)
from ..utilities.lambdify import _check_evaluation_budget, _functions, _numeric_source
from ..utilities.source_certification import _preserve_source_function_tags, _source_budget
from .certified import _integral_binding

__all__ = ["certified_improper_integral", "ImproperIntegralEnclosureReceipt"]

_BASIC_VALUE = Basic.__dict__["_value"]
_POSITIVE_INFINITY = _native.Expr("oo")
_NEGATIVE_INFINITY = _native.Expr("-oo")


def _endpoint(value, budget):
    """Capture exact endpoints without consulting shell equality or conversion hooks."""
    if type(value) is Expr:
        try:
            payload = _BASIC_VALUE.__get__(value, Basic)
        except AttributeError:
            raise TypeError("infinite endpoints require an exact native infinity payload") from None
        if type(payload) is not _native.Expr:
            raise TypeError("infinite endpoints require an exact native infinity payload")
        _charge_exact_work(budget, bits=1)
        if payload == _POSITIVE_INFINITY:
            return payload, float("inf"), True
        if payload == _NEGATIVE_INFINITY:
            return payload, float("-inf"), True
    rational = _rational(value, budget)
    return _native_number(rational, budget), rational, False


def _improper_statement(integrand, variable, binding, lower, upper, tolerance, budget):
    lower, lower_order, lower_infinite = _endpoint(lower, budget)
    upper, upper_order, upper_infinite = _endpoint(upper, budget)
    if not lower_infinite and not upper_infinite:
        raise ValueError("certified improper integration requires at least one infinite endpoint")
    if lower_infinite and upper_infinite and lower_order == upper_order:
        raise ValueError("equal infinite endpoints do not define an improper integral")
    tolerance = _rational(tolerance, budget)
    _charge_exact_work(budget, tolerance, operations=3)
    if tolerance <= 0:
        raise ValueError("certified improper integral tolerance must be positive")
    assumptions = bound_assumptions([variable], [binding])
    # Infinities here are only ordered sign sentinels for assumptions about the
    # finite real axis. Exact native endpoint payloads carry the mathematical
    # statement; no floating value enters generation or independent checking.
    _check_assumptions(
        [(min(lower_order, upper_order), max(lower_order, upper_order))], assumptions,
    )
    if type(integrand) is bool:
        raise TypeError("certified improper integral source requires an exact mathematical expression")
    inexact = [False]
    source = _numeric_source(integrand, _functions(), [0], inexact=inexact)
    _check_evaluation_budget(budget)
    if inexact[0]:
        raise ValueError("certified improper integral source requires exact literals; replace Float with explicit Rational")
    # Closed lowering retains held arithmetic and every original inverse guard.
    # Native source verifiers separately admit rational functions and rational
    # amplitudes multiplied by one exponential of a polynomial.
    source = _preserve_source_function_tags([source])[0]
    _check_evaluation_budget(budget)
    return source, binding, lower, upper, _native_number(tolerance, budget)


class ImproperIntegralEnclosureReceipt:
    """Immutable original-source enclosure of a convergent improper integral.

    'bounds' enclose the oriented integral over 'interval'. The exact rational
    'midpoint' has absolute error at most 'error_bound', and the full enclosure
    width is at most 'absolute_tolerance'. 'variable' is an immutable native
    SymbolBinding that retains its declared identity.

    Rational tails use independently checked finite substitutions. Exponential
    tails use checked finite prefixes and independently proved absolute tail
    bounds. 'piece_count' is one for a half-line and two for the whole real
    line; 'interval_count' counts their combined finite quadrature cells.
    """

    __slots__ = ("_receipt",)

    def __init__(self, receipt):
        if hasattr(self, "_receipt"):
            raise AttributeError("accepted improper integral receipts are immutable")
        if type(receipt) is not _native.ImproperIntegralEnclosureReceipt:
            raise TypeError("an accepted native improper integral enclosure is required")
        object.__setattr__(self, "_receipt", receipt)

    def __setattr__(self, name, value):
        raise AttributeError("accepted improper integral receipts are immutable")

    def __delattr__(self, name):
        raise AttributeError("accepted improper integral receipts are immutable")

    @property
    def integrand(self):
        return _wrap(self._receipt.integrand)

    @property
    def variable(self):
        return self._receipt.variable

    @property
    def interval(self):
        return tuple(_wrap(value) for value in self._receipt.interval)

    @property
    def bounds(self):
        return tuple(_wrap(value) for value in self._receipt.bounds)

    @property
    def midpoint(self):
        return _wrap(self._receipt.midpoint)

    @property
    def error_bound(self):
        return _wrap(self._receipt.error_bound)

    @property
    def absolute_tolerance(self):
        return _wrap(self._receipt.absolute_tolerance)

    @property
    def precision_digits(self):
        return self._receipt.precision_digits

    @property
    def piece_count(self):
        return self._receipt.piece_count

    @property
    def interval_count(self):
        return self._receipt.interval_count

    @property
    def claim(self):
        return "absolutely convergent improper real integral enclosed within the requested absolute width"

    def __repr__(self):
        return (f"ImproperIntegralEnclosureReceipt(bounds={self.bounds!r}, "
                f"interval={self.interval!r}, error_bound={self.error_bound!r}, "
                f"piece_count={self.piece_count!r}, interval_count={self.interval_count!r})")


def certified_improper_integral(
    integrand, limits, *, tolerance=Fraction(1, 10000), precision=32,
    max_intervals=512, budget=None,
):
    """Enclose a supported absolutely convergent integral over an infinite interval.

    'limits' is an exact list/tuple (x, a, b) with an exact Symbol or Dummy and
    at least one endpoint equal to oo or -oo. Finite endpoints and tolerance
    admit exact int, Rational and fractions.Fraction values; floating inputs
    and arbitrary conversion hooks are refused. Reversed endpoints negate the
    integral. Equal infinite endpoints are invalid.

    The source grammar is exact rational coefficients, the declared variable,
    arithmetic and integer powers, with numerator and denominator degrees at
    most 32. A rational function must decay at least quadratically at each
    infinite tail, unless it is identically zero on its original domain.
    Alternatively the source may be R(x)*exp(G(x)), where R has this rational
    grammar and G is a rational-coefficient polynomial of degree at most eight.
    Each infinite direction must independently establish polynomial exponential
    decay, a separated rational denominator and a sufficiently small tail bound.
    This includes exponential and Gaussian decay with polynomial/rational weights.
    Every finite endpoint and interior point must satisfy that original domain:
    held zero products, cancelled factors and zero powers cannot conceal poles.
    Singular finite endpoints, conditional convergence, Cauchy principal values,
    unknown parameters and other nonrational families are outside this scope.

    Rational tails are mapped exactly to finite intervals. Exponential tails
    have finite cutoffs and exact polynomial/exponential majorants beyond them.
    Independent native checks verify every transformation or tail bound,
    original source restriction and quadrature cell. A whole-line integral has
    two separately verified tails, split at zero. No symbolic primitive or sampled error estimate grants
    acceptance. 'tolerance' bounds the full rational enclosure width, so the
    midpoint's absolute error is at most half that tolerance.

    'precision' is an exact integer from 8 through 128; 'max_intervals' is an
    exact integer from 1 through 1024 per tail. Unsupported requests or an
    unestablished enclosure refuse without publishing a partial receipt.
    Preparation, candidate generation and independent verification consume one
    cumulative EvaluationBudget, including failed attempts. Omission captures
    one private bounded budget. Exhaustion raises EvaluationBudgetExceeded;
    cancellation raises EvaluationCancelled and prevents receipt publication.
    """
    budget = _source_budget(budget)
    variable, lower, upper = _sequence(limits, 3, "integration limits")
    binding = _integral_binding(variable)
    if type(precision) is not int or not 8 <= precision <= 128:
        raise ValueError("certified precision must be an integer from 8 through 128")
    if type(max_intervals) is not int or not 1 <= max_intervals <= 1024:
        raise ValueError("max_intervals must be an integer from 1 through 1024")
    statement = _improper_statement(
        integrand, variable, binding, lower, upper, tolerance, budget,
    )
    native = _native.certified_improper_integral_native(
        *statement, precision, max_intervals, budget=budget,
    )
    result = ImproperIntegralEnclosureReceipt(native)
    _check_evaluation_budget(budget)
    return result
