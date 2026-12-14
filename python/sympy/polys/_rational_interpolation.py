"""Exact rational interpolation with complete bounded acceptance checks.

A rational nullspace candidate provides P0,Q0 with degree bounds m,n and all
N=m+n+1 interpolation equations. Extended Euclid proposes a reduced monic
denominator and a Bezout witness. A separate integer-ratio checker verifies
every original equation, both complete reduction identities, coprimeness,
and every denominator at the sample nodes. Distinct nodes and the degree
bounds make the represented rational function unique; a verified candidate
with a bad reduced sample therefore certifies that no interpolant exists.

The first slice accepts 1..64 exact QQ coordinate pairs, degree below the
sample count, 4096-bit coefficients, and one original Symbol/Dummy target.
All original containers, atoms, controls and outputs survive one supervised
request with separate native-inclusive phase allowances. No upstream engine
or retry path executes this operation. These are in-process exact checks,
not portable proof-kernel certificates.
"""

import contextlib
from fractions import Fraction
from math import gcd

from ..core import (
    Basic, Dummy, Integer, Rational, Symbol, _active_callback_session,
    _native_expr, _symbol_binding, supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _extended_gcd as euclid
from . import _finitefield as retained
from . import _interpolation as interpolation
from ._normalization import _Output
from ._scalar_gcdex import _read_atom
from .polyerrors import OptionError


_MAX_POINTS = 64
_MAX_DEGREE = _MAX_POINTS - 1
_MAX_BITS = 4096
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_MEMBERS = ("raw_numerator", "raw_denominator", "numerator", "denominator",
            "multiplier", "bezout_numerator", "bezout_denominator")


def _interfaces():
    arithmetic._interfaces()
    interpolation._interfaces()


class _Work(arithmetic._Work):
    def __init__(self, session, guard, guard_cost):
        super().__init__(session, guard, guard_cost)
        self.start = queries._SESSION_USED.__get__(session)

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("rational interpolation exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.guard()
        queries._current(self.session)
        _interfaces()
        if queries._SESSION_USED.__get__(self.session) - self.start > _PHASE_STEPS:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("rational interpolation exceeds its bounded phase work")

    def next_phase(self, name):
        self.charge()
        self.phase = name
        self.start = queries._SESSION_USED.__get__(self.session)


def _nullvector(points, numerator_degree, work):
    """Stop at the first dependent column of the exact sample matrix.

    Earlier independent columns are reduced incrementally, with their full
    linear combinations retained. Later coordinates of the first nullvector
    are zero, so low-degree rational fits need no work on later columns.
    """
    count = len(points)
    nodes, values = [], []
    for (a, b), (c, d) in points:
        work.integers(a, b, c, d)
        nodes.append(Fraction(a, b))
        values.append(Fraction(c, d))
    powers = [Fraction(1)] * count
    basis = []
    for column in range(count + 1):
        work.charge(count + 1)
        if column == numerator_degree + 1:
            powers = [Fraction(1)] * count
        elif column:
            advanced = []
            for value, node in zip(powers, nodes):
                work.integers(value.numerator, value.denominator, node.numerator, node.denominator)
                advanced.append(arithmetic._check_fraction(value * node))
            powers = advanced
        if column <= numerator_degree:
            vector = list(powers)
        else:
            vector = []
            for value, y in zip(powers, values):
                work.integers(value.numerator, value.denominator, y.numerator, y.denominator)
                vector.append(arithmetic._check_fraction(-value * y))
        combination = {column: Fraction(1)}
        for pivot, reduced, coefficients in basis:
            factor = vector[pivot]
            if not factor:
                continue
            following = []
            for before, value in zip(vector, reduced):
                work.integers(factor.numerator, factor.denominator, value.numerator, value.denominator)
                product = arithmetic._check_fraction(factor * value)
                work.integers(before.numerator, before.denominator, product.numerator, product.denominator)
                following.append(arithmetic._check_fraction(before - product))
            vector = following
            combination = euclid._subtract(combination, euclid._scale(coefficients, factor, work), work)
        pivot = next((index for index, value in enumerate(vector) if value), None)
        if pivot is None:
            return [combination.get(index, Fraction(0)) for index in range(count + 1)]
        leading = vector[pivot]
        work.integers(leading.numerator, leading.denominator)
        reciprocal = arithmetic._check_fraction(1 / leading)
        normalized = []
        for value in vector:
            work.integers(value.numerator, value.denominator, reciprocal.numerator, reciprocal.denominator)
            normalized.append(arithmetic._check_fraction(value * reciprocal))
        basis.append((pivot, normalized, euclid._scale(combination, reciprocal, work)))
    raise RuntimeError("rational interpolation matrix has no generated nullvector")


def _generate(points, numerator_degree, work):
    vector = _nullvector(points, numerator_degree, work)
    numerator = {degree: value for degree, value in enumerate(vector[:numerator_degree + 1]) if value}
    denominator = {degree: value for degree, value in enumerate(vector[numerator_degree + 1:]) if value}
    if not denominator:
        raise RuntimeError("rational interpolation generated a zero raw denominator")
    bezout = euclid._generate(numerator, denominator, "gcdex", work)
    p, q = bezout["left_quotient"], bezout["right_quotient"]
    leading = q[max(q)]
    work.integers(leading.numerator, leading.denominator)
    reciprocal = arithmetic._check_fraction(1 / leading)
    return {
        "raw_numerator": numerator,
        "raw_denominator": denominator,
        "numerator": euclid._scale(p, reciprocal, work),
        "denominator": euclid._scale(q, reciprocal, work),
        "multiplier": euclid._scale(bezout["h"], leading, work),
        "bezout_numerator": euclid._scale(bezout["s"], leading, work),
        "bezout_denominator": euclid._scale(bezout["t"], leading, work),
    }


def _freeze(candidate, work):
    """Copy exact bounded ints before any reentrant admission charge."""
    if (type(candidate) is not dict or len(candidate) != len(_MEMBERS)
            or any(type(name) is not str for name in candidate)
            or set(candidate) != set(_MEMBERS)):
        raise RuntimeError("rational interpolation certificate has invalid members")
    result = {}
    for name in _MEMBERS:
        rows = candidate[name]
        if type(rows) is not dict or len(rows) > _MAX_POINTS:
            raise ValueError("rational interpolation certificate exceeds 64 terms per polynomial")
        copied = {}
        for degree, value in tuple(rows.items()):
            if type(degree) is not int or not 0 <= degree <= _MAX_DEGREE or type(value) is not Fraction:
                raise ValueError("rational interpolation certificate has invalid coordinates")
            numerator, denominator = value.numerator, value.denominator
            if (type(numerator) is not int or type(denominator) is not int or not numerator
                    or denominator <= 0 or numerator.bit_length() > _MAX_BITS
                    or denominator.bit_length() > _MAX_BITS):
                raise ValueError("rational interpolation certificate has invalid coefficient bits")
            work.integers(numerator, denominator)
            if gcd(abs(numerator), denominator) != 1:
                raise ValueError("rational interpolation certificate has noncanonical coefficients")
            copied[(degree,)] = numerator, denominator
        result[name] = copied
    return result


def _ratio(numerator, denominator, work):
    work.integers(numerator, denominator)
    if denominator <= 0:
        raise RuntimeError("rational interpolation verifier has an invalid denominator")
    common = gcd(abs(numerator), denominator)
    numerator, denominator = numerator // common, denominator // common
    if numerator.bit_length() > _MAX_BITS or denominator.bit_length() > _MAX_BITS:
        raise ValueError("rational interpolation verifier exceeds 4096 coefficient bits")
    return numerator, denominator


def _evaluate(rows, point, work):
    """Independent dense Horner evaluation using bounded integer ratios."""
    numerator, denominator = 0, 1
    a, b = point
    for degree in range(max(rows)[0] if rows else 0, -1, -1):
        c, d = rows.get((degree,), (0, 1))
        work.integers(numerator, denominator, a, b, c, d)
        numerator, denominator = _ratio(
            numerator * a * d + c * denominator * b,
            denominator * b * d, work,
        )
    return numerator, denominator


def _equal(actual, expected, label, work):
    work.charge(len(actual) + len(expected) + 1)
    if actual.keys() != expected.keys():
        raise RuntimeError("rational interpolation %s support failed verification" % label)
    for powers, (a, b) in actual.items():
        c, d = expected[powers]
        work.integers(a, b, c, d)
        if a * d != c * b:
            raise RuntimeError("rational interpolation %s coefficient failed verification" % label)


def _product(left, right, work):
    """Independent integer convolution; no candidate polynomial arithmetic."""
    result = {}
    work.charge(len(left) + len(right) + 1)
    for (degree,) in sorted(left, reverse=True):
        a, b = left[(degree,)]
        for (other,) in sorted(right, reverse=True):
            c, d = right[(other,)]
            work.integers(a, b, c, d)
            if degree + other > 2 * _MAX_DEGREE:
                raise ValueError("rational interpolation proof product exceeds degree 126")
            arithmetic._reference_accumulate(result, (degree + other,), a * c, b * d, work)
    return result


def _verify(points, numerator_degree, proof, work):
    """Verify the raw witness before deciding either success or impossibility."""
    raw_p, raw_q = proof["raw_numerator"], proof["raw_denominator"]
    p, q = proof["numerator"], proof["denominator"]
    denominator_degree = len(points) - numerator_degree - 1
    if not raw_q:
        raise RuntimeError("rational interpolation nonzero raw denominator failed verification")
    for rows, bound in ((raw_p, numerator_degree), (raw_q, denominator_degree),
                        (p, numerator_degree), (q, denominator_degree)):
        if rows and max(rows)[0] > bound:
            raise RuntimeError("rational interpolation degree bounds failed verification")
    for x, (y, y_den) in points:
        a, b = _evaluate(raw_p, x, work)
        c, d = _evaluate(raw_q, x, work)
        work.integers(a, b, c, d, y, y_den)
        if a * d * y_den != b * c * y:
            raise RuntimeError("rational interpolation raw sample equation failed verification")
    if not q or q[max(q)][0] != q[max(q)][1]:
        raise RuntimeError("rational interpolation monic denominator failed verification")
    multiplier = proof["multiplier"]
    if not multiplier:
        raise RuntimeError("rational interpolation nonzero reduction multiplier failed verification")
    _equal(_product(multiplier, p, work), raw_p, "numerator reduction", work)
    _equal(_product(multiplier, q, work), raw_q, "denominator reduction", work)
    identity = _product(proof["bezout_numerator"], p, work)
    for powers, (numerator, denominator) in _product(proof["bezout_denominator"], q, work).items():
        arithmetic._reference_accumulate(identity, powers, numerator, denominator, work)
    _equal(identity, {(0,): (1, 1)}, "coprime Bezout identity", work)
    valid = True
    for x, (y, y_den) in points:
        a, b = _evaluate(p, x, work)
        c, d = _evaluate(q, x, work)
        work.integers(a, b, c, d, y, y_den)
        if not c or a * d * y_den != b * c * y:
            valid = False
    return valid


def _quotient(numerator, denominator):
    return numerator / denominator


def _publish(result, work):
    work.charge()
    return result


def _request(points, degree, target, originals, session):
    requests = []

    def guard():
        queries._current(session)
        _interfaces()
        for original in originals:
            original.unchanged()
        for request in requests:
            request.unchanged()
        for output in work.outputs:
            output.unchanged()
        queries._current(session)
        _interfaces()

    def guard_cost():
        return (len(interpolation._NATIVE_RECORD) + 1
                + sum(arithmetic._snapshot_cost(value.snapshot)
                      + sum(len(items) + 1 for _, items in value.containers)
                      for value in originals)
                + sum(arithmetic._snapshot_cost(value.snapshot) for value in requests)
                + sum(arithmetic._snapshot_cost(value.snapshot) for value in work.outputs))

    work = _Work(session, guard, guard_cost)
    work.charge()
    target_request = retained._Request([target], (target,))
    requests.append(target_request)
    queries._check_dummies(target_request)
    work.charge()
    numerator_degree, degree_denominator = _read_atom(degree, work)
    if degree_denominator != 1:
        raise TypeError("rational interpolation numerator degree must be an integer")
    if numerator_degree < 0:
        raise ValueError("rational interpolation numerator degree must be nonnegative")
    if numerator_degree >= len(points):
        raise OptionError("Too few values for the required degree.")
    ratios = []
    seen = set()
    for x, y in points:
        left, right = _read_atom(x, work), _read_atom(y, work)
        a, b = left
        work.integers(a, b)
        common = gcd(abs(a), b)
        key = a // common, b // common
        if key in seen:
            raise ValueError("rational interpolation requires distinct sample nodes")
        seen.add(key)
        ratios.append((left, right))
    ratios = tuple(ratios)
    work.next_phase("generation")
    proof = _freeze(_generate(ratios, numerator_degree, work), work)
    expressions = []
    for name in ("numerator", "denominator"):
        coefficients = {}
        for powers, (numerator, denominator) in proof[name].items():
            work.integers(numerator, denominator)
            coefficients[powers] = Fraction(numerator, denominator)
        expression = arithmetic._expression(coefficients, (target,), work)
        work.outputs.append(_Output(expression, (target,)))
        expressions.append(expression)
        work.charge()
    work.charge(len(proof["numerator"]) + len(proof["denominator"]) + 1)
    result = _quotient(*expressions)
    work.outputs.append(_Output(result, (target,)))
    work.charge()
    work.next_phase("verification")
    for name, expression in zip(("numerator", "denominator"), expressions):
        bindings = [_symbol_binding(target)]
        guard()
        raw = queries._project(_native_expr(expression), bindings, "QQ", "lex", session)
        guard()
        proof[name] = arithmetic._read_rows(raw, 1, work)
    # The native operator owners are pinned independently of _quotient.
    # This binds the actual final expression as well as both polynomial parts.
    work.charge(len(proof["numerator"]) + len(proof["denominator"]) + 1)
    expected = _native_expr(expressions[0]) / _native_expr(expressions[1])
    guard()
    if _native_expr(result) != expected:
        raise RuntimeError("rational interpolation actual quotient failed verification")
    valid = _verify(ratios, numerator_degree, proof, work)
    work.next_phase("publication")
    result = _publish(result, work)
    if not valid:
        raise ValueError("no rational interpolant exists within the degree bounds without sample poles")
    return result


def rational_interpolate_entry(data, degnum, X):
    """Interpolate exact coordinate pairs into one checked rational Expr.

    Duplicate nodes and negative degrees explicitly refuse. Inconsistent
    degree-constrained data raises ValueError, including cases where the
    pinned upstream implementation returns an expression missing samples.
    General iterators, symbolic coefficients and non-symbol targets are
    outside this first bounded exact slice.
    """
    if type(X) is not Symbol and type(X) is not Dummy:
        raise NotImplementedError("rational interpolation requires an original Symbol or Dummy target")
    if type(data) is not list and type(data) is not tuple:
        raise NotImplementedError("rational interpolation requires a bounded list or tuple of coordinate pairs")
    if not data:
        raise ValueError("rational interpolation requires at least one coordinate pair")
    if len(data) > _MAX_POINTS:
        raise ValueError("rational interpolation supports at most 64 points")
    if any(type(row) not in (list, tuple) or len(row) != 2 for row in data):
        raise ValueError("rational interpolation data must contain coordinate pairs")
    if not retained._exact(degnum, retained._INTEGER_TYPES):
        raise TypeError("rational interpolation numerator degree must be an exact nonboolean integer")
    points = tuple(tuple(row) for row in data)
    values = tuple(value for point in points for value in point)
    if any(type(value) is bool for value in values):
        raise TypeError("rational interpolation requires nonboolean exact rational samples")
    if any(not interpolation._literal(value) for value in values):
        raise NotImplementedError("rational interpolation requires exact Integer/Rational samples")
    _interfaces()
    for value in (*values, degnum, X):
        arithmetic._literal_tree(value)
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("rational interpolation requires an original SupervisedCallbackSession")
    queries._current(session)
    original = retained._Retained((*values, X), (X,), containers=(data, *data))
    control = retained._Retained([degnum], (X,))
    for captured in (original, control):
        arithmetic._admit_numeric_atoms(captured)
        captured.unchanged()
    queries._check_dummies(original)
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _request(points, degnum, X, (original, control), request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise
