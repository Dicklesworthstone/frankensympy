"""Bounded exact scalar overloads for polynomial gcdex and inversion.

These are the no-generator Integer/Rational contracts. Integer coefficients
use signed Euclidean generation; rational coefficients use their positive
content gcd and the pinned field coefficient normalization. A separate
integer-ratio verifier checks the actual published atoms, complete Bezout
identity, primitive gcd quotients, and canonical coefficient/residue ranges.
No external algebra implementation or retry route participates in this work.
"""

import contextlib
from fractions import Fraction
from math import gcd, lcm

from ..core import (
    Basic, Half, Rational, _active_callback_session, supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _finitefield as retained
from ._normalization import _Output
from .polyerrors import NotInvertible


_MAX_BITS = 4096
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_OPERATIONS = ("gcdex", "half_gcdex", "invert")
_SCALAR_TYPES = (*retained._INTEGER_TYPES, Rational, Half)


class _Work:
    def __init__(self, session, guard, guard_cost):
        self.session = session
        self.guard = guard
        self.guard_cost = guard_cost
        self.start = queries._SESSION_USED.__get__(session)
        self.phase = "admission"
        self.outputs = []

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("scalar extended GCD exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.guard()
        queries._current(self.session)
        arithmetic._interfaces()
        if queries._SESSION_USED.__get__(self.session) - self.start > _PHASE_STEPS:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("scalar extended GCD exceeds its bounded phase work")

    def integers(self, *values):
        limbs = sum(1 + abs(value).bit_length() // 64 for value in values)
        self.charge(1 + limbs * limbs)

    def next_phase(self, name):
        self.charge()
        self.phase = name
        self.start = queries._SESSION_USED.__get__(self.session)


def _bounded_integer(value):
    if value.bit_length() > _MAX_BITS:
        raise ValueError("scalar extended GCD supports at most 4096 coefficient bits")
    return value


def _bounded_fraction(value):
    _bounded_integer(value.numerator)
    _bounded_integer(value.denominator)
    return value


def _read_atom(value, work):
    if not retained._exact(value, _SCALAR_TYPES):
        raise TypeError("scalar extended GCD requires original exact numeric owners")
    arithmetic._literal_tree(value)
    work.charge()
    if type(value) is int:
        return _bounded_integer(value), 1
    native = arithmetic._VALUE.__get__(value, Basic)
    arithmetic._PREFLIGHT(native)
    work.guard()
    if not (arithmetic._IS_INTEGER.__get__(native) or arithmetic._IS_RATIONAL.__get__(native)):
        raise ValueError("scalar extended GCD requires rational native scalar storage")
    numerator = arithmetic._NUMERATOR(native)
    denominator = arithmetic._DENOMINATOR(native)
    work.guard()
    _bounded_integer(numerator)
    _bounded_integer(denominator)
    if denominator <= 0:
        raise ValueError("scalar extended GCD requires a positive exact denominator")
    return numerator, denominator


def _integer_bezout(left, right, work):
    """Generate a signed integer witness from positive Euclidean remainders."""
    if left == 0 and right == 0:
        return 0, 0, 0
    a, b = abs(left), abs(right)
    current_s, next_s, current_t, next_t = 1, 0, 0, 1
    rounds = 0
    while b:
        rounds += 1
        if rounds > 2 * _MAX_BITS + 1:
            raise ValueError("scalar extended GCD exceeds its bounded Euclidean steps")
        work.integers(a, b, current_s, next_s, current_t, next_t)
        quotient, remainder = divmod(a, b)
        work.integers(quotient, current_s, next_s, current_t, next_t)
        a, b = b, remainder
        current_s, next_s = next_s, _bounded_integer(current_s - quotient * next_s)
        current_t, next_t = next_t, _bounded_integer(current_t - quotient * next_t)
    return current_s * (-1 if left < 0 else 1), current_t * (-1 if right < 0 else 1), a


def _generate(left, right, operation, work):
    a, a_den = left
    b, b_den = right
    rational = a_den != 1 or b_den != 1
    if rational:
        # QQ's scalar gcd is rational content, not the polynomial unit gcd.
        # Even negative inversion results carry a witness for verification.
        work.integers(a, a_den, b, b_den)
        divisor = _bounded_fraction(Fraction(gcd(a, b), lcm(a_den, b_den)))
        if a:
            work.integers(divisor.numerator, divisor.denominator, a, a_den)
            s = _bounded_fraction(divisor / Fraction(a, a_den))
            t = Fraction(0)
        else:
            work.integers(divisor.numerator, divisor.denominator, b, b_den)
            s = Fraction(0)
            t = _bounded_fraction(divisor / Fraction(b, b_den))
        result = (s, t, divisor)
        return result + (None,) if operation == "invert" else result
    s, t, divisor = _integer_bezout(a, b, work)
    result = (Fraction(s), Fraction(t), Fraction(divisor))
    if operation == "invert":
        if divisor != 1 or b == 0:
            result += (None,)
        else:
            work.integers(s, b)
            result += (Fraction(s % b),)
    return result


def _verify(left, right, values, operation, work):
    """Verify native atom values using integer identities, not generation."""
    a, a_den = left
    b, b_den = right
    (s, s_den), (t, t_den), (h, h_den) = values[:3]
    work.integers(a, a_den, b, b_den, s, s_den, t, t_den, h, h_den)
    if not a and not b:
        if any(numerator for numerator, _ in values[:3]):
            raise RuntimeError("zero scalar extended GCD failed verification")
        if operation == "invert":
            if values[3] is not None:
                raise RuntimeError("zero modulus and zero value cannot have a modular inverse")
            return "not_invertible"
        return None
    if h <= 0:
        raise RuntimeError("scalar extended GCD must have a positive canonical gcd")
    # Cross-products have at most five bounded coefficient factors.
    identity_left = (a * s * b_den * t_den + b * t * a_den * s_den) * h_den
    identity_right = h * a_den * s_den * b_den * t_den
    if identity_left != identity_right:
        raise RuntimeError("scalar Bezout identity failed verification")
    work.integers(a, a_den, b, b_den, h, h_den)
    left_quotient, left_remainder = divmod(a * h_den, a_den * h)
    right_quotient, right_remainder = divmod(b * h_den, b_den * h)
    if left_remainder or right_remainder:
        raise RuntimeError("scalar gcd does not divide its original coefficients")
    work.integers(left_quotient, right_quotient)
    if gcd(left_quotient, right_quotient) != 1:
        raise RuntimeError("scalar gcd is not the canonical primitive coefficient gcd")
    rational = a_den != 1 or b_den != 1
    if rational:
        if (a and t != 0) or (not a and s != 0):
            raise RuntimeError("rational Bezout coefficient normalization failed verification")
    else:
        if s_den != 1 or t_den != 1 or h_den != 1:
            raise RuntimeError("integer extended GCD must publish integer coefficients")
        if not a:
            if s != 0:
                raise RuntimeError("zero-left integer Bezout normalization failed verification")
        elif not b:
            if t != 0 or s != (-1 if a < 0 else 1):
                raise RuntimeError("zero-right integer Bezout normalization failed verification")
        else:
            # The positive-input Euclidean coefficient is the centered
            # inverse modulo |b|/h, with a positive tie at modulus two.
            period = abs(b) // h
            normalized = s * (-1 if a < 0 else 1)
            work.integers(period, normalized)
            if not -period < 2 * normalized <= period:
                raise RuntimeError("integer Bezout coefficient is not canonical")
    if operation == "invert":
        if h != 1 or h_den != 1:
            if values[3] is not None:
                raise RuntimeError("a nonunit scalar gcd cannot have an inverse candidate")
            return "not_invertible"
        if b == 0:
            if values[3] is not None:
                raise RuntimeError("zero modulus cannot have an inverse candidate")
            return "zero_modulus"
        if values[3] is None:
            raise RuntimeError("scalar modular inverse candidate is missing")
        value, denominator = values[3]
        work.integers(a, b, value, denominator, h, h_den)
        if rational or denominator != 1:
            raise RuntimeError("scalar modular inverse domain failed verification")
        if (a * value - 1) % b:
            raise RuntimeError("scalar modular inverse identity failed verification")
        if not (0 <= value < b if b > 0 else b < value <= 0):
            raise RuntimeError("scalar modular inverse residue is not canonical")
    return None


def _scalar_request(left, right, operation, original, originals, session):
    def guard():
        queries._current(session)
        arithmetic._interfaces()
        for retained_source in originals:
            retained_source.unchanged()
        original.unchanged()
        for output in work.outputs:
            output.unchanged()

    def guard_cost():
        return (1 + arithmetic._snapshot_cost(original.snapshot)
                + sum(arithmetic._snapshot_cost(value.snapshot) for value in originals)
                + sum(arithmetic._snapshot_cost(value.snapshot) for value in work.outputs))

    work = _Work(session, guard, guard_cost)
    work.charge()
    left_ratio = _read_atom(left, work)
    right_ratio = _read_atom(right, work)
    work.next_phase("generation")
    candidate = _generate(left_ratio, right_ratio, operation, work)
    expected = 4 if operation == "invert" else 3
    if type(candidate) is not tuple or len(candidate) != expected:
        raise RuntimeError("scalar extended GCD candidate has invalid arity")
    outputs = []
    for index, coefficient in enumerate(candidate):
        if operation == "invert" and index == 3 and coefficient is None:
            outputs.append(None)
            continue
        if type(coefficient) is not Fraction:
            raise TypeError("scalar extended GCD candidate must contain exact rational coefficients")
        numerator, denominator = coefficient.numerator, coefficient.denominator
        if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
            raise TypeError("scalar extended GCD candidate requires exact integer ratio storage")
        _bounded_integer(numerator)
        _bounded_integer(denominator)
        work.integers(numerator, denominator)
        # Fraction storage is mutable; lift only the captured admitted ints.
        value = Rational(numerator, denominator)
        arithmetic._literal_tree(value)
        work.outputs.append(_Output(value, ()))
        outputs.append(value)
        work.guard()
    work.next_phase("verification")
    actual = tuple(None if value is None else _read_atom(value, work) for value in outputs)
    outcome = _verify(left_ratio, right_ratio, actual, operation, work)
    work.next_phase("publication")
    if operation == "invert":
        result = outputs[3]
    elif operation == "half_gcdex":
        result = (outputs[0], outputs[2])
    else:
        result = tuple(outputs)
    # Final source/container/output retention also covers hidden witnesses
    # used to justify half_gcdex and modular inversion.
    work.charge()
    if outcome == "not_invertible":
        raise NotInvertible("zero divisor")
    if outcome == "zero_modulus":
        raise ZeroDivisionError("integer modulo by zero")
    return result


def scalar_entry(left, right, *, operation, _originals=()):
    """Return a checked no-generator scalar result, or preselect another API.

    Inputs and published coefficients are bounded to 4096 bits. Euclidean
    generation and independent verification may additionally refuse their
    cumulative phase allowance. No checked failure is converted to a retry.
    """
    if type(operation) is not str or operation not in _OPERATIONS:
        raise ValueError("unsupported scalar extended GCD operation")
    if not retained._exact(left, _SCALAR_TYPES) or not retained._exact(right, _SCALAR_TYPES):
        return NotImplemented
    if type(_originals) is not tuple or len(_originals) > 8:
        raise TypeError("scalar extended GCD requires a bounded retained source tuple")
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("scalar extended GCD requires an original SupervisedCallbackSession")
    queries._current(session)
    arithmetic._interfaces()
    arithmetic._literal_tree(left)
    arithmetic._literal_tree(right)
    original = retained._Retained([left, right], ())
    arithmetic._admit_numeric_atoms(original)
    for source in _originals:
        source.unchanged()
    original.unchanged()
    queries._current(session)
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _scalar_request(left, right, operation, original, _originals, request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise
