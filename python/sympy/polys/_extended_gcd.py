"""Checked univariate extended Euclid and quotient-ring inverses over QQ.

Original ZZ/QQ declarations are admitted before field promotion. Sparse
Fraction arithmetic proposes a monic gcd, Bezout coefficients, and exact
quotient witnesses. A separate integer-ratio convolution checks the complete
Bezout and divisibility identities against the original native projections.
Every public expression is projected afresh, then its tuple and Poly members
are retained through the final request charge.

The bounded slice accepts degree at most 256 and coefficients of at most
4096 bits. Intermediate proof products may have degree 512. Multivariate
rings are refused; existing generic and finite-field routes are selected
before checked entry. These checks are in-process identities, not portable
proof-kernel certificates.
"""

import contextlib
from fractions import Fraction

from ..core import (
    _active_callback_session, _native_expr, _surface_binding_key,
    _symbol_binding, supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _finitefield as retained
from .polyerrors import CoercionFailed, DomainError, NotInvertible, UnificationFailed


_MAX_DEGREE = 256
_MAX_PRODUCT_DEGREE = 2 * _MAX_DEGREE
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_CERTIFICATE_NAMES = (
    "s", "t", "h", "left_quotient", "right_quotient", "inverse", "inverse_quotient",
)


class _Work(arithmetic._Work):
    """Reuse retained guards while counting native work in each phase."""

    def __init__(self, session, guard, guard_cost):
        super().__init__(session, guard, guard_cost)
        self.start = queries._SESSION_USED.__get__(session)

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("extended polynomial GCD exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.guard()
        if queries._SESSION_USED.__get__(self.session) - self.start > _PHASE_STEPS:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("extended polynomial GCD exceeds its bounded phase work")

    def next_phase(self, name):
        self.charge()
        self.phase = name
        self.start = queries._SESSION_USED.__get__(self.session)


def _prepare(polynomial, other, session, original_polys, original_guards):
    from .polytools import Poly, PurePoly

    if not retained._exact(polynomial, (Poly, PurePoly)):
        return None
    arithmetic._interfaces()
    for source in original_guards:
        source.unchanged()
    if retained.is_finite(polynomial):
        return None
    if retained.is_finite(other):
        raise UnificationFailed("cannot unify rational and prime-field polynomials")
    if type(other) is bool:
        raise TypeError("extended polynomial GCD requires nonboolean exact operands")
    operands = [polynomial]
    scalar = not retained._exact(other, (Poly, PurePoly))
    if not scalar:
        operands.append(other)
    preceding = [queries._state(operand) for operand in original_polys]
    states = [queries._state(operand) for operand in operands]
    all_states = preceding + states
    if any(legacy for _, _, legacy in all_states):
        return None
    for state, _, _ in all_states:
        if not arithmetic._literal_tree(state.expression):
            if state.namespace["_domain_given"]:
                raise CoercionFailed("polynomial source is not in its declared QQ/ZZ domain")
            return None
    if scalar and not arithmetic._literal_tree(other):
        raise UnificationFailed("extended polynomial GCD requires a ground scalar or Poly operand")
    originals = [state.expression for state, _, _ in all_states]
    if scalar:
        originals.append(other)
    originals.extend(variable for state, _, _ in all_states for variable in state.gens)
    original = retained._Retained(originals, states[0][0].gens,
                                  tuple(state for state, _, _ in all_states))
    arithmetic._admit_numeric_atoms(original)
    queries._check_dummies(original)

    def unchanged():
        queries._current(session)
        arithmetic._interfaces()
        original.unchanged()
        for source in original_guards:
            source.unchanged()
        for state, _, _ in all_states:
            queries._state_unchanged(state)

    unchanged()
    for state, _, legacy in all_states:
        generic = queries._legacy_selected(state, legacy)
        unchanged()
        if generic:
            return None
    return states, scalar, original, preceding, original_guards


def _subtract(left, right, work):
    result = {}
    work.charge(len(left) + len(right) + 1)
    for degree in sorted(left.keys() | right.keys(), reverse=True):
        a, b = left.get(degree, Fraction(0)), right.get(degree, Fraction(0))
        work.integers(a.numerator, a.denominator, b.numerator, b.denominator)
        value = arithmetic._check_fraction(a - b)
        if value:
            result[degree] = value
    return result


def _multiply(left, right, work):
    result = {}
    for degree, a in left.items():
        for other, b in right.items():
            work.integers(a.numerator, a.denominator, b.numerator, b.denominator)
            target = degree + other
            if target > _MAX_PRODUCT_DEGREE:
                raise ValueError("extended polynomial GCD intermediate exceeds degree 512")
            product = arithmetic._check_fraction(a * b)
            previous = result.get(target, Fraction(0))
            work.integers(previous.numerator, previous.denominator,
                          product.numerator, product.denominator)
            value = arithmetic._check_fraction(previous + product)
            if value:
                result[target] = value
            else:
                result.pop(target, None)
    return result


def _scale(polynomial, factor, work):
    result = {}
    for degree, value in polynomial.items():
        work.integers(value.numerator, value.denominator, factor.numerator, factor.denominator)
        product = arithmetic._check_fraction(value * factor)
        if product:
            result[degree] = product
    return result


def _divide(dividend, divisor, work):
    if not divisor:
        raise ZeroDivisionError("polynomial division")
    work.charge(len(dividend) + len(divisor) + 1)
    remainder, quotient = dict(dividend), {}
    divisor_degree = max(divisor)
    leading = divisor[divisor_degree]
    while remainder:
        work.charge(len(remainder) + 1)
        degree = max(remainder)
        if degree < divisor_degree:
            break
        value = remainder[degree]
        work.integers(value.numerator, value.denominator, leading.numerator, leading.denominator)
        factor = arithmetic._check_fraction(value / leading)
        shift = degree - divisor_degree
        quotient[shift] = factor
        for power, coefficient in divisor.items():
            previous = remainder.get(power + shift, Fraction(0))
            work.integers(coefficient.numerator, coefficient.denominator,
                          factor.numerator, factor.denominator)
            product = arithmetic._check_fraction(coefficient * factor)
            work.integers(previous.numerator, previous.denominator,
                          product.numerator, product.denominator)
            reduced = arithmetic._check_fraction(previous - product)
            if reduced:
                remainder[power + shift] = reduced
            else:
                remainder.pop(power + shift, None)
    return quotient, remainder


def _generate(left, right, operation, work):
    """Propose a certificate; no generator output is accepted on trust."""
    previous, current = dict(left), dict(right)
    old_s, new_s = {0: Fraction(1)}, {}
    old_t, new_t = {}, {0: Fraction(1)}
    rounds = 0
    while current:
        work.charge()
        rounds += 1
        if rounds > _MAX_DEGREE + 2:
            raise ValueError("extended polynomial GCD exceeds its bounded Euclidean descent")
        quotient, remainder = _divide(previous, current, work)
        next_s = _subtract(old_s, _multiply(quotient, new_s, work), work)
        next_t = _subtract(old_t, _multiply(quotient, new_t, work), work)
        previous, current = current, remainder
        old_s, new_s = new_s, next_s
        old_t, new_t = new_t, next_t
    leading = previous[max(previous)]
    work.integers(leading.numerator, leading.denominator)
    inverse_leading = arithmetic._check_fraction(1 / leading)
    h = _scale(previous, inverse_leading, work)
    s = _scale(old_s, inverse_leading, work)
    t = _scale(old_t, inverse_leading, work)
    left_quotient, left_remainder = _divide(left, h, work)
    right_quotient, right_remainder = _divide(right, h, work)
    if left_remainder or right_remainder:
        raise RuntimeError("extended polynomial GCD generated inexact quotient witnesses")
    inverse, inverse_quotient = None, None
    if operation == "invert" and h == {0: Fraction(1)} and right:
        quotient, inverse = _divide(s, right, work)
        # s = inverse + quotient*g, so the complete inverse witness is
        # inverse*f + (t + quotient*f)*g = 1.
        inverse_quotient = _subtract(t, _scale(_multiply(quotient, left, work), Fraction(-1), work), work)
    return dict(s=s, t=t, h=h, left_quotient=left_quotient,
                right_quotient=right_quotient, inverse=inverse, inverse_quotient=inverse_quotient)


def _freeze(candidate, work):
    """Copy bounded generated maps into integer-ratio verifier inputs."""
    if type(candidate) is not dict or set(candidate) != set(_CERTIFICATE_NAMES):
        raise RuntimeError("extended polynomial GCD certificate has invalid members")
    frozen = {}
    for name in _CERTIFICATE_NAMES:
        rows = candidate[name]
        if rows is None and name in ("inverse", "inverse_quotient"):
            frozen[name] = None
            continue
        if type(rows) is not dict or len(rows) > _MAX_DEGREE + 1:
            raise ValueError("extended polynomial GCD certificate exceeds 257 terms")
        copied = {}
        for degree, value in tuple(rows.items()):
            if type(degree) is not int or not 0 <= degree <= _MAX_DEGREE or type(value) is not Fraction:
                raise ValueError("extended polynomial GCD certificate has invalid coordinates")
            numerator, denominator = value.numerator, value.denominator
            if (type(numerator) is not int or type(denominator) is not int or not numerator
                    or denominator <= 0 or numerator.bit_length() > 4096 or denominator.bit_length() > 4096):
                raise ValueError("extended polynomial GCD certificate has invalid coefficient bits")
            copied[(degree,)] = numerator, denominator
            work.integers(numerator, denominator)
        frozen[name] = copied
    return frozen


def _reference_product(left, right, work):
    """Independent integer convolution, including cancelled high degrees."""
    result = {}
    work.charge(len(left) + len(right) + 1)
    for (degree,) in sorted(left, reverse=True):
        a, b = left[(degree,)]
        for (other,) in sorted(right, reverse=True):
            c, d = right[(other,)]
            work.integers(a, b, c, d)
            target = degree + other
            if target > _MAX_PRODUCT_DEGREE:
                raise ValueError("extended polynomial GCD verifier exceeds degree 512")
            arithmetic._reference_accumulate(result, (target,), a * c, b * d, work)
    return result


def _reference_sum(left, right, work):
    result = {}
    for rows in (left, right):
        for powers, (numerator, denominator) in rows.items():
            arithmetic._reference_accumulate(result, powers, numerator, denominator, work)
    return result


def _equal(actual, expected, label, work):
    work.charge(len(actual) + len(expected) + 1)
    if actual.keys() != expected.keys():
        raise RuntimeError("extended polynomial GCD %s support failed verification" % label)
    for powers, (numerator, denominator) in actual.items():
        before, divisor = expected[powers]
        work.integers(numerator, denominator, before, divisor)
        if numerator * divisor != before * denominator:
            raise RuntimeError("extended polynomial GCD %s coefficient failed verification" % label)


def _verify(sources, proof, work):
    left, right = sources
    s, t, h = (proof[name] for name in ("s", "t", "h"))
    work.charge(len(s) + len(t) + len(h) + 1)
    if not h or h[max(h)][0] != h[max(h)][1]:
        raise RuntimeError("extended polynomial GCD monic normalization failed verification")
    if right and s and max(s)[0] >= max(right)[0] - max(h)[0]:
        raise RuntimeError("extended polynomial GCD Bezout degree failed verification")
    bezout = _reference_sum(_reference_product(s, left, work),
                            _reference_product(t, right, work), work)
    _equal(bezout, h, "Bezout identity", work)
    # Bezout alone permits false common divisors such as f itself. Exact
    # quotient witnesses prove that this same monic h divides both originals.
    _equal(_reference_product(h, proof["left_quotient"], work), left, "left divisibility", work)
    _equal(_reference_product(h, proof["right_quotient"], work), right, "right divisibility", work)


def _verify_inverse(sources, proof, work):
    left, right = sources
    inverse, quotient = proof["inverse"], proof["inverse_quotient"]
    if inverse is None or quotient is None:
        raise RuntimeError("extended polynomial inverse has no complete witness")
    if inverse and max(inverse)[0] >= max(right)[0]:
        raise RuntimeError("extended polynomial inverse remainder degree failed verification")
    identity = _reference_sum(_reference_product(inverse, left, work),
                              _reference_product(quotient, right, work), work)
    _equal(identity, {(0,): (1, 1)}, "inverse identity", work)


def _publish(state, expressions, generators, operation, polys, work, publications):
    work.charge(len(expressions) + 1)
    members = []
    for expression in expressions:
        result = object.__new__(type(state.polynomial))
        object.__getattribute__(result, "__dict__").update({
            "_expr": expression, "_gens": generators, "_domain": "QQ",
            "_domain_given": True, "_extra_syms": frozenset(),
        })
        work.results.append(retained._PolyState(result, require_field=False))
        members.append(result)
    members = tuple(members)
    public = members if polys else tuple(expressions)
    publications.append(retained._Retained(expressions, generators, tuple(work.results), (members, public)))
    # The final reentrant charge retains every member, even when the public
    # result is the inverse alone or a half-GCD tuple with an omitted witness.
    work.charge(len(members) + 1)
    return public[0] if operation == "invert" else public


def _extended_gcd(prepared, other, operation, auto, polys, session):
    from .polytools import PurePoly, _RationalCancelSource

    states, scalar, original, preceding, original_guards = prepared
    all_states = preceding + states
    requests, publications = [], []

    def guard():
        queries._current(session)
        arithmetic._interfaces()
        original.unchanged()
        for source in original_guards:
            source.unchanged()
        for state, _, _ in all_states:
            queries._state_unchanged(state)
        for request in requests:
            request.unchanged()
        for output in work.outputs:
            output.unchanged()
        for result in work.results:
            result.unchanged()
        for publication in publications:
            publication.unchanged()

    def guard_cost():
        return (arithmetic._snapshot_cost(original.snapshot)
                + sum(len(state.items) for state, _, _ in all_states)
                + sum(arithmetic._snapshot_cost(source.snapshot) for source in original_guards)
                + sum(arithmetic._snapshot_cost(request.snapshot) for request in requests)
                + sum(arithmetic._snapshot_cost(output) for output in work.outputs)
                + sum(len(result.items) + 1 for result in work.results)
                + sum(arithmetic._snapshot_cost(value.snapshot) + len(value.states)
                      for value in publications) + 1)

    work = _Work(session, guard, guard_cost)
    work.charge()
    original_rows, domains = [], []
    left_state = states[0][0]
    for index, (state, domain, _) in enumerate(all_states):
        request = retained._Request([state.expression], state.gens, (state,))
        requests.append(request)
        queries._check_dummies(request)
        guard()
        declared = domain if state.namespace["_domain_given"] else "auto"
        raw = queries._project(request.raw[0], request.bindings, declared, "lex", session)
        guard()
        rows = arithmetic._read_rows(raw, len(state.gens), work)
        if index < len(preceding):
            continue
        original_rows.append(rows)
        domains.append(domain if state.namespace["_domain_given"] else (
            "QQ" if any(denominator != 1 for _, denominator in rows.values()) else "ZZ"))
    if scalar:
        request = retained._Request([other], left_state.gens)
        requests.append(request)
        guard()
        try:
            raw = queries._project(request.raw[0], request.bindings, domains[0], "lex", session)
        except CoercionFailed as error:
            raise UnificationFailed("scalar is not in the polynomial coefficient domain") from error
        guard()
        rows = arithmetic._read_rows(raw, len(left_state.gens), work)
        if any(any(powers) for powers in rows):
            raise UnificationFailed("extended polynomial GCD requires a ground scalar or Poly operand")
        original_rows.append(rows)
    generators = left_state.gens
    positional = type(left_state.polynomial) is PurePoly and not scalar
    if positional and len(generators) != len(states[1][0].gens):
        raise UnificationFailed("PurePoly extended GCD requires equal generator counts")
    if len(generators) != 1 or any(len(state.gens) != 1 for state, _, _ in states):
        raise ValueError("univariate polynomial expected")
    if not scalar and not positional:
        left_binding = _surface_binding_key(_symbol_binding(generators[0]))
        right_binding = _surface_binding_key(_symbol_binding(states[1][0].gens[0]))
        guard()
        if left_binding != right_binding:
            raise ValueError("univariate polynomial expected")
    if not auto and "QQ" not in domains:
        raise DomainError("ground domain must be a field")
    if not original_rows[0] and not original_rows[1] or operation == "gcdex" and not original_rows[1]:
        raise ZeroDivisionError("polynomial division")
    work.next_phase("generation")
    operands = []
    for rows in original_rows:
        operand = {}
        for (degree,), (numerator, denominator) in rows.items():
            work.integers(numerator, denominator)
            operand[degree] = Fraction(numerator, denominator)
        operands.append(operand)
    proof = _freeze(_generate(*operands, operation, work), work)
    if operation == "gcdex":
        names = ("s", "t", "h")
    elif operation == "half_gcdex":
        names = ("s", "h")
    else:
        names = ("inverse",) if proof["inverse"] is not None else ()
    expressions = []
    for name in names:
        rows = {}
        for powers, (numerator, denominator) in proof[name].items():
            work.integers(numerator, denominator)
            rows[powers] = Fraction(numerator, denominator)
        expression = arithmetic._expression(rows, generators, work)
        work.outputs.append(_RationalCancelSource(expression, generators))
        output = retained._Retained([expression], generators)
        requests.append(output)
        arithmetic._admit_numeric_atoms(output)
        expressions.append(expression)
        guard()
    work.next_phase("verification")
    for name, expression in zip(names, expressions):
        bindings = [_symbol_binding(variable) for variable in generators]
        guard()
        raw = queries._project(_native_expr(expression), bindings, "QQ", "lex", session)
        guard()
        proof[name] = arithmetic._read_rows(raw, 1, work)
    _verify(original_rows, proof, work)
    if operation == "invert":
        if set(proof["h"]) != {(0,)}:
            raise NotInvertible("zero divisor")
        if not original_rows[1]:
            raise ZeroDivisionError("polynomial division")
        _verify_inverse(original_rows, proof, work)
    work.next_phase("publication")
    return _publish(left_state, expressions, generators, operation, polys, work, publications)


def extended_gcd(polynomial, other, *, operation, auto=True, _states=(), _originals=(), _polys=True):
    """Return a checked result or preselect an existing generic/finite route.

    Methods accept another Poly or a ground scalar already in the left
    coefficient domain. ZZ inputs are promoted to QQ when auto=True; with
    auto=False the unified original domain must already be a field.
    """
    if type(operation) is not str or operation not in ("gcdex", "half_gcdex", "invert"):
        raise ValueError("unknown extended polynomial GCD operation")
    if type(auto) is not bool:
        raise TypeError("auto must be a bool")
    if type(_polys) is not bool:
        raise TypeError("polys must be a bool")
    if type(_states) is not tuple or len(_states) > 2 or type(_originals) is not tuple or len(_originals) > 8:
        raise TypeError("extended polynomial GCD requires bounded original source tuples")
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("extended polynomial GCD requires an original SupervisedCallbackSession")
    queries._current(session)
    prepared = _prepare(polynomial, other, session, _states, _originals)
    if prepared is None:
        return NotImplemented
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _extended_gcd(prepared, other, operation, auto, _polys, request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise
