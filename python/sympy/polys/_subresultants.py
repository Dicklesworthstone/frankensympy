"""Checked subresultant polynomial remainder sequences over QQ and ZZ.

Brown's fraction-free recurrence proposes the sequence and complete pseudo
quotients. A separate integer-ratio checker reconstructs the canonical
scales and checks every coefficient of every pseudo-division identity,
including the terminal zero remainder. It never calls the generator's
division or Fraction arithmetic. Actual public expressions are projected
afresh before those checks, and retained through list publication.

This first slice is univariate, with degree at most 256, 4096-bit rational
coefficients and at most 16384 certificate terms. Admission, generation,
verification and publication share a supervised request with separate phase
allowances. These are in-process exact checks, not portable kernel proofs.
"""

import contextlib
from fractions import Fraction
from math import gcd

from ..core import (
    _active_callback_session, _native_expr, _surface_binding_key,
    _symbol_binding, supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _finitefield as retained
from .polyerrors import CoercionFailed, UnificationFailed


_MAX_DEGREE = 256
_MAX_BITS = 4096
_MAX_SEQUENCE = _MAX_DEGREE + 2
_MAX_CERTIFICATE_TERMS = 16_384
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000


class _Work(arithmetic._Work):
    def __init__(self, session, guard, guard_cost):
        super().__init__(session, guard, guard_cost)
        self.start = queries._SESSION_USED.__get__(session)

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial subresultants exceed their bounded phase work")
        queries._charge(self.session, amount)
        self.guard()
        queries._current(self.session)
        arithmetic._interfaces()
        if queries._SESSION_USED.__get__(self.session) - self.start > _PHASE_STEPS:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial subresultants exceed their bounded phase work")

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
        raise TypeError("polynomial subresultants require nonboolean exact operands")
    scalar = not retained._exact(other, (Poly, PurePoly))
    operands = [polynomial] if scalar else [polynomial, other]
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
        raise UnificationFailed("polynomial subresultants require a ground scalar or Poly operand")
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


def _power(value, exponent, work):
    result = Fraction(1)
    while exponent:
        if exponent & 1:
            work.integers(result.numerator, result.denominator, value.numerator, value.denominator)
            result = arithmetic._check_fraction(result * value)
        exponent >>= 1
        if exponent:
            work.integers(value.numerator, value.denominator)
            value = arithmetic._check_fraction(value * value)
    return result


def _scale(rows, factor, work):
    result = {}
    for degree, coefficient in rows.items():
        work.integers(coefficient.numerator, coefficient.denominator,
                      factor.numerator, factor.denominator)
        value = arithmetic._check_fraction(coefficient * factor)
        if value:
            result[degree] = value
    return result


def _pseudo_divide(left, right, work):
    """Propose Q,R with LC(right)**(deg(left)-deg(right)+1)*left=Q*right+R."""
    work.charge(len(left) + len(right) + 1)
    remainder, quotient = dict(left), {}
    degree = max(right)
    leading = right[degree]
    remaining = max(left) - degree + 1
    while remainder and max(remainder) >= degree:
        work.charge(len(remainder) + 1)
        shift = max(remainder) - degree
        coefficient = remainder[max(remainder)]
        quotient = _scale(quotient, leading, work)
        before = quotient.get(shift, Fraction(0))
        work.integers(before.numerator, before.denominator,
                      coefficient.numerator, coefficient.denominator)
        quotient[shift] = arithmetic._check_fraction(before + coefficient)
        if not quotient[shift]:
            del quotient[shift]
        remainder = _scale(remainder, leading, work)
        for power, value in right.items():
            before = remainder.get(power + shift, Fraction(0))
            work.integers(coefficient.numerator, coefficient.denominator,
                          value.numerator, value.denominator)
            product = arithmetic._check_fraction(coefficient * value)
            work.integers(before.numerator, before.denominator,
                          product.numerator, product.denominator)
            reduced = arithmetic._check_fraction(before - product)
            if reduced:
                remainder[power + shift] = reduced
            else:
                remainder.pop(power + shift, None)
        remaining -= 1
    factor = _power(leading, remaining, work)
    return _scale(quotient, factor, work), _scale(remainder, factor, work)


def _generate(left, right, work):
    """Propose Brown's PRS and a quotient for every step, including the last."""
    if not left:
        return {"sequence": [dict(right)] if right else [], "quotients": []}
    if not right:
        return {"sequence": [dict(left)], "quotients": []}
    if max(left) < max(right):
        left, right = right, left
    sequence, quotients = [dict(left), dict(right)], []
    first, previous_leading, psi = True, None, None
    total_terms = len(left) + len(right)
    while right:
        work.charge()
        gap = max(left) - max(right)
        quotient, remainder = _pseudo_divide(left, right, work)
        if first:
            beta = Fraction(-1 if (gap + 1) % 2 else 1)
        else:
            power = _power(psi, gap, work)
            work.integers(previous_leading.numerator, previous_leading.denominator,
                          power.numerator, power.denominator)
            beta = arithmetic._check_fraction(-previous_leading * power)
        work.integers(beta.numerator, beta.denominator)
        following = _scale(remainder, arithmetic._check_fraction(1 / beta), work)
        total_terms += len(quotient) + len(following)
        if total_terms > _MAX_CERTIFICATE_TERMS:
            raise ValueError("polynomial subresultants exceed 16384 certificate terms")
        quotients.append(quotient)
        if not following:
            break
        if len(sequence) >= _MAX_SEQUENCE or max(following) >= max(right):
            raise RuntimeError("polynomial subresultant generator failed degree descent")
        sequence.append(following)
        leading = right[max(right)]
        if first:
            psi = -_power(leading, gap, work)
        else:
            numerator = _power(-leading, gap, work)
            denominator = _power(psi, gap - 1, work)
            work.integers(numerator.numerator, numerator.denominator,
                          denominator.numerator, denominator.denominator)
            psi = arithmetic._check_fraction(numerator / denominator)
        previous_leading = leading
        left, right, first = right, following, False
    return {"sequence": sequence, "quotients": quotients}


def _freeze(candidate, work):
    """Capture bounded built-in integers before any reentrant charge."""
    if (type(candidate) is not dict or len(candidate) != 2
            or any(type(key) is not str for key in candidate)
            or set(candidate) != {"sequence", "quotients"}):
        raise RuntimeError("polynomial subresultant certificate has invalid members")
    result, total = {}, 0
    for name in ("sequence", "quotients"):
        maps = candidate[name]
        if type(maps) is not list or len(maps) > _MAX_SEQUENCE:
            raise ValueError("polynomial subresultant certificate exceeds its bounded sequence")
        frozen = []
        for rows in tuple(maps):
            if type(rows) is not dict or len(rows) > _MAX_DEGREE + 1:
                raise ValueError("polynomial subresultant certificate exceeds 257 terms per polynomial")
            total += len(rows)
            if total > _MAX_CERTIFICATE_TERMS:
                raise ValueError("polynomial subresultants exceed 16384 certificate terms")
            copied = {}
            for degree, value in tuple(rows.items()):
                if type(degree) is not int or not 0 <= degree <= _MAX_DEGREE or type(value) is not Fraction:
                    raise ValueError("polynomial subresultant certificate has invalid coordinates")
                numerator, denominator = value.numerator, value.denominator
                if (type(numerator) is not int or type(denominator) is not int or not numerator
                        or denominator <= 0 or numerator.bit_length() > _MAX_BITS
                        or denominator.bit_length() > _MAX_BITS):
                    raise ValueError("polynomial subresultant certificate has invalid coefficient bits")
                work.integers(numerator, denominator)
                if gcd(abs(numerator), denominator) != 1:
                    raise ValueError("polynomial subresultant certificate has noncanonical coefficients")
                copied[(degree,)] = numerator, denominator
            frozen.append(copied)
        result[name] = frozen
    return result


def _ratio(numerator, denominator, work):
    work.integers(numerator, denominator)
    if not denominator:
        raise RuntimeError("polynomial subresultant scale failed verification")
    if denominator < 0:
        numerator, denominator = -numerator, -denominator
    common = gcd(abs(numerator), denominator)
    numerator, denominator = numerator // common, denominator // common
    if numerator.bit_length() > _MAX_BITS or denominator.bit_length() > _MAX_BITS:
        raise ValueError("polynomial subresultant verifier exceeds 4096 coefficient bits")
    return numerator, denominator


def _reference_power(value, exponent, work):
    # Successive integer products are independent of binary Fraction powers.
    numerator, denominator = 1, 1
    for _ in range(exponent):
        a, b = value
        work.integers(numerator, denominator, a, b)
        numerator, denominator = _ratio(numerator * a, denominator * b, work)
    return numerator, denominator


def _reference_scale(rows, scalar, work):
    result = {}
    a, b = scalar
    for powers, (numerator, denominator) in rows.items():
        work.integers(numerator, denominator, a, b)
        arithmetic._reference_accumulate(result, powers, numerator * a, denominator * b, work)
    return result


def _reference_product(left, right, work):
    result = {}
    work.charge(len(left) + len(right) + 1)
    for (degree,) in sorted(left, reverse=True):
        a, b = left[(degree,)]
        for (other,) in sorted(right, reverse=True):
            c, d = right[(other,)]
            work.integers(a, b, c, d)
            if degree + other > _MAX_DEGREE:
                raise ValueError("polynomial subresultant verifier exceeds degree 256")
            arithmetic._reference_accumulate(result, (degree + other,), a * c, b * d, work)
    return result


def _equal(actual, expected, label, work):
    work.charge(len(actual) + len(expected) + 1)
    if actual.keys() != expected.keys():
        raise RuntimeError("polynomial subresultant %s support failed verification" % label)
    for powers, (numerator, denominator) in actual.items():
        before, divisor = expected[powers]
        work.integers(numerator, denominator, before, divisor)
        if numerator * divisor != before * denominator:
            raise RuntimeError("polynomial subresultant %s coefficient failed verification" % label)


def _verify(sources, proof, work):
    left, right = sources
    sequence, quotients = proof["sequence"], proof["quotients"]
    if not left or not right:
        nonzero = left or right
        if len(sequence) != int(bool(nonzero)) or quotients:
            raise RuntimeError("polynomial subresultant zero-input shape failed verification")
        if nonzero:
            _equal(sequence[0], nonzero, "zero-input sequence", work)
        return
    if max(left) < max(right):
        left, right = right, left
    if len(sequence) < 2 or len(quotients) != len(sequence) - 1:
        raise RuntimeError("polynomial subresultant sequence completeness failed verification")
    _equal(sequence[0], left, "first input", work)
    _equal(sequence[1], right, "second input", work)
    previous_leading, psi = None, None
    for index, quotient in enumerate(quotients):
        left, right = sequence[index], sequence[index + 1]
        if not left or not right:
            raise RuntimeError("polynomial subresultant nonzero sequence failed verification")
        gap = max(left)[0] - max(right)[0]
        if gap < 0 or (index and gap == 0):
            raise RuntimeError("polynomial subresultant degree descent failed verification")
        following = sequence[index + 2] if index + 2 < len(sequence) else {}
        if following and max(following) >= max(right):
            raise RuntimeError("polynomial subresultant remainder degree failed verification")
        if quotient and max(quotient)[0] > gap:
            raise RuntimeError("polynomial subresultant quotient degree failed verification")
        leading = right[max(right)]
        multiplier = _reference_power(leading, gap + 1, work)
        if index == 0:
            beta = (-1 if (gap + 1) % 2 else 1, 1)
        else:
            a, b = previous_leading
            c, d = _reference_power(psi, gap, work)
            work.integers(a, b, c, d)
            beta = _ratio(-a * c, b * d, work)
        expected = _reference_scale(left, multiplier, work)
        identity = _reference_product(quotient, right, work)
        for powers, (numerator, denominator) in _reference_scale(following, beta, work).items():
            arithmetic._reference_accumulate(identity, powers, numerator, denominator, work)
        _equal(identity, expected, "pseudo-division identity", work)
        if not following:
            continue
        if index == 0:
            a, b = _reference_power(leading, gap, work)
            psi = -a, b
        else:
            a, b = leading
            c, d = _reference_power((-a, b), gap, work)
            e, f = _reference_power(psi, gap - 1, work)
            work.integers(c, d, e, f)
            psi = _ratio(c * f, d * e, work)
        previous_leading = leading


class _Publication:
    """Retain the complete list; a degree-256 PRS may exceed 65 members."""

    def __init__(self, value):
        if type(value) is not list or len(value) > _MAX_SEQUENCE:
            raise ValueError("polynomial subresultant publication exceeds its bounded sequence")
        self.value, self.members = value, tuple(value)

    def unchanged(self):
        if (len(self.value) != len(self.members)
                or any(value is not original for value, original in zip(self.value, self.members))):
            raise RuntimeError("polynomial subresultant result list mutated during exact evaluation")


def _publish(state, expressions, generators, domain, polys, work, publications):
    work.charge(len(expressions) + 1)
    members = []
    for expression in expressions:
        result = object.__new__(type(state.polynomial))
        object.__getattribute__(result, "__dict__").update({
            "_expr": expression, "_gens": generators, "_domain": domain,
            "_domain_given": True, "_extra_syms": frozenset(),
        })
        work.results.append(retained._PolyState(result, require_field=False))
        members.append(result)
    public = members if polys else list(expressions)
    publications.append(_Publication(public))
    work.charge(len(members) + 1)
    return public


def _subresultants(prepared, other, polys, session):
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
                + sum(len(value.members) + 1 for value in publications) + 1)

    work = _Work(session, guard, guard_cost)
    work.charge()
    left_state = states[0][0]
    original_rows, domains = [], []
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
            raise UnificationFailed("polynomial subresultants require a ground scalar or Poly operand")
        original_rows.append(rows)
    generators = left_state.gens
    positional = type(left_state.polynomial) is PurePoly and not scalar
    if positional and len(generators) != len(states[1][0].gens):
        raise UnificationFailed("PurePoly subresultants require equal generator counts")
    if len(generators) != 1 or any(len(state.gens) != 1 for state, _, _ in states):
        raise ValueError("univariate polynomial expected")
    if not scalar and not positional:
        left_binding = _surface_binding_key(_symbol_binding(generators[0]))
        right_binding = _surface_binding_key(_symbol_binding(states[1][0].gens[0]))
        guard()
        if left_binding != right_binding:
            raise ValueError("univariate polynomial expected")
    domain = "QQ" if "QQ" in domains else "ZZ"
    work.next_phase("generation")
    operands = []
    for rows in original_rows:
        operand = {}
        for (degree,), (numerator, denominator) in rows.items():
            work.integers(numerator, denominator)
            operand[degree] = Fraction(numerator, denominator)
        operands.append(operand)
    proof = _freeze(_generate(*operands, work), work)
    expressions = []
    for rows in proof["sequence"]:
        coefficients = {}
        for powers, (numerator, denominator) in rows.items():
            work.integers(numerator, denominator)
            coefficients[powers] = Fraction(numerator, denominator)
        expression = arithmetic._expression(coefficients, generators, work)
        work.outputs.append(_RationalCancelSource(expression, generators))
        output = retained._Retained([expression], generators)
        requests.append(output)
        arithmetic._admit_numeric_atoms(output)
        expressions.append(expression)
        guard()
    work.next_phase("verification")
    actual = []
    for expression in expressions:
        bindings = [_symbol_binding(variable) for variable in generators]
        guard()
        raw = queries._project(_native_expr(expression), bindings, domain, "lex", session)
        guard()
        actual.append(arithmetic._read_rows(raw, 1, work))
    proof["sequence"] = actual
    _verify(original_rows, proof, work)
    work.next_phase("publication")
    return _publish(left_state, expressions, generators, domain, polys, work, publications)


def polynomial_subresultants(polynomial, other, *, _states=(), _originals=(), _polys=True):
    """Return a checked list, or preselect an unsupported coefficient family.

    QQ is preserved and ZZ stays integral. Methods accept another Poly or a
    ground scalar already in the left coefficient domain. Named Poly axes
    must match; PurePoly uses ordinal axes and the left operand's names.
    """
    if type(_polys) is not bool:
        raise TypeError("polys must be a bool")
    if type(_states) is not tuple or len(_states) > 2 or type(_originals) is not tuple or len(_originals) > 8:
        raise TypeError("polynomial subresultants require bounded original source tuples")
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("polynomial subresultants require an original SupervisedCallbackSession")
    queries._current(session)
    prepared = _prepare(polynomial, other, session, _states, _originals)
    if prepared is None:
        return NotImplemented
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _subresultants(prepared, other, _polys, request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise
