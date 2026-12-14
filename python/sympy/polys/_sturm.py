"""Checked exact Sturm sequences for bounded univariate QQ/ZZ polynomials.

The generator removes multiplicities and makes the first polynomial monic.
An independent integer-ratio checker proves the derivative, the complete GCD
certificate, square-free normalization, every signed remainder relation, and
the terminal zero remainder. Every actual public expression is projected by
the native polynomial reader before the retained output list is published.

The admitted slice has degree at most 64 and coefficients of at most 4096
bits. Intermediate proofs and all native projections share one cumulative
request, with separate phase caps. These are checked in-process identities,
not portable proof-kernel certificates.
"""

import contextlib
from fractions import Fraction

from ..core import (
    _active_callback_session, _native_expr, _symbol_binding,
    supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _extended_gcd as euclid
from . import _finitefield as retained
from .polyerrors import CoercionFailed, DomainError


_MAX_DEGREE = 64
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_CERTIFICATE_NAMES = ("derivative", "gcd", "sequence", "quotients")


class _Work(arithmetic._Work):
    """Account for native work as well as Python proof work in every phase."""

    def __init__(self, session, guard, guard_cost):
        super().__init__(session, guard, guard_cost)
        self.start = queries._SESSION_USED.__get__(session)

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial Sturm sequence exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.guard()
        queries._current(self.session)
        arithmetic._interfaces()
        if queries._SESSION_USED.__get__(self.session) - self.start > _PHASE_STEPS:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial Sturm sequence exceeds its bounded phase work")

    def next_phase(self, name):
        self.charge()
        self.phase = name
        self.start = queries._SESSION_USED.__get__(self.session)


def _prepare(polynomial, session, original_polys, original_guards):
    from .polytools import Poly, PurePoly

    if not retained._exact(polynomial, (Poly, PurePoly)):
        return None
    arithmetic._interfaces()
    for source in original_guards:
        source.unchanged()
    if retained.is_finite(polynomial):
        return None
    preceding = [queries._state(operand) for operand in original_polys]
    state = queries._state(polynomial)
    all_states = preceding + [state]
    if any(legacy for _, _, legacy in all_states):
        return None
    for source, _, _ in all_states:
        if not arithmetic._literal_tree(source.expression):
            if source.namespace["_domain_given"]:
                raise CoercionFailed("polynomial source is not in its declared QQ/ZZ domain")
            return None
    expressions = [source.expression for source, _, _ in all_states]
    expressions.extend(variable for source, _, _ in all_states for variable in source.gens)
    original = retained._Retained(
        expressions, state[0].gens, tuple(source for source, _, _ in all_states))
    arithmetic._admit_numeric_atoms(original)
    queries._check_dummies(original)

    def unchanged():
        queries._current(session)
        arithmetic._interfaces()
        original.unchanged()
        for source in original_guards:
            source.unchanged()
        for source, _, _ in all_states:
            queries._state_unchanged(source)
        queries._current(session)
        arithmetic._interfaces()

    unchanged()
    for source, _, legacy in all_states:
        generic = queries._legacy_selected(source, legacy)
        unchanged()
        if generic:
            return None
    return state, preceding, original, original_guards


def _derivative(polynomial, work):
    result = {}
    for degree, coefficient in polynomial.items():
        work.integers(degree, coefficient.numerator, coefficient.denominator)
        if degree:
            result[degree - 1] = arithmetic._check_fraction(degree * coefficient)
    return result


def _generate(source, work):
    """Propose complete normalization and signed-remainder witnesses."""
    derivative = _derivative(source, work)
    if not source:
        return dict(derivative=derivative, gcd=None, sequence=[{}], quotients=[])
    proof = euclid._generate(source, derivative, "half_gcdex", work)
    leading = source[max(source)]
    work.integers(leading.numerator, leading.denominator)
    square_free = euclid._scale(
        proof["left_quotient"], arithmetic._check_fraction(1 / leading), work)
    sequence = [square_free]
    second = _derivative(square_free, work)
    quotients = []
    if second:
        sequence.append(second)
        while True:
            work.charge()
            quotient, remainder = euclid._divide(sequence[-2], sequence[-1], work)
            quotients.append(quotient)
            if not remainder:
                break
            if len(sequence) >= _MAX_DEGREE + 1:
                raise ValueError("polynomial Sturm sequence exceeds 65 members")
            sequence.append(euclid._scale(remainder, Fraction(-1), work))
    return dict(derivative=derivative, gcd=proof, sequence=sequence, quotients=quotients)


def _freeze_rows(rows, work):
    if type(rows) is not dict or len(rows) > _MAX_DEGREE + 1:
        raise ValueError("polynomial Sturm certificate exceeds 65 terms")
    result = {}
    for degree, value in tuple(rows.items()):
        if (type(degree) is not int or not 0 <= degree <= _MAX_DEGREE
                or type(value) is not Fraction):
            raise ValueError("polynomial Sturm certificate has invalid coordinates")
        numerator, denominator = value.numerator, value.denominator
        if (type(numerator) is not int or type(denominator) is not int or not numerator
                or denominator <= 0 or numerator.bit_length() > 4096
                or denominator.bit_length() > 4096):
            raise ValueError("polynomial Sturm certificate has invalid coefficient bits")
        work.integers(numerator, denominator)
        result[(degree,)] = numerator, denominator
    return result


def _freeze(candidate, work):
    if type(candidate) is not dict or set(candidate) != set(_CERTIFICATE_NAMES):
        raise RuntimeError("polynomial Sturm certificate has invalid members")
    sequence, quotients = candidate["sequence"], candidate["quotients"]
    if type(sequence) is not list or not 1 <= len(sequence) <= _MAX_DEGREE + 1:
        raise ValueError("polynomial Sturm certificate requires 1 to 65 sequence members")
    if type(quotients) is not list or len(quotients) > _MAX_DEGREE:
        raise ValueError("polynomial Sturm certificate exceeds 64 division witnesses")
    proof = candidate["gcd"]
    if proof is not None:
        proof = euclid._freeze(proof, work)
        for rows in proof.values():
            if rows is not None and (len(rows) > _MAX_DEGREE + 1
                                     or any(powers[0] > _MAX_DEGREE for powers in rows)):
                raise ValueError("polynomial Sturm GCD certificate exceeds degree 64")
    return dict(derivative=_freeze_rows(candidate["derivative"], work), gcd=proof,
                sequence=[_freeze_rows(rows, work) for rows in sequence],
                quotients=[_freeze_rows(rows, work) for rows in quotients])


def _verify_derivative(source, derivative, work):
    """Check all coefficients with integer arithmetic, not the generator."""
    expected = {}
    for (degree,), (numerator, denominator) in source.items():
        work.integers(degree, numerator, denominator)
        if degree:
            arithmetic._reference_accumulate(
                expected, (degree - 1,), degree * numerator, denominator, work)
    euclid._equal(derivative, expected, "Sturm derivative", work)


def _verify(source, certificate, sequence, work):
    """Verify complete identities without performing polynomial division."""
    derivative, proof = certificate["derivative"], certificate["gcd"]
    quotients = certificate["quotients"]
    _verify_derivative(source, derivative, work)
    if not source:
        if proof is not None or quotients or len(sequence) != 1 or sequence[0]:
            raise RuntimeError("polynomial Sturm zero normalization failed verification")
        return
    if proof is None:
        raise RuntimeError("polynomial Sturm square-free GCD failed verification")
    euclid._verify((source, derivative), proof, work)
    first = sequence[0]
    if not first or first[max(first)][0] != first[max(first)][1]:
        raise RuntimeError("polynomial Sturm monic normalization failed verification")
    leading = {(0,): source[max(source)]}
    euclid._equal(euclid._reference_product(leading, first, work),
                  proof["left_quotient"], "Sturm square-free normalization", work)
    if max(first)[0] == 0:
        if len(sequence) != 1 or quotients:
            raise RuntimeError("polynomial Sturm constant termination failed verification")
        return
    if len(sequence) < 2 or len(quotients) != len(sequence) - 1:
        raise RuntimeError("polynomial Sturm division witnesses failed verification")
    _verify_derivative(first, sequence[1], work)
    for index in range(1, len(sequence)):
        previous, current = sequence[index - 1], sequence[index]
        work.charge(len(previous) + len(current) + 1)
        if not current or max(current)[0] >= max(previous)[0]:
            raise RuntimeError("polynomial Sturm degree descent failed verification")
        product = euclid._reference_product(quotients[index - 1], current, work)
        if index + 1 < len(sequence):
            negative = {powers: (-numerator, denominator)
                        for powers, (numerator, denominator) in sequence[index + 1].items()}
            product = euclid._reference_sum(product, negative, work)
        euclid._equal(product, previous, "Sturm signed remainder", work)
    if max(sequence[-1])[0] != 0:
        raise RuntimeError("polynomial Sturm terminal zero remainder failed verification")


def _publish(state, expressions, polys, work, publications):
    work.charge(len(expressions) + 1)
    members = []
    for expression in expressions:
        result = object.__new__(type(state.polynomial))
        object.__getattribute__(result, "__dict__").update({
            "_expr": expression, "_gens": state.gens, "_domain": "QQ",
            "_domain_given": True, "_extra_syms": frozenset(),
        })
        work.results.append(retained._PolyState(result, require_field=False))
        members.append(result)
    public = members if polys else list(expressions)
    publications.append(retained._Retained(
        expressions, state.gens, tuple(work.results), (members, public)))
    # Retain the actual mutable list, its ordering, and every result member
    # through the last reentrant charge, including expression output mode.
    work.charge(len(public) + 1)
    return public


def _sturm(prepared, auto, polys, session):
    from .polytools import _RationalCancelSource

    state_info, preceding, original, original_guards = prepared
    state = state_info[0]
    all_states = preceding + [state_info]
    requests, publications = [], []

    def guard():
        queries._current(session)
        arithmetic._interfaces()
        original.unchanged()
        for source in original_guards:
            source.unchanged()
        for source, _, _ in all_states:
            queries._state_unchanged(source)
        for request in requests:
            request.unchanged()
        for output in work.outputs:
            output.unchanged()
        for result in work.results:
            result.unchanged()
        for publication in publications:
            publication.unchanged()
        queries._current(session)
        arithmetic._interfaces()

    def guard_cost():
        return (arithmetic._snapshot_cost(original.snapshot)
                + sum(len(source.items) for source, _, _ in all_states)
                + sum(arithmetic._snapshot_cost(source.snapshot) for source in original_guards)
                + sum(arithmetic._snapshot_cost(request.snapshot) for request in requests)
                + sum(arithmetic._snapshot_cost(output) for output in work.outputs)
                + sum(len(result.items) + 1 for result in work.results)
                + sum(arithmetic._snapshot_cost(value.snapshot) + len(value.states)
                      for value in publications) + 1)

    work = _Work(session, guard, guard_cost)
    work.charge()
    source_rows, source_domain = None, None
    for source, domain, _ in all_states:
        request = retained._Request([source.expression], source.gens, (source,))
        requests.append(request)
        queries._check_dummies(request)
        guard()
        declared = domain if source.namespace["_domain_given"] else "auto"
        raw = queries._project(request.raw[0], request.bindings, declared, "lex", session)
        guard()
        rows = arithmetic._read_rows(raw, len(source.gens), work)
        if source is state:
            source_rows = rows
            source_domain = domain if source.namespace["_domain_given"] else (
                "QQ" if any(denominator != 1 for _, denominator in rows.values()) else "ZZ")
    if len(state.gens) != 1:
        raise ValueError("univariate polynomial expected")
    if not auto and source_domain != "QQ":
        raise DomainError("Cannot compute Sturm sequence over %s" % source_domain)
    if any(powers[0] > _MAX_DEGREE for powers in source_rows):
        raise ValueError("polynomial Sturm source exceeds degree 64")
    work.next_phase("generation")
    operand = {}
    for (degree,), (numerator, denominator) in source_rows.items():
        work.integers(numerator, denominator)
        operand[degree] = Fraction(numerator, denominator)
    certificate = _freeze(_generate(operand, work), work)
    expressions = []
    for rows in certificate["sequence"]:
        coefficients = {}
        for powers, (numerator, denominator) in rows.items():
            work.integers(numerator, denominator)
            coefficients[powers] = Fraction(numerator, denominator)
        expression = arithmetic._expression(coefficients, state.gens, work)
        work.outputs.append(_RationalCancelSource(expression, state.gens))
        output = retained._Retained([expression], state.gens)
        requests.append(output)
        arithmetic._admit_numeric_atoms(output)
        expressions.append(expression)
        guard()
    work.next_phase("verification")
    actual_sequence = []
    for expression in expressions:
        bindings = [_symbol_binding(variable) for variable in state.gens]
        guard()
        raw = queries._project(_native_expr(expression), bindings, "QQ", "lex", session)
        guard()
        actual_sequence.append(arithmetic._read_rows(raw, 1, work))
    _verify(source_rows, certificate, actual_sequence, work)
    work.next_phase("publication")
    return _publish(state, expressions, polys, work, publications)


def polynomial_sturm(polynomial, *, auto=True, _states=(), _originals=(), _polys=True):
    """Return a checked list, or preselect a generic/finite coefficient route.

    Original declared rings are admitted before promotion. auto=False requires
    the admitted original domain to be QQ. The exact univariate degree limit
    of 64 keeps the full returned list inside the retained-container bound.
    """
    if type(auto) is not bool:
        raise TypeError("auto must be a bool")
    if type(_polys) is not bool:
        raise TypeError("polys must be a bool")
    if type(_states) is not tuple or len(_states) > 2 or type(_originals) is not tuple or len(_originals) > 8:
        raise TypeError("polynomial Sturm sequences require bounded original source tuples")
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("polynomial Sturm sequence requires an original SupervisedCallbackSession")
    queries._current(session)
    prepared = _prepare(polynomial, session, _states, _originals)
    if prepared is None:
        return NotImplemented
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _sturm(prepared, auto, _polys, request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise
