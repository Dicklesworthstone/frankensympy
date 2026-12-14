"""Checked sparse QQ/ZZ arithmetic in retained, typed polynomial rings.

Each original declared ring is admitted before coordinate unification.
Fraction-based sparse generation is cross-checked against an independent
integer-ratio convolution of the originals and the actual published value.
Powers use squaring in generation and successive products in verification.
These are bounded in-process checks, not portable proof-kernel certificates.
"""

import contextlib
from fractions import Fraction
from math import gcd

from ..core import (
    Add, Basic, Dummy, Half, Integer, Mul, NegativeOne, One, Pow, Rational, Symbol, Zero,
    _active_callback_session, _native, _native_expr, _surface_binding_key,
    _symbol_binding, supervised_callback_session,
)
from . import _coefficient_queries as queries
from . import _finitefield as retained
from .polyerrors import CoercionFailed, GeneratorsError, UnificationFailed


_MAX_DEGREE = 256
_MAX_TERMS = 4096
_MAX_BITS = 4096
_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_NATIVE_TYPE = _native.Expr
_VALUE = Basic.__dict__["_value"]
_NUMERATOR = _NATIVE_TYPE.exact_numerator
_DENOMINATOR = _NATIVE_TYPE.exact_denominator
_IS_INTEGER = _NATIVE_TYPE.__dict__["is_integer"]
_IS_RATIONAL = _NATIVE_TYPE.__dict__["is_rational"]
_PREFLIGHT = _native.prime_field_source_preflight_native


def _interfaces():
    queries._interfaces()
    if (_native.Expr is not _NATIVE_TYPE
            or _NATIVE_TYPE.exact_numerator is not _NUMERATOR
            or _NATIVE_TYPE.exact_denominator is not _DENOMINATOR
            or _NATIVE_TYPE.__dict__.get("is_integer") is not _IS_INTEGER
            or _NATIVE_TYPE.__dict__.get("is_rational") is not _IS_RATIONAL
            or _native.prime_field_source_preflight_native is not _PREFLIGHT):
        raise TypeError("polynomial arithmetic requires original native scalar interfaces")


def _literal_tree(value):
    """Read only original slots when preselecting generic coefficient work."""
    atoms = (*retained._INTEGER_TYPES, Rational, Half, Symbol, Dummy)
    pending, seen = [(value, 0)], set()
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > 65_536 or depth > 64:
            raise ValueError("polynomial arithmetic source exceeds its bounded tree")
        if id(node) in seen:
            continue
        seen.add(id(node))
        if type(node) is int:
            if node.bit_length() > _MAX_BITS:
                raise ValueError("polynomial arithmetic integer exceeds 4096 bits")
            continue
        arithmetic = retained._exact(node, (Add, Mul, Pow))
        if not retained._exact(node, atoms) and not arithmetic:
            return False
        slots = [(Basic, "_struct_args"), (Basic, "_surface_args")]
        if arithmetic:
            slots.append((type(node), "_args"))
        for owner, name in slots:
            try:
                children = owner.__dict__[name].__get__(node, owner)
            except AttributeError:
                continue
            if children is None:
                continue
            if not arithmetic:
                raise ValueError("polynomial arithmetic atoms cannot retain children")
            if type(children) is not tuple or len(children) > 65_536 - count - len(pending):
                raise ValueError("polynomial arithmetic requires bounded original children")
            pending.extend((child, depth + 1) for child in children)
    return True


def _admit_numeric_atoms(original):
    """Bind numeric Python owners, including singleton values, to their atoms."""
    fixed = ((Zero, 0, 1), (One, 1, 1), (NegativeOne, -1, 1), (Half, 1, 2))
    seen = set()
    for node, owner, name, _, native in original.snapshot.slots:
        if (owner is not Basic or name != "_value" or id(node) in seen
                or not retained._exact(node, (*retained._INTEGER_TYPES, Rational, Half))):
            continue
        seen.add(id(node))
        if type(native) is not _NATIVE_TYPE:
            raise ValueError("polynomial arithmetic numeric atom has invalid native storage")
        # Borrowed preflight bounds coefficient payloads before integer copies.
        _PREFLIGHT(native)
        original.unchanged()
        if not (_IS_INTEGER.__get__(native) or _IS_RATIONAL.__get__(native)):
            raise ValueError("polynomial arithmetic numeric owner has a nonrational native atom")
        numerator, denominator = _NUMERATOR(native), _DENOMINATOR(native)
        if retained._exact(node, retained._INTEGER_TYPES) and denominator != 1:
            raise ValueError("polynomial arithmetic integer owner has a noninteger native atom")
        for cls, expected_numerator, expected_denominator in fixed:
            if type(node) is cls and (numerator, denominator) != (expected_numerator, expected_denominator):
                raise ValueError("polynomial arithmetic singleton disagrees with its fixed value")
        original.unchanged()
    _interfaces()


def _snapshot_cost(snapshot):
    cost = (1 + len(snapshot.slots) + len(snapshot.fields)
            + sum(1 + len(previous) for _, previous in snapshot.dictionaries)
            + sum(1 + len(expressions) + len(generators)
                  for _, _, _, expressions, generators in snapshot.bases))
    nested = getattr(snapshot, "symbol_snapshot", None)
    return cost + (_snapshot_cost(nested) if nested is not None else 0)


class _Work:
    def __init__(self, session, guard, guard_cost):
        self.session = session
        self.guard = guard
        self.guard_cost = guard_cost
        self.phase = "admission"
        self.steps = {}
        self.outputs = []
        self.results = []

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = self.steps.get(self.phase, 0)
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial arithmetic exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.steps[self.phase] = used + amount
        self.guard()

    def integers(self, *values):
        limbs = sum(1 + abs(value).bit_length() // 64 for value in values)
        self.charge(1 + limbs * limbs)


def _prepare(polynomial, other, operation, ground, session):
    from .polytools import Poly, PurePoly

    if not retained._exact(polynomial, (Poly, PurePoly)):
        return None
    _interfaces()
    if type(other) is bool:
        raise TypeError("polynomial arithmetic requires exact nonboolean operands")
    operands = [polynomial]
    if operation in ("add", "sub", "mul") and retained._exact(other, (Poly, PurePoly)):
        operands.append(other)
    states = [queries._state(operand) for operand in operands]
    # Select explicit generic fields without treating checked failures as a
    # reason to change arithmetic domains.
    if any(legacy for _, _, legacy in states):
        return None
    for state, _, _ in states:
        if not _literal_tree(state.expression):
            if state.namespace["_domain_given"]:
                raise CoercionFailed("polynomial source is not in its declared QQ/ZZ domain")
            return None
    scalar = len(states) == 1 and operation in ("add", "sub", "mul")
    if scalar and not _literal_tree(other):
        return None
    if operation == "pow":
        if not retained._exact(other, retained._INTEGER_TYPES):
            raise TypeError("polynomial exponent must be a nonnegative exact integer")
        _literal_tree(other)
    originals = [state.expression for state, _, _ in states]
    if scalar or operation == "pow":
        originals.append(other)
    # Include unused right axes before request construction can reenter.
    originals.extend(variable for state, _, _ in states for variable in state.gens)
    original = retained._Retained(originals, states[0][0].gens,
                                  tuple(state for state, _, _ in states))
    _admit_numeric_atoms(original)
    queries._check_dummies(original)

    def unchanged():
        queries._current(session)
        _interfaces()
        original.unchanged()
        for state, _, _ in states:
            queries._state_unchanged(state)

    # Grammar selection is a bounded borrowed probe, before creation of a
    # standalone allowance. Once the checked request starts it cannot retry
    # through generic arithmetic with a fresh session.
    unchanged()
    for state, _, legacy_domain in states:
        generic = queries._legacy_selected(state, legacy_domain)
        unchanged()
        if generic:
            return None
    if scalar and type(other) is not int:
        raw = _VALUE.__get__(other, Basic)
        _PREFLIGHT(raw)
        unchanged()
        generic = queries._NATIVE_GENERIC(raw)
        unchanged()
        keys = queries._generator_keys(states[0][0])
        unchanged()
        parameter = any(_surface_binding_key(binding) not in keys
                        for binding in raw.free_symbol_bindings)
        unchanged()
        if generic or parameter:
            if ground:
                raise CoercionFailed("scalar is not in the polynomial coefficient domain")
            return None
    return states, scalar, original


def _read_rows(raw, width, work):
    if type(raw) is not list or len(raw) > _MAX_TERMS:
        raise ValueError("polynomial arithmetic exceeds 4096 coefficient terms")
    result = {}
    for powers, coefficient in raw:
        work.charge(width + 1)
        if (len(powers) != width or any(type(power) is not int or power < 0 for power in powers)
                or sum(powers) > _MAX_DEGREE or type(coefficient) is not _NATIVE_TYPE):
            raise ValueError("polynomial arithmetic coefficient map has invalid coordinates")
        numerator, denominator = _NUMERATOR(coefficient), _DENOMINATOR(coefficient)
        if (denominator <= 0 or numerator.bit_length() > _MAX_BITS
                or denominator.bit_length() > _MAX_BITS):
            raise ValueError("polynomial arithmetic coefficient exceeds 4096 bits")
        powers = tuple(powers)
        if powers in result:
            raise RuntimeError("polynomial arithmetic coefficient map has duplicate coordinates")
        if numerator:
            result[powers] = (numerator, denominator)
    return result


def _check_fraction(value):
    if value.numerator.bit_length() > _MAX_BITS or value.denominator.bit_length() > _MAX_BITS:
        raise ValueError("polynomial arithmetic coefficient exceeds 4096 bits")
    return value


def _remap(rows, source_axes, target_axes, positional, work):
    positions = tuple(range(len(source_axes))) if positional else tuple(
        target_axes.index(axis) for axis in source_axes)
    result = {}
    for powers, (numerator, denominator) in rows.items():
        work.charge(len(target_axes) + len(source_axes) + 1)
        coordinates = [0] * len(target_axes)
        for index, exponent in zip(positions, powers):
            coordinates[index] = exponent
        work.integers(numerator, denominator)
        result[tuple(coordinates)] = Fraction(numerator, denominator)
    return result


def _multiply(left, right, work):
    result = {}
    for a, x in left.items():
        for b, y in right.items():
            work.integers(x.numerator, x.denominator, y.numerator, y.denominator)
            powers = tuple(i + j for i, j in zip(a, b))
            if sum(powers) > _MAX_DEGREE:
                raise ValueError("polynomial arithmetic result exceeds total degree 256")
            coefficient = _check_fraction(x * y)
            previous = result.get(powers)
            if previous is not None:
                work.integers(previous.numerator, previous.denominator,
                              coefficient.numerator, coefficient.denominator)
                coefficient = _check_fraction(previous + coefficient)
            if coefficient:
                result[powers] = coefficient
            else:
                result.pop(powers, None)
            if len(result) > _MAX_TERMS:
                raise ValueError("polynomial arithmetic exceeds 4096 coefficient terms")
    return result


def _generate(left, right, operation, exponent, width, work):
    if operation == "mul":
        return _multiply(left, right, work)
    if operation == "pow":
        result, base = {(0,) * width: Fraction(1)}, left
        while exponent:
            work.charge()
            if exponent & 1:
                result = _multiply(result, base, work)
            exponent //= 2
            if exponent:
                base = _multiply(base, base, work)
        return result
    result = {}
    for powers in sorted(left.keys() | right.keys(), reverse=True):
        a, b = left.get(powers, Fraction(0)), right.get(powers, Fraction(0))
        work.integers(a.numerator, a.denominator, b.numerator, b.denominator)
        coefficient = _check_fraction(a + b if operation == "add" else a - b)
        if coefficient:
            result[powers] = coefficient
        if len(result) > _MAX_TERMS:
            raise ValueError("polynomial arithmetic exceeds 4096 coefficient terms")
    return result


def _expression(rows, generators, work):
    terms = []
    for powers in sorted(rows, reverse=True):
        coefficient = rows[powers]
        work.integers(coefficient.numerator, coefficient.denominator)
        factors = [Rational(coefficient.numerator, coefficient.denominator)]
        for variable, power in zip(generators, powers):
            work.charge()
            if power:
                factors.append(variable if power == 1 else Pow(variable, Integer(power)))
        terms.append(Mul(*factors))
    work.charge(len(terms) + 1)
    return Add(*terms) if terms else Integer(0)


def _reference_sources(original_rows, original_axes, generators, positional, work):
    """Reconstruct coordinates independently of the generator's remap."""
    reference = []
    for operand, (rows, axes) in enumerate(zip(original_rows, original_axes)):
        mapped = {}
        for powers, coefficient in rows.items():
            work.charge(len(generators) * len(axes) + 1)
            if positional and operand == 1:
                coordinates = tuple(powers)
            else:
                coordinates = tuple(next((powers[index] for index, source in enumerate(axes)
                                          if source == target), 0) for target in generators)
            mapped[coordinates] = coefficient
        reference.append(mapped)
    return reference


def _reference_accumulate(result, powers, numerator, denominator, work):
    before, divisor = result.get(powers, (0, 1))
    work.integers(before, divisor, numerator, denominator)
    numerator = before * denominator + numerator * divisor
    denominator *= divisor
    common = gcd(abs(numerator), denominator)
    numerator //= common
    denominator //= common
    if numerator.bit_length() > _MAX_BITS or denominator.bit_length() > _MAX_BITS:
        raise ValueError("polynomial arithmetic verifier exceeds 4096 coefficient bits")
    if numerator:
        result[powers] = numerator, denominator
    else:
        result.pop(powers, None)
    if len(result) > _MAX_TERMS:
        raise ValueError("polynomial arithmetic verifier exceeds 4096 terms")


def _reference_product(left, right, work):
    result = {}
    # Independent traversal and integer cross-products avoid the Fraction
    # arithmetic and multiplication helper used by the candidate generator.
    right_powers = sorted(right, reverse=True)
    work.charge(len(left) + len(right) + 1)
    for powers in sorted(left, reverse=True):
        a, b = left[powers]
        for other in right_powers:
            c, d = right[other]
            work.integers(a, b, c, d)
            target = tuple(powers[index] + other[index] for index in range(len(powers)))
            if sum(target) > _MAX_DEGREE:
                raise ValueError("polynomial arithmetic verifier exceeds total degree 256")
            _reference_accumulate(result, target, a * c, b * d, work)
    return result


def _verify(sources, candidate, operation, exponent, width, work):
    left, right = sources
    if operation == "mul":
        expected = _reference_product(left, right, work)
    elif operation == "pow":
        expected = {(0,) * width: (1, 1)}
        for _ in range(exponent):
            work.charge()
            expected = _reference_product(expected, left, work)
    else:
        expected = {}
        for powers, (numerator, denominator) in left.items():
            _reference_accumulate(expected, powers, numerator, denominator, work)
        for powers, (numerator, denominator) in right.items():
            _reference_accumulate(expected, powers, numerator if operation == "add" else -numerator,
                                  denominator, work)
    work.charge(len(expected) + len(candidate) + 1)
    if candidate.keys() != expected.keys():
        raise RuntimeError("polynomial arithmetic coefficient support failed verification")
    for powers, (numerator, denominator) in candidate.items():
        before, divisor = expected[powers]
        work.integers(numerator, denominator, before, divisor)
        if numerator * divisor != before * denominator:
            raise RuntimeError("polynomial arithmetic coefficient identity failed verification")


def _publish(state, expression, generators, domain, work):
    work.charge(len(generators) + 1)
    result = object.__new__(type(state.polynomial))
    object.__getattribute__(result, "__dict__").update({
        "_expr": expression, "_gens": generators, "_domain": domain,
        "_domain_given": True, "_extra_syms": frozenset(),
    })
    work.results.append(retained._PolyState(result, require_field=False))
    work.charge(len(state.items) + len(generators) + 1)
    return result


def _arithmetic(prepared, other, operation, reverse, ground, session):
    from .polytools import PurePoly, _RationalCancelSource, _elimination_generator_union

    states, scalar, original = prepared
    requests = []

    def guard():
        queries._current(session)
        _interfaces()
        original.unchanged()
        for state, _, _ in states:
            queries._state_unchanged(state)
        for request in requests:
            request.unchanged()
        for output in work.outputs:
            output.unchanged()
        for result in work.results:
            result.unchanged()

    def guard_cost():
        return (_snapshot_cost(original.snapshot) + sum(len(state.items) for state, _, _ in states)
                + sum(_snapshot_cost(request.snapshot) for request in requests)
                + sum(_snapshot_cost(output) for output in work.outputs)
                + sum(len(result.items) + 1 for result in work.results) + 1)

    work = _Work(session, guard, guard_cost)
    work.charge()
    left_state = states[0][0]
    original_rows, original_axes, domains = [], [], []
    for state, domain, _ in states:
        request = retained._Request([state.expression], state.gens, (state,))
        requests.append(request)
        queries._check_dummies(request)
        guard()
        declared = domain if state.namespace["_domain_given"] else "auto"
        raw = queries._project(request.raw[0], request.bindings, declared, "lex", session)
        guard()
        rows = _read_rows(raw, len(state.gens), work)
        original_rows.append(rows)
        original_axes.append(state.gens)
        domains.append(domain if state.namespace["_domain_given"] else (
            "QQ" if any(denominator != 1 for _, denominator in rows.values()) else "ZZ"))
    exponent = 0
    if operation == "pow":
        if type(other) is int:
            exponent = other
        else:
            raw = _VALUE.__get__(other, Basic)
            _PREFLIGHT(raw)
            if _DENOMINATOR(raw) != 1:
                raise TypeError("polynomial exponent must be a nonnegative exact integer")
            exponent = _NUMERATOR(raw)
        guard()
        if exponent < 0:
            raise TypeError("polynomial exponent must be a nonnegative exact integer")
        if exponent > _MAX_DEGREE:
            raise ValueError("checked polynomial powers support exponents at most 256")
    if scalar:
        request = retained._Request([other], left_state.gens)
        requests.append(request)
        guard()
        raw = queries._project(request.raw[0], request.bindings,
                               domains[0] if ground else "auto", "lex", session)
        guard()
        rows = _read_rows(raw, len(left_state.gens), work)
        if ground and any(any(powers) for powers in rows):
            raise CoercionFailed("scalar is not in the polynomial coefficient domain")
        original_rows.append(rows)
        original_axes.append(left_state.gens)
        domains.append("QQ" if any(denominator != 1 for _, denominator in rows.values()) else "ZZ")
    positional = type(left_state.polynomial) is PurePoly and len(states) == 2
    if positional and len(states[0][0].gens) != len(states[1][0].gens):
        raise UnificationFailed("PurePoly arithmetic requires equal generator counts")
    generators = left_state.gens
    if len(states) == 2 and not positional:
        generators = _elimination_generator_union(generators, states[1][0].gens)
    if len(generators) > 8:
        raise GeneratorsError("polynomial arithmetic supports at most eight generators")
    if len(original_rows) == 1:
        original_rows.append({})
        original_axes.append(generators)
    if operation == "neg":
        operation = "sub"
        original_rows.reverse()
        original_axes.reverse()
    elif reverse:
        original_rows.reverse()
        original_axes.reverse()
    domain = "QQ" if "QQ" in domains else "ZZ"
    work.phase = "generation"
    left = _remap(original_rows[0], original_axes[0], generators, False, work)
    right = _remap(original_rows[1], original_axes[1], generators, positional, work)
    proposed = _generate(left, right, operation, exponent, len(generators), work)
    expression = _expression(proposed, generators, work)
    # Freeze the visible output tree before the verifier and final charge.
    work.outputs.append(_RationalCancelSource(expression, generators))
    guard()
    work.phase = "verification"
    reference = _reference_sources(original_rows, original_axes, generators, positional, work)
    # The native reader retains and checks the original coordinate list around
    # ownership callbacks; its PyList boundary also applies to output replay.
    bindings = [_symbol_binding(variable) for variable in generators]
    guard()
    raw = queries._project(_native_expr(expression), bindings, domain, "lex", session)
    guard()
    _verify(reference, _read_rows(raw, len(generators), work), operation,
            exponent, len(generators), work)
    work.phase = "publication"
    return _publish(left_state, expression, generators, domain, work)


def arithmetic(polynomial, other=None, *, operation, reverse=False, ground=False):
    """Return a checked QQ/ZZ result, or preselect the existing generic route."""
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("polynomial arithmetic requires an original SupervisedCallbackSession")
    queries._current(session)
    prepared = _prepare(polynomial, other, operation, ground, session)
    if prepared is None:
        return NotImplemented
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _arithmetic(prepared, other, operation, reverse, ground, request)
        except BaseException:
            if (queries._SESSION_USED.__get__(request)
                    >= queries._SESSION_LIMIT.__get__(request)):
                queries._SESSION_CANCEL(request)
            raise
