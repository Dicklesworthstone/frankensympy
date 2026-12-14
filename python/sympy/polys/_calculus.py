"""Bounded polynomial calculus over retained typed QQ/ZZ coefficient maps.

Poly specifications name independent axes, unlike scalar diff/integrate
arguments. Exact sources are projected and checked by the native coefficient
reader. A separate coefficient relation checks the constructed derivative or
zero-constant primitive before publication. Existing generic coefficient
sources keep their preselected scalar route and acquire no new certificate.
"""

import contextlib
from math import factorial as _factorial, gcd as _gcd

from ..core import (
    Add, Basic, Dummy, Integer, Mul, Pow, Rational, Symbol,
    _active_callback_session, _native, _native_expr, _symbol_binding,
    _surface_binding_key, supervised_callback_session,
)
from . import _coefficient_queries as queries
from . import _finitefield as retained
from .polyerrors import CoercionFailed, ExactQuotientFailed, PolynomialError


_MAX_DEGREE = 256
_MAX_COEFFICIENT_BITS = 4096
_MAX_STEPS = 64_000_000
_NATIVE_TYPE = _native.Expr
_VALUE = Basic.__dict__["_value"]
_NUMERATOR = _NATIVE_TYPE.exact_numerator
_DENOMINATOR = _NATIVE_TYPE.exact_denominator
_SYMBOL_BINDING = _NATIVE_TYPE.__dict__["symbol_binding"]
_IS_SYMBOL = _NATIVE_TYPE.__dict__["is_symbol"]
_PREFLIGHT = _native.prime_field_source_preflight_native


def _interfaces():
    queries._interfaces()
    if (_native.Expr is not _NATIVE_TYPE
            or _NATIVE_TYPE.exact_numerator is not _NUMERATOR
            or _NATIVE_TYPE.exact_denominator is not _DENOMINATOR
            or _NATIVE_TYPE.__dict__.get("symbol_binding") is not _SYMBOL_BINDING
            or _NATIVE_TYPE.__dict__.get("is_symbol") is not _IS_SYMBOL
            or _native.prime_field_source_preflight_native is not _PREFLIGHT):
        raise TypeError("polynomial calculus requires original native scalar interfaces")


class _Work:
    def __init__(self, session, guard, guard_cost):
        self.session = session
        self.guard = guard
        self.guard_cost = guard_cost
        self.steps = 0
        self.outputs = []
        self.results = []

    def charge(self, steps=1):
        steps += self.guard_cost()
        if steps > _MAX_STEPS - self.steps:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial calculus exceeds its bounded arithmetic work")
        queries._charge(self.session, steps)
        self.steps += steps
        self.guard()

    def integers(self, *values):
        # All values are bounded built-in integers. Charge before multiplication,
        # division or gcd; every elementary coefficient step is a safe point.
        limbs = sum(1 + abs(value).bit_length() // 64 for value in values)
        self.charge(1 + limbs * limbs)


def _specifications(specs):
    if len(specs) > 64:
        raise ValueError("polynomial calculus accepts at most 64 specifications")
    pairs, controls, containers = [], [], [specs]
    for spec in specs:
        if type(spec) is tuple:
            if len(spec) != 2:
                raise PolynomialError("a polynomial specification must be (generator, order)")
            variable, count = spec
            containers.append(spec)
        else:
            variable, count = spec, 1
        if not retained._exact(variable, (int, Symbol, Dummy, str)):
            raise PolynomialError("generator is not in this polynomial")
        if type(variable) is str:
            if len(variable) > 65_536:
                raise PolynomialError("polynomial generator name exceeds its bound")
        else:
            controls.append(variable)
        if not retained._exact(count, retained._INTEGER_TYPES):
            raise CoercionFailed("polynomial calculus order must be an exact integer")
        controls.append(count)
        pairs.append((variable, count))
    return pairs, controls, containers


def _admit_controls(original, controls):
    from ._arithmetic import _admit_numeric_atoms
    from .polytools import _IDEAL_ABSENT

    # Capturing a singleton's current pointer does not establish its fixed
    # mathematical value. Validate numeric owners before a request can reenter.
    _admit_numeric_atoms(original)
    atoms = {id(value) for value in controls if type(value) is not int}
    # _Retained has already captured every scalar and container. An Integer
    # or Symbol control must be an actual leaf, not a retained surface tree
    # whose immutable native value happens to have a convenient scalar value.
    for node, owner, name, _, value in original.snapshot.slots:
        if owner is not Basic or id(node) not in atoms:
            continue
        if name in ("_struct_args", "_surface_args"):
            if value is not _IDEAL_ABSENT and value is not None:
                raise ValueError("polynomial calculus control atoms cannot retain children")
        elif name == "_value":
            if type(value) is not _NATIVE_TYPE:
                raise ValueError("polynomial calculus control has invalid native storage")
            # Bound original names/coefficients before any binding or integer
            # extraction can copy their contents into the Python request.
            _PREFLIGHT(value)
    original.unchanged()


def _integer(value):
    if type(value) is int:
        if value.bit_length() > _MAX_COEFFICIENT_BITS:
            raise ValueError("polynomial calculus order exceeds 4096 bits")
        return value
    native = _VALUE.__get__(value, Basic)
    _PREFLIGHT(native)
    if _DENOMINATOR(native) != 1:
        raise CoercionFailed("polynomial calculus order must be an exact integer")
    return _NUMERATOR(native)


def _orders(state, pairs, integration, work, *, bounded=True):
    orders = [0] * len(state.gens)
    for variable, count in pairs or ((0, 1),):
        work.charge()
        if type(variable) is int:
            if not -len(state.gens) <= variable < len(state.gens):
                raise PolynomialError("generator is not in this polynomial")
            index = variable % len(state.gens)
        else:
            variable = Symbol(variable) if type(variable) is str else variable
            native = _VALUE.__get__(variable, Basic)
            if type(native) is not _NATIVE_TYPE or not _IS_SYMBOL.__get__(native):
                raise ValueError("polynomial calculus selector has invalid native storage")
            _PREFLIGHT(native)
            work.guard()
            key = _surface_binding_key(_symbol_binding(variable))
            if _surface_binding_key(_SYMBOL_BINDING.__get__(native)) != key:
                raise ValueError("polynomial calculus selector has stale typed identity")
            index = next((i for i, gen in enumerate(state.gens)
                          if _surface_binding_key(_symbol_binding(gen)) == key), None)
            if index is None:
                raise PolynomialError("generator is not in this polynomial")
        count = _integer(count)
        work.guard()
        # The pinned Poly contract treats nonpositive orders as no-ops.
        # Every selector was still checked, including a zero-order selector.
        if count > 0:
            if integration:
                if count > _MAX_DEGREE - sum(orders):
                    raise ValueError("polynomial integration order exceeds 256")
                orders[index] += count
            elif not bounded:
                if count > _MAX_DEGREE - sum(orders):
                    raise ValueError("generic polynomial derivative order exceeds 256")
                orders[index] += count
            else:
                # Source admission still happens when the order exceeds the
                # entire polynomial degree; no enormous iteration is needed.
                orders[index] = min(_MAX_DEGREE + 1, orders[index] + count)
    return tuple(orders)


def _coefficients(raw, work):
    rows = {}
    for powers, coefficient in raw:
        work.charge(len(powers) + 1)
        numerator = _NUMERATOR(coefficient)
        denominator = _DENOMINATOR(coefficient)
        if (numerator.bit_length() > _MAX_COEFFICIENT_BITS
                or denominator.bit_length() > _MAX_COEFFICIENT_BITS
                or denominator <= 0):
            raise ValueError("polynomial calculus coefficient exceeds its exact bound")
        if numerator:
            rows[tuple(powers)] = (numerator, denominator)
    return rows


def _generate(rows, orders, integration, domain, work):
    result = {}
    for powers, (numerator, denominator) in rows.items():
        work.charge(len(powers) + 1)
        if integration:
            if sum(powers) + sum(orders) > _MAX_DEGREE:
                raise ValueError("polynomial primitive exceeds total degree 256")
            target = tuple(power + count for power, count in zip(powers, orders))
        else:
            if any(count > power for power, count in zip(powers, orders)):
                continue
            target = tuple(power - count for power, count in zip(powers, orders))
        for power, count in zip(powers, orders):
            factors = (range(power + 1, power + count + 1) if integration
                       else range(power, power - count, -1))
            for factor in factors:
                work.integers(numerator, denominator, factor)
                if integration:
                    common = _gcd(abs(numerator), factor)
                    numerator //= common
                    denominator *= factor // common
                else:
                    common = _gcd(denominator, factor)
                    numerator *= factor // common
                    denominator //= common
                if (numerator.bit_length() > _MAX_COEFFICIENT_BITS
                        or denominator.bit_length() > _MAX_COEFFICIENT_BITS):
                    raise ValueError("polynomial calculus coefficient exceeds 4096 bits")
        if domain == "ZZ" and denominator != 1:
            raise ExactQuotientFailed("polynomial primitive requires noninteger coefficients")
        result[target] = (numerator, denominator)
    return result


def _expression(rows, generators, work):
    terms = []
    for powers, (numerator, denominator) in rows.items():
        work.integers(numerator, denominator)
        factors = [Rational(numerator, denominator)]
        for variable, exponent in zip(generators, powers):
            work.charge()
            if exponent:
                factors.append(variable if exponent == 1 else Pow(variable, Integer(exponent)))
        terms.append(Mul(*factors))
    work.charge(len(terms) + 1)
    return Add(*terms) if terms else Integer(0)


def _verify(original, candidate, orders, integration, work):
    """Check complete coefficient identities without recurrence generation.

    Traverse the candidate's native projection, use factorial ratios, and
    compare cross-multiplied rational coefficients. The complete support check
    and absent low powers also fix every primitive's integration constants.
    """
    expected = sum(integration or all(power >= count for power, count in zip(powers, orders))
                   for powers in original)
    work.charge(len(original) + len(candidate) + 1)
    if len(candidate) != expected:
        raise RuntimeError("polynomial calculus coefficient support failed verification")
    ratios = {}
    for powers, (numerator, denominator) in candidate.items():
        if integration and any(power < count for power, count in zip(powers, orders)):
            raise RuntimeError("polynomial primitive contains an integration constant")
        source = tuple(power - count if integration else power + count
                       for power, count in zip(powers, orders))
        previous = original.get(source)
        if previous is None:
            raise RuntimeError("polynomial calculus contains an unexpected coefficient")
        multiplier = 1
        for output_power, source_power in zip(powers, source):
            high, low = max(output_power, source_power), min(output_power, source_power)
            key = (high, low)
            if key not in ratios:
                work.charge(1 + high * (1 + high.bit_length()))
                ratios[key] = _factorial(high) // _factorial(low)
            work.integers(multiplier, ratios[key])
            multiplier *= ratios[key]
        before_num, before_den = previous
        work.integers(numerator, denominator, before_num, before_den, multiplier)
        if integration:
            equal = numerator * before_den * multiplier == before_num * denominator
        else:
            equal = numerator * before_den == before_num * denominator * multiplier
        if not equal:
            raise RuntimeError("polynomial calculus coefficient identity failed verification")


def _publish(state, expression, domain, extra, work):
    work.charge(len(state.gens) + 1)
    result = object.__new__(type(state.polynomial))
    namespace = object.__getattribute__(result, "__dict__")
    namespace.update({
        "_expr": expression,
        "_gens": state.gens,
        "_domain": domain if domain is not None else state.namespace["_domain"],
        "_domain_given": domain is not None,
        "_extra_syms": extra,
    })
    work.results.append(retained._PolyState(result, require_field=False))
    # This is the last reentrant charge. Its guard checks input and output.
    work.charge(len(state.items) + 1)
    return result


def _legacy(state, orders, integration, auto, work):
    """Existing generic scalar semantics, preselected before QQ admission."""
    from ..core import diff
    from ..integrals import integrate

    if integration and not auto:
        raise NotImplementedError("nonrational polynomial integration with auto=False is unsupported")
    expression = state.expression
    extra = state.namespace["_extra_syms"] | frozenset(expression.free_symbols - set(state.gens))
    for variable, count in zip(state.gens, orders):
        for _ in range(count):
            work.charge()
            expression = integrate(expression, variable) if integration else diff(expression, variable)
            work.guard()
    domain = state.namespace["_domain"] if state.namespace["_domain_given"] else None
    if integration:
        # Promotion precedes every primitive, including a zero-order one.
        # Gaussian integer coefficients need the Gaussian rational field just
        # as ZZ coefficients need QQ; publishing I/2 in ZZ_I is a false domain.
        if domain == "ZZ_I":
            domain = "QQ_I"
        elif domain is not None and domain.startswith(("ZZ[", "QQ[")):
            domain = domain[:2] + "(" + domain[3:-1] + ")"
    from .polytools import _RationalCancelSource
    work.outputs.append(_RationalCancelSource(expression, state.gens))
    work.guard()
    return _publish(state, expression, domain, extra, work)


def _prepare(polynomial, specs):
    from .polytools import _RationalCancelSource

    _interfaces()
    state, domain, legacy_domain = queries._state(polynomial)
    pairs, controls, containers = _specifications(specs)
    legacy = queries._legacy_selected(state, legacy_domain)
    originals = controls if legacy else [state.expression, *controls]
    original = retained._Retained(originals, state.gens, (state,), containers)
    _admit_controls(original, controls)
    queries._check_dummies(original)
    # This routing snapshot also supports registered generic coefficient
    # functions and retains native-hidden symbol owners without using printers.
    generic = _RationalCancelSource(state.expression, state.gens) if legacy else None
    return state, domain, pairs, legacy, original, generic


def _calculus(prepared, integration, auto, session):
    state, domain, pairs, legacy, original, generic = prepared
    request = None

    def guard():
        queries._current(session)
        _interfaces()
        queries._state_unchanged(state)
        original.unchanged()
        if generic is not None:
            generic.unchanged()
        if request is not None:
            request.unchanged()
        for output in work.outputs:
            output.unchanged()
        for result in work.results:
            result.unchanged()

    def snapshot_cost(snapshot):
        cost = (1 + len(snapshot.slots) + len(snapshot.fields)
                + sum(1 + len(previous) for _, previous in snapshot.dictionaries)
                + sum(1 + len(expressions) + len(generators)
                      for _, _, _, expressions, generators in snapshot.bases))
        nested = getattr(snapshot, "symbol_snapshot", None)
        return cost + (snapshot_cost(nested) if nested is not None else 0)

    def guard_cost():
        return (snapshot_cost(original.snapshot) + len(state.items)
                + (snapshot_cost(generic) if generic is not None else 0)
                + (snapshot_cost(request.snapshot) if request is not None else 0)
                + sum(snapshot_cost(output) for output in work.outputs)
                + sum(len(result.items) + 1 for result in work.results) + 1)

    work = _Work(session, guard, guard_cost)
    # Retain every original/control before this ownership check can reenter.
    work.charge(len(original.snapshot.slots) + len(state.items) + 1)
    orders = _orders(state, pairs, integration, work, bounded=not legacy)
    if legacy:
        return _legacy(state, orders, integration, auto, work)

    request = retained._Request([state.expression], state.gens, (state,))
    queries._check_dummies(request)
    work.guard()
    raw = queries._project(request.raw[0], request.bindings,
                           domain if state.namespace["_domain_given"] else "auto", "lex", session)
    work.guard()
    rows = _coefficients(raw, work)
    source_domain = domain if state.namespace["_domain_given"] else (
        "QQ" if any(denominator != 1 for _, denominator in rows.values()) else "ZZ")
    result_domain = "QQ" if integration and auto else source_domain
    candidate = _generate(rows, orders, integration, result_domain, work)
    expression = _expression(candidate, state.gens, work)
    from .polytools import _RationalCancelSource
    # Check retained Python children against their immutable native parents,
    # then keep both views frozen through checking and final publication.
    work.outputs.append(_RationalCancelSource(expression, state.gens))
    work.guard()
    # Independently project the constructed value; do not accept the proposed
    # Python coefficient table as evidence for what the shell will publish.
    output = queries._project(_native_expr(expression), request.bindings,
                              result_domain, "lex", session)
    work.guard()
    _verify(rows, _coefficients(output, work), orders, integration, work)
    return _publish(state, expression, result_domain, frozenset(), work)


def calculus(polynomial, specs, *, integration=False, auto=True):
    if type(auto) is not bool:
        raise TypeError("auto must be a bool for checked polynomial integration")
    prepared = _prepare(polynomial, specs)
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("polynomial calculus requires an original SupervisedCallbackSession")
    # Standalone calls also share one fixed allowance across source admission,
    # coefficient arithmetic, independent checking and result publication.
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _calculus(prepared, integration, auto, request)
        except BaseException:
            if (queries._SESSION_USED.__get__(request)
                    >= queries._SESSION_LIMIT.__get__(request)):
                queries._SESSION_CANCEL(request)
            raise
