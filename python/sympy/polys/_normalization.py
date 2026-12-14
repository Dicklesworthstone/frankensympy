"""Checked normalization in complete, retained QQ/ZZ polynomial rings.

Candidates use sparse rational scaling. The separate verifier reads the
actual published scalar and expression through the native coefficient reader,
checks every coefficient identity, and proves the canonical normalization.
Source admission, generation, checking and publication share one allowance.
These bounded in-process checks are not portable proof-kernel certificates.
"""

import contextlib
from fractions import Fraction
from math import gcd, lcm

from ..core import (
    Basic, Integer, Rational, _active_callback_session, _native_expr,
    supervised_callback_session,
)
from . import _arithmetic as arithmetic
from . import _coefficient_queries as queries
from . import _finitefield as retained
from .polyerrors import CoercionFailed, ComputationFailed, ExactQuotientFailed, GeneratorsError


_MAX_STEPS = 64_000_000
_PHASE_STEPS = 16_000_000
_MAX_BITS = 4096
_OPERATIONS = ("monic", "content", "primitive", "clear_denoms", "clear_denoms_to_ring")


class _Work:
    def __init__(self, session, guard, guard_cost):
        self.session = session
        self.guard = guard
        self.guard_cost = guard_cost
        self.phase = "admission"
        self.start = queries._SESSION_USED.__get__(session)
        self.outputs = []
        self.results = []

    def charge(self, amount=1):
        amount += self.guard_cost()
        used = queries._SESSION_USED.__get__(self.session) - self.start
        if amount > _PHASE_STEPS - used:
            queries._SESSION_CANCEL(self.session)
            raise ValueError("polynomial normalization exceeds its bounded phase work")
        queries._charge(self.session, amount)
        self.guard()

    def integers(self, *values):
        limbs = sum(1 + abs(value).bit_length() // 64 for value in values)
        self.charge(1 + limbs * limbs)

    def next_phase(self, name):
        self.charge()
        self.phase = name
        self.start = queries._SESSION_USED.__get__(self.session)


def _prepare(polynomial, session, states, originals):
    arithmetic._interfaces()
    state, domain, legacy_domain = queries._state(polynomial)
    if legacy_domain:
        return None
    if not arithmetic._literal_tree(state.expression):
        if state.namespace["_domain_given"]:
            raise CoercionFailed("polynomial source is not in its declared QQ/ZZ domain")
        return None
    states = (*states, state)
    original = retained._Retained(
        [*(item.expression for item in states),
         *(variable for item in states for variable in item.gens)],
        state.gens, states,
    )
    arithmetic._admit_numeric_atoms(original)
    queries._check_dummies(original)

    def unchanged():
        queries._current(session)
        arithmetic._interfaces()
        original.unchanged()
        for item in states:
            item.unchanged()
        for item in originals:
            item.unchanged()

    unchanged()
    generic = queries._legacy_selected(state, legacy_domain)
    unchanged()
    if generic:
        return None
    return state, domain, states, (*originals, original)


class _Output:
    """Bind candidate numeric owners as well as their native expression."""

    def __init__(self, expression, generators):
        from .polytools import _RationalCancelSource

        self.snapshot = _RationalCancelSource(expression, generators)
        arithmetic._admit_numeric_atoms(self)

    def unchanged(self):
        self.snapshot.unchanged()


def _bounded(value):
    if value.numerator.bit_length() > _MAX_BITS or value.denominator.bit_length() > _MAX_BITS:
        raise ValueError("normalized polynomial coefficient exceeds 4096 bits")
    return value


def _generate(rows, operation, domain, work):
    """Generate a candidate; the verifier does not reuse these recurrences."""
    common_num, common_den = 0, 1
    if operation != "monic":
        for numerator, denominator in rows.values():
            work.integers(common_num, common_den, numerator, denominator)
            common_num = gcd(common_num, numerator)
            common_den = lcm(common_den, denominator)
            if common_den.bit_length() > _MAX_BITS:
                raise ValueError("polynomial normalization denominator exceeds 4096 bits")
    content = _bounded(Fraction(common_num, common_den))
    if operation == "content":
        return content, {}
    if operation == "monic":
        scalar = Fraction(*rows[max(rows)]) if rows else Fraction(0)
    elif operation == "primitive":
        scalar = content
    else:
        scalar = Fraction(common_den)
    result = {}
    for powers, (numerator, denominator) in rows.items():
        work.integers(numerator, denominator, scalar.numerator, scalar.denominator)
        coefficient = Fraction(numerator, denominator)
        coefficient = _bounded(coefficient * scalar if operation.startswith("clear_denoms")
                               else coefficient / scalar)
        if domain == "ZZ" and coefficient.denominator != 1:
            raise ExactQuotientFailed("leading coefficient does not divide every coefficient in ZZ")
        result[powers] = coefficient
    return scalar, result


def _scalar_rows(rows, width):
    if not rows:
        return 0, 1
    if len(rows) != 1 or (0,) * width not in rows:
        raise RuntimeError("polynomial normalization scalar is not constant")
    return rows[(0,) * width]


def _verify(source, candidate, scalar, operation, work):
    """Prove canonical scaling from complete integer-ratio identities.

Primitive coefficients must be integral with gcd one. A positive denominator
multiplier is minimal exactly when its gcd with all cleared coefficients is
one. These conditions do not trust the generator's numerator gcd or lcm.
"""
    numerator, denominator = scalar
    if operation == "content":
        if not source:
            if numerator != 0:
                raise RuntimeError("zero polynomial content failed verification")
            return
        if numerator <= 0:
            raise RuntimeError("polynomial content must be positive")
        divisor = 0
        for before, before_den in source.values():
            work.integers(before, before_den, numerator, denominator, divisor)
            scaled_num, scaled_den = before * denominator, before_den * numerator
            quotient, remainder = divmod(scaled_num, scaled_den)
            if remainder:
                raise RuntimeError("polynomial content does not divide every coefficient")
            divisor = gcd(divisor, quotient)
        if divisor != 1:
            raise RuntimeError("polynomial content is not the canonical coefficient gcd")
        return

    work.charge(len(source) + len(candidate) + 1)
    if source.keys() != candidate.keys():
        raise RuntimeError("polynomial normalization coefficient support failed verification")
    if not source:
        expected = 1 if operation.startswith("clear_denoms") else 0
        if numerator != expected or denominator != 1:
            raise RuntimeError("zero polynomial normalization scalar failed verification")
        return
    clearing = operation.startswith("clear_denoms")
    if operation == "monic":
        numerator, denominator = source[max(source)]
        if candidate[max(candidate)] != (1, 1):
            raise RuntimeError("monic polynomial leading coefficient failed verification")
    elif numerator <= 0 or clearing and denominator != 1:
        raise RuntimeError("polynomial normalization requires a positive canonical scalar")
    divisor = numerator if clearing else 0
    for powers, (value, value_den) in candidate.items():
        before, before_den = source[powers]
        work.integers(value, value_den, before, before_den, numerator, denominator, divisor)
        if clearing:
            equal = value * denominator * before_den == before * numerator * value_den
        else:
            equal = value * numerator * before_den == before * denominator * value_den
        if not equal:
            raise RuntimeError("polynomial normalization coefficient identity failed verification")
        if operation != "monic":
            if value_den != 1:
                raise RuntimeError("primitive and denominator-cleared coefficients must be integers")
            divisor = gcd(divisor, value)
    if operation != "monic" and divisor != 1:
        raise RuntimeError("polynomial normalization scalar is not canonical")


def _publish(state, expression, domain, scalar, operation, reuse, as_expr, work):
    work.charge()
    if operation == "content":
        result = scalar
    else:
        if reuse:
            polynomial = state.polynomial
        else:
            polynomial = object.__new__(type(state.polynomial))
            object.__getattribute__(polynomial, "__dict__").update({
                "_expr": expression, "_gens": state.gens, "_domain": domain,
                "_domain_given": True, "_extra_syms": frozenset(),
            })
            work.results.append(retained._PolyState(polynomial, require_field=False))
        result = ((expression if as_expr else polynomial) if operation == "monic"
                  else (scalar, polynomial))
    # Every public scalar, expression and Poly field is frozen before this
    # final reentrant ownership check; zero/content-only paths use it too.
    work.charge(len(state.items) + 1)
    return result


def _normalize(prepared, operation, auto, as_expr, session):
    state, domain, states, originals = prepared
    requests = []

    def guard():
        queries._current(session)
        arithmetic._interfaces()
        for item in states:
            item.unchanged()
        for item in (*originals, *requests):
            item.unchanged()
        for output in work.outputs:
            output.unchanged()
        for result in work.results:
            result.unchanged()

    def guard_cost():
        return (1 + sum(len(item.items) + 1 for item in states)
                + sum(arithmetic._snapshot_cost(item.snapshot) for item in (*originals, *requests))
                + sum(arithmetic._snapshot_cost(item.snapshot) for item in work.outputs)
                + sum(len(item.items) + 1 for item in work.results))

    work = _Work(session, guard, guard_cost)
    work.charge()
    # A top-level domain/order override must first admit an existing Poly in
    # its original ring; it cannot repair an invalid original declaration.
    rows = None
    for item in states:
        request = retained._Request([item.expression], item.gens, (item,))
        requests.append(request)
        queries._check_dummies(request)
        guard()
        declared = item.namespace["_domain"] if item.namespace["_domain_given"] else "auto"
        raw = queries._project(request.raw[0], request.bindings, declared, "lex", session)
        guard()
        rows = arithmetic._read_rows(raw, len(item.gens), work)
    source_domain = domain if state.namespace["_domain_given"] else (
        "QQ" if any(divisor != 1 for _, divisor in rows.values()) else "ZZ")
    result_domain = ("QQ" if operation == "monic" and auto else
                     "ZZ" if operation == "clear_denoms_to_ring" else source_domain)
    work.next_phase("generation")
    factor, proposed = _generate(rows, operation, result_domain, work)
    scalar = Rational(factor.numerator, factor.denominator)
    work.outputs.append(_Output(scalar, state.gens))
    reuse = operation.startswith("clear_denoms") and source_domain == "ZZ"
    expression = (state.expression if reuse else
                  arithmetic._expression(proposed, state.gens, work))
    if operation != "content":
        work.outputs.append(_Output(expression, state.gens))
    guard()
    work.next_phase("verification")
    # _Request bindings are an original PyList, as required by the native
    # boundary; use the same complete typed coordinate list for replay.
    bindings = requests[-1].bindings
    raw_scalar = queries._project(_native_expr(scalar), bindings, "QQ", "lex", session)
    guard()
    actual_scalar = _scalar_rows(arithmetic._read_rows(raw_scalar, len(state.gens), work),
                                 len(state.gens))
    if operation == "content":
        actual = {}
    else:
        raw = queries._project(_native_expr(expression), bindings, result_domain, "lex", session)
        guard()
        actual = arithmetic._read_rows(raw, len(state.gens), work)
    _verify(rows, actual, actual_scalar, operation, work)
    work.next_phase("publication")
    return _publish(state, expression, result_domain, scalar, operation, reuse, as_expr, work)


def normalize(polynomial, operation, *, auto=True, states=(), originals=(), as_expr=False):
    """Normalize QQ/ZZ, or preselect the existing generic coefficient route."""
    if operation not in _OPERATIONS:
        raise ValueError("unsupported polynomial normalization")
    if type(auto) is not bool:
        raise TypeError("auto must be a bool")
    session = _active_callback_session()
    if session is not None and type(session) is not queries._SESSION_TYPE:
        raise TypeError("polynomial normalization requires an original SupervisedCallbackSession")
    queries._current(session)
    prepared = _prepare(polynomial, session, states, originals)
    if prepared is None:
        return NotImplemented
    manager = (supervised_callback_session(max_nested_steps=_MAX_STEPS) if session is None
               else contextlib.nullcontext(session))
    with manager as request:
        try:
            queries._current(request)
            return _normalize(prepared, operation, auto, as_expr, request)
        except BaseException:
            if queries._SESSION_USED.__get__(request) >= queries._SESSION_LIMIT.__get__(request):
                queries._SESSION_CANCEL(request)
            raise


class _EntrySource:
    def __init__(self, expression, generators, states, containers):
        from .polytools import _RationalCancelSource

        self.states = states
        self.containers = [(container, tuple(container)) for container in containers]
        self.snapshot = _RationalCancelSource(expression, generators)
        self.unchanged()

    def unchanged(self):
        for state in self.states:
            state.unchanged()
        for container, before in self.containers:
            if len(container) != len(before) or any(a is not b for a, b in zip(container, before)):
                raise RuntimeError("polynomial normalization generator container mutated")
        self.snapshot.unchanged()


def monic_entry(source, generators, options):
    """Select a complete ring without discarding an original Poly declaration."""
    from .polytools import Poly, PurePoly, _sort_gens

    auto = options.get("auto", options.get("domain") is None)
    if type(auto) is not bool:
        raise TypeError("auto must be a bool")
    field_options = {name: value for name, value in options.items() if name != "auto"}
    finite = retained.unary_entry(source, generators, field_options, "monic")
    if finite is not None:
        return finite
    unknown = options.keys() - {"auto", "domain", "polys", "gens"}
    if unknown:
        raise NotImplementedError("unsupported monic option %r" % min(unknown))
    domain = options.get("domain")
    if domain is not None and (type(domain) is not str or domain not in ("ZZ", "QQ")):
        raise NotImplementedError("monic domain selection supports ZZ and QQ")
    polys = options.get("polys")
    if polys is not None and type(polys) is not bool:
        raise TypeError("polys must be a bool")
    axes = retained._generator_tuple(generators, options)
    arithmetic._interfaces()
    is_poly = retained._exact(source, (Poly, PurePoly))
    original_state = queries._state(source)[0] if is_poly else None
    expression = original_state.expression if original_state is not None else source
    if type(expression) is int:
        if expression.bit_length() > _MAX_BITS:
            raise ValueError("polynomial normalization integer exceeds 4096 bits")
        expression = Integer(expression)
    elif type(expression) is str:
        if len(expression) > 65_536:
            raise ValueError("polynomial normalization expression exceeds its text bound")
        expression = Poly(expression, *axes)._expr
    elif not isinstance(expression, Basic):
        raise TypeError("monic requires an exact symbolic expression or polynomial")
    states = (original_state,) if original_state is not None else ()
    original_axes = original_state.gens if original_state is not None else ()
    entrance = _EntrySource(expression, (*original_axes, *axes), states,
                            retained._generator_containers(generators, options))
    if not axes:
        axes = original_axes or tuple(_sort_gens(expression.free_symbols))
        if not axes:
            raise ComputationFailed("monic(%s) failed without generators" % expression)
    entrance.unchanged()
    if original_state is not None and any(variable not in axes for variable in original_axes):
        raise GeneratorsError("checked monic must retain every original polynomial generator")
    if len(axes) > 8:
        raise GeneratorsError("polynomial normalization supports at most eight generators")
    if original_state is not None and axes == original_axes and domain is None:
        polynomial = source
        admission = ()
    else:
        polynomial = object.__new__(type(source) if is_poly else Poly)
        object.__getattribute__(polynomial, "__dict__").update({
            "_expr": expression, "_gens": axes,
            "_domain": (domain if domain is not None else
                        original_state.namespace["_domain"] if original_state is not None else "QQ"),
            "_domain_given": (domain is not None or original_state is not None
                              and original_state.namespace["_domain_given"]),
            "_extra_syms": (original_state.namespace["_extra_syms"]
                            if original_state is not None else frozenset()),
        })
        admission = states
    entrance.unchanged()
    return_poly = is_poly if polys is None else polys
    result = normalize(polynomial, "monic", auto=auto, states=admission,
                       originals=(entrance,), as_expr=not return_poly)
    if result is not NotImplemented:
        # Output shaping already happened inside the retained publication
        # phase. No callable adaptation may follow that final request guard.
        return result
    # Generic coefficients were selected before checked admission. Preserve
    # their existing route while retaining its result during output shaping.
    result = polynomial.monic(auto=auto)
    result_state = retained._PolyState(result, require_field=False)
    output = _EntrySource(result_state.expression, result_state.gens, (result_state,), ())
    entrance.unchanged()
    output.unchanged()
    return result if return_poly else result_state.expression
