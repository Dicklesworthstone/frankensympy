"""Checked exact rational interpolation for original built-in symbol targets.

Python retains the source atoms and containers and reconstructs the returned
coefficient vector. Native Newton generation and independent evaluation at
every original node share the caller's request. The existing symbolic-data
and general-target surface is selected before this exact lane.
"""

import contextlib
from types import BuiltinFunctionType

from ..core import (
    Add, Basic, Dummy, Half, Integer, Mul, NegativeOne, One, Pow, Rational,
    Symbol, Zero, _active_callback_session, _lift_native_result, _native,
    _native_expr, _surface_binding_key, _symbol_binding, supervised_callback_session,
)
from . import _coefficient_queries as queries
from . import _finitefield as retained
from ._evaluation_owners import require_original_owners


_NATIVE_INTERPOLATE = getattr(_native, "polynomial_interpolate_native", None)
_NATIVE_PREFLIGHT = getattr(_native, "ideal_source_preflight_native", None)
_NATIVE_ARGUMENTS = getattr(_native, "polynomial_interpolation_arguments_native", None)
_NATIVE_EXPR = _native.Expr
_TYPE_DICT = type.__dict__["__dict__"]
_NATIVE_RECORD = tuple(_TYPE_DICT.__get__(_NATIVE_EXPR).items())
_VALUE_SLOT = Basic.__dict__["_value"]
_ASSUMPTIONS_SLOT = Symbol.__dict__["_assumptions"]
_SESSION_TYPE = _native.SupervisedCallbackSession
_SESSION_CHARGE = _SESSION_TYPE.charge_nested_steps_atomic
_SESSION_CANCELLED = _SESSION_TYPE.cancelled
_SESSION_TAINTED = _SESSION_TYPE.unknown_effect_tainted
_ATOMS = (Integer, Rational, Zero, One, NegativeOne, Half)


def _literal(value):
    return type(value) is int or any(type(value) is cls for cls in _ATOMS)


def _interfaces():
    require_original_owners()
    namespace = _TYPE_DICT.__get__(_NATIVE_EXPR)
    if (vars(_native).get("Expr") is not _NATIVE_EXPR
            or len(namespace) != len(_NATIVE_RECORD)
            or any(namespace.get(name) is not value for name, value in _NATIVE_RECORD)):
        raise TypeError("interpolation requires original native scalar interfaces")
    entry = vars(_native).get("polynomial_interpolate_native")
    if (entry is not _NATIVE_INTERPOLATE or type(entry) is not BuiltinFunctionType
            or entry.__self__ is not _native
            or entry.__name__ != "polynomial_interpolate_native"):
        raise TypeError("interpolation requires the original checked native entry point")
    preflight = vars(_native).get("ideal_source_preflight_native")
    if (preflight is not _NATIVE_PREFLIGHT or type(preflight) is not BuiltinFunctionType
            or preflight.__self__ is not _native
            or preflight.__name__ != "ideal_source_preflight_native"):
        raise TypeError("interpolation requires original native source admission")
    arguments = vars(_native).get("polynomial_interpolation_arguments_native")
    if (arguments is not _NATIVE_ARGUMENTS or type(arguments) is not BuiltinFunctionType
            or arguments.__self__ is not _native
            or arguments.__name__ != "polynomial_interpolation_arguments_native"):
        raise TypeError("interpolation requires original native argument validation")


def _current(session):
    if _active_callback_session() is not session:
        raise RuntimeError("interpolation callback session changed during evaluation")
    if session is not None and (
        _SESSION_CANCELLED.__get__(session) or _SESSION_TAINTED.__get__(session)
    ):
        raise RuntimeError("cancelled or tainted callback session cannot publish interpolation")


def _charge(session, steps):
    _current(session)
    if session is not None:
        _SESSION_CHARGE(session, steps)
        _current(session)


def _closed_expression(value, session, generators=()):
    """Bind public children to a bounded native tree, without source bit caps."""
    captured = retained._Retained((value,), generators)
    slots = captured.snapshot.slots
    for node, _, name, _, native in slots:
        if name != "_value":
            continue
        operator = ("add" if type(node) is Add else "mul" if type(node) is Mul
                    else "pow" if type(node) is Pow else "")
        _NATIVE_ARGUMENTS(native, "native" if operator else "", (), session=session)
        captured.unchanged()
        for owner, _, field, _, children in slots:
            if (owner is not node or field not in ("_args", "_struct_args", "_surface_args")
                    or type(children) is not tuple):
                continue
            if not operator:
                raise ValueError("interpolation atom has unexpected retained children")
            raw = tuple(_VALUE_SLOT.__get__(child, Basic) for child in children)
            _NATIVE_ARGUMENTS(native, operator, raw, session=session)
            captured.unchanged()
    return captured


def interpolate_entry(data, target):
    if type(target) is not Symbol and type(target) is not Dummy:
        return NotImplemented
    if type(data) not in (dict, tuple, list):
        return NotImplemented
    assumptions = _ASSUMPTIONS_SLOT.__get__(target, Symbol)
    if type(assumptions) is not dict or assumptions.get("commutative", True) is not True:
        return NotImplemented
    if len(data) > 64:
        # Preselection only inspects exact built-in storage and scalar types.
        # Symbolic data retains its existing route even beyond the exact lane's
        # bound; all-literal data must not escape that bound through fallback.
        if type(data) is dict:
            literal_data = all(_literal(key) and _literal(value)
                               for key, value in data.items())
        elif type(data[0]) in (tuple, list):
            literal_data = all(type(row) in (tuple, list) and len(row) == 2
                               and _literal(row[0]) and _literal(row[1])
                               for row in data)
        else:
            literal_data = all(_literal(value) for value in data)
        if not literal_data:
            return NotImplemented
        raise ValueError("checked interpolation supports at most 64 points")

    containers = []
    mapping = None
    if type(data) is dict:
        points = tuple(data.items())
        mapping = (data, points)
    else:
        containers.append(data)
        if data and type(data[0]) in (tuple, list):
            if any(type(row) not in (tuple, list) or len(row) != 2 for row in data):
                raise ValueError("interpolation data must contain coordinate pairs")
            containers.extend(data)
            points = tuple(tuple(row) for row in data)
        else:
            points = tuple((index + 1, value) for index, value in enumerate(data))
    if not all(_literal(value) for point in points for value in point):
        return NotImplemented

    _interfaces()
    session = _active_callback_session()
    if session is not None and type(session) is not _SESSION_TYPE:
        raise TypeError("interpolation requires an original SupervisedCallbackSession")
    _current(session)
    originals = tuple(value for point in points for value in point)
    snapshot = retained._Retained((*originals, target), (target,), containers=containers)
    native_target = _VALUE_SLOT.__get__(target, Basic)
    if type(native_target) is not _NATIVE_EXPR or not native_target.is_symbol:
        raise ValueError("interpolation target has no original typed symbol")
    # Creating a standalone session may call Python to establish ownership.
    # The original containers, atoms and target are already retained above.
    manager = (supervised_callback_session(max_nested_steps=64_000_000)
               if session is None else contextlib.nullcontext(session))
    with manager as session:
        output_snapshots = []

        def unchanged():
            _interfaces()
            snapshot.unchanged()
            for output in output_snapshots:
                output.unchanged()
            if mapping is not None:
                current = tuple(mapping[0].items())
                previous = mapping[1]
                if (len(current) != len(previous)
                        or any(a is not c or b is not d
                               for (a, b), (c, d) in zip(current, previous))):
                    raise RuntimeError("interpolation data mutated during exact evaluation")
            _current(session)

        def charge(steps):
            cost = len(_NATIVE_RECORD) + len(originals) + 1
            for captured in (snapshot, *output_snapshots):
                raw = captured.snapshot
                cost += len(raw.slots) + len(raw.fields)
                cost += sum(len(previous) + 1 for _, previous in raw.dictionaries)
            _charge(session, steps + cost)
            unchanged()

        unchanged()
        charge(len(originals) + 1)
        # Borrowed admission bounds the name before binding accessors or
        # result constructors can copy it into Python.
        _NATIVE_PREFLIGHT(native_target)
        unchanged()
        for value in originals:
            if type(value) is not int:
                output_snapshots.append(_closed_expression(value, session))
                unchanged()
        output_snapshots.append(_closed_expression(target, session))
        unchanged()
        native_binding = native_target.symbol_binding
        charge(1 + len(native_binding.name) // 64)
        if (_surface_binding_key(native_binding)
                != _surface_binding_key(_symbol_binding(target))):
            raise ValueError("interpolation target identity disagrees with its assumptions")
        if type(target) is Dummy:
            queries._check_dummy(target, native_target)
        unchanged()
        native_points = tuple((_native_expr(x), _native_expr(y)) for x, y in points)
        unchanged()
        coefficients = _NATIVE_INTERPOLATE(native_points, session=session)
        unchanged()
        if type(coefficients) is not list or not 1 <= len(coefficients) <= max(1, len(points)):
            raise RuntimeError("native interpolation returned an invalid coefficient vector")
        terms = []
        for degree, raw in enumerate(coefficients):
            charge(degree + 2)
            if type(raw) is not _NATIVE_EXPR:
                raise RuntimeError("native interpolation returned an invalid coefficient")
            coefficient = _lift_native_result(raw)
            if _native_expr(coefficient) != raw:
                raise RuntimeError("interpolation coefficient changed while lifting")
            output_snapshots.append(_closed_expression(coefficient, session))
            unchanged()
            if degree == 0:
                terms.append(coefficient)
            else:
                if degree == 1:
                    power = target
                else:
                    exponent = Integer(degree)
                    if _native_expr(exponent) != _native_expr(degree):
                        raise RuntimeError("interpolation exponent changed while constructing")
                    output_snapshots.append(_closed_expression(exponent, session))
                    unchanged()
                    power = Pow(target, exponent)
                    unchanged()
                    output_snapshots.append(_closed_expression(power, session, (target,)))
                    unchanged()
                terms.append(Mul(coefficient, power))
            unchanged()
            output_snapshots.append(_closed_expression(terms[-1], session, (target,)))
            unchanged()
        charge(len(terms) + 1)
        result = Add(*terms)
        unchanged()
        output_snapshots.append(_closed_expression(result, session, (target,)))
        unchanged()
        charge(len(originals) + len(terms) + 1)
        return result
