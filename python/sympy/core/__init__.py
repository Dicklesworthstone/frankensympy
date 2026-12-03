"""Small, honest SymPy-compatible surface backed by the native kernel.

This module intentionally exposes only the implemented vertical slice. It
never substitutes placeholder Python classes when the native extension is
missing: importing an unusable symbolic shell would make capability checks lie.
"""

from __future__ import annotations

import contextlib
import copyreg
import decimal
import math
import re
import struct
import sys
import threading
import weakref
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache
from typing import Any, Iterable

# The Python str printer recurses ~3 frames per nesting level and admissible
# trees go to MAX_EXPR_DEPTH=4096, so keep the interpreter limit safely above
# the worst case (a deeper construction is refused by the bridge anyway).
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

_DUMMY_PREFIX = "__fsymDummy_"
_FLOAT_INTERN = "__fsymFloat"
_dummy_next = 1
# Registered by rootoftools only after its genuine built-in class exists.
# Function names and module-name claims do not establish binder semantics.
_bound_algebraic_root_type: type | None = None

try:
    import fsym_python as _native
except ImportError as exc:
    _native = None
    if sys.modules.get("fsym_python", -1) is not None:
        import importlib.machinery
        import importlib.util
        import os
        from pathlib import Path

        search_dirs = []
        if "CARGO_TARGET_DIR" in os.environ:
            target = Path(os.environ["CARGO_TARGET_DIR"])
            search_dirs.extend([target / "debug", target / "release", target])
        search_dirs.extend([
            Path("target/debug"),
            Path("target/release"),
            Path("../target/debug"),
            Path("../target/release"),
            Path(__file__).resolve().parent.parent.parent.parent / "target" / "debug",
            Path("/data/tmp/cargo-target/debug"),
        ])
        names = ("fsym_python.so", "libfsym_python.so", "fsym_python.pyd", "libfsym_python.dylib")
        for directory in search_dirs:
            if not directory.is_dir():
                continue
            for name in names:
                so = directory / name
                if not so.is_file():
                    continue
                try:
                    loader = importlib.machinery.ExtensionFileLoader("fsym_python", str(so.resolve()))
                    spec = importlib.util.spec_from_loader("fsym_python", loader)
                    if spec is not None and spec.loader is not None:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules["fsym_python"] = module
                        spec.loader.exec_module(module)
                        _native = module
                        break
                except Exception:
                    continue
            if _native is not None:
                break

    if _native is None:
        raise ImportError(
            "FrankenSymPy requires its fsym_python native extension; "
            "build or install the package with maturin before importing sympy"
        ) from exc

SupervisedCallbackSession = _native.SupervisedCallbackSession
check_interpreter_support = _native.check_interpreter_support

_callback_tls = threading.local()
_BUILTIN_HOOK_OWNERS = frozenset({
    "Basic",
    "Atom",
    "AtomicExpr",
    "Expr",
    "Application",
    "Function",
    "_NativeFunction",
    "AppliedUndef",
})
_HOOK_ATTRS = ("eval", "_eval_derivative", "fdiff", "_eval_subs", "_eval_evalf", "_imp_")


def _has_user_override(cls: type, attr: str) -> bool:
    for base in cls.__mro__:
        if base is object or base.__name__ in _BUILTIN_HOOK_OWNERS:
            continue
        if attr in base.__dict__:
            return base.__dict__[attr] is not None
    return False


def _class_capability_signature(cls: type) -> tuple[Any, ...]:
    return (
        cls,
        type(cls),
        getattr(cls, "nargs", None),
        tuple((attr, base.__dict__.get(attr)) for base in cls.__mro__ if base is not object and base.__name__ not in _BUILTIN_HOOK_OWNERS for attr in _HOOK_ATTRS if attr in base.__dict__),
    )


def _expr_node_count(value: Any, max_scan: int = 8192) -> int:
    count = 0
    stack = [value]
    while stack:
        node = stack.pop()
        count += 1
        if count > max_scan:
            return count
        if isinstance(node, Basic):
            args = object.__getattribute__(node, "_args") if hasattr(node, "_args") else getattr(node, "args", ())
            stack.extend(args)
        elif isinstance(node, (tuple, list)):
            stack.extend(node)
    return count


def _active_callback_session() -> Any:
    return getattr(_callback_tls, "session", None)


@contextlib.contextmanager
def supervised_callback_session(
    session: Any = None,
    *,
    max_reentrancy_depth: int = 8,
    max_invocations: int = 128,
    max_nested_steps: int = 10_000,
    max_input_nodes: int = 2048,
    max_output_nodes: int = 2048,
    max_wall_time_ms: int = 5000,
):
    """Bind a supervised callback session to the current thread/request."""
    check_interpreter_support()
    prev = getattr(_callback_tls, "session", None)
    if session is None:
        session = SupervisedCallbackSession(
            max_reentrancy_depth=max_reentrancy_depth,
            max_invocations=max_invocations,
            max_nested_steps=max_nested_steps,
            max_input_nodes=max_input_nodes,
            max_output_nodes=max_output_nodes,
            max_wall_time_ms=max_wall_time_ms,
        )
    else:
        session.verify_ownership()
    _callback_tls.session = session
    try:
        yield session
    finally:
        _callback_tls.session = prev


def _charge_nested_if_active(steps: int = 1) -> None:
    session = _active_callback_session()
    if session is not None:
        session.charge_nested_steps_atomic(max(1, int(steps)))


_callback_class_identities: dict[int, tuple[Any, int]] = {}
_callback_class_generation = 0


def _callback_class_identity(cls: type) -> int:
    """Issue a non-recycled local token without retaining an ephemeral class."""
    global _callback_class_generation
    address = id(cls)
    previous = _callback_class_identities.get(address)
    if previous is not None and previous[0]() is cls:
        return previous[1]
    if previous is None and len(_callback_class_identities) >= 16384:
        raise ValueError("callback class identity exceeds its live-owner limit")
    _callback_class_generation += 1
    generation = _callback_class_generation

    def release(reference):
        current = _callback_class_identities.get(address)
        if current is not None and current[0] is reference:
            del _callback_class_identities[address]

    reference = weakref.ref(cls, release)
    _callback_class_identities[address] = (reference, generation)
    return generation


def _callback_effect_keys(cls: type, hook_kind: str, values: tuple[Any, ...]):
    """Bound one local callback effect to typed inputs, never their printers.

    These keys belong only to the owning Python callback session. They are not
    semantic term IDs or mathematical evidence. Inputs without a supported
    effect-free structural description use a fresh supervised invocation.
    """
    from ._surface_transforms import _effect_key

    target_key = f"class:{_callback_class_identity(cls)}"
    parts = []
    remaining = 4096 - len(target_key) - len(hook_kind)
    for value in values:
        if type(value) is int:
            if value.bit_length() > 16384:
                raise ValueError("callback identity exceeds its byte limit")
            key = repr(("python-integer", hex(value)))
        elif any(owner is Basic for owner in type.__dict__["__mro__"].__get__(type(value))):
            try:
                key = _effect_key(value)
            except NotImplementedError:
                return target_key, None
        else:
            return target_key, None
        # Length framing preserves argument boundaries without a second repr
        # or any string conversion of the caller's symbolic objects.
        part = f"{len(key)}:{key}"
        remaining -= len(part.encode("utf-8"))
        if remaining < 0:
            raise ValueError("callback identity exceeds its byte limit")
        parts.append(part)
    return target_key, "".join(parts)


def _invoke_supervised_callback(
    hook_kind: str,
    target_key: str,
    args_key: str | None,
    callback: Any,
    cb_args: tuple[Any, ...],
    *,
    input_exprs: tuple[Any, ...] = (),
    session: Any = None,
) -> Any:
    check_interpreter_support()
    active = session if session is not None else _active_callback_session()
    input_nodes = sum(_expr_node_count(e) for e in (input_exprs or cb_args)) or 1
    if active is not None:
        if args_key is None:
            return active.invoke_fresh(
                hook_kind, target_key, input_nodes, callback, cb_args, _expr_node_count,
            )
        return active.invoke_once(
            hook_kind,
            target_key,
            args_key,
            input_nodes,
            callback,
            cb_args,
            _expr_node_count,
        )
    with supervised_callback_session() as temp_session:
        if args_key is None:
            return temp_session.invoke_fresh(
                hook_kind, target_key, input_nodes, callback, cb_args, _expr_node_count,
            )
        return temp_session.invoke_once(
            hook_kind,
            target_key,
            args_key,
            input_nodes,
            callback,
            cb_args,
            _expr_node_count,
        )


def _exact_surface_types():
    types = [
        Basic,
        Atom,
        AtomicExpr,
        Expr,
        Symbol,
        Dummy,
        Number,
        Integer,
        Rational,
        Float,
        ComplexInfinity,
        Add,
        Mul,
        Pow,
        Derivative,
        Zero,
        One,
        NegativeOne,
        Half,
        AppliedUndef,
        Application,
        Function,
    ]
    for name in ("Relational", "Eq", "Ne", "Lt", "Le", "Gt", "Ge", "_ExactDecimalFloat"):
        cls = globals().get(name)
        if cls is not None:
            types.append(cls)
    wild = sys.modules.get(__name__ + ".match")
    if wild is not None:
        types.append(wild.Wild)  # built-in pattern atom with a native name
    return tuple(types)


def _contains_opaque(value: Any) -> bool:
    # Numeric singleton construction precedes the complete class universe at
    # module import. No custom application can exist before Function does.
    if "Relational" not in globals():
        return False
    from ._opaque_arithmetic import contains_opaque

    return contains_opaque(value)


def _surface_arithmetic(operator, values, *, evaluate=True, cls=None):
    matrix_support = sys.modules.get("sympy.matrices.expressions._support")
    if matrix_support is not None:
        result = matrix_support.scalar_dispatch(operator, values, evaluate=evaluate)
        if result is not NotImplemented:
            return result
    if "Relational" not in globals():
        return None
    from ._opaque_arithmetic import arithmetic

    return arithmetic(operator, values, evaluate=evaluate, cls=cls)


def _retained_decimal_arithmetic(operator, values, *, operator_method=False):
    # Numeric singleton construction precedes retained Float admission. Load
    # this lane only once its original class/storage records are complete.
    if "_EVALF_OWNERS" not in globals():
        return None
    from ._decimal_arithmetic import UNHANDLED, arithmetic

    result = arithmetic(operator, values, operator_method=operator_method)
    return None if result is UNHANDLED else result


def _native_expr(value: Any):
    if isinstance(value, Basic):
        cls = type(value)
        exact_surface = any(cls is builtin for builtin in _exact_surface_types())
        function = any(base is Function for base in type.__dict__["__mro__"].__get__(cls))
        if not exact_surface and not function:
            raise NotImplementedError(
                "custom symbolic subclasses require a supervised Python override lane; "
                "the native fast path accepts exact built-in classes only"
            )
        if _contains_opaque(value):
            raise NotImplementedError(
                "opaque Python applications require a retained surface or supervised callback lane"
            )
        if not exact_surface and function:
            _require_closed_function_class(cls)
        native = (_function_capability_roster.native_value(value)
                  if _function_capability_roster is not None else value._value)
        return _require_closed_native_functions(native)
    if isinstance(value, _native.Expr):
        return _require_closed_native_functions(value)
    if isinstance(value, int):
        return _native.py_integer(value)
    if isinstance(value, float):
        return _float_intern(_ieee_bits(value))
    if isinstance(value, (tuple, list)):
        inner_items = [_wrap(_native_expr(item)) for item in value]
        tuple_str = f"Tuple({', '.join(str(i) for i in inner_items)})"
        return _require_closed_native_functions(_native.Expr(tuple_str))
    if isinstance(value, str):
        return _require_closed_native_functions(_native.Expr(value))
    raise TypeError(f"cannot convert {type(value).__name__} to native Expr")


def _dummy_intern_name(name: str, number: int) -> str:
    return f"{_DUMMY_PREFIX}_{number}_{name}"


def _parse_dummy_intern_name(name: str) -> tuple[int, str] | None:
    if not name.startswith(_DUMMY_PREFIX + "_"):
        return None
    rest = name[len(_DUMMY_PREFIX) + 1 :]
    parts = rest.split("_", 1)
    if len(parts) != 2:
        return None
    try:
        number = int(parts[0])
    except ValueError:
        return None
    return number, parts[1]


def _note_dummy_number(number: int) -> None:
    global _dummy_next
    if number >= _dummy_next:
        _dummy_next = number + 1


def _allocate_dummy_number() -> int:
    global _dummy_next
    number = _dummy_next
    _dummy_next += 1
    return number


def _dummy_integer_index(value: Any) -> int:
    """Admit built-in integer identity indices without consulting user code."""
    if type(value) in (int, bool):
        return int(value)
    # Symbolic Integer indices have a different equality identity from Python
    # ints in the pinned oracle; treating them as the same native index would
    # alias distinct Dummies. Their separate identity lane remains unsupported.
    raise TypeError("Dummy dummy_index must be a built-in integer")


def _symbol_from_intern_name(name: str) -> "Symbol":
    parsed = _parse_dummy_intern_name(name)
    if parsed is None:
        return Symbol(name)
    number, printed = parsed
    return Dummy._from_intern(printed, number)


def _canonical_assumption_value(value: Any) -> bool:
    """Semantic value of one declared assumption flag.

    Assumption facts participate in the typed identity, so equivalent
    spellings of the same declaration must produce identical facts:
    the pinned oracle treats `positive=1`, `positive=True` (and any other
    truthy spelling) as the same assumption, and likewise for falsy ones.
    Spelling-level digests would split equivalent declarations into
    distinct atoms (gate finding fra-j3y, fra-rc-lowering-gate-ba5).
    """
    return bool(value)


_DUMMY_SUPPORTED_ASSUMPTIONS = frozenset({
    "integer", "rational", "real", "complex", "positive", "negative",
    "zero", "nonzero", "nonnegative", "nonpositive", "even", "odd",
    "prime", "finite", "infinite", "commutative",
})


def _require_supported_dummy_assumptions(assumptions: dict[str, bool]) -> None:
    """Keep new Dummy declarations within the native arithmetic capabilities."""
    unsupported = assumptions.keys() - _DUMMY_SUPPORTED_ASSUMPTIONS
    if unsupported:
        raise NotImplementedError(
            f"unsupported Dummy assumptions: {', '.join(sorted(unsupported))}"
        )
    if assumptions.get("commutative") is False:
        raise NotImplementedError("noncommutative Dummy symbols are not supported")
    if assumptions.get("infinite") is True or assumptions.get("finite") is False:
        raise NotImplementedError("infinite Dummy symbols are not supported")


def _assumption_fact_value(value: Any) -> str:
    """Canonical spelling of one declared assumption value.

    Values are canonicalized to their semantic truth before they reach the
    typed identity, so `foo=True` and `foo=1` always collapse into one
    fact, and no spelled value can fork an identity.
    """
    return "True" if _canonical_assumption_value(value) else "False"


def _assumption_facts(symbol: "Symbol") -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted((str(key), _assumption_fact_value(value)) for key, value in symbol._assumptions.items())
    )


_binding_cache: dict[tuple[str, tuple[tuple[str, str], ...]], Any] = {}
_SURFACE_SYMBOL_SCOPE = "session"
_surface_symbols: "OrderedDict[tuple[str, str | None], Any]" = OrderedDict()


def _symbol_binding(symbol: "Symbol"):
    """Typed lowering handle for a surface symbol.

    The printed name is only a view: two symbols that render identically but
    declare different assumptions must not share a native atom. The name comes
    from lowering the symbol itself, so non-admitted subclasses refuse here
    (before any user override runs) and Dummy intern keys stay intact.
    """
    facts = _assumption_facts(symbol)
    name = str(_native_expr(symbol))
    key = (name, facts)
    binding = _binding_cache.get(key)
    if binding is None:
        binding = _native.SymbolBinding(name, list(facts))
        _binding_cache[key] = binding
    return binding


def _native_symbol_key(symbol: "Symbol") -> str:
    """Printed-name view for the remaining string-taking algorithm lanes.

    This is deliberately *not* semantic identity: lanes that still accept a
    name (polys, series, transforms, ODE helpers) remain name-keyed and cannot
    distinguish same-name symbols. Differentiation goes through
    :func:`_symbol_binding` instead, which carries the typed identity.
    """
    return str(_native_expr(symbol))


_FACT_NAMES = ("positive", "negative", "nonzero", "nonnegative", "nonpositive", "real", "integer")


def _symbol_facts(*exprs: Any) -> list:
    """Declared assumption facts of the free symbols of ``exprs``, keyed by
    the printed native name, for the native algorithm lanes' fact scope."""
    out: dict = {}
    for e in exprs:
        for sym in getattr(e, "free_symbols", ()) or ():
            if not isinstance(sym, Symbol):
                continue
            names = [n for n in _FACT_NAMES if getattr(sym, "is_" + n, None) is True]
            if names:
                out[_native_symbol_key(sym)] = names
    return list(out.items())


def _typed_symbol_facts(*exprs: Any) -> list:
    """Declared assumption facts of the free symbols of ``exprs``, keyed by
    their typed ``SymbolBinding`` so same-name symbols with distinct identities
    never collide."""
    out: dict = {}
    for e in exprs:
        for sym in getattr(e, "free_symbols", ()) or ():
            if not isinstance(sym, Symbol):
                continue
            names = [n for n in _FACT_NAMES if getattr(sym, "is_" + n, None) is True]
            if names:
                binding = _symbol_binding(sym)
                out[(binding.name, binding.identity_hex)] = (binding, names)
    return list(out.values())


def _surface_binding_key(binding: Any) -> tuple[str, str | None]:
    # Plain bindings have no semantic assumptions identity. Their constructor
    # and native projection can expose different placeholder digests, while
    # declared identities must retain their exact digest (including all zeroes).
    return binding.name, None if binding.plain else binding.identity_hex


def _register_surface_symbol(symbol: "Symbol", *, preserve_existing: bool = False) -> None:
    """Remember which Python object owns a typed symbol identity.

    Lifting returns this object rather than a fresh look-alike, so surface
    identity (`result.free_symbols() == {x}` and `x is ...`) survives a
    lower/diff/lift round trip.

    Memory contract (declared): the registry is durable for the session and
    keyed by typed identity `(name, identity_hex)` (None for plain bindings), so it grows with the
    number of *distinct declared identities*, exactly like the pinned
    oracle's own unbounded Symbol cache grows with distinct declarations.
    The previous 4096-entry LRU evicted the oldest declaration, after which
    lifting refused with "no registered surface object" and ``free_symbols``
    lost the declared object (gate finding fra-yzl,
    fra-rc-lowering-gate-ba5). A declared hard bound with Refused-on-bound
    semantics was rejected because refusing the 4097th declaration would
    itself diverge from the pinned oracle. Session-scoped budgets for
    controlled native lanes remain the declared resource contract
    (``_SURFACE_SYMBOL_SCOPE``); the shell registry is outside those
    budgets, like the oracle's cache.
    """
    binding = _symbol_binding(symbol)
    key = _surface_binding_key(binding)
    if preserve_existing:
        # A copied or reconstructed Dummy has the same semantic identity,
        # but must not replace the owner of an already lowered occurrence.
        _surface_symbols.setdefault(key, symbol)
    else:
        _surface_symbols[key] = symbol


def _symbol_from_binding(binding: Any) -> "Symbol":
    """Restore the declared surface object for a typed native binding."""
    registered = _surface_symbols.get(_surface_binding_key(binding))
    if registered is not None:
        return registered
    if binding.name.startswith("__fsymWild_"):
        from .match import _wild_from_native

        wild = _wild_from_native(binding.name)
        if wild is not None:
            return wild
    if binding.plain:
        return _symbol_from_intern_name(binding.name)
    raise NotImplementedError(
        "native result carries a symbol identity with no registered surface object"
    )


def _surface_symbol(native_value: Any) -> "Symbol":
    """Lift a native symbol atom back onto the registered surface object."""
    binding = getattr(native_value, "symbol_binding", None)
    if binding is None:
        return _symbol_from_intern_name(str(native_value))
    # Reuse the owner and its original native handle. Plain Symbols are
    # interned too; refreshing their handle during lifting mutates source
    # storage that active solvers have already snapshotted.
    return _symbol_from_binding(binding)


_known_functions: dict[str, type] = {}
_closed_function_classes: tuple[type, ...] | None = None
# Keep admission state distinct from the _function_capabilities submodule.
# Importing that module assigns a module attribute on this package.
_function_capability_roster = None
_builtin_free_symbol_readers = None
_missing_free_symbol_reader = object()


def _is_registered_function_class(cls) -> bool:
    classes = (_known_functions.values() if _closed_function_classes is None
               else _closed_function_classes)
    return any(cls is known for known in classes)


def _is_closed_function_class(cls) -> bool:
    if _function_capability_roster is None:
        return _is_registered_function_class(cls)
    return _function_capability_roster.is_current(cls)


def _require_closed_function_class(cls) -> None:
    if _function_capability_roster is not None:
        _function_capability_roster.require_class(cls)


def _require_default_function_identity() -> None:
    if _function_capability_roster is not None:
        _function_capability_roster.require_default_identity()


def _require_closed_native_function_tag(name) -> None:
    if _function_capability_roster is not None:
        _function_capability_roster.require_native_tag(name)


def _require_closed_native_functions(value):
    if _function_capability_roster is not None:
        _function_capability_roster.require_native(value)
    return value


def _builtin_free_symbol_readers_unchanged() -> bool:
    """Admit semantic child reads without changing native lowering rules."""
    from ._function_capabilities import _DICT, _MRO, _implementation

    if _builtin_free_symbol_readers is None:
        return False
    try:
        for owner, recorded_mro, expected in _builtin_free_symbol_readers:
            current_mro = _MRO.__get__(owner)
            if (len(current_mro) != len(recorded_mro)
                    or any(a is not b for a, b in zip(current_mro, recorded_mro))):
                return False
            current = _implementation(
                _DICT.__get__(owner).get("free_symbols", _missing_free_symbol_reader)
            )
            if (len(current) != len(expected)
                    or any(a is not b for a, b in zip(current, expected))):
                return False
    except ValueError:
        return False
    return True


def _freeze_builtin_function_classes() -> None:
    """Seal the classes imported by the package, before user extensions run."""
    global _closed_function_classes, _function_capability_roster, _builtin_free_symbol_readers
    if _closed_function_classes is None:
        from ._function_capabilities import FunctionCapabilities, _DICT, _MRO, _implementation
        from ..logic.boolalg import (
            And, BooleanFalse, BooleanTrue, Equivalent, Implies, Not, Or, Xor,
        )

        _closed_function_classes = tuple(_known_functions.values())
        _function_capability_roster = FunctionCapabilities(
            _closed_function_classes, _native.Expr, Basic.__dict__["_value"], Function
        )
        # A separate record gates only Piecewise-aware child symbol reads.
        # Changed properties keep the old native binding path; they do not
        # make native admission fall through to user Python properties.
        owners = []
        for cls in (*_exact_surface_types(), *_closed_function_classes,
                    And, BooleanFalse, BooleanTrue, Equivalent, Implies, Not, Or, Xor):
            for owner in _MRO.__get__(cls):
                if not any(owner is previous for previous in owners):
                    owners.append(owner)
        _builtin_free_symbol_readers = tuple(
            (owner, _MRO.__get__(owner), _implementation(
                _DICT.__get__(owner).get("free_symbols", _missing_free_symbol_reader)
            )) for owner in owners
        )
_user_functions: weakref.WeakValueDictionary[str, type] = weakref.WeakValueDictionary()


def _lookup_known_function(name: str) -> type | None:
    root_type = _bound_algebraic_root_type
    if root_type is not None and name == root_type.__name__:
        return root_type
    known = _known_functions.get(name)
    if known is not None and _is_registered_function_class(known):
        # Native intrinsic tags denote the registered built-in class. A user
        # class with the same spelling must not capture lifted native nodes.
        # This also applies to built-ins with a Python-owned implementation,
        # such as erf/erfc. Exact capability checks still reject changed classes.
        return known
    cls = _user_functions.get(name)
    if cls is not None:
        return cls
    return _known_functions.get(name)


def _wrap(value: Any) -> "Basic":
    if isinstance(value, Basic):
        return value
    if not isinstance(value, _native.Expr):
        raise TypeError(f"native expression required, got {type(value).__name__}")
    if value.func_name == "Symbol":
        parsed = _parse_dummy_intern_name(str(value))
        if parsed is not None:
            # A Dummy's intern index is its native identity, but constructing
            # another equal Dummy would lose the original Python object.
            # Consult the same typed registry used for ordinary symbols.
            binding = getattr(value, "symbol_binding", None)
            if binding is not None:
                return _symbol_from_binding(binding)
            number, name = parsed
            return Dummy._from_intern(name, number, value)
        text = str(value)
        if text.startswith("__fsymWild_"):
            from .match import _wild_from_native

            wild = _wild_from_native(text)
            if wild is not None:
                return wild
        return _surface_symbol(value)
    if value.func_name == "Constant":
        if str(value) == "zoo":
            return zoo
        if str(value) == "nan" and (singleton := globals().get("nan")) is not None:
            return singleton
        return Expr(str(value))
    if value.func_name == _FLOAT_INTERN:
        return Float._from_native(value)
    cls = {
        "Symbol": Symbol,
        "Integer": Integer,
        "Rational": Rational,
        "Add": Add,
        "Mul": Mul,
        "Pow": Pow,
        "Derivative": Derivative,
        "diff": Derivative,
        "Eq": Eq,
        "Ne": Ne,
        "Lt": Lt,
        "Le": Le,
        "Gt": Gt,
        "Ge": Ge,
        "Equality": Eq,
        "Unequality": Ne,
        "StrictLessThan": Lt,
        "LessThan": Le,
        "StrictGreaterThan": Gt,
        "GreaterThan": Ge,
        "Constant": Expr,
    }.get(value.func_name)
    if cls is None:
        if value.func_name == "Piecewise":
            from ..functions.elementary.piecewise import Piecewise

            # Native branch tuples belong to this built-in surface, never a
            # user class which happens to reuse its spelling.
            return Piecewise._from_native(value)
        func_cls = _lookup_known_function(value.func_name)
        if func_cls is None:
            func_cls = Function(value.func_name)
        obj = object.__new__(func_cls)
        Basic.__dict__["_value"].__set__(obj, value)
        if not issubclass(func_cls, _NativeFunction):
            # Opaque applications own their surface arguments: Basic.args
            # deliberately cannot recover them through native admission.
            # Write the actual slots without constructors or user setters.
            Function.__dict__["_args"].__set__(obj, tuple(_wrap(a) for a in value.args))
        return obj
    obj = object.__new__(cls)
    obj._value = value
    if cls is Integer:
        # Native-recovered integers route to the same singletons the
        # constructors produce (bead fra-shell-number-canonical-construction-qf6).
        p = obj.p
        if p == 0:
            return _ZERO
        if p == 1:
            return _ONE
        if p == -1:
            return _NEGATIVE_ONE
    if cls is Rational and obj.p == 1 and obj.q == 2:
        # Native Rational(1, 2) is the Half singleton for the surface
        # (oracle func parity; printer-parity bead qxr).
        return _HALF
    return obj


def _parse_result(value: str) -> "Expr":
    return _fold_floats(_wrap(_native.Expr(value)))


def _lift_builtin_result(value: Any) -> "Basic":
    """Lift evaluated arithmetic through shell constructors, without parsing.

    Native algorithm ordering is not the Python Add/Mul argument-order
    contract. Reconstruct only known arithmetic nodes; never invoke an
    arbitrary Function subclass constructor or hook during lifting.
    """
    if value.func_name == "Piecewise":
        # Rehydrate native Tuple(expr, condition) branches together. A generic
        # function lift would create an opaque Tuple application and then try
        # to lower it again, crossing the closed-source boundary needlessly.
        return _wrap(value)
    if value.func_name == "Heaviside":
        from ..functions.special.delta_functions import Heaviside

        # Native output must use the actual registered built-in constructor,
        # including its proved shell sign facts. Never invoke a replacement
        # class or a modified implementation merely because its name matches.
        if _known_functions.get("Heaviside") is not Heaviside:
            raise NotImplementedError("Heaviside lifting requires its registered built-in class")
        _require_closed_function_class(Heaviside)
        return Heaviside(*(_lift_builtin_result(arg) for arg in value.args))
    constructor = {"Add": Add, "Mul": Mul, "Pow": Pow}.get(value.func_name)
    if constructor is not None:
        return constructor(*(_lift_builtin_result(arg) for arg in value.args))
    if value.args and value.func_name not in (
        "Symbol",
        "Integer",
        "Rational",
        "Constant",
        "Derivative",
        "diff",
        _FLOAT_INTERN,
    ):
        lifted_args = [_native_expr(_lift_builtin_result(arg)) for arg in value.args]
        evaluated = _native.py_eval_function(value.func_name, lifted_args)
        if evaluated is not None:
            return _lift_builtin_result(evaluated)
        rebuilt = _native.py_function(value.func_name, *lifted_args)
        return _wrap(rebuilt)
    return _wrap(value)


def _lift_native_result(value: Any, *sources: Any) -> "Basic":
    for src in sources:
        if isinstance(src, Symbol):
            _register_surface_symbol(src)
        else:
            for sym in getattr(src, "free_symbols", ()) or ():
                if isinstance(sym, Symbol):
                    _register_surface_symbol(sym)
    return _fold_floats(_lift_builtin_result(value))


def _restore_nary(cls, args):
    # Oracle-pinned (SymPy 1.14.0, Add(x, x, evaluate=False) probed):
    # unpickling reconstructs through normal evaluation - the round trip
    # re-canonicalizes held composites (args (x, x) -> (2*x,)).
    return cls(*args)


def _restore_pow(cls, base, exponent):
    return cls(base, exponent, evaluate=False)


def _is_sympy_operand(value: Any) -> bool:
    """True for objects that are themselves SymPy-surface values (shell
    expressions, matrices, ...) — their reflected operators deserve a
    NotImplemented round-trip instead of a hard TypeError (finding 4)."""
    if isinstance(value, Basic):
        return True
    # A retained matrix deliberately raises on _native when its cells cannot
    # lower. Recognize its base class without probing that guarded property,
    # so a scalar can defer to the matrix's reflected operator.
    package = __package__.rsplit(".", 1)[0]
    matrix_module = sys.modules.get(f"{package}.matrices.dense")
    matrix_base = vars(matrix_module).get("MatrixBase") if matrix_module is not None else None
    if matrix_base is not None and isinstance(value, matrix_base):
        return True
    return hasattr(value, "_value") or hasattr(value, "_native")


def _admitted_exact_int(value: Any) -> int | None:
    """Non-raising exact-integer probe for construction folds (returns None
    for anything that is not a shell Integer or a built-in int)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Integer):
        return int(value.p)
    if isinstance(value, int):
        return value
    return None

def _ieee_bits(value: float) -> int:
    return int.from_bytes(struct.pack(">d", value), "big")


def _bits_to_float(bits: int) -> float:
    value = int(bits)
    if value < 0 or value >= 1 << 64:
        raise ValueError("malformed Float intern encoding")
    return struct.unpack(">d", value.to_bytes(8, "big"))[0]


def _float_intern(bits: int):
    return _native.py_function(_FLOAT_INTERN, _native.py_integer(bits))


def _admitted_python_float(value: Any) -> float:
    """Pinned built-in conversions without invoking user ``__float__`` hooks."""
    if type(value) is float:
        return value
    if type(value) is bool:
        return 1.0 if value else 0.0
    if type(value) is int:
        return float(value)
    if type(value) is str:
        return float(value)
    if type(value) in (Integer, Zero, One, NegativeOne):
        return float(value.p)
    if type(value) in (Rational, Half):
        return value.p / value.q
    if type(value) is Float:
        return value._as_python_float()
    raise TypeError("admitted built-in number, Integer, Rational, or Float required")


def _maybe_python_float(value: Any) -> float | None:
    try:
        return _admitted_python_float(value)
    except (TypeError, ValueError, OverflowError):
        return None

def _exact_ratio(value: Any) -> tuple[int, int] | None:
    """Canonical (p, q) for admitted numeric atoms. Non-finite floats are None."""
    if type(value) is Zero:
        return 0, 1
    if type(value) is bool:
        return (1 if value else 0), 1
    if type(value) is int:
        return value, 1
    if type(value) in (Integer, One, NegativeOne):
        return value.p, 1
    if type(value) in (Rational, Half):
        return value.p, value.q
    if type(value) is float:
        try:
            return value.as_integer_ratio()
        except (OverflowError, ValueError):
            return None
    if type(value) is Float:
        try:
            return value._as_python_float().as_integer_ratio()
        except (OverflowError, ValueError):
            return None
    if type(value) is Mul:
        cur_p, cur_q = 1, 1
        for a in value.args:
            r = _exact_ratio(a)
            if r is None:
                return None
            cur_p *= r[0]
            cur_q *= r[1]
        return cur_p, cur_q
    if type(value) is Add:
        cur_p, cur_q = 0, 1
        for a in value.args:
            r = _exact_ratio(a)
            if r is None:
                return None
            cur_p = cur_p * r[1] + r[0] * cur_q
            cur_q = cur_q * r[1]
            g = math.gcd(abs(cur_p), abs(cur_q))
            if g > 1:
                cur_p //= g
                cur_q //= g
        return cur_p, cur_q
    if type(value) is Pow:
        args = getattr(value, "args", ())
        if len(args) == 2:
            r_base = _exact_ratio(args[0])
            r_exp = _exact_ratio(args[1])
            if r_base is not None and r_exp is not None and r_exp[1] == 1:
                e = r_exp[0]
                if -100 <= e <= 100:
                    if e >= 0:
                        return r_base[0] ** e, r_base[1] ** e
                    elif r_base[0] != 0:
                        return r_base[1] ** (-e), r_base[0] ** (-e)
    return None


def _is_imaginary_unit(value: Any) -> bool:
    # The current shell stores constants as exact Expr objects. A Symbol or
    # custom printer spelling "I" does not establish constant identity.
    return type(value) is Expr and value == I


def _is_numeric_coeff(value: Any, rational: bool) -> bool:
    # Singleton numbers have their own exact classes. Do not replace this
    # admission list with isinstance: arbitrary subclasses stay opaque.
    if type(value) in (Integer, Rational, Zero, One, NegativeOne, Half):
        return True
    return (not rational) and type(value) is Float


def _combine_mul(factors: list["Expr"]) -> "Expr":
    if not factors:
        return Integer(1)
    if len(factors) == 1:
        return factors[0]
    return Mul(*factors)


def _combine_add(terms: list["Expr"]) -> "Expr":
    if not terms:
        return Integer(0)
    if len(terms) == 1:
        return terms[0]
    return Add(*terms)


def _raise_integer_power(base: "Expr", power: int) -> "Expr":
    """Raise a split numerator/denominator. Fold ±1 and 0 so we don't emit 1**n."""
    if power == 1:
        return base
    if type(base) is Integer:
        value = base.p
        if value == 0:
            return Integer(0)
        if value == 1:
            return Integer(1)
        if value == -1:
            return Integer(-1 if power % 2 else 1)
    return base**power


def _unsigned_term(term: "Expr") -> tuple["Expr", int]:
    """Peel a numeric leading minus. Returns (unsigned term, +1/-1)."""
    coeff, rest = term.as_coeff_Mul(rational=False)
    ratio = _exact_ratio(coeff)
    if ratio is None:
        return term, 1
    numer, denom = ratio
    if numer == 0:
        return term, 1
    if (numer < 0) == (denom < 0):
        return term, 1
    abs_numer, abs_denom = abs(numer), abs(denom)
    if type(coeff) is Float:
        positive: Expr = Float(abs(coeff._as_python_float()))
    elif type(coeff) is Integer or abs_denom == 1:
        positive = Integer(abs_numer)
    else:
        positive = Rational(abs_numer, abs_denom)
    if rest == Integer(1):
        return positive, -1
    if positive == Integer(1):
        return rest, -1
    return positive * rest, -1


def _add_tie_term_key(term: "Expr") -> tuple:
    """Term key emulating the pinned SymPy 1.14 tie-break ordering.

    Upstream resolves Add sign ties through sort_key() whose term order flows
    through as_terms()/monomial-key: degree DESCENDING, then generator names
    ascending, numeric coefficient (sign) last. Validated against the pinned
    oracle on: x-1, 1-x, x-y, y-x, 3-sqrt(2), -3+sqrt(2), x-sqrt(2),
    sqrt(2)-x, x-3, 3-x.
    """
    if isinstance(term, Number):
        ratio = _exact_ratio(term)
        coeff = Fraction(ratio[0], ratio[1]) if ratio else Fraction(0)
        return (0, (), coeff)
    if type(term) is Symbol or type(term) is Dummy:
        return (1, (term.name,), Fraction(1))
    if type(term) is Pow:
        base, exp = term.as_base_exp()
        base_degree, base_names, _ = _add_tie_term_key(base)
        exp_ratio = _exact_ratio(exp) if isinstance(exp, Number) else None
        degree = base_degree + (exp_ratio[0] // exp_ratio[1] if exp_ratio and exp_ratio[1] != 0 else 0)
        return (degree, base_names + (str(exp),), Fraction(1))
    if type(term) is Mul:
        coeff = Fraction(1)
        degree = 0
        names: tuple[str, ...] = ()
        for a in term.args:
            if isinstance(a, Number):
                r = _exact_ratio(a)
                if r:
                    coeff *= Fraction(r[0], r[1])
            else:
                d, nm, c = _add_tie_term_key(a)
                degree += d
                names += nm
                coeff *= c
        return (degree, names, coeff)
    return (1, (str(term),), Fraction(1))

def _add_tie_less(expr: "Expr") -> bool:
    """bool(expr.sort_key() < (-expr).sort_key()) as the pinned oracle computes it."""
    negated = Add(*(-arg for arg in expr.args))
    self_keys = sorted((-k[0], k[1], k[2]) for k in (_add_tie_term_key(a) for a in expr.args))
    neg_keys = sorted((-k[0], k[1], k[2]) for k in (_add_tie_term_key(a) for a in negated.args))
    return self_keys < neg_keys


def _number_is_extended_negative(n: "Expr") -> bool:
    """SymPy 1.14 Number.is_extended_negative semantics for concrete numbers.

    Rational keeps canonical q > 0, so p < 0 decides; Float follows binary64
    comparison (so -0.0 is not negative, matching upstream).
    """
    if type(n) is Float:
        return n._as_python_float() < 0.0
    if isinstance(n, Rational):
        return n.p < 0
    return False


def _exact_integer_argument(value: Any) -> int:
    """Apply the pinned built-in conversions without invoking user hooks."""
    if type(value) is int:
        return value
    if type(value) is bool:
        return 1 if value else 0
    if type(value) is float:
        return int(value)
    if type(value) is str:
        return int(value)
    if type(value) in (Integer, Zero, One, NegativeOne):
        return value.p
    if type(value) in (Rational, Half):
        return int(value)
    if type(value) is Float:
        return int(value._as_python_float())
    if type(value) is globals().get("_ExactDecimalFloat"):
        from ._decimal_arithmetic import truncate

        return truncate(value)
    raise TypeError("admitted built-in number or Integer required")


def _exact_rational_argument(value: Any) -> tuple[int, int]:
    """Return an exact ratio for admitted built-ins and exact shell numbers."""
    if type(value) is str:
        # Parse decimal/scientific literals exactly, never through binary64 or
        # expression evaluation. Each constructor argument has its own ratio.
        if value.count("/") > 1:
            raise TypeError(f"invalid input: {value}")
        text = value.replace(" ", "")
        if "/" in text:
            numerator, denominator = text.rsplit("/", 1)
            ratio = Fraction(numerator) / Fraction(denominator)
        else:
            try:
                ratio = Fraction(text)
            except ValueError:
                raise TypeError(f"invalid input: {text}") from None
        return ratio.numerator, ratio.denominator
    if type(value) is int:
        return value, 1
    if type(value) is bool:
        return (1 if value else 0), 1
    if type(value) is float:
        return value.as_integer_ratio()
    if type(value) is Float:
        binary_value = value._as_python_float()
        if math.isfinite(binary_value):
            return binary_value.as_integer_ratio()
    if type(value) in (Integer, Zero, One, NegativeOne):
        return value.p, 1
    if type(value) in (Rational, Half):
        return value.p, value.q
    raise TypeError("exact built-in number, Integer, or Rational required")


def _literal_product_is_nan(values) -> bool:
    """Fold admitted exact literals only, leaving raw source trees intact.

    Native products preserve pole obligations. Evaluated Python arithmetic
    gives explicit zero/infinity products the profile's NaN singleton, while
    symbolic, held and opaque operands retain their existing paths.
    """
    zero = infinite = undefined = False
    for value in values:
        if value.is_integer:
            zero = zero or value == _native.py_integer(0)
        elif value.is_rational:
            zero = zero or value == _native.py_rational(0, 1)
        elif value.func_name == "Constant":
            literal = str(value)
            if literal not in ("pi", "E", "I", "oo", "-oo", "zoo", "nan"):
                return False
            infinite = infinite or literal in ("oo", "-oo", "zoo")
            undefined = undefined or literal == "nan"
        else:
            return False
    return undefined or (zero and infinite)


class Basic:
    """Base class for all SymPy objects in the compatibility shell."""

    is_Integer = False

    __slots__ = ("_value", "_struct_args", "_surface_args")

    def __new__(cls, *args: Any, **kwargs: Any):
        # Oracle-pinned (SymPy 1.14.0 Basic.__new__): arbitrary user
        # subclasses construct with structural args - V(x, 2) stores
        # (x, 2), driving args/func/printers/eq/hash/copy/pickle
        # generically. Native-backed shell types define their own
        # __new__, so this path only activates for user subclasses.
        mod = getattr(cls, "__module__", "") or ""
        if not mod.startswith("sympy"):
            # User-defined subclass (any module outside the shell package):
            # structural args semantics, mirroring upstream Basic.__new__.
            obj = object.__new__(cls)
            obj._struct_args = args
            return obj
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any):
        if getattr(self, "_struct_args", None) is not None:
            return  # structural subclass: no native handle, args drive all
        src = args[0] if args else None
        if isinstance(src, Basic):
            self._value = src._value
        elif isinstance(src, _native.Expr):
            self._value = src
        elif src is None or isinstance(src, str):
            self._value = _native.Expr(src)
        else:
            self._value = _native_expr(src)

    def __bool__(self) -> bool:
        # SymPy 1.14.0: bool(expr) is False only when the expression is
        # *definitely* zero; unknown (None) stays truthy (finding 5).
        is_zero = getattr(self, "is_zero", None)
        return is_zero is not True

    @property
    def args(self) -> tuple["Basic", ...]:
        try:
            return Basic.__dict__["_surface_args"].__get__(self, Basic)
        except AttributeError:
            pass
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            return struct_args
        try:
            return tuple(_wrap(arg) for arg in _native_expr(self).args)
        except (NotImplementedError, TypeError):
            return ()

    @property
    def func(self):
        if _contains_opaque(self):
            return type(self)
        if type(self) not in _exact_surface_types():
            return type(self)
        return type(_wrap(self._value))

    @property
    def free_symbols(self) -> set["Symbol"]:
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            # Oracle parity: union over ALL args - non-Basic args raise
            # AttributeError exactly as upstream's Basic.free_symbols does
            # (V(x, 2).free_symbols -> 'int' object has no attribute
            # 'free_symbols').
            syms: set[Symbol] = set()
            for a in struct_args:
                syms |= a.free_symbols
            return syms
        if _bound_algebraic_root_type is not None and _tree_has_bound_algebraic_root(self):
            # The same symbol can be bound inside one root and free outside
            # it. Subtracting a root's generator from a native symbol set
            # would therefore be incorrect; respect each child's binding.
            syms: set[Symbol] = set()
            for arg in self.args:
                syms.update(arg.free_symbols)
            return syms
        try:
            native = _native_expr(self)
            cls = type(self)
            if native.has_function("Piecewise") and (
                cls is Add or cls is Mul or cls is Pow
                or _is_closed_function_class(cls)
            ) and _builtin_free_symbol_readers_unchanged():
                # Piecewise's default condition has a native symbol marker.
                # Only its semantic branch children distinguish that marker
                # from a genuine Symbol("True") in a value or condition.
                from ._opaque_arithmetic import stored_args

                children = stored_args(self)
                if children is None:
                    children = tuple(_wrap(arg) for arg in native.args)
                # A legacy native function tag may lift to a custom owner.
                # Keep such objects on the existing native-symbol path,
                # without introducing calls to their Python properties.
                if not any(_contains_opaque(arg) for arg in children):
                    syms: set[Symbol] = set()
                    for arg in children:
                        syms.update(arg.free_symbols)
                    return syms
            return {
                _symbol_from_binding(binding)
                for binding in native.free_symbol_bindings
            }
        except (NotImplementedError, TypeError):
            syms: set[Symbol] = set()
            for arg in self.args:
                if hasattr(arg, "free_symbols"):
                    syms.update(arg.free_symbols)
            return syms

    # Pattern matching, structural replacement and decompositions
    # (upstream Basic/Expr API; implemented in sympy.core.match).
    def match(self, pattern: Any, old: bool = False) -> Any:
        from .match import match as _m

        return _m(self, pattern, old)

    def replace(self, query: Any, value: Any, map: bool = False, simultaneous: bool = True, exact: Any = None) -> Any:
        from .match import replace as _r

        return _r(self, query, value, map=map, simultaneous=simultaneous, exact=exact)

    def find(self, query: Any, group: bool = False) -> Any:
        from .match import find as _f

        return _f(self, query, group)

    def count(self, query: Any) -> int:
        from .match import count as _c

        return _c(self, query)

    def as_independent(self, *deps: Any, **hint: Any) -> tuple:
        from .match import as_independent as _ai

        return _ai(self, *deps, **hint)

    def as_coefficients_dict(self, *syms: Any) -> Any:
        from .match import as_coefficients_dict as _acd

        return _acd(self, *syms)

    def as_coeff_mul(self, *deps: Any, **kwargs: Any) -> tuple:
        from .match import as_coeff_mul as _acm

        return _acm(self, *deps)

    def as_coeff_add(self, *deps: Any) -> tuple:
        from .match import as_coeff_add as _aca

        return _aca(self, *deps)

    def is_polynomial(self, *syms: Any) -> bool:
        from .match import is_polynomial as _ip

        return _ip(self, *syms)

    def is_rational_function(self, *syms: Any) -> bool:
        from .match import is_rational_function as _irf

        return _irf(self, *syms)

    def as_poly(self, *gens: Any, **args: Any) -> Any:
        from ..polys.polytools import Poly as _Poly

        try:
            return _Poly(self, *gens, **args)
        except Exception:
            return None

    @property
    def is_Symbol(self) -> bool:
        return isinstance(self, Symbol)

    @property
    def is_Function(self) -> bool:
        return isinstance(self, Function)

    @property
    def is_Number(self) -> bool:
        return isinstance(self, (Rational, Float))

    @property
    def is_Wild(self) -> bool:
        return False

    def has(self, *patterns: Any) -> bool:
        """Test structural containment of any expression or symbolic class.

        The shell graph is authoritative here: held arguments, bound symbols,
        and distinct Python function classes must survive the query. This is
        neither a free-symbol query nor a test of mathematical equivalence.
        """
        if not patterns:
            return False
        classes = []
        expressions = set()
        for pattern in patterns:
            if isinstance(pattern, type) and issubclass(pattern, Basic):
                classes.append(pattern)
                continue
            if not isinstance(pattern, Basic):
                # Upstream uses strict sympification here. In particular a
                # string is not a parsed expression, nor is a list an OR of
                # its members. The shell's general sympify accepts both.
                if isinstance(pattern, (str, bytes, bytearray, list, dict, set)):
                    continue
                if isinstance(pattern, bool):
                    from ..logic.boolalg import false, true

                    pattern = true if pattern else false
                elif type(pattern) is Fraction:
                    pattern = Rational(pattern.numerator, pattern.denominator)
                elif type(pattern) is tuple:
                    pattern = Tuple(*pattern)
                elif type(pattern) is int or type(pattern) is float:
                    pattern = sympify(pattern, strict=True)
                else:
                    active = _active_callback_session()
                    request = (contextlib.nullcontext(active) if active is not None
                               else supervised_callback_session())
                    with request as session:
                        def convert(value):
                            try:
                                converter = getattr(value, "_sympy_", None)
                                result = (value._sympy_() if converter is not None
                                          else sympify(value, strict=True))
                                return True, result
                            except SympifyError:
                                # Unsupported patterns are normal query misses,
                                # not a failed effect that poisons the request.
                                return False, None

                        admitted, pattern = session.invoke_fresh(
                            "has.sympify", f"has-pattern:{id(pattern)}",
                            _expr_node_count(pattern), convert, (pattern,),
                            _expr_node_count,
                        )
                    if not admitted:
                        continue
            # Preserve the profile's failure for an unhashable symbolic
            # pattern instead of silently treating it as absent.
            expressions.add(pattern)

        types = tuple(classes)
        nodes = [self]
        for node in nodes:
            _charge_nested_if_active()
            if node in expressions or isinstance(node, types):
                return True
            nodes.extend(node.args)

        # Add/Mul have exact argument-containment matchers. User matchers
        # remain Python behavior and run in one supervised request; they do
        # not gain native mathematical or proof authority.
        from inspect import getattr_static

        for pattern in expressions:
            definition = getattr_static(pattern, "_has_matcher", None)
            if (definition is None
                    and any(type(pattern) is cls for cls in _exact_surface_types())):
                continue
            owner = type(pattern)
            native_matcher = (
                (owner is Add or owner is Mul)
                and definition is _ASSOC_HAS_MATCHER
                and _ASSOC_HAS_MATCHER.__code__ is _ASSOC_HAS_MATCHER_CODE
                and not _contains_opaque(pattern)
                and all(type(node) is owner and not _contains_opaque(node)
                        for node in nodes if isinstance(node, owner))
            )
            if native_matcher:
                match = _ASSOC_HAS_MATCHER(pattern)
                for node in nodes:
                    _charge_nested_if_active()
                    if match(node):
                        return True
                continue
            active = _active_callback_session()
            request = (contextlib.nullcontext(active) if active is not None
                       else supervised_callback_session())
            with request as session:
                key = f"has-matcher:{id(pattern)}"

                def make_matcher():
                    # Descriptor lookup is itself user code. Keep both the
                    # profile's presence check and factory call supervised.
                    if not hasattr(pattern, "_has_matcher"):
                        return False, None
                    return True, pattern._has_matcher()

                found, match = session.invoke_fresh(
                    "_has_matcher", key, _expr_node_count(pattern),
                    make_matcher, (), _expr_node_count,
                )
                if not found:
                    continue

                def matches(node):
                    # An arbitrary predicate's __bool__ is also an effect.
                    return bool(match(node))

                for node in nodes:
                    if session.invoke_fresh(
                        "_has_matcher.match", key,
                        _expr_node_count(pattern) + _expr_node_count(node),
                        matches, (node,), _expr_node_count,
                    ):
                        return True
        return False

    def subs(self, *args: Any, **kwargs: Any) -> "Basic":
        matrix_support = sys.modules.get("sympy.matrices.expressions._support")
        if matrix_support is not None and matrix_support.contains_elements(self):
            return matrix_support.substitution(self, args, kwargs)
        simultaneous = bool(kwargs.pop("simultaneous", False))
        if len(args) == 1:
            sequence = args[0]
            unordered = False
            if isinstance(sequence, dict):
                items = list(sequence.items())
                unordered = True
            elif isinstance(sequence, (list, tuple)):
                items = list(sequence)
            else:
                raise ValueError("subs requires a dict, sequence of pairs, or (old, new)")
            normalized_items = []
            for old, new in items:
                old_s = Symbol(old) if isinstance(old, str) else (old if isinstance(old, Basic) else sympify(old))
                new_s = new if isinstance(new, Basic) else sympify(new)
                if not _aresame_surface(old_s, new_s):
                    normalized_items.append((old_s, new_s))
            if unordered:
                seq_dict = dict(normalized_items)
                ordered_keys = sorted(
                    seq_dict.keys(),
                    key=lambda k: (-_expr_node_count(k), k.sort_key() if hasattr(k, "sort_key") else str(k)),
                )
                normalized_items = [(k, seq_dict[k]) for k in ordered_keys]
            if simultaneous:
                # A compound placeholder records evaluation at a replaced
                # coordinate instead of renaming that coordinate in a binder.
                # Restore all placeholders structurally in one pass so a
                # replacement cannot be consumed by a later substitution.
                marker = Dummy("subs_marker")
                replacements = {marker: _ONE}
                cur = self
                for idx, (old_s, new_s) in enumerate(normalized_items):
                    d = Dummy(f"subs_d_{idx}")
                    replacements[d] = new_s
                    cur = cur.subs(old_s, d * marker)
                cur = cur.xreplace(replacements)
            else:
                cur = self
                for old_s, new_s in normalized_items:
                    cur = cur.subs(old_s, new_s)
            if kwargs:
                for k, v in kwargs.items():
                    cur = cur.subs(Symbol(k), v)
            return cur
        elif len(args) == 2:
            old, new = args
            old_s = Symbol(old) if isinstance(old, str) else (old if isinstance(old, Basic) else sympify(old))
            new_s = new if isinstance(new, Basic) else sympify(new)
            retained = tuple(_contains_opaque(value) for value in (self, old_s, new_s))
            # A Boolean replacement has a Python identity even though the
            # native condition protocol uses plain True/False symbol atoms.
            # Preserve that distinction when a nested Piecewise owns the guard.
            from ..logic.boolalg import BooleanFalse, BooleanTrue
            boolean_replacement = type(new_s) is BooleanTrue or type(new_s) is BooleanFalse
            if (boolean_replacement and not retained[0] and not retained[1]
                    and Basic.__dict__["_value"].__get__(self, Basic).has_function("Piecewise")):
                _charge_nested_if_active(_expr_node_count(self))
                res = _subs_supervised(self, old_s, new_s)
            elif any(retained):
                from ._surface_transforms import substitute

                res = substitute(self, old_s, new_s)
            elif (_tree_requires_supervised_subs(self)
                  or _substitution_contains_decimal(self, old_s, new_s)):
                _charge_nested_if_active(_expr_node_count(self))
                res = _subs_supervised(self, old_s, new_s)
            else:
                _charge_nested_if_active(_expr_node_count(self))
                try:
                    res = _wrap(_native_expr(self).subs(_native_expr(old_s), _native_expr(new_s)))
                except (NotImplementedError, TypeError):
                    res = _subs_supervised(self, old_s, new_s)
            if kwargs:
                for k, v in kwargs.items():
                    res = res.subs(Symbol(k), v)
            return res
        elif len(args) == 0 and kwargs:
            cur = self
            for k, v in kwargs.items():
                cur = cur.subs(Symbol(k), v)
            return cur
        else:
            raise TypeError(f"subs takes 1 or 2 positional arguments, got {len(args)}")

    def evalf(self, n: int = 15, *, budget: Any = None) -> "Basic":
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        new_args = [a.evalf(n) if hasattr(a, "evalf") else a for a in self.args]
        return self.func(*new_args)

    def n(self, n: int = 15, *, budget: Any = None) -> "Basic":
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        return self.evalf(n=n)

    def atoms(self, *types: type) -> set["Basic"]:
        """Collect subexpressions. With no types, only atoms (empty args)."""
        found: set[Basic] = set()
        stack = [self]
        while stack:
            node = stack.pop()
            if not isinstance(node, Basic):
                continue
            args = node.args
            if types:
                if isinstance(node, types):
                    found.add(node)
                stack.extend(args)
                continue
            if args:
                stack.extend(args)
            else:
                found.add(node)
        return found

    def doit(self, **hints: Any) -> "Basic":
        """Evaluate held constructors one layer. Derivative evaluates; relationals stay held."""
        if type(self) is Derivative:
            args = self.args
            if len(args) < 2:
                return self
            return diff(args[0], *args[1:])
        if type(self).__name__ == "Integral" and hasattr(self, "doit"):
            return self.doit(**hints)
        func_name = getattr(self.func, "__name__", None) or getattr(self.func, "name", None) or str(self.func)
        if func_name == "diff":
            args = self.args
            if len(args) >= 2:
                res = args[0].doit(**hints) if isinstance(args[0], Basic) else args[0]
                for v in args[1:]:
                    res = diff(res, v)
                return res
        if isinstance(self, Relational) or not self.args:
            return self
        new_args = tuple(arg.doit(**hints) if isinstance(arg, Basic) else arg for arg in self.args)
        if new_args == self.args and not hasattr(self, "_args"):
            # Held wrappers (evaluate=False) always evaluate through
            # construction on doit (oracle: doit(Add(y, x, evaluate=False))
            # -> canonical Add(x, y); doit(Add(x, x, evaluate=False)) -> 2*x).
            return self
        return self.func(*new_args)

    def xreplace(self, rule: Any) -> "Basic":
        """Replace exact nodes. Unlike ``subs``, this does not rewrite algebraically."""
        matrix_support = sys.modules.get("sympy.matrices.expressions._support")
        if matrix_support is not None and matrix_support.contains_elements(self):
            return matrix_support.substitution(self, (rule,), {}, exact=True)
        from ._surface_transforms import xreplace

        return xreplace(self, rule)

    def _repr_latex_(self) -> str:
        if _contains_opaque(self):
            from ..printing.latex import latex

            return "$" + latex(self) + "$"
        return self._value._repr_latex_()

    def pretty(self) -> str:
        return "\n".join(_ascii_pretty_lines(self))

    def __str__(self) -> str:
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            # Oracle: custom subclass str is generic over structural args
            # (V(x, 2) -> 'V(x, 2)').
            return f"{type(self).__name__}({', '.join(str(a) for a in struct_args)})"
        # SymPy 1.14.0 plain str printer (printer-parity bead qxr): Python
        # rendering over wrapped args; the native Display wraps every Add in
        # parentheses and keeps ' + -1' terms, which diverges from the oracle.
        return _str_expr(self)

    def __repr__(self) -> str:
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            return f"{type(self).__name__}({', '.join(str(a) for a in struct_args)})"
        # Upstream SymPy: repr == str for core expressions (both StrPrinter).
        return _str_expr(self)

    def __hash__(self) -> int:
        if isinstance(self, Relational):
            # Oracle: equal relationals hash equal (structural content).
            return hash((type(self).__name__, self.args))
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            # Oracle: equal structural instances hash equal (V(x, 2)).
            return hash((type(self).__name__, struct_args))
        if _bound_algebraic_root_type is not None:
            from ._algebraic_identity import hash_override

            root_hash = hash_override(self)
            if root_hash is not None:
                return root_hash
        if "_EVALF_OWNERS" in globals():
            from ._decimal_arithmetic import UNHANDLED, structural_hash

            retained_hash = structural_hash(self)
            if retained_hash is not UNHANDLED:
                return retained_hash
        if _contains_opaque(self):
            from ._opaque_arithmetic import surface_hash

            return surface_hash(self)
        if type(self) not in _exact_surface_types() and not isinstance(self, Function):
            return object.__hash__(self)
        # Held arithmetic remains a structural expression, even when its
        # value is rational. Numeric helper evaluation must not collapse its
        # equality/hash identity into the value of an evaluated atom.
        ratio = None if type(self) in (Add, Mul, Pow) else _exact_ratio(self)
        if ratio is not None:
            from fractions import Fraction

            return hash(Fraction(ratio[0], ratio[1]))
        return hash(self._value)

    def __eq__(self, other: object) -> bool:
        if isinstance(self, Relational):
            # Oracle: relationals compare structurally - exact class plus
            # (lhs, rhs) (Lt(x, 3) == Lt(x, 3) True).
            if not isinstance(other, Relational) or type(self) is not type(other):
                return False
            return self.args == other.args
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            # Oracle: structural subclass equality compares exact class and
            # args (V(x, 2) == V(x, 2) True; V(x, 2) == V(x, 3) False).
            if type(self) is not type(other):
                return NotImplemented
            return struct_args == getattr(other, "_struct_args", None)
        if _bound_algebraic_root_type is not None:
            from ._algebraic_identity import equality_override

            root_equality = equality_override(self, other)
            if root_equality is not None:
                return root_equality
        if "_EVALF_OWNERS" in globals():
            from ._decimal_arithmetic import UNHANDLED, structural_equal

            retained_equality = structural_equal(self, other)
            if retained_equality is not UNHANDLED:
                return retained_equality
        if _contains_opaque(self) or _contains_opaque(other):
            from ._opaque_arithmetic import surface_equal

            return surface_equal(self, other)
        if type(self) not in _exact_surface_types() and not isinstance(self, Function):
            return self is other
        # Applied functions carry their defining class: two same-named custom
        # classes are different functions even though they print identically
        # (pinned oracle: AppliedUndef equality compares the func class).
        if isinstance(self, Function):
            if not isinstance(other, Function) or type(self) is not type(other):
                return False
            return self._value == _native_expr(other)
        # SymPy 1.14.0 parity (bead fra-fra-shell-float-zero-eq-structural-crx):
        # Float participates in equality only against another Float
        # (Float(0.0) == 0, Float(1.0) == Integer(1), Rational(1, 2) == 0.5 are
        # all False on the pinned oracle); python-float operands compare by
        # value against Float only.
        if isinstance(self, Float) or isinstance(other, Float):
            if isinstance(self, Float) and isinstance(other, Float):
                a, b = self._as_python_float(), other._as_python_float()
                if a != a and b != b:
                    return True  # nan == nan for the same nan payload
                return a == b
            return False
        if isinstance(other, float):
            return False
        left = None if type(self) in (Add, Mul, Pow) else _exact_ratio(self)
        right = None if type(other) in (Add, Mul, Pow) else _exact_ratio(other)
        if left is not None and right is not None:
            return left == right
        try:
            return self._value == _native_expr(other)
        except (TypeError, NotImplementedError):
            return False

    def __ne__(self, other: object) -> bool:
        return not self == other

    def sort_key(self, order: Any = None) -> tuple:
        """Canonical ordering key. Not a mathematical comparison and not TermId."""
        del order
        if type(self) not in _exact_surface_types() and not isinstance(self, Function):
            return (0, type(self).__name__)
        ratio = _exact_ratio(self)
        if ratio is not None:
            return (1, ratio, type(self).__name__)
        if type(self) is Float:
            # Non-finite floats reach here (finite ones returned a ratio
            # above). Use the numeric value itself in a 1-tuple so the key
            # stays comparable with the finite (p, q) 2-tuples (finding 11:
            # the old str-tuple crashed mixed sorts).
            return (1, (self._as_python_float(),), "Float")
        if type(self) is Dummy:
            # Intern encodings put the ID before the name and compare decimal
            # digits lexically. Ordering needs the name and numeric identity.
            return (2, "Dummy", (self.name, self.dummy_index))
        args = self.args
        if not args:
            return (2, type(self).__name__, (str(self),))
        return (
            3,
            type(self).__name__,
            tuple(arg.sort_key() for arg in args),
        )

    def __copy__(self) -> "Basic":
        # Oracle-pinned (SymPy 1.14.0): most atoms copy to themselves;
        # Dummies and composites return NEW equal objects. Copies
        # go through construction, so held (evaluate=False) composites
        # re-canonicalize exactly as the oracle's reduce-based copy does.
        if type(self) is Dummy:
            return _restore_dummy(
                self.name, self._dummy_number, tuple(self._assumptions.items())
            )
        if not self.args:
            return self
        return type(self)(*self.args)

    def __deepcopy__(self, memo) -> "Basic":
        # Oracle: ordinary Symbols deepcopy to themselves, while Dummies
        # retain their index in a new object. Composite reconstruction can
        # re-evaluate held forms (held Add args (x, 2, 3) become (5, x)).
        del memo
        if type(self) is Dummy:
            return _restore_dummy(
                self.name, self._dummy_number, tuple(self._assumptions.items())
            )
        if not self.args:
            return self
        return type(self)(*self.args)

    def __reduce__(self):
        struct_args = getattr(self, "_struct_args", None)
        if struct_args is not None:
            # Structural subclasses pickle by class reference plus the
            # stored construction args - never the printed string.
            return type(self), struct_args
        if type(self) is Dummy:
            return _restore_dummy, (
                self.name, self._dummy_number, tuple(self._assumptions.items())
            )
        if isinstance(self, AppliedUndef):
            # Arity and assumptions belong to the defining class. Rebuilding
            # from its printed name alone can silently select another function.
            _undefined_function_semantic_identity(type(self), require_hashable=True)
            return type(self), self.args
        if isinstance(self, Function):
            # Custom applied Function subclasses pickle by class reference
            # plus structural args (upstream SymPy parity: the defining
            # module must provide the class at unpickle time). Never the
            # printed-string fallthrough below - str() is not an identity.
            return type(self), self.args
        if isinstance(self, Symbol):
            if self._assumptions:
                return _restore_symbol, (
                    type(self),
                    self.name,
                    tuple(sorted(self._assumptions.items())),
                )
            return type(self), (self.name,)
        if isinstance(self, Integer):
            return type(self), (self.p,)
        if type(self) is Float:
            return _restore_float, (self._as_python_float(), self.dps)
        if isinstance(self, Rational):
            return type(self), (self.p, self.q)
        if isinstance(self, (Add, Mul, Derivative)):
            return _restore_nary, (type(self), self.args)
        if isinstance(self, Pow):
            return _restore_pow, (type(self), *self.args)
        if isinstance(self, Relational):
            return type(self), self.args
        return type(self), (str(self),)


class Atom(Basic):
    """A basic object that has no subexpressions (args == ())."""

    __slots__ = ()


def _str_number(value: "Rational") -> tuple[bool, str]:
    """(is_negative, unsigned_body) for exact numbers."""
    p, q = value.p, value.q
    if q == 1:
        return p < 0, str(abs(p))
    return p < 0, f"{abs(p)}/{q}"


def _str_float_value(raw: float) -> str:
    # SymPy 1.14 str(Float): 15 SIGNIFICANT digits, positional notation in the
    # human range, e-notation outside it; zero prints '0.0'; trailing zeros
    # are kept (Float('0.75') -> '0.750000000000000',
    # Float(2.0) -> '2.00000000000000', Float(0.0) -> '0.0').
    if math.isnan(raw):
        return "nan"
    if math.isinf(raw):
        return "oo" if raw > 0 else "-oo"
    if raw == 0:
        return "-0.0" if math.copysign(1.0, raw) < 0 else "0.0"
    if 1e-4 <= abs(raw) < 1e16:
        digits = math.floor(math.log10(abs(raw))) + 1 - 15
        quantum = decimal.Decimal(1).scaleb(digits)
        return format(decimal.Decimal(raw).quantize(quantum, rounding=decimal.ROUND_HALF_EVEN), "f")
    return f"{raw:.14e}"


def _str_parenthesize(text: str, expr: "Expr") -> str:
    if (
        type(expr) is Add
        or type(expr) is Mul
        or (isinstance(expr, Rational) and (value := _str_number(expr))[0])
    ):
        return f"({text})"
    if isinstance(expr, Rational) and expr.q != 1:
        return f"({text})"
    return text


def _expr_degree(expr: "Expr") -> int:
    """Total formal degree for polynomial-shaped terms; 0 otherwise.
    Mirrors the dominant case of the oracle's monomial ordering."""
    if isinstance(expr, Symbol):
        return 1
    if isinstance(expr, Rational):
        return 0
    if type(expr) is Pow:
        base, exp = expr.args
        b = _expr_degree(base)
        n = _admitted_exact_int(exp)
        return b * n if (b is not None and n is not None and n > 0) else 0
    if type(expr) is Mul:
        return sum(_expr_degree(a) for a in expr.args)
    return 0
_SIGN_POS = frozenset({1})
_SIGN_NEG = frozenset({-1})
_SIGN_ZERO = frozenset({0})
_SIGN_ALL = frozenset({-1, 0, 1})


_FACT_UNKNOWN = {
    "integer": None, "rational": None, "even": None, "odd": None,
    "irrational": None, "imaginary": None, "finite": None,
}


def _num_facts(e: Any, depth: int = 0) -> dict:
    """Exact integer/rational/parity/irrationality facts of ``e`` derived
    structurally (upstream ``_eval_is_integer`` and friends): every value
    is True, False or None (unknown); nothing is guessed."""
    out = dict(_FACT_UNKNOWN)
    if depth > 40:
        return out
    if isinstance(e, Rational):
        integer = e.q == 1
        out.update(integer=integer, rational=True, irrational=False, imaginary=False, finite=True)
        out["even"] = integer and e.p % 2 == 0
        out["odd"] = integer and e.p % 2 != 0
        return out
    if isinstance(e, Symbol):
        get = e._get_assumption
        integer = get("integer")
        even, odd = get("even"), get("odd")
        if even or odd:
            integer = True
        rational = get("rational")
        if integer:
            rational = True
        out.update(integer=integer, rational=rational, even=even, odd=odd,
                   irrational=get("irrational"), imaginary=get("imaginary"))
        if integer is True and even is None and odd is True:
            out["even"] = False
        if integer is True and odd is None and even is True:
            out["odd"] = False
        if rational is True:
            out["irrational"] = False
        real = get("real")
        if real is True or rational is True:
            out["imaginary"] = False
        out["finite"] = get("finite")
        if rational is True or integer is True or real is True:
            out["finite"] = True if out["finite"] is None else out["finite"]
        return out
    if type(e) is Expr and not e.args:
        value = e._value
        if value == _native.Expr("pi") or value == _native.Expr("E"):
            out.update(integer=False, rational=False, even=False, odd=False,
                       irrational=True, imaginary=False, finite=True)
        elif value == _native.Expr("I"):
            out.update(integer=False, rational=False, even=False, odd=False,
                       irrational=False, imaginary=True, finite=True)
        elif any(value == _native.Expr(literal) for literal in ("oo", "-oo", "zoo")):
            out.update(integer=False, rational=False, even=False, odd=False,
                       irrational=False, imaginary=False, finite=False)
        return out
    args = getattr(e, "args", ()) or ()
    if isinstance(e, Add):
        fs = [_num_facts(a, depth + 1) for a in args]
        if all(f["finite"] is True for f in fs):
            out["finite"] = True
        if all(f["integer"] is True for f in fs):
            out.update(integer=True, rational=True, irrational=False)
            if all(f["odd"] is not None for f in fs):
                odd = sum(1 for f in fs if f["odd"]) % 2 == 1
                out.update(odd=odd, even=not odd)
            return out
        if all(f["rational"] is True for f in fs):
            out.update(rational=True, irrational=False)
            nonint = [f for f in fs if f["integer"] is False]
            if len(nonint) == 1 and all(f["integer"] is True for f in fs if f is not nonint[0]):
                out.update(integer=False, even=False, odd=False)
            return out
        irr = [f for f in fs if f["irrational"] is True]
        if len(irr) == 1 and all(f["rational"] is True for f in fs if f is not irr[0]):
            out.update(irrational=True, rational=False, integer=False, even=False, odd=False)
        return out
    if isinstance(e, Mul):
        fs = [_num_facts(a, depth + 1) for a in args]
        if all(f["finite"] is True for f in fs):
            out["finite"] = True
        if args and isinstance(args[0], Rational) and args[0].q == 2 and all(f["integer"] is True for f in fs[1:]):
            # (even integer)/2 is an integer (upstream e/2 for even e).
            if any(f["even"] is True for f in fs[1:]):
                out.update(integer=True, rational=True, irrational=False, even=None, odd=None)
                return out
        if all(f["integer"] is True for f in fs):
            out.update(integer=True, rational=True, irrational=False)
            if any(f["even"] is True for f in fs):
                out.update(even=True, odd=False)
            elif all(f["odd"] is True for f in fs):
                out.update(odd=True, even=False)
            return out
        if all(f["rational"] is True for f in fs):
            out.update(rational=True, irrational=False)
            return out
        irr = [f for f in fs if f["irrational"] is True]
        others = [a for a, f in zip(args, fs) if f["irrational"] is not True]
        if len(irr) == 1 and all(
            _num_facts(a, depth + 1)["rational"] is True and getattr(a, "is_zero", None) is False
            for a in others
        ):
            out.update(irrational=True, rational=False, integer=False, even=False, odd=False)
        return out
    if isinstance(e, Pow):
        b, x = args
        fb = _num_facts(b, depth + 1)
        if isinstance(x, Integer):
            k = x.p
            if k >= 0:
                if fb["integer"] is True:
                    out.update(integer=True, rational=True, irrational=False)
                    if k > 0 and fb["even"] is not None:
                        out.update(even=fb["even"], odd=not fb["even"])
                    elif k == 0:
                        out.update(even=False, odd=True)
                elif fb["rational"] is True:
                    out.update(rational=True, irrational=False)
            elif fb["rational"] is True and getattr(b, "is_zero", None) is False:
                out.update(rational=True, irrational=False)
            if fb["finite"] is True and (k >= 0 or getattr(b, "is_zero", None) is False):
                out["finite"] = True
            return out
        if isinstance(b, Rational) and b.p > 0 and isinstance(x, Rational):
            # The kernel extracts perfect powers, so a surviving rational
            # power of a positive rational is irrational.
            out.update(irrational=True, rational=False, integer=False, even=False, odd=False,
                       imaginary=False, finite=True)
        return out
    name = type(e).__name__
    if name in ("factorial", "binomial", "fibonacci", "lucas", "subfactorial", "catalan", "bell"):
        if all(_num_facts(a, depth + 1)["integer"] is True for a in args):
            out.update(integer=True, rational=True, irrational=False, finite=True)
    return out


def _sign_info(e: Any, depth: int = 0) -> tuple:
    """(is_real, possible_signs) from structural or checked algebraic facts.

    Signs is a subset of {-1, 0, 1} for real values, None when unknown.
    Floating approximations do not decide exact algebraic predicates.
    """
    if depth > 60:
        return (None, None)
    t = type(e)
    if isinstance(e, Rational):
        v = e.p
        return (True, frozenset({(v > 0) - (v < 0)}))
    if t is Float:
        v = e._as_python_float()
        if v != v:
            return (None, None)
        return (True, frozenset({(v > 0) - (v < 0)}))
    algebraic_source = _bound_algebraic_root_type is not None and (
        t is _bound_algebraic_root_type
        or t in (Add, Mul, Pow) and _tree_has_bound_algebraic_root(e)
    )
    if algebraic_source:
        from ..polys.rootoftools import _algebraic_comparison

        if t is _bound_algebraic_root_type and not e.is_real:
            return (False, None)
        try:
            sign = _algebraic_comparison(e, Integer(0))
            return (True, frozenset({sign}))
        except NotImplementedError:
            # Arithmetic outside the bounded exact lane may still have a
            # structural sign, such as a sum of positive real expressions.
            pass
        except (ValueError, OverflowError, TypeError):
            # An original pole or exhausted exact check cannot become an
            # accepted sign through a simpler structural fallback.
            return (None, None)
    if t is Expr and not e.args:
        # Printed names cannot distinguish mathematical constants from
        # ordinary symbols. Only the native constant identities admit facts.
        if e._value == _native.Expr("pi") or e._value == _native.Expr("E"):
            return (True, _SIGN_POS)
        if e._value == _native.Expr("I"):
            return (False, None)
        return (None, None)
    if isinstance(e, Symbol):
        real = e.is_real
        if e.is_zero:
            return (True, _SIGN_ZERO)
        if e.is_positive:
            return (True, _SIGN_POS)
        if e.is_negative:
            return (True, _SIGN_NEG)
        if e.is_nonnegative:
            return (True, frozenset({0, 1}))
        if e.is_nonpositive:
            return (True, frozenset({-1, 0}))
        if real and e.is_nonzero:
            return (True, frozenset({-1, 1}))
        return (real, _SIGN_ALL if real else None)
    if t is Add:
        infos = [_sign_info(a, depth + 1) for a in e.args]
        reals = [r for r, _ in infos]
        if any(r is None for r in reals):
            return (None, None)
        nonreal = sum(1 for r in reals if r is False)
        if nonreal:
            return ((False if nonreal == 1 else None), None)
        sets = [sg for _, sg in infos]
        if any(sg is None for sg in sets):
            return (True, None)
        if all(sg <= {0, 1} for sg in sets):
            return (True, _SIGN_POS if any(sg == _SIGN_POS for sg in sets) else frozenset({0, 1}) if any(1 in sg for sg in sets) else _SIGN_ZERO)
        if all(sg <= {-1, 0} for sg in sets):
            return (True, _SIGN_NEG if any(sg == _SIGN_NEG for sg in sets) else frozenset({-1, 0}) if any(-1 in sg for sg in sets) else _SIGN_ZERO)
        bound = _integer_lower_bound(e, depth)
        if bound is not None:
            value, strict = bound
            if value > 0 or (value == 0 and strict):
                return (True, _SIGN_POS)
            if value == 0:
                return (True, frozenset({0, 1}))
        return (True, _SIGN_ALL)
    if t is Mul:
        real = True
        signs = frozenset({1})
        for a in e.args:
            r, sg = _sign_info(a, depth + 1)
            if r is not True:
                return (_mul_nonreal(e.args, depth), None)
            if sg is None:
                return (True, None)
            signs = frozenset(x * y for x in signs for y in sg)
        return (real, signs)
    if t is Pow:
        b, x = e.args
        rb, sb = _sign_info(b, depth + 1)
        rx, _ = _sign_info(x, depth + 1)
        if sb == _SIGN_POS and rx:
            return (True, _SIGN_POS)
        if isinstance(x, Integer) and rb:
            k = x.p
            if k == 0 and algebraic_source and (sb is None or 0 in sb):
                # Unsupported multi-root arithmetic still retains the
                # original nonzero-base obligation of a held zeroth power.
                return (None, None)
            if sb is None:
                return (True, None) if k >= 0 else (True, None)
            if k < 0 and 0 in sb:
                return (None, None)
            return (True, frozenset(sg ** k if k else 1 for sg in sb))
        if isinstance(x, Rational) and x.q % 2 == 0 and sb is not None and sb <= {0, 1}:
            return (True, sb)
        return (None, None)
    name = t.__name__
    if isinstance(e, Function) and len(e.args) == 1:
        ra, sa = _sign_info(e.args[0], depth + 1)
        if name == "exp" and ra:
            return (True, _SIGN_POS)
        if name == "Abs":
            if ra is None and sa is None:
                return (True, frozenset({0, 1}))
            return (True, _SIGN_POS if (sa is not None and 0 not in sa) else frozenset({0, 1}))
        if name in ("sinh", "atan", "tanh", "asinh", "cbrt") and ra:
            return (True, sa)
        if name == "cosh" and ra:
            return (True, _SIGN_POS)
        if name == "factorial" and ra and sa is not None and sa <= {0, 1} and _num_facts(e.args[0])["integer"] is True:
            return (True, _SIGN_POS)
        if name in ("sin", "cos", "tan", "cot", "sec", "csc", "acot", "floor", "ceiling", "sign") and ra:
            return (True, _SIGN_ALL)
        if name == "log" and sa == _SIGN_POS:
            return (True, _SIGN_ALL)
    return (None, None)


def _integer_lower_bound(e: Any, depth: int) -> tuple | None:
    """(lower bound, strict) of a sum from integer facts: a positive
    integer is >= 1 (upstream: m - 1 is nonnegative for positive integer
    m), a nonnegative integer >= 0, a positive real > 0; None when some
    term has no lower bound."""
    from fractions import Fraction as _F

    total = _F(0)
    strict = False
    for t in e.args:
        if isinstance(t, Rational):
            total += _F(int(t.p), int(t.q))
            continue
        coeff = _F(1)
        rest = t
        if type(t) is Mul and isinstance(t.args[0], Rational):
            coeff = _F(int(t.args[0].p), int(t.args[0].q))
            rest = Mul(*t.args[1:])
        if coeff <= 0:
            return None
        real, signs = _sign_info(rest, depth + 1)
        if real is not True or signs is None or not signs <= {0, 1}:
            return None
        integer = _num_facts(rest)["integer"] is True
        if signs == _SIGN_POS:
            if integer:
                total += coeff
            else:
                strict = True
        elif not integer:
            return None
    return total, strict


def _mul_nonreal(args: Any, depth: int) -> bool | None:
    """A product with exactly one non-real factor and nonzero real others
    is non-real; anything else is undecided."""
    infos = [_sign_info(a, depth + 1) for a in args]
    if any(r is None for r, _ in infos):
        return None
    nonreal = [i for i in infos if i[0] is False]
    if len(nonreal) != 1:
        return None
    if all(sg is not None and 0 not in sg for r, sg in infos if r):
        return False
    return None


def _assumption_pow(base: Any, exponent: Any) -> Any:
    """Upstream assumption-driven power folds: (b**e1)**e2 -> b**(e1*e2) for
    nonnegative b and real exponents; (b**(2k))**(1/(2k)) -> Abs(b) for real
    b. Returns None when no rule applies."""
    if type(base) is Pow:
        b, e1 = base.args
        if not isinstance(e1, Rational) or not isinstance(exponent, Rational):
            return None
        if b.is_nonnegative:
            return Pow(b, e1 * exponent)
        if b.is_real and isinstance(e1, Integer) and e1.p % 2 == 0 and e1 * exponent == 1:
            from ..functions.elementary.complexes import Abs as _Abs

            return _Abs(b)
    if type(base) is Mul and isinstance(exponent, Rational) and not isinstance(exponent, Integer):
        # Upstream Pow._eval_power splits nonnegative factors out of a
        # fractional power: sqrt(4*a**2) -> 2*a for positive a.
        args = list(base.args)
        flags = [
            not isinstance(f, Rational) and bool(f.free_symbols) and f.is_nonnegative is True
            for f in args
        ]
        nonneg = [f for f, keep in zip(args, flags) if keep]
        if nonneg:
            rest = [f for f, keep in zip(args, flags) if not keep]
            out = Pow(Mul(*rest), exponent) if rest else _ONE
            for f in nonneg:
                out = out * Pow(f, exponent)
            return out
    return None


def _sign_query(e: Any, prop: str) -> bool | None:
    try:
        real, signs = _sign_info(e)
    except Exception:
        return None
    # Zero is real. The sign predicates, including SymPy's real-only
    # "nonzero", are also false for values known to be nonreal.
    if prop in ("positive", "negative", "nonnegative", "nonpositive", "zero", "nonzero") and real is False:
        return False
    if signs is None or real is not True:
        return None
    if prop == "positive":
        return True if signs == _SIGN_POS else (False if 1 not in signs else None)
    if prop == "negative":
        return True if signs == _SIGN_NEG else (False if -1 not in signs else None)
    if prop == "zero":
        return True if signs == _SIGN_ZERO else (False if 0 not in signs else None)
    if prop == "nonzero":
        return True if 0 not in signs else (False if signs == _SIGN_ZERO else None)
    if prop == "nonnegative":
        return True if signs <= {0, 1} else (False if signs == _SIGN_NEG else None)
    if prop == "nonpositive":
        return True if signs <= {-1, 0} else (False if signs == _SIGN_POS else None)
    return None


def _contains_node(e: Any, target: Any) -> bool:
    if e == target:
        return True
    return any(_contains_node(a, target) for a in getattr(e, "args", ()))


def _str_expr(expr: "Expr") -> str:
    """SymPy 1.14.0-faithful plain str printer.

    The arithmetic core (Add/Mul/Pow, numbers, functions) is printed by the
    StrPrinter port in ``sympy.printing.str``; held forms and structural
    classes keep their oracle-pinned renderings via ``_str_expr_legacy``.
    """
    from ..printing.str import StrPrinter

    return StrPrinter(_str_expr_legacy).doprint(expr)


def _str_expr_legacy(expr: "Expr") -> str:
    """Pre-port renderer kept for held forms and structural classes."""
    matrix_module = sys.modules.get("sympy.matrices.expressions.matexpr")
    if matrix_module is not None and type(expr) is matrix_module.MatrixElement:
        return str(expr)
    neg, body = _str_term(expr)
    return ("-" + body) if neg else body




_FUNCTION_CLASS_RANK = {
    "exp": 10, "log": 11, "sin": 20, "cos": 21, "tan": 22, "cot": 23,
    "sinh": 30, "cosh": 31, "tanh": 32, "coth": 33,
    "conjugate": 40, "re": 41, "im": 42, "arg": 43,
}


def _gen_sort_key(gen: "Expr") -> tuple:
    """Mirror of upstream default_sort_key for gen bases: Symbol family (2)
    before applied functions (family 4, ranked per upstream
    Function.class_key's hardcoded table), names/args compared recursively."""
    if isinstance(gen, Symbol):
        return (2, 0, "Symbol", 0, ((1, (gen.name,)),))
    name = type(gen).__name__
    if isinstance(gen, Function):
        # Upstream: fixed-nargs functions rank 0, variable/unknown rank 10000;
        # shell applied-undefined functions are fixed-arity, so rank 0.
        rank = _FUNCTION_CLASS_RANK.get(name, 0)
        return (4, rank, name, 0, tuple(_gen_sort_key(a) for a in gen.args))
    if type(gen) is Pow:
        base, _ = gen.args
        return _gen_sort_key(base)
    return (5, 0, name, 0, ())


def _term_decompose(term: "Expr") -> tuple[int, int, dict]:
    """Split an additive term into (coeff_p, coeff_q, {gen: exponent})."""
    coeff_p, coeff_q = 1, 1
    gmap: dict = {}
    factors = term.args if type(term) is Mul else (term,)
    for f in factors:
        if isinstance(f, Rational):
            coeff_p *= f.p
            coeff_q *= f.q
            continue
        base, expn = f, 1
        if type(f) is Pow:
            b, e2 = f.args
            if isinstance(e2, Rational) and e2.q == 1:
                base, expn = b, e2.p
            elif isinstance(e2, Rational):
                base, expn = b, e2.p / e2.q
        gmap[base] = gmap.get(base, 0) + expn
    return coeff_p, coeff_q, gmap


def _add_ordered_terms(expr: "Expr") -> list["Expr"]:
    """Port of upstream Add as_terms + as_ordered_terms(order=None):
    terms sort ascending by negated monomial (lex over gens sorted by
    _gen_sort_key), tie-breaking on the rational coefficient. All-zero
    monoms (pure constants) therefore land last."""
    if type(expr) is not Add:
        return [expr]
    terms = []
    all_gens: dict = {}
    for a in expr.args:
        coeff_p, coeff_q, gmap = _term_decompose(a)
        terms.append((coeff_p, coeff_q, gmap, a))
        for g in gmap:
            all_gens[g] = None
    gens = sorted(all_gens, key=_gen_sort_key)
    index = {g: i for i, g in enumerate(gens)}

    def _key(t):
        monom = [0] * len(gens)
        for g, e in t[2].items():
            monom[index[g]] = e
        return tuple(-m for m in monom), t[0] / t[1]

    return [t[3] for t in sorted(terms, key=_key)]

def _str_term(expr: "Expr") -> tuple[bool, str]:
    """Render one additive term as (negative, unsigned_body)."""
    if type(expr) is _ExactDecimalFloat:
        text = expr._decimal
        return text.startswith("-"), text.lstrip("-")
    if isinstance(expr, Rational):
        return _str_number(expr)
    if type(expr) is Float:
        text = _str_float_value(expr._as_python_float())
        return text.startswith("-"), text.lstrip("-")
    if type(expr) is Pow:
        base, exp = expr.args
        # Oracle-pinned: x**(1/2) renders as sqrt(x) (SymPy sqrt printing).
        if isinstance(exp, Rational) and exp.q == 2 and exp.p == 1:
            return False, f"sqrt({_str_expr(base)})"
        return False, f"{_str_parenthesize(_str_expr(base), base)}**{_str_parenthesize(_str_expr(exp), exp)}"
    if type(expr) is Mul:
        # Held Mul (evaluate=False): print stored args verbatim in given
        # order (oracle: Mul(x, -3, y, evaluate=False) -> 'x*(-3)*y').
        # Non-leading args are parenthesized iff a Number that is negative
        # or a non-integer Rational, or an Add; everything else bare.
        held_args = getattr(expr, "_args", None)
        if held_args is not None:
            parts = []
            decimal_negative = bool(held_args and type(held_args[0]) is _ExactDecimalFloat
                                    and held_args[0]._decimal.startswith("-"))
            for i, a in enumerate(held_args):
                s = _str_expr(a)
                if i == 0 and decimal_negative:
                    s = s[1:]
                if i > 0 and (
                    (isinstance(a, (Integer, Rational)) and (a.p < 0 or a.q != 1))
                    or type(a) is Add
                ):
                    s = f"({s})"
                parts.append(s)
            return decimal_negative, "*".join(parts)
        # Self-contained coefficient split (no as_coeff_Mul dependency).
        coeff_p, coeff_q = 1, 1
        rest = []
        for a in expr.args:
            if isinstance(a, Rational):
                coeff_p *= a.p
                coeff_q *= a.q
            else:
                rest.append(a)
        neg = coeff_p < 0
        coeff_p = abs(coeff_p)
        if len(rest) <= 1:
            rest_strs = [_str_parenthesize(_str_expr(a), a) for a in rest]
        else:
            rest_strs = [
                _str_parenthesize(_str_expr(a), a)
                for a in sorted(rest, key=lambda a: a.sort_key())
            ]
        body = "*".join(rest_strs)
        if not rest:
            return (neg, f"{coeff_p}/{coeff_q}") if coeff_q != 1 else (neg, str(coeff_p))
        if coeff_q != 1:
            if coeff_p == 1:
                return neg, f"{body}/{coeff_q}"
            return neg, f"{coeff_p}*{body}/{coeff_q}"
        if coeff_p == 1:
            return neg, body
        return neg, f"{coeff_p}*{body}"
    if type(expr) is Add:
        # Held Add (evaluate=False): non-numeric terms in stored order,
        # then numeric terms in ascending numeric order, sign absorbed
        # into separators (oracle: Add(x, -2, y, evaluate=False) ->
        # 'x + y - 2'; Add(x, -2, 2, evaluate=False) -> 'x - 2 + 2').
        held_args = getattr(expr, "_args", None)
        if held_args is not None:
            # Oracle sorts held Add terms canonically too (held
            # add_noncanonical_order -> 'x + y'; 'z + w - 2' -> 'w + z - 2').
            # _add_ordered_terms lands pure constants last, ascending.
            rendered = [_str_term(a) for a in _add_ordered_terms(expr)]
            first_neg, first_body = rendered[0]
            out = ("-" + first_body) if first_neg else first_body
            for neg, body in rendered[1:]:
                out += (f" - {body}") if neg else (f" + {body}")
            return False, out
        const = None
        rest = []
        for a in expr.args:
            if isinstance(a, Rational):
                const = a if const is None else Rational(const.p * a.q + a.p * const.q, const.q * a.q)
            else:
                rest.append(a)
        if not isinstance(const, Rational):
            const = None
        if not rest:
            # Pure-number Add (e.g. produced by held-form folding): the
            # summed constant is the whole rendering.
            if isinstance(const, Rational):
                return _str_number(const)
            return False, str(_native_expr(expr))
        if len(rest) <= 1:
            rendered = [_str_term(rest[0])]
        else:
            ordered = _add_ordered_terms(expr)
            rest_set = set(rest)
            rendered = [_str_term(t) for t in ordered if t in rest_set]
        first_neg, first_body = rendered[0]
        out = ("-" + first_body) if first_neg else first_body
        for neg, body in rendered[1:]:
            out += (f" - {body}") if neg else (f" + {body}")
        if isinstance(const, Rational) and (const.p != 0 or not rendered):
            cneg, cbody = _str_number(const)
            out += (f" - {cbody}") if cneg else (f" + {cbody}")
        return False, out
    if isinstance(expr, Dummy):
        # Oracle-pinned: Dummy renders '_<name>' (intern encoding internal).
        return False, str(expr)
    if type(expr).__name__ == "Derivative":
        # Oracle-pinned: str(Derivative(f(x, y), x)) ==
        # 'Derivative(f(x, y), x)' - the native Display renders 'diff(...)'
        # which diverges; print the Python-side structural form instead.
        args = expr.args
        return False, f"Derivative({', '.join(_str_expr(a) for a in args)})"
    if isinstance(expr, Function):
        return False, _str_expr(expr)
    return False, str(_native_expr(expr))


def _keep_coeff(coeff: Any, expr: Any) -> Any:
    """``coeff*expr`` keeping a rational coefficient outside a sum, as
    upstream ``_keep_coeff`` does (2*(x + 1), -(y - 2)/3); plain
    construction would distribute it."""
    coeff = sympify(coeff)
    expr = sympify(expr)
    if coeff == 1:
        return expr
    if coeff == -1:
        return -expr  # upstream: a bare -1 still distributes (-x - 1)
    if isinstance(expr, Add) and isinstance(coeff, Rational) and coeff != 0:
        return _wrap(_native.Mul(_native_expr(coeff), _native_expr(expr), evaluate=False).as_expr())
    return coeff * expr


def _complex_value(e: Any) -> complex | None:
    """Bounded binary64 complex value, lowering the shell's Float storage."""
    try:
        source = _native_expr(e)
        # The private Float bit tag belongs to the Python shell, not to the
        # native complex evaluator. Validate the whole raw tree before any
        # child/payload copies, then lower finite bits without changing held
        # operation order, function tags or the caller's surface objects.
        _native.CompiledFunction._validate_source(source)
        if source.has_function(_FLOAT_INTERN):
            def lower(node):
                if node.is_number or node.is_symbol:
                    return node
                if node.is_add:
                    kind, name = "add", None
                elif node.is_mul:
                    kind, name = "mul", None
                elif node.is_pow:
                    kind, name = "pow", None
                else:
                    kind, name = "function", node.func_name
                    if name == _FLOAT_INTERN:
                        children = node.args
                        if len(children) != 1 or not children[0].is_integer:
                            raise ValueError("malformed Float intern encoding")
                        bits = children[0].exact_numerator()
                        if bits < 0 or bits.bit_length() > 64:
                            raise ValueError("malformed Float intern encoding")
                        value = _bits_to_float(bits)
                        if not math.isfinite(value):
                            raise ValueError("complex Float literals must be finite")
                        return _native.py_rational(*value.as_integer_ratio())
                children = [lower(child) for child in node.args]
                if kind == "add":
                    return _native.Add(*children, evaluate=False).as_expr()
                if kind == "mul":
                    return _native.Mul(*children, evaluate=False).as_expr()
                if kind == "pow":
                    return _native.Pow(*children, evaluate=False).as_expr()
                return _native.py_function(name, *children)

            source = lower(source)
        v = _native.complex_value_native(source)
    except (TypeError, ValueError, NotImplementedError, OverflowError):
        return None
    return None if v is None else complex(v[0], v[1])


def sort_key_of(a):
    return a.sort_key()


class Expr(Basic):
    """Python-visible wrapper for a native exact mathematical expression."""

    __slots__ = ()

    @property
    def is_integer(self) -> bool:
        return self._value.is_integer

    @property
    def is_rational(self) -> bool:
        return self._value.is_rational

    @property
    def is_symbol(self) -> bool:
        return False if _contains_opaque(self) else self._value.is_symbol

    @property
    def is_Add(self) -> bool:
        return type(self) is Add if _contains_opaque(self) else self._value.is_add

    @property
    def is_Mul(self) -> bool:
        return type(self) is Mul if _contains_opaque(self) else self._value.is_mul

    @property
    def is_Pow(self) -> bool:
        return type(self) is Pow if _contains_opaque(self) else self._value.is_pow

    @property
    def is_number(self) -> bool:
        if _contains_opaque(self):
            return False
        return self._value.is_number

    # Tri-valued assumption family at the base: compounds infer from their
    # parts (upstream _eval_is_* rules: products/sums/powers of signed reals,
    # exp of a real is positive, ...); unknown stays None. Concrete numbers
    # and Symbols override with definite / assumption-driven answers.
    # (bead fra-fra-shell-atom-assumptions-bypasses-7o3)
    @property
    def is_positive(self) -> bool | None:
        return _sign_query(self, "positive")

    @property
    def is_negative(self) -> bool | None:
        return _sign_query(self, "negative")

    @property
    def is_zero(self) -> bool | None:
        return _sign_query(self, "zero")

    @property
    def is_nonzero(self) -> bool | None:
        return _sign_query(self, "nonzero")

    @property
    def is_real(self) -> bool | None:
        return _sign_info(self)[0]

    @property
    def is_complex(self) -> bool | None:
        if _num_facts(self)["finite"] is True:
            return True
        return None

    @property
    def is_rational(self) -> bool | None:
        return _num_facts(self)["rational"]

    @property
    def is_irrational(self) -> bool | None:
        return _num_facts(self)["irrational"]

    @property
    def is_integer(self) -> bool | None:
        return _num_facts(self)["integer"]

    @property
    def is_even(self) -> bool | None:
        return _num_facts(self)["even"]

    @property
    def is_odd(self) -> bool | None:
        return _num_facts(self)["odd"]

    @property
    def is_imaginary(self) -> bool | None:
        f = _num_facts(self)
        if f["imaginary"] is not None:
            return f["imaginary"]
        if self.is_real is True:
            return False
        return None

    @property
    def is_commutative(self) -> bool:
        return True

    @property
    def is_prime(self) -> bool | None:
        if _num_facts(self)["integer"] is False:
            return False
        return None

    @property
    def is_composite(self) -> bool | None:
        if _num_facts(self)["integer"] is False:
            return False
        return None

    @property
    def is_nonnegative(self) -> bool | None:
        return _sign_query(self, "nonnegative")

    @property
    def is_nonpositive(self) -> bool | None:
        return _sign_query(self, "nonpositive")

    @property
    def is_finite(self) -> bool | None:
        return _num_facts(self)["finite"]

    @property
    def is_infinite(self) -> bool | None:
        f = _num_facts(self)["finite"]
        return None if f is None else not f

    def diff(self, *variables: Any, evaluate: bool = True) -> "Expr":
        return diff(self, *variables, evaluate=evaluate)

    def simplify(self) -> "Expr":
        return simplify(self)

    def factor(self, *gens: Any) -> "Expr":
        from ..polys import factor
        return factor(self, *gens)

    def expand(self, *args: Any, **hints: Any) -> "Expr":
        if getattr(self, "_struct_args", None) is not None:
            # Oracle: expand of a structural subclass instance reconstructs
            # with recursively expanded args (V(x, 2).expand() -> V(x, 2)).
            new_args = tuple(
                a.expand() if isinstance(a, Basic) else a for a in self._struct_args
            )
            return type(self)(*new_args)
        return expand(self, *args, **hints)

    def coeff(self, x: Any, n: Any = 1, right: bool = False) -> "Expr":
        """Extract a structural coefficient without expanding the expression."""
        x = sympify(x)
        from ._coeff import commutative_coeff

        result = commutative_coeff(self, x, n)
        if result is not None:
            return result
        n = sympify(n)
        target = _ONE if n == 0 else (x if n == 1 else Pow(x, n))
        terms = self.args if type(self) is Add else (self,)
        total = _ZERO
        for t in terms:
            if n == 0:
                if x not in getattr(t, "free_symbols", set()) and not (
                    type(x) is not Symbol and _contains_node(t, x)
                ):
                    total = total + t
                continue
            factors = t.args if type(t) is Mul else (t,)
            if target in factors:
                rest = _ONE
                removed = False
                for f in factors:
                    if f == target and not removed:
                        removed = True
                        continue
                    rest = rest * f
                if x not in getattr(rest, "free_symbols", set()):
                    total = total + rest
            elif t == target:
                total = total + _ONE
        return total

    def as_coeff_exponent(self, x: Any) -> tuple:
        """``c*x**e -> (c, e)`` (upstream ``as_coeff_exponent``)."""
        x = sympify(x)
        factors = self.args if type(self) is Mul else (self,)
        coeff = _ONE
        exponent = _ZERO
        for f in factors:
            if f == x:
                exponent = exponent + 1
            elif type(f) is Pow and f.args[0] == x and x not in f.args[1].free_symbols:
                exponent = exponent + f.args[1]
            else:
                coeff = coeff * f
        if x in getattr(coeff, "free_symbols", set()):
            return (self, _ZERO)
        return (coeff, exponent)

    def as_expr(self) -> "Expr":
        return self

    def series(self, x: Any = None, x0: Any = 0, n: int = 6, dir: str = "+", **kwargs: Any) -> "Expr":
        import sympy
        return sympy.series(self, x=x, x0=x0, n=n, dir=dir, **kwargs)

    def integrate(self, *variables: Any) -> "Expr":
        import sympy
        return sympy.integrate(self, *variables)

    def limit(self, variable: Any, point: Any, dir: str = "+", **kwargs: Any) -> "Expr":
        import sympy
        return sympy.limit(self, variable=variable, point=point, dir=dir, **kwargs)

    def collect(self, syms: Any, evaluate: bool = True) -> "Expr":
        from ..simplify import collect
        return collect(self, syms, evaluate=evaluate)

    def cancel(self, *gens: Any) -> "Expr":
        from ..polys import cancel
        return cancel(self, *gens)

    def apart(self, *gens: Any, **kwargs: Any) -> "Expr":
        from ..polys import apart
        return apart(self, *gens, **kwargs)

    def together(self) -> "Expr":
        from ..polys import together
        return together(self)

    def trigsimp(self, **kwargs: Any) -> "Expr":
        from ..simplify import trigsimp
        return trigsimp(self, **kwargs)

    def powsimp(self, **kwargs: Any) -> "Expr":
        from ..simplify import powsimp
        return powsimp(self, **kwargs)

    def radsimp(self, **kwargs: Any) -> "Expr":
        from ..simplify import radsimp
        return radsimp(self, **kwargs)

    def nsimplify(self, **kwargs: Any) -> "Expr":
        from ..simplify import nsimplify
        return nsimplify(self, **kwargs)

    def rewrite(self, *args: Any, **hints: Any) -> "Expr":
        """Rewrite expression in terms of other functions (e.g. sin(x).rewrite(exp))."""
        if not args:
            return self
        target = args[0]
        target_name = target if isinstance(target, str) else getattr(target, "__name__", str(target))
        method_name = f"_eval_rewrite_as_{target_name}"
        if hasattr(self, method_name):
            res = getattr(self, method_name)(*args[1:], **hints)
            if res is not None:
                return res

        fn = getattr(getattr(self, "func", None), "__name__", "")
        if fn == "sin" and target_name == "exp":
            from .numbers import I, Integer
            from ..functions import exp
            x = self.args[0]
            return (exp(I * x) - exp(-I * x)) / (Integer(2) * I)
        elif fn == "cos" and target_name == "exp":
            from .numbers import I, Integer
            from ..functions import exp
            x = self.args[0]
            return (exp(I * x) + exp(-I * x)) / Integer(2)
        elif fn == "tan" and target_name == "exp":
            from .numbers import I
            from ..functions import exp
            x = self.args[0]
            return -I * (exp(I * x) - exp(-I * x)) / (exp(I * x) + exp(-I * x))
        elif fn == "tan" and target_name in ("sin", "cos"):
            from ..functions import cos, sin
            x = self.args[0]
            return sin(x) / cos(x)
        elif fn == "cot" and target_name in ("sin", "cos"):
            from ..functions import cos, sin
            x = self.args[0]
            return cos(x) / sin(x)
        elif fn == "sinh" and target_name == "exp":
            from .numbers import Integer
            from ..functions import exp
            x = self.args[0]
            return (exp(x) - exp(-x)) / Integer(2)
        elif fn == "cosh" and target_name == "exp":
            from .numbers import Integer
            from ..functions import exp
            x = self.args[0]
            return (exp(x) + exp(-x)) / Integer(2)
        elif fn == "tanh" and target_name == "exp":
            from .numbers import Integer
            from ..functions import exp
            x = self.args[0]
            return (exp(Integer(2) * x) - Integer(1)) / (exp(Integer(2) * x) + Integer(1))
        elif fn == "factorial" and target_name == "gamma":
            from .numbers import Integer
            from ..functions import gamma
            return gamma(self.args[0] + Integer(1))
        elif fn == "gamma" and target_name == "factorial":
            from .numbers import Integer
            from ..functions import factorial
            return factorial(self.args[0] - Integer(1))
        elif fn == "binomial" and target_name == "factorial":
            from ..functions import factorial
            n, k = self.args[0], self.args[1]
            return factorial(n) / (factorial(k) * factorial(n - k))
        elif fn == "binomial" and target_name == "gamma":
            from .numbers import Integer
            from ..functions import gamma
            n, k = self.args[0], self.args[1]
            return gamma(n + Integer(1)) / (gamma(k + Integer(1)) * gamma(n - k + Integer(1)))
        elif fn == "exp" and target_name in ("sin", "cos"):
            from .numbers import I
            from ..functions import cos, sin
            x = self.args[0]
            if hasattr(x, "as_coeff_Mul"):
                coeff, rest = x.as_coeff_Mul(rational=True)
                if coeff == I or rest == I:
                    y = x / I
                    return cos(y) + I * sin(y)
            return cos(x / I) + I * sin(x / I)

        if hasattr(self, "args") and self.args:
            new_args = [a.rewrite(*args, **hints) if hasattr(a, "rewrite") else a for a in self.args]
            if new_args != list(self.args):
                return self.func(*new_args)
        return self

    def removeO(self) -> "Expr":
        """Remove Order terms from the expression."""
        if hasattr(self, "func") and getattr(self.func, "__name__", "") == "Order":
            from .numbers import Integer
            return Integer(0)
        if type(self) is Add:
            remaining = [
                arg for arg in self.args
                if getattr(getattr(arg, "func", None), "__name__", "") != "Order"
            ]
            if len(remaining) == len(self.args):
                return self
            if not remaining:
                from .numbers import Integer
                return Integer(0)
            if len(remaining) == 1:
                return remaining[0]
            return Add(*remaining)
        return self

    def conjugate(self) -> "Expr":
        """Return the complex conjugate of this expression."""
        from ..functions.elementary.complexes import conjugate
        return conjugate(self)

    def as_real_imag(self) -> tuple["Expr", "Expr"]:
        """Return (real_part, imaginary_part) such that self == real_part + I*imaginary_part."""
        from ..functions.elementary.complexes import re, im
        if getattr(self, "is_real", None) is True:
            return (self, S.Zero)
        if self == I:
            return (S.Zero, S.One)
        if self == -I:
            return (S.Zero, S.NegativeOne)
        if type(self) is Add:
            re_parts = []
            im_parts = []
            for a in self.args:
                r, i = a.as_real_imag()
                re_parts.append(r)
                im_parts.append(i)
            # A sole decimal owner must not pass through binary64 addition
            # with exact zero while decomposing a rounded complex result.
            return (Add(*(part for part in re_parts if part is not _ZERO)),
                    Add(*(part for part in im_parts if part is not _ZERO)))
        if type(self) is Mul:
            has_I = False
            rest = []
            for a in self.args:
                if a == I:
                    has_I = True
                else:
                    rest.append(a)
            if has_I:
                rest_expr = Mul(*rest) if rest else S.One
                r_rest, i_rest = rest_expr.as_real_imag()
                return (-i_rest, r_rest)
            if all(getattr(a, "is_real", None) is True for a in self.args):
                return (self, S.Zero)
        if isinstance(self, Symbol):
            if getattr(self, "is_real", None) is True:
                return (self, S.Zero)
            return (re(self, evaluate=False), im(self, evaluate=False))
        if type(self) is Pow:
            base, exp = self.args
            if getattr(base, "is_real", None) is True and getattr(exp, "is_real", None) is True:
                try:
                    if base >= 0:
                        return (self, S.Zero)
                except Exception:
                    pass
        return (re(self, evaluate=False), im(self, evaluate=False))

    def evalf(self, n: int = 15, *, budget: Any = None) -> "Float":
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        if type(n) is not int or n < 1:
            raise TypeError("evalf dps must be a positive int")
        _charge_nested_if_active(_expr_node_count(self))
        if _tree_has_custom_evalf_hook(self):
            prec = max(1, int(round((int(n) + 1) * 3.3219280948873626))) + (14 if type(self) is Add else 4)
            lowered_tree = _eval_custom_evalf_tree(self, n, prec)
            if not _tree_has_custom_evalf_hook(lowered_tree):
                return lowered_tree.evalf(n) if isinstance(lowered_tree, Expr) else Float(_admitted_python_float(lowered_tree), n)
        certified = _certified_complex_float(self, n)
        if certified is not None:
            return certified
        certified = _certified_float(self, n)
        if certified is not None:
            return certified
        if n > _F64_HONEST_DIGITS:
            raise NotImplementedError(
                f"precision-honest evalf: unsupported source beyond "
                f"{_F64_HONEST_DIGITS} significant digits; requested {n}"
            )
        try:
            return Float(_native_expr(self).evalf(), n)
        except ValueError as exc:
            # Non-real numbers evaluate as re + im*I (upstream N(1 + 2*I)).
            if "not real-valued" not in str(exc) or self.free_symbols:
                raise
            value = _complex_value(self)
            if value is None:
                raise
            def digits(v: float) -> Any:
                text = f"{v:#.{min(n, _F64_HONEST_DIGITS)}g}"
                if "e" not in text and text.endswith("."):
                    text += "0"
                return _ExactDecimalFloat(text, n)

            re_part = digits(value.real) if value.real != 0 else _ZERO
            return re_part + digits(value.imag) * I
        except (NotImplementedError, TypeError):
            return super().evalf(n)

    def _evalf(self, prec: int = 53) -> Any:
        dps = max(1, int(round(int(prec) * 0.3010299956639812 - 1)))
        return self.evalf(dps)

    def n(self, n: int = 15, *, budget: Any = None) -> Any:
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        return self.evalf(n=n)

    def __complex__(self) -> complex:
        try:
            return complex(float(self))
        except (TypeError, ValueError):
            pass
        value = _complex_value(self)
        if value is None:
            raise TypeError(f"cannot convert {self} to complex")
        return value

    def __float__(self) -> float:
        ratio = _exact_ratio(self)
        if ratio is not None:
            return float(ratio[0] / ratio[1])
        try:
            evaluated = self.evalf()
            if (
                isinstance(evaluated, Expr)
                and type(evaluated).__float__ is Expr.__float__
                and _exact_ratio(evaluated) is None
            ):
                # An unevaluated or nonreal expression has no scalar
                # conversion; retrying this method would recurse forever.
                raise TypeError("expression did not evaluate to a real number")
            return float(evaluated)
        except Exception:
            raise TypeError(f"cannot convert {type(self).__name__} to float")

    def as_ordered_terms(self) -> tuple["Expr", ...]:
        """Addends in sort_key order. Non-Add expressions are a one-term tuple."""
        if type(self) is Add:
            return tuple(sorted(self.args, key=lambda term: term.sort_key()))
        return (self,)

    def as_coeff_Mul(self, rational: bool = False) -> tuple["Expr", "Expr"]:
        """Split a numeric multiplicative coefficient from the rest."""
        if type(self) is Mul:
            coeff: Expr = Integer(1)
            rest: list[Expr] = []
            for arg in self.args:
                if _is_numeric_coeff(arg, rational):
                    coeff = coeff * arg
                elif rational and type(arg) is Float and arg.is_negative is True:
                    # A negative floating coefficient contributes its exact
                    # sign even when its magnitude stays in the remainder.
                    coeff = -coeff
                    rest.append(abs(arg))
                else:
                    rest.append(arg)
            if not rest:
                return coeff, Integer(1)
            if len(rest) == 1:
                return coeff, rest[0]
            if any(type(a) is Float for a in rest):
                # A Float magnitude kept in the remainder is its numeric
                # coefficient again (upstream Mul._from_args canonical form).
                return coeff, Mul(*rest)
            return coeff, Mul(*rest, evaluate=False)
        if _is_numeric_coeff(self, rational):
            return self, Integer(1)
        return Integer(1), self

    def as_coeff_Add(self, rational: bool = False) -> tuple["Expr", "Expr"]:
        """Split a numeric additive coefficient from the rest."""
        if type(self) is Add:
            coeff: Expr = Integer(0)
            rest: list[Expr] = []
            for arg in self.args:
                if _is_numeric_coeff(arg, rational):
                    coeff = coeff + arg
                else:
                    rest.append(arg)
            if not rest:
                return coeff, Integer(0)
            if len(rest) == 1:
                return coeff, rest[0]
            return coeff, Add(*rest, evaluate=False)
        if _is_numeric_coeff(self, rational):
            return self, Integer(0)
        return Integer(0), self

    def as_base_exp(self) -> tuple["Expr", "Expr"]:
        """Split a power into ``(base, exp)``. Non-Pow expressions are ``(self, 1)``."""
        if type(self) is Pow:
            base, exp = self.args
            return base, exp
        return self, Integer(1)

    def as_numer_denom(self) -> tuple["Expr", "Expr"]:
        """Split into ``(numerator, denominator)`` without canceling symbolic factors."""
        if isinstance(self, Rational):
            return Integer(self.p), Integer(self.q)
        if type(self) is Float:
            return self, Integer(1)
        if type(self) is Pow:
            base, exp = self.args
            ratio = _exact_ratio(exp)
            if ratio is None or ratio[1] != 1:
                return self, Integer(1)
            numer, denom = base.as_numer_denom()
            power = ratio[0]
            if power < 0:
                numer, denom = denom, numer
                power = -power
            if power == 0:
                return Integer(1), Integer(1)
            return _raise_integer_power(numer, power), _raise_integer_power(denom, power)
        if type(self) is Mul:
            numers: list[Expr] = []
            denoms: list[Expr] = []
            for arg in self.args:
                numer, denom = arg.as_numer_denom()
                numers.append(numer)
                denoms.append(denom)
            return _combine_mul(numers), _combine_mul(denoms)
        if type(self) is Add:
            # Clear rational content before grouping symbolic denominators.
            # In particular, 2*y and 3*y share y, not the product 6*y**2.
            parts = []
            for arg in self.args:
                numer, denom = arg.as_numer_denom()
                nc, numer = numer.as_coeff_Mul(rational=True)
                dc, denom = denom.as_coeff_Mul(rational=True)
                nr, dr = _exact_ratio(nc), _exact_ratio(dc)
                if nr is None or dr is None or dr[0] == 0:
                    return self, Integer(1)
                coefficient = Rational(nr[0] * dr[1], nr[1] * dr[0])
                parts.append((coefficient, numer, denom))
            content_n = math.gcd(*(c.p for c, _, _ in parts))
            content_d = math.lcm(*(c.q for c, _, _ in parts))
            if content_n == 0:
                return Integer(0), Integer(1)
            grouped: dict[Expr, list[Expr]] = {}
            for coefficient, numer, denom in parts:
                scale = coefficient.p * (content_d // coefficient.q) // content_n
                grouped.setdefault(denom, []).append(Integer(scale) * numer)
            denoms = list(grouped)
            if len(denoms) == 1:
                numer = _combine_add([
                    Integer(content_n) * term for term in grouped[denoms[0]]
                ])
                return numer, Integer(content_d) * denoms[0]
            numers = [_combine_add(grouped[d]) for d in denoms]
            terms = [
                _combine_mul(denoms[:i] + [numer] + denoms[i + 1:])
                for i, numer in enumerate(numers)
            ]
            numer = _combine_add(terms)
            # SymPy retains rational content outside the assembled Add.
            if content_n != 1:
                numer = (Mul(Integer(content_n), numer, evaluate=False)
                         if type(numer) is Add else Integer(content_n) * numer)
            return numer, _combine_mul([Integer(content_d)] + denoms)
        return self, Integer(1)

    def could_extract_minus_sign(self) -> bool:
        """Profile-correct vs SymPy 1.14.0.

        Mirrors sympy/core/numbers.py (Number -> extended negativity),
        sympy/core/mul.py (leading Number factor, zoo self-negation guard), and
        sympy/core/add.py:_could_extract_minus_sign (majority count with
        sort_key tie-break against the negated form). Default False.
        """
        if type(self) is Mul:
            if self == (-self):
                return False
            # Upstream canonical Mul carries its Number coefficient in args[0];
            # the native kernel may keep it in any slot, so fold all Number
            # factors (product sign == coefficient sign, magnitude irrelevant).
            saw_number = False
            coefficient_negative = False
            for a in self.args:
                if isinstance(a, Number):
                    saw_number = True
                    if _number_is_extended_negative(a):
                        coefficient_negative = not coefficient_negative
            return saw_number and coefficient_negative
        if type(self) is Add:
            negative_args = sum(1 for i in self.args if i.could_extract_minus_sign())
            positive_args = len(self.args) - negative_args
            if positive_args > negative_args:
                return False
            if positive_args < negative_args:
                return True
            return _add_tie_less(self)
        if isinstance(self, Number):
            return _number_is_extended_negative(self)
        return False

    def __getitem__(self, index: Any) -> Any:
        if not _contains_opaque(self) and self._value.func_name == "Tuple":
            return self.args[index]
        raise TypeError(f"'{type(self).__name__}' object is not subscriptable")

    def __len__(self) -> int:
        if not _contains_opaque(self) and self._value.func_name == "Tuple":
            return len(self.args)
        raise TypeError(f"'{type(self).__name__}' object of type '{type(self).__name__}' has no len()")

    def __iter__(self) -> Any:
        if not _contains_opaque(self) and self._value.func_name == "Tuple":
            return iter(self.args)
        raise TypeError(f"'{type(self).__name__}' object is not iterable")

    def __lt__(self, other: Any) -> Any:
        # Upstream: symbolic comparisons build a relational; comparable
        # real numbers evaluate to true/false.
        try:
            other = sympify(other, strict=True)
        except SympifyError:
            return NotImplemented
        return StrictLessThan(self, other)

    def __le__(self, other: Any) -> Any:
        # Upstream: symbolic comparisons build a relational; comparable
        # real numbers evaluate to true/false.
        try:
            other = sympify(other, strict=True)
        except SympifyError:
            return NotImplemented
        return LessThan(self, other)

    def __gt__(self, other: Any) -> Any:
        # Upstream: symbolic comparisons build a relational; comparable
        # real numbers evaluate to true/false.
        try:
            other = sympify(other, strict=True)
        except SympifyError:
            return NotImplemented
        return StrictGreaterThan(self, other)

    def __ge__(self, other: Any) -> Any:
        # Upstream: symbolic comparisons build a relational; comparable
        # real numbers evaluate to true/false.
        try:
            other = sympify(other, strict=True)
        except SympifyError:
            return NotImplemented
        return GreaterThan(self, other)

    def __add__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("add", (self, other), operator_method=True)
        if retained is not None:
            return retained
        try:
            surface = _surface_arithmetic("add", (self, other))
            if surface is not None:
                return _fold_floats(surface)
            if (_is_numeric_coeff(self, True) and type(other) is Float
                    and math.isfinite(other._as_python_float())):
                return other.__radd__(self)
            return _fold_floats(_wrap(_native_expr(self) + _native_expr(other)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __radd__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("add", (other, self), operator_method=True)
        if retained is not None:
            return retained
        try:
            surface = _surface_arithmetic("add", (other, self))
            if surface is not None:
                return _fold_floats(surface)
            return _fold_floats(_wrap(_native_expr(other) + _native_expr(self)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __sub__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("sub", (self, other), operator_method=True)
        if retained is not None:
            return retained
        try:
            if _contains_opaque(self) or _contains_opaque(other):
                return Add(self, Mul(-1, other))
            if (_is_numeric_coeff(self, True) and type(other) is Float
                    and math.isfinite(other._as_python_float())):
                return other.__rsub__(self)
            return _fold_floats(_wrap(_native_expr(self) - _native_expr(other)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __rsub__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("sub", (other, self), operator_method=True)
        if retained is not None:
            return retained
        try:
            if _contains_opaque(self) or _contains_opaque(other):
                return Add(other, Mul(-1, self))
            return _fold_floats(_wrap(_native_expr(other) - _native_expr(self)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __mul__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("mul", (self, other), operator_method=True)
        if retained is not None:
            return retained
        try:
            surface = _surface_arithmetic("mul", (self, other))
            if surface is not None:
                return _fold_floats(surface)
            if (_is_numeric_coeff(self, True) and type(other) is Float
                    and math.isfinite(other._as_python_float())):
                return other.__rmul__(self)
            left, right = _native_expr(self), _native_expr(other)
            if _literal_product_is_nan((left, right)):
                return nan
            return _fold_floats(_wrap(left * right))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __rmul__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("mul", (other, self), operator_method=True)
        if retained is not None:
            return retained
        try:
            surface = _surface_arithmetic("mul", (other, self))
            if surface is not None:
                return _fold_floats(surface)
            left, right = _native_expr(other), _native_expr(self)
            if _literal_product_is_nan((left, right)):
                return nan
            return _fold_floats(_wrap(left * right))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __truediv__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("div", (self, other), operator_method=True)
        if retained is not None:
            return retained
        try:
            if _contains_opaque(self) or _contains_opaque(other):
                return Mul(self, Pow(other, -1))
            if _is_numeric_coeff(self, True) and type(other) in (float, Float):
                approximate = Float(other) if type(other) is float else other
                if math.isfinite(approximate._as_python_float()):
                    # Sibling numeric classes do not get reflected-operator
                    # precedence. Explicitly use the existing Float lane.
                    return approximate.__rtruediv__(self)
            if not (isinstance(self, (float, Float)) or isinstance(other, (float, Float))):
                ratio_self = _exact_ratio(self)
                ratio_other = _exact_ratio(other)
                if ratio_self is not None and ratio_other is not None:
                    p1, q1 = ratio_self
                    p2, q2 = ratio_other
                    return Rational(p1 * q2, q1 * p2)
                if ratio_other is not None:
                    p2, q2 = ratio_other
                    if p2 != 0:
                        return _fold_floats(_wrap(_native_expr(self) * _native_expr(Rational(q2, p2))))
            reciprocal = Pow(other, -1)
            return _fold_floats(_wrap(_native_expr(self) * _native_expr(reciprocal)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __rtruediv__(self, other: Any) -> "Expr":
        retained = _retained_decimal_arithmetic("div", (other, self), operator_method=True)
        if retained is not None:
            return retained
        try:
            if _contains_opaque(self) or _contains_opaque(other):
                return Mul(other, Pow(self, -1))
            if _is_numeric_coeff(self, True) and type(other) in (float, Float):
                approximate = Float(other) if type(other) is float else other
                if math.isfinite(approximate._as_python_float()):
                    return approximate.__truediv__(self)
            if not (isinstance(self, (float, Float)) or isinstance(other, (float, Float))):
                ratio_self = _exact_ratio(self)
                ratio_other = _exact_ratio(other)
                if ratio_self is not None and ratio_other is not None:
                    p1, q1 = ratio_other
                    p2, q2 = ratio_self
                    return Rational(p1 * q2, q1 * p2)
            reciprocal = Pow(self, -1)
            return _fold_floats(_wrap(_native_expr(other) * _native_expr(reciprocal)))
        except TypeError:
            if _is_sympy_operand(other):
                return NotImplemented
            raise

    def __pow__(self, exponent: Any, modulo: Any = None) -> "Expr":
        if modulo is not None:
            raise TypeError("modular symbolic exponentiation is not implemented")
        retained = _retained_decimal_arithmetic("pow", (self, exponent), operator_method=True)
        if retained is not None:
            return retained
        surface = _surface_arithmetic("pow", (self, exponent))
        if surface is not None:
            return _fold_floats(surface)
        # SymPy 1.14.0 power identities (bead
        # fra-shell-number-canonical-construction-qf6): the native lane keeps
        # Pow(x, 0) etc. applied, the oracle folds them at construction.
        base_int = _admitted_exact_int(self)
        exp_int = _admitted_exact_int(exponent)
        if exp_int is not None:
            if exp_int == 0:
                return _ONE
            if exp_int == 1:
                return self
            if base_int is not None:
                if base_int == 1:
                    return _ONE
                if base_int == 0:
                    if exp_int > 0:
                        return _ZERO
                    return zoo
            if _is_imaginary_unit(self):
                m = exp_int % 4
                if m == 0:
                    return _ONE
                elif m == 1:
                    return I
                elif m == 2:
                    return _NEGATIVE_ONE
                else:
                    return -I
        folded = _float_pow(self, sympify(exponent))
        if folded is not None:
            return folded
        folded = _assumption_pow(self, sympify(exponent))
        if folded is not None:
            return folded
        return _fold_floats(_wrap(_native.py_pow(_native_expr(self), _native_expr(exponent))))

    def __mod__(self, other: Any) -> "Expr":
        from .mod import Mod

        return Mod(self, other)

    def __rmod__(self, other: Any) -> "Expr":
        from .mod import Mod

        return Mod(other, self)

    def __rpow__(self, other: Any) -> "Expr":
        if isinstance(other, (int, Fraction)) or type(other) is float:
            return sympify(other) ** self
        return NotImplemented

    def __neg__(self) -> "Expr":
        retained = _retained_decimal_arithmetic("mul", (-1, self))
        if retained is not None:
            return retained
        surface = _surface_arithmetic("mul", (-1, self))
        if surface is not None:
            return _fold_floats(surface)
        return _fold_floats(_wrap(-_native_expr(self)))

    def __abs__(self) -> "Expr":
        if _contains_opaque(self):
            return Abs(self)
        return _wrap(_native.py_abs(_native_expr(self)))

    def __and__(self, other: Any) -> "Expr":
        from ..logic.boolalg import And
        return And(self, other)

    def __rand__(self, other: Any) -> "Expr":
        from ..logic.boolalg import And
        return And(other, self)

    def __or__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Or
        return Or(self, other)

    def __ror__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Or
        return Or(other, self)

    def __invert__(self) -> "Expr":
        from ..logic.boolalg import Not
        return Not(self)

    def __rshift__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Implies
        return Implies(self, other)

    def __rrshift__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Implies
        return Implies(other, self)

    def __xor__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Xor
        return Xor(self, other)

    def __rxor__(self, other: Any) -> "Expr":
        from ..logic.boolalg import Xor
        return Xor(other, self)


class AtomicExpr(Expr, Atom):
    """An expression that is also an Atom."""

    __slots__ = ()


_SYMBOL_CACHE: dict[tuple, "Symbol"] = {}


@lru_cache(maxsize=256)
def _closed_symbol_assumptions(declarations: tuple) -> tuple:
    """Deduce scalar properties separately from a symbol's typed identity.

    The constructor closure already used for undefined functions preserves
    signed declarations and Python's finite/real/parity partitions. Native
    positive-only queries lose negative premises and use a different meaning
    of finite/nonzero. Retain the declaration as the cache key, never the
    printed symbol name or an ambient assumptions context. Immutable results
    cannot mutate the original declarations or another symbol's closure.
    """
    if not declarations:
        return ()
    try:
        return tuple(_function_assumption_closure(dict(declarations)).items())
    except ValueError as exc:
        if str(exc) == "inconsistent undefined-function assumptions":
            raise ValueError("inconsistent symbol assumptions") from exc
        raise


class Symbol(AtomicExpr):
    __slots__ = ("_assumptions",)

    def __new__(cls, name: str, **assumptions: Any):
        # Oracle-pinned (SymPy 1.14.0): Symbol construction is interned -
        # Symbol('x', positive=True) is Symbol('x', positive=True) -> True,
        # and the same instance comes back through pickle. Only the exact
        # surface class interns; subclasses stay uncached opaque objects.
        if cls is not Symbol:
            return object.__new__(cls)
        key = (
            name,
            tuple(
                sorted(
                    (k, _canonical_assumption_value(v))
                    for k, v in assumptions.items()
                    if v is not None
                )
            ),
        )
        cached = _SYMBOL_CACHE.get(key)
        if cached is not None:
            return cached
        return object.__new__(cls)

    def __init__(self, name: str, **assumptions: Any):
        if hasattr(self, "_assumptions"):
            return  # interned cache hit; already fully initialized
        if not isinstance(name, str):
            raise TypeError("Symbol name must be a string")
        if name.startswith(_DUMMY_PREFIX):
            raise ValueError("Symbol name collides with Dummy intern encoding")
        # Declared values are canonicalized to their semantic truth so
        # equivalent spellings share one atom, one identity digest, and one
        # answer on the assumption properties (pinned oracle: Symbol('x',
        # positive=1).is_positive is True, not 1).
        declarations = {
            k: _canonical_assumption_value(v)
            for k, v in assumptions.items()
            if v is not None
        }
        # Reject contradictions before creating a native handle or publishing
        # a cached/liftable atom. Derived facts must not change its identity.
        _closed_symbol_assumptions(tuple(sorted(declarations.items())))
        self._assumptions = declarations
        # The native handle carries the typed identity, so arithmetic built
        # from this symbol keeps its declared assumptions instead of silently
        # lowering to a plain same-name atom.
        self._value = _native.py_symbol(name, list(_assumption_facts(self)))
        if type(self) is Symbol:
            # Only the exact surface class owns a lift-back target: a custom
            # subclass stays opaque and must never capture a native atom.
            _register_surface_symbol(self)
            _SYMBOL_CACHE[(
                self.name,
                tuple(sorted(self._assumptions.items())),
            )] = self

    @property
    def name(self) -> str:
        return str(self)

    def _get_assumption(self, key: str) -> bool | None:
        declarations = self._assumptions
        _charge_nested_if_active(len(declarations) + 1)
        # A declaration snapshot also prevents a previously cached answer
        # from hiding a later inconsistent mutation of this private mapping.
        for name, value in _closed_symbol_assumptions(tuple(sorted(declarations.items()))):
            if name == key:
                return value
        return None

    @property
    def is_positive(self) -> bool | None:
        return self._get_assumption("positive")

    @property
    def is_negative(self) -> bool | None:
        return self._get_assumption("negative")

    @property
    def is_zero(self) -> bool | None:
        return self._get_assumption("zero")

    @property
    def is_nonzero(self) -> bool | None:
        return self._get_assumption("nonzero")

    @property
    def is_real(self) -> bool | None:
        return self._get_assumption("real")

    @property
    def is_complex(self) -> bool | None:
        return self._get_assumption("complex")

    @property
    def is_rational(self) -> bool | None:
        return self._get_assumption("rational")

    @property
    def is_integer(self) -> bool | None:
        return self._get_assumption("integer")

    @property
    def is_even(self) -> bool | None:
        return self._get_assumption("even")

    @property
    def is_odd(self) -> bool | None:
        return self._get_assumption("odd")

    @property
    def is_prime(self) -> bool | None:
        return self._get_assumption("prime")

    @property
    def is_composite(self) -> bool | None:
        return self._get_assumption("composite")

    @property
    def is_commutative(self) -> bool:
        value = self._get_assumption("commutative")
        return True if value is None else value

    @property
    def is_nonnegative(self) -> bool | None:
        return self._get_assumption("nonnegative")

    @property
    def is_nonpositive(self) -> bool | None:
        return self._get_assumption("nonpositive")

    @property
    def is_finite(self) -> bool | None:
        return self._get_assumption("finite")

    @property
    def is_infinite(self) -> bool | None:
        return self._get_assumption("infinite")

    def __repr__(self) -> str:
        return self.name

    def _srepr(self) -> str:
        if self._assumptions:
            items = ", ".join(f"{k}={v!r}" for k, v in sorted(self._assumptions.items()))
            return f"Symbol({self.name!r}, {items})"
        return f"Symbol({self.name!r})"


class Dummy(Symbol):
    """Fresh symbolic atom with a unique integer identity and declared facts."""

    __slots__ = ("_dummy_name", "_dummy_number")

    is_Dummy = True
    is_Symbol = True

    def __new__(cls, name: str | None = None, dummy_index: Any = None,
                **assumptions: Any):
        # Unlike exact Symbol construction, fresh Dummies are never interned
        # by their spelling or assumptions. An explicit index reconstructs an
        # existing identity without reusing its Python object.
        return object.__new__(cls)

    def __str__(self) -> str:
        # Oracle-pinned (SymPy 1.14.0): str(Dummy('d')) == '_d'; the
        # intern encoding stays internal.
        return f"_{self._dummy_name}"

    def __init__(self, name: str | None = None, dummy_index: Any = None,
                 **assumptions: Any):
        if name is None:
            if dummy_index is not None:
                raise AssertionError("If you specify a dummy_index, you must also provide a name")
            name = f"Dummy_{_dummy_next}"
        if not isinstance(name, str):
            raise TypeError("Dummy name must be a string")
        number = (_allocate_dummy_number() if dummy_index is None
                  else _dummy_integer_index(dummy_index))
        self._dummy_name = name
        self._dummy_number = number if dummy_index is None else dummy_index
        declarations = {
            key: _canonical_assumption_value(value)
            for key, value in assumptions.items()
            if value is not None
        }
        _require_supported_dummy_assumptions(declarations)
        _closed_symbol_assumptions(tuple(sorted(declarations.items())))
        self._assumptions = declarations
        self._value = _native.py_symbol(
            _dummy_intern_name(name, number), list(_assumption_facts(self))
        )
        _note_dummy_number(number)
        if type(self) is Dummy:
            _register_surface_symbol(self, preserve_existing=True)

    @property
    def name(self) -> str:
        return self._dummy_name

    @property
    def dummy_index(self) -> Any:
        return self._dummy_number

    def _srepr(self) -> str:
        # SymPy 1.14.0 preserves declared fact order and appends the identity.
        # Native binding facts remain independently sorted for canonical identity.
        facts = [f"{key}={value!r}" for key, value in self._assumptions.items()]
        arguments = [repr(self._dummy_name), *facts, f"dummy_index={self._dummy_number}"]
        return f"Dummy({', '.join(arguments)})"

    @classmethod
    def _from_intern(cls, name: str, number: Any, value: Any = None,
                     assumptions: tuple = ()) -> "Dummy":
        dummy = object.__new__(cls)
        dummy._dummy_name = name
        dummy._dummy_number = number
        declarations = {
            key: _canonical_assumption_value(fact)
            for key, fact in assumptions
            if fact is not None
        }
        _require_supported_dummy_assumptions(declarations)
        _closed_symbol_assumptions(tuple(sorted(declarations.items())))
        dummy._assumptions = declarations
        native_number = _dummy_integer_index(number)
        dummy._value = (
            value if value is not None else _native.py_symbol(
                _dummy_intern_name(name, native_number), list(_assumption_facts(dummy))
            )
        )
        _note_dummy_number(native_number)
        if type(dummy) is Dummy:
            _register_surface_symbol(dummy, preserve_existing=True)
        return dummy


def _restore_dummy(name: str, number: Any, assumptions: tuple = ()) -> Dummy:
    return Dummy._from_intern(name, number, assumptions=assumptions)


def _restore_symbol(cls: type, name: str, assumptions: tuple) -> "Symbol":
    """Unpickle a symbol together with its declared assumptions.

    Dropping assumptions here would hand back an atom that is not equal to the
    one that was pickled, since identity is declaration-driven.
    """
    return cls(name, **dict(assumptions))


class Number(AtomicExpr):
    """Base class for exact numbers in the compatibility shell."""

    __slots__ = ()


class Rational(Number):
    __slots__ = ()

    def __new__(cls, p: Any, q: Any = None):
        if cls is Rational:
            # SymPy 1.14.0 construction semantics (bead
            # fra-shell-number-canonical-construction-qf6): zero q
            # is nan for 0/0, otherwise zoo; exact integers promote to Integer
            # (routing the 0/1/-1 singletons); everything else normalizes sign.
            retained = globals().get("_ExactDecimalFloat")
            if type(p) is retained or type(q) is retained:
                from ._decimal_arithmetic import exact_rational

                return exact_rational(p, 1 if q is None else q)
            if q is None:
                numerator_p, numerator_q = _exact_rational_argument(p)
                denominator_p, denominator_q = 1, 1
            else:
                numerator_p, numerator_q = _exact_rational_argument(p)
                denominator_p, denominator_q = _exact_rational_argument(q)
            num = numerator_p * denominator_q
            den = numerator_q * denominator_p
            if den == 0:
                return nan if num == 0 else zoo
            common = math.gcd(abs(num), abs(den))
            if common:
                num //= common
                den //= common
            if den < 0:
                num, den = -num, -den
            if den == 2 and num == 1:
                return _HALF
            if den == 1:
                return Integer(num)
            obj = object.__new__(cls)
            obj._value = _native.py_rational(num, den)
            return obj
        return object.__new__(cls)
    @property
    def p(self) -> int:
        return self._value.exact_numerator()

    @property
    def q(self) -> int:
        return self._value.exact_denominator()

    def __float__(self) -> float:
        # Divide exact integers before rounding: either component can exceed
        # binary64's range even when their ratio is finite. SymPy converts an
        # out-of-range ratio to signed infinity rather than raising overflow.
        numerator, denominator = self.p, self.q
        try:
            return numerator / denominator
        except OverflowError:
            return -math.inf if numerator < 0 else math.inf

    def __int__(self) -> int:
        # Truncate toward zero without losing exact bits or overflowing a float.
        numerator, denominator = self.p, self.q
        magnitude = abs(numerator) // denominator
        return -magnitude if numerator < 0 else magnitude

    def __init__(self, *args: Any, **kwargs: Any):
        # __new__ builds the native value (or routes to a promoted singleton);
        # type(instance).__init__ receives the ORIGINAL caller args regardless
        # of which class __new__ returned, so this must accept anything.
        pass

    @property
    def p(self) -> int:
        return self._value.exact_numerator()

    @property
    def q(self) -> int:
        return self._value.exact_denominator()

    # Tri-valued assumption properties, pinned against SymPy 1.14.0 for
    # concrete rationals (gauntlet bead fra-shell-atom-assumptions-bypasses-7o3,
    # fresh-eyes finding 7): the native value is exact, so every answer is a
    # concrete True/False — never None.
    @property
    def is_positive(self) -> bool:
        return self.p > 0

    @property
    def is_negative(self) -> bool:
        return self.p < 0

    @property
    def is_zero(self) -> bool:
        return self.p == 0

    @property
    def is_nonnegative(self) -> bool:
        return self.p >= 0

    @property
    def is_nonpositive(self) -> bool:
        return self.p <= 0

    @property
    def is_real(self) -> bool:
        return True

    @property
    def is_integer(self) -> bool:
        return self.q == 1

    @property
    def is_even(self) -> bool:
        return self.q == 1 and self.p % 2 == 0

    @property
    def is_odd(self) -> bool:
        return self.q == 1 and self.p % 2 != 0

    @property
    def is_prime(self) -> bool:
        if self.q != 1 or self.p < 2:
            return False
        from ..ntheory import isprime as _isprime

        return bool(_isprime(int(self.p)))

    @property
    def is_composite(self) -> bool:
        if self.q != 1 or self.p < 4:
            return False
        return not self.is_prime


class Integer(Rational):
    __slots__ = ()
    is_Integer = True

    def __new__(cls, i: int):
        v = _exact_integer_argument(i)
        if cls is Integer:
            # Construction routing to the SymPy 1.14.0 integer singletons
            # (bead fra-shell-number-canonical-construction-qf6).
            if v == 0:
                return _ZERO
            if v == 1:
                return _ONE
            if v == -1:
                return _NEGATIVE_ONE
        obj = object.__new__(cls)
        obj._value = _native.py_integer(v)
        return obj

    def __init__(self, *args: Any, **kwargs: Any):
        # __new__ sets the native value (or routes to a promoted singleton);
        # type(instance).__init__ gets the ORIGINAL caller args regardless of
        # which class __new__ returned, so this must accept anything.
        pass

    @property
    def p(self) -> int:
        return self._value.exact_numerator()

    @property
    def q(self) -> int:
        return 1

class Zero(Integer):
    """The singleton integer zero (SymPy 1.14: sympy.core.numbers.Zero).

    Profile identity: type name ``Zero``, module ``sympy.core.numbers``,
    ``is_Zero`` True, repr ``0``. Arithmetic results are not required to stay
    in this class; the registry hands out this single instance.
    """

    __slots__ = ()
    is_Zero = True

    def __new__(cls):
        obj = object.__new__(cls)
        obj._value = _native.py_integer(0)
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __reduce__(self):
        return _restore_zero, ()

    def _srepr(self) -> str:
        # Oracle parity: sympy.srepr(S.Zero) == "Integer(0)".
        return "Integer(0)"


Zero.__module__ = "sympy.core.numbers"
_ZERO = Zero()


class One(Integer):
    """The singleton integer one (SymPy 1.14: sympy.core.numbers.One)."""

    __slots__ = ()
    is_One = True

    def __new__(cls):
        obj = object.__new__(cls)
        obj._value = _native.py_integer(1)
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __reduce__(self):
        return _restore_one, ()

    def _srepr(self) -> str:
        # Oracle parity: sympy.srepr(S.One) == "Integer(1)".
        return "Integer(1)"

One.__module__ = "sympy.core.numbers"
_ONE = One()


class NegativeOne(Integer):
    """The singleton integer minus one (SymPy 1.14: NegativeOne)."""

    __slots__ = ()
    is_NegativeOne = True

    def __new__(cls):
        obj = object.__new__(cls)
        obj._value = _native.py_integer(-1)
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __reduce__(self):
        return _restore_negative_one, ()

    def _srepr(self) -> str:
        # Oracle parity: sympy.srepr(S.NegativeOne) == "Integer(-1)".
        return "Integer(-1)"


NegativeOne.__module__ = "sympy.core.numbers"
_NEGATIVE_ONE = NegativeOne()


def _restore_zero():
    return _ZERO


def _restore_one():
    return _ONE


def _restore_negative_one():
    return _NEGATIVE_ONE


class Half(Rational):
    """The singleton rational one-half (SymPy 1.14: sympy.core.numbers.Half).

    Oracle semantics: Rational(1, 2), Rational(2, 4), Rational(3, 6) are ALL
    this singleton; negative one-half stays a plain Rational.
    """

    __slots__ = ()

    def __new__(cls):
        obj = object.__new__(cls)
        obj._value = _native.py_rational(1, 2)
        return obj

    def __init__(self, *args, **kwargs):
        pass

    def __reduce__(self):
        return _restore_half, ()

    def _srepr(self) -> str:
        # Oracle parity: sympy.srepr(S.Half) == "Rational(1, 2)".
        return "Rational(1, 2)"


Half.__module__ = "sympy.core.numbers"
_HALF = Half()


def _restore_half():
    return _HALF


def _float_arithmetic_result(value: float, zero_is_exact: bool = True) -> "Expr":
    """Canonicalize genuine arithmetic zero, but not rounded underflow."""
    return _ZERO if value == 0.0 and zero_is_exact else Float(value)


def _maybe_arithmetic_float(value: Any) -> float | None:
    result = _maybe_python_float(value)
    if result is not None and (type(value) is int or _is_numeric_coeff(value, True)):
        # Rounding an exact operand before the operation can erase a small
        # residual (e.g. (2**53 + 1) - Float(2**53)). Keep that path symbolic.
        if not math.isfinite(result) or result.as_integer_ratio() != _exact_ratio(value):
            return None
    return result


def _has_float(value: Any) -> bool:
    if _contains_opaque(value):
        from ._opaque_arithmetic import stored_args
        pending, seen = [value], set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            try:
                native = Basic.__dict__["_value"].__get__(node, Basic)
            except (AttributeError, TypeError):
                native = None
            if type(native) is _native.Expr and native.has_function(_FLOAT_INTERN):
                return True
            pending.extend(stored_args(node) or ())
        return False
    native = getattr(value, "_value", None)
    return isinstance(native, _native.Expr) and native.has_function(_FLOAT_INTERN)


def _num_fraction(value: Any) -> Fraction | None:
    """Exact value of a finite Integer/Rational/built-in Float atom, else
    None (Float subclasses stay off this fast path)."""
    if type(value) is Float:
        f = value._as_python_float()
        return Fraction(f) if math.isfinite(f) else None
    ratio = _exact_ratio(value) if isinstance(value, Rational) else None
    return Fraction(*ratio) if ratio is not None else None


def _raw_add(args: list) -> "Expr":
    if len(args) == 1:
        return args[0]
    surface = _surface_arithmetic("add", args)
    if surface is not None:
        return surface
    return _wrap(_native.Add(*[_native_expr(a) for a in args], evaluate=True).as_expr())


def _raw_mul(args: list) -> "Expr":
    if len(args) == 1:
        return args[0]
    surface = _surface_arithmetic("mul", args)
    if surface is not None:
        return surface
    return _wrap(_native.Mul(*[_native_expr(a) for a in args], evaluate=True).as_expr())


def _float_pow(base: Any, exponent: Any) -> Any:
    """Numeric powers with a Float operand evaluate to a Float (upstream
    Float(2.0)**-1 -> 0.5, 2**Float(0.5) -> 1.414..., Float(-2.0)**(1/2)
    -> 1.414...*I); None when not admitted (zero base, non-half-integer
    power of a negative base, non-finite operands)."""
    if type(exponent) is int:
        exponent = Integer(exponent)
    if type(base) is int:
        base = Integer(base)
    if not (type(base) is Float or type(exponent) is Float):
        return None
    b, e = _num_fraction(base), _num_fraction(exponent)
    if b is None or e is None:
        return None
    if b == 0:
        return zoo if e < 0 else None
    try:
        if b > 0:
            return _admitted_float(float(b) ** float(e))
        if e.denominator == 1:
            return _admitted_float(float(b) ** int(e))
        if (2 * e).denominator != 1:
            return None
        mag = _admitted_float(float(-b) ** float(e))
    except (OverflowError, ZeroDivisionError):
        return None
    if mag is not None:
        quarter = int(2 * e) % 4
        return mag * I if quarter == 1 else -mag * I
    return None


def _admitted_float(value: float) -> "Float | None":
    """A finite nonzero binary64 result, else None (keep exact form)."""
    return Float(value) if math.isfinite(value) and value != 0.0 else None


def _fraction_float(value: Fraction) -> "Float | None":
    try:
        return _admitted_float(float(value))
    except OverflowError:
        return None


def _fold_floats(expr: Any) -> Any:
    """SymPy 1.14 Float coefficient arithmetic over an evaluated tree the
    native kernel built with Floats as opaque atoms: the numbers of a Mul
    combine into one Float (exact sum/product, rounded once), a Float
    coefficient distributes over a single Add factor, and Add terms with
    the same non-numeric part and a Float coefficient combine. A Float
    zero coefficient annihilates a Mul; a Float zero term drops from an
    Add (upstream: 0.0*x -> 0, 0.0 + x -> x)."""
    matrix_module = sys.modules.get("sympy.matrices.expressions.matexpr")
    if matrix_module is not None and isinstance(expr, matrix_module.MatrixExpr):
        return expr
    if "_EVALF_OWNERS" in globals():
        from ._decimal_arithmetic import contains_decimal

        if contains_decimal((expr,)):
            return expr
    if isinstance(expr, Float) or not _has_float(expr):
        return expr
    if isinstance(expr, Pow):
        folded = _float_pow(*expr.args)
        return expr if folded is None else folded
    if not isinstance(expr, (Add, Mul)) or hasattr(expr, "_args"):
        return expr
    args = [_fold_floats(a) for a in expr.args]
    if isinstance(expr, Mul):
        nums = [a for a in args if _num_fraction(a) is not None]
        rest = [a for a in args if _num_fraction(a) is None]
        if not any(type(n) is Float for n in nums):
            return _raw_mul(args)
        prod = Fraction(1)
        for n in nums:
            prod *= _num_fraction(n)
        if prod == 0:
            return _ZERO
        coeff = _fraction_float(prod)
        if coeff is None:
            return expr
        if not rest:
            return coeff
        if len(rest) == 1 and isinstance(rest[0], Add):
            return _fold_floats(_raw_add([_raw_mul([coeff, t]) for t in rest[0].args]))
        return _raw_mul([coeff] + rest)
    groups: dict = {}
    order: list = []
    for t in args:
        factors = list(t.args) if isinstance(t, Mul) else [t]
        nums = [f for f in factors if _num_fraction(f) is not None]
        rest = [f for f in factors if _num_fraction(f) is None]
        key = _raw_mul(rest) if rest else _ONE
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(nums)
    terms = []
    for key in order:
        entries = groups[key]
        floaty = any(type(n) is Float for nums in entries for n in nums)
        if not floaty:
            for nums in entries:
                terms.append(_raw_mul(nums + ([key] if key != _ONE else [])) if nums else key)
            continue
        total = Fraction(0)
        for nums in entries:
            c = Fraction(1)
            for n in nums:
                c *= _num_fraction(n)
            total += c
        if total == 0:
            continue
        coeff = _fraction_float(total)
        if coeff is None:
            return expr
        terms.append(coeff if key == _ONE else _raw_mul([coeff, key]))
    if not terms:
        return _ZERO
    return _raw_add(terms)


class Float(Number):
    """Floating-point atom with binary64 or retained decimal storage."""

    __slots__ = ("_dps",)

    def __new__(cls, *args, **kwargs):
        if cls is Float:
            return _allocate_float(*args, **kwargs)
        return super().__new__(cls, *args, **kwargs)

    def __eq__(self, other: object) -> bool:
        # Float structural identity includes precision. This also keeps
        # equality transitive when retained and binary64 Float owners mix.
        if "_EVALF_OWNERS" in globals():
            from ._decimal_arithmetic import UNHANDLED, equal

            retained = equal(self, other)
            if retained is not UNHANDLED:
                return retained
        if isinstance(other, Float):
            a, b = self._as_python_float(), other._as_python_float()
            if a != a and b != b:
                return True
            if math.isfinite(a) and math.isfinite(b) and self._dps != other._dps:
                return False
            return a == b
        if isinstance(other, float) and not isinstance(other, bool):
            if math.isfinite(self._as_python_float()) and self._dps != 15:
                return False
            return self._as_python_float() == other
        return False

    def __hash__(self) -> int:
        # Oracle parity: hash(Float(1.0)) == hash(Integer(1)) (numeric value
        # hash) even though Float == Integer is structurally False.
        return hash(self._as_python_float())

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __init__(self, value: Any = 0, dps: int = 15):
        if type(dps) is not int or dps < 1:
            raise TypeError("Float dps must be a positive int")
        self._dps = dps
        self._value = _float_intern(_ieee_bits(_admitted_python_float(value)))

    @classmethod
    def _from_native(cls, value: Any) -> "Float":
        obj = object.__new__(cls)
        obj._value = value
        obj._dps = 15
        return obj

    def _as_python_float(self) -> float:
        payload = self._value.args
        if len(payload) != 1:
            raise ValueError("malformed Float intern encoding")
        return _bits_to_float(payload[0].exact_numerator())

    # Tri-valued assumption properties pinned against SymPy 1.14.0: a nan
    # answers None for everything; every other binary64 value answers
    # concretely (Float(0.0).is_integer is True, Float(2.5).is_integer False).
    @property
    def is_positive(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value > 0

    @property
    def is_negative(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value < 0

    @property
    def is_zero(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value == 0.0

    @property
    def is_real(self) -> bool | None:
        return None if math.isnan(self._as_python_float()) else True

    @property
    def is_nonnegative(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value >= 0

    @property
    def is_nonpositive(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value <= 0
    @property
    def is_integer(self) -> bool | None:
        value = self._as_python_float()
        return None if math.isnan(value) else value.is_integer()

    @property
    def dps(self) -> int:
        return self._dps

    @property
    def args(self) -> tuple:
        return ()

    @property
    def func(self):
        return Float

    @property
    def is_number(self) -> bool:
        return True

    @property
    def is_rational(self) -> bool:
        return False

    @property
    def is_symbol(self) -> bool:
        return False

    def evalf(self, n: int = 15, *, budget: Any = None) -> "Float":
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        if type(n) is not int or n < 1:
            raise TypeError("evalf dps must be a positive int")
        if n == self._dps:
            return self
        return Float(self._as_python_float(), n)

    def __float__(self) -> float:
        return self._as_python_float()

    def __int__(self) -> int:
        # Truncates toward zero like SymPy 1.14; nan/inf raise via float().
        return int(self._as_python_float())

    def __abs__(self) -> "Float":
        return Float(abs(self._as_python_float()), self._dps)

    def __neg__(self) -> "Expr":
        if type(self) is not Float:
            return Expr.__neg__(self)
        value = self._as_python_float()
        # SymPy's numeric zero has no negative sign. Keep Float identity
        # and precision metadata instead of lowering to a symbolic Mul.
        return Float(0.0 if value == 0.0 else -value, self._dps)

    def __str__(self) -> str:
        # Oracle str(Float('0.75')) == '0.750000000000000' (15 fixed digits).
        return _str_float_value(self._as_python_float())

    def __repr__(self) -> str:
        # Upstream SymPy: repr == str for Float (oracle: repr(Float(0.0)) ==
        # '0.0', repr(Float('nan')) == 'nan' — not a Float(...) constructor).
        return _str_float_value(self._as_python_float())

    def _srepr(self) -> str:
        return f"Float({self._as_python_float()!r})"

    def __add__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            return _float_arithmetic_result(self._as_python_float() + rhs)
        return Expr.__add__(self, other)

    def __radd__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            return _float_arithmetic_result(rhs + self._as_python_float())
        return Expr.__radd__(self, other)

    def __sub__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            return _float_arithmetic_result(self._as_python_float() - rhs)
        return Expr.__sub__(self, other)

    def __rsub__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            return _float_arithmetic_result(rhs - self._as_python_float())
        return Expr.__rsub__(self, other)

    def __mul__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            lhs = self._as_python_float()
            return _float_arithmetic_result(lhs * rhs, lhs == 0.0 or rhs == 0.0)
        return Expr.__mul__(self, other)

    def __rmul__(self, other: Any) -> "Expr":
        rhs = _maybe_arithmetic_float(other)
        if rhs is not None:
            lhs = self._as_python_float()
            return _float_arithmetic_result(rhs * lhs, lhs == 0.0 or rhs == 0.0)
        return Expr.__rmul__(self, other)

    def __truediv__(self, other: Any) -> "Expr":
        if type(self) is not Float:
            return Expr.__truediv__(self, other)
        lhs = self._as_python_float()
        exact_rhs = None
        if math.isfinite(lhs) and (type(other) is int or _is_numeric_coeff(other, True)):
            # Decide exact zero before binary64 conversion: a tiny nonzero
            # rational must not become a spurious zero divisor.
            exact_rhs = _exact_ratio(other)
            if exact_rhs[0] == 0:
                return nan if lhs == 0.0 else zoo
            if lhs == 0.0:
                return _ZERO
        rhs = _maybe_python_float(other)
        if rhs == 0.0 and exact_rhs is not None:
            return Expr.__truediv__(self, other)
        if rhs is not None:
            if math.isfinite(lhs) and math.isfinite(rhs):
                if rhs == 0.0:
                    # Float zero is structurally distinct from exact zero in
                    # the profiled forward numeric division implementation.
                    raise ZeroDivisionError()
                return _float_arithmetic_result(lhs / rhs, lhs == 0.0)
            return Float(lhs / rhs)
        return Expr.__truediv__(self, other)

    def __rtruediv__(self, other: Any) -> "Expr":
        if type(self) is not Float:
            return Expr.__rtruediv__(self, other)
        divisor = self._as_python_float()
        ratio = None
        if (math.isfinite(divisor)
                and (type(other) in (int, float, Float) or _is_numeric_coeff(other, True))):
            ratio = _exact_ratio(other)
            if ratio is not None:
                # The reflected path constructs a reciprocal and product,
                # unlike forward Float/Float division. Preserve that policy.
                if divisor == 0.0:
                    return nan if ratio[0] == 0 else zoo
                if ratio[0] == 0:
                    return _ZERO
        rhs = _maybe_python_float(other)
        if rhs == 0.0 and ratio is not None and ratio[0] != 0:
            return Expr.__rtruediv__(self, other)
        if rhs is not None:
            if math.isfinite(rhs) and math.isfinite(divisor):
                return _float_arithmetic_result(rhs / divisor, rhs == 0.0)
            return Float(rhs / divisor)
        return Expr.__rtruediv__(self, other)


_FLOAT_DEFAULT_DPS = object()


def _allocate_float(value: Any = 0, dps: Any = _FLOAT_DEFAULT_DPS) -> Float:
    owner = type(value)
    if dps is _FLOAT_DEFAULT_DPS:
        if owner is _ExactDecimalFloat:
            return value
        dps = 15
    if type(dps) is not int or dps < 1:
        raise TypeError("Float dps must be a positive int")
    if owner is _ExactDecimalFloat or (dps > 15 and any(
        owner is kind for kind in (str, int, Integer, Rational, Zero, One, NegativeOne, Half)
    )):
        if owner is str:
            if len(value) > 4096:
                raise ValueError("Float decimal literal exceeds its size limit")
            if value.strip().lower().lstrip("+-") in ("inf", "infinity", "nan"):
                return object.__new__(Float)
        from ._decimal_arithmetic import from_exact_source

        return from_exact_source(value, dps)
    return object.__new__(Float)


def _restore_float(value: float, dps: int) -> Float:
    return Float(value, dps)


class ComplexInfinity(AtomicExpr):
    """Complex infinity (zoo) singleton."""

    __slots__ = ()

    def __init__(self, name: str = "zoo"):
        self._value = _native.Expr("zoo")

    @property
    def is_number(self) -> bool:
        return True

    def __repr__(self) -> str:
        return "zoo"

    def __str__(self) -> str:
        return "zoo"

    def _repr_latex_(self) -> str:
        return r"\tilde{\infty}"

    def _srepr(self) -> str:
        return "zoo"


zoo = ComplexInfinity("zoo")


def _real_sign_of_difference(lhs: Any, rhs: Any) -> int | None:
    """Sign of lhs - rhs for comparable real constants; None when unknown.

    Rationals, indexed real roots and supported one-root rational differences
    use exact native checks. An undecided algebraic comparison stays unknown.
    Other symbol-free constants retain their existing approximate lane.
    Non-real constants raise TypeError, as upstream ordering does.
    """
    if "_EVALF_OWNERS" in globals():
        from ._decimal_arithmetic import UNHANDLED, compare

        retained = compare(lhs, rhs)
        if retained is not UNHANDLED:
            return retained
    r1 = _exact_ratio(lhs)
    r2 = _exact_ratio(rhs)
    if r1 is not None and r2 is not None:
        a = r1[0] * r2[1] - r2[0] * r1[1]
        return (a > 0) - (a < 0)
    if getattr(lhs, "free_symbols", None) or getattr(rhs, "free_symbols", None):
        return None
    for side in (lhs, rhs):
        if side == I or (type(side) is Mul and any(a == I for a in side.args)):
            raise TypeError(f"Invalid comparison of non-real {side}")
    if _bound_algebraic_root_type is not None and (
        _tree_has_bound_algebraic_root(lhs) or _tree_has_bound_algebraic_root(rhs)
    ):
        from ..polys.rootoftools import _algebraic_comparison

        try:
            return _algebraic_comparison(lhs, rhs)
        except (NotImplementedError, ValueError, OverflowError):
            return None
    try:
        d = float(lhs) - float(rhs)
    except (TypeError, ValueError, OverflowError):
        return None
    if d != d:
        return None
    scale = 1.0 + abs(float(lhs)) + abs(float(rhs))
    if abs(d) <= 1e-12 * scale:
        return None
    return 1 if d > 0 else -1


class Relational(Expr):
    """Held comparison. Not a Boolean proof and not a mathematical order."""

    __slots__ = ("_relational_sides",)
    rel_op = "=="

    def __new__(cls, lhs: Any, rhs: Any = 0, evaluate: bool = True, **kwargs: Any):
        lhs = sympify(lhs)
        rhs = sympify(rhs)
        if evaluate:
            decided = cls._decide(lhs, rhs)
            if decided is not None:
                from ..logic.boolalg import false, true

                return true if decided else false
        obj = object.__new__(cls)
        # The native function tag cannot retain an arbitrary Python class's
        # identity. Capture the actual sympified sides before lowering them;
        # later reads must not recover a custom function from its printed name.
        Relational.__dict__["_relational_sides"].__set__(obj, (lhs, rhs))
        from ._opaque_arithmetic import contains_opaque

        obj._value = (None if contains_opaque(lhs) or contains_opaque(rhs)
                      else _native.py_function(cls.__name__, _native_expr(lhs), _native_expr(rhs)))
        return obj

    def __init__(self, lhs: Any, rhs: Any = 0, evaluate: bool = True, **kwargs: Any):
        pass

    @property
    def args(self) -> tuple["Basic", ...]:
        try:
            return Relational.__dict__["_relational_sides"].__get__(self, Relational)
        except AttributeError:
            # Native-only objects have no recoverable original Python sides.
            # Numerical admission handles that case without invoking this lift.
            return Basic.__dict__["args"].__get__(self, Relational)

    @classmethod
    def _decide(cls, lhs: Any, rhs: Any) -> bool | None:
        if cls.rel_op in ("==", "!="):
            if lhs == rhs:
                same = True
            else:
                sign = None
                if not lhs.free_symbols and not rhs.free_symbols:
                    try:
                        sign = _real_sign_of_difference(lhs, rhs)
                    except TypeError:
                        sign = None
                    if sign is None and _exact_ratio(lhs) is not None and _exact_ratio(rhs) is not None:
                        sign = 0
                if sign is None:
                    return None
                same = sign == 0
            return same if cls.rel_op == "==" else not same
        if lhs == rhs and _exact_ratio(lhs) is not None:
            return cls.rel_op in ("<=", ">=")
        sign = _real_sign_of_difference(lhs, rhs)
        if sign is None:
            return None
        return {"<": sign < 0, "<=": sign <= 0, ">": sign > 0, ">=": sign >= 0}[cls.rel_op]

    def __bool__(self) -> bool:
        raise TypeError("cannot determine truth value of Relational")

    @property
    def negated(self) -> "Relational":
        """The logical complement (upstream ``Relational.negated``)."""
        inverse = {
            "==": Unequality, "!=": Equality, "<": GreaterThan,
            "<=": StrictGreaterThan, ">": LessThan, ">=": StrictLessThan,
        }[self.rel_op]
        return inverse(self.lhs, self.rhs, evaluate=False)

    @property
    def canonical(self) -> "Relational":
        """Upstream ``canonical`` (subset): numbers move to the right side."""
        lhs, rhs = self.lhs, self.rhs
        if _exact_ratio(lhs) is not None and _exact_ratio(rhs) is None:
            return self.reversed
        if not lhs.free_symbols and rhs.free_symbols:
            return self.reversed
        return self

    @property
    def reversed(self) -> "Relational":
        flipped = {
            "==": Equality, "!=": Unequality, "<": StrictGreaterThan,
            "<=": GreaterThan, ">": StrictLessThan, ">=": LessThan,
        }[self.rel_op]
        return flipped(self.rhs, self.lhs, evaluate=False)

    def subs(self, *args: Any, **kwargs: Any) -> Any:
        return type(self)(self.lhs.subs(*args, **kwargs), self.rhs.subs(*args, **kwargs))

    @property
    def lts(self) -> Basic:
        return self.lhs if self.rel_op in ("<", "<=") else self.rhs

    @property
    def gts(self) -> Basic:
        return self.lhs if self.rel_op in (">", ">=") else self.rhs

    @property
    def lhs(self) -> Basic:
        return Relational.__dict__["args"].__get__(self, Relational)[0]

    @property
    def rhs(self) -> Basic:
        return Relational.__dict__["args"].__get__(self, Relational)[1]

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        # Oracle-pinned: strict/order relations render in operator form
        # (Lt(x, 3) -> 'x < 3'); Equality/Unequality keep function form
        # (Eq(x, 2), Ne(x, 2)).
        if self.rel_op in ("<", ">", "<=", ">="):
            return f"{self.lhs} {self.rel_op} {self.rhs}"
        name = {Equality: "Eq", Unequality: "Ne"}.get(type(self), type(self).__name__)
        return f"{name}({self.lhs}, {self.rhs})"


class Equality(Relational):
    rel_op = "=="


Eq = Equality


class Unequality(Relational):
    rel_op = "!="


Ne = Unequality


class StrictLessThan(Relational):
    rel_op = "<"


Lt = StrictLessThan


class LessThan(Relational):
    rel_op = "<="


Le = LessThan


class StrictGreaterThan(Relational):
    rel_op = ">"


Gt = StrictGreaterThan


class GreaterThan(Relational):
    rel_op = ">="


Ge = GreaterThan



class _SingletonRegistry:
    """Exact-atom registry. ``S(float)`` constructs compatibility ``Float``."""

    @property
    def Zero(self) -> "Zero":
        return _ZERO

    @property
    def One(self) -> "One":
        return _ONE

    @property
    def NegativeOne(self) -> "NegativeOne":
        return _NEGATIVE_ONE

    @property
    def Half(self) -> "Half":
        return _HALF

    @property
    def Infinity(self) -> Expr:
        return Expr("oo")

    @property
    def NegativeInfinity(self) -> Expr:
        return Expr("-oo")

    @property
    def ComplexInfinity(self) -> ComplexInfinity:
        return zoo
    @property
    def NaN(self) -> Expr:
        return nan

    @property
    def Pi(self) -> Expr:
        return Expr("pi")

    @property
    def Exp1(self) -> Expr:
        return Expr("E")

    @property
    def ImaginaryUnit(self) -> Expr:
        return Expr("I")

    @property
    def true(self) -> Any:
        from ..logic.boolalg import true
        return true

    @property
    def false(self) -> Any:
        from ..logic.boolalg import false
        return false

    @property
    def EmptySet(self) -> Any:
        from ..sets.sets import EmptySet
        return EmptySet()

    @property
    def UniversalSet(self) -> Any:
        from ..sets.sets import UniversalSet
        return UniversalSet()

    @property
    def Reals(self) -> Any:
        from ..sets.sets import Reals
        return Reals()

    @property
    def Integers(self) -> Any:
        from ..sets.fancysets import Integers
        return Integers()

    @property
    def Naturals(self) -> Any:
        from ..sets.fancysets import Naturals
        return Naturals()

    @property
    def Naturals0(self) -> Any:
        from ..sets.fancysets import Naturals0
        return Naturals0()

    @property
    def Rationals(self) -> Any:
        from ..sets.fancysets import Rationals
        return Rationals()

    @property
    def Complexes(self) -> Any:
        from ..sets.fancysets import Complexes
        return Complexes()

    def __call__(self, value: Any) -> Basic:
        if isinstance(value, Basic):
            return value
        if type(value) is bool:
            return Integer(1 if value else 0)
        if type(value) is int:
            return Integer(value)
        if type(value) is float:
            return Float(value)
        raise TypeError(f"cannot convert {type(value).__name__} through S")


S = _SingletonRegistry()
pi = Expr("pi")
E = Expr("E")
I = Expr("I")
oo = Expr("oo")
nan = Expr("nan")
EulerGamma = Expr("EulerGamma")
Catalan = Expr("Catalan")
GoldenRatio = Expr("GoldenRatio")




class AssocOp(Basic):
    """Associative operator base (SympPy 1.14: sympy.core.operations.AssocOp).

    Present so the shell MRO matches the pinned oracle's for Add/Mul; the
    oracle MRO is Add -> Expr -> AssocOp -> Basic.
    """

    __slots__ = ()

    @classmethod
    def make_args(cls, expr: Any) -> tuple:
        """``expr.args`` when ``expr`` is a ``cls`` node, else ``(expr,)``."""
        expr = sympify(expr)
        if isinstance(expr, cls):
            return tuple(expr.args)
        return (expr,)

    def _has_matcher(self):
        """Match an exact argument subset without algebraic rewriting."""
        owner = type(self)
        commuting = set()
        ordered = []
        for argument in self.args:
            if argument.is_commutative is True:
                commuting.add(argument)
            else:
                ordered.append(argument)

        def contains(node):
            if not isinstance(node, owner):
                return False
            available = set()
            sequence = []
            for argument in node.args:
                if argument.is_commutative is True:
                    available.add(argument)
                else:
                    sequence.append(argument)
            if not commuting.issubset(available):
                return False
            width = len(ordered)
            return not ordered or any(
                sequence[start:start + width] == ordered
                for start in range(len(sequence) - width + 1)
            )

        return contains


_ASSOC_HAS_MATCHER = AssocOp._has_matcher
_ASSOC_HAS_MATCHER_CODE = _ASSOC_HAS_MATCHER.__code__


AssocOp.__module__ = "sympy.core.operations"


class Add(Expr, AssocOp):
    __slots__ = ("_args",)

    def __new__(cls, *args: Any, evaluate: bool = True):
        if not args:
            return _ZERO
        if len(args) == 1:
            return args[0] if isinstance(args[0], Basic) else _wrap(_native_expr(args[0]))
        if evaluate and cls is Add:
            retained = _retained_decimal_arithmetic("add", args)
            if retained is not None:
                return retained
        surface = _surface_arithmetic("add", args, evaluate=evaluate, cls=cls)
        if surface is not None:
            return _fold_floats(surface) if evaluate else surface
        native_args = [_native_expr(arg) for arg in args]
        val = _native.Add(*native_args, evaluate=evaluate).as_expr()
        if evaluate and val.has_function(_FLOAT_INTERN):
            return _fold_floats(_wrap(val))
        if evaluate:
            # Canonical args order (bead fra-add-args-canonical-order-o1i):
            # the pinned oracle sorts Add args in EVERY case — Add(-8, w)
            # and Add(w, -8) both read (-8, w); Add(z, y) and Add(y, z) both
            # read (y, z). The native kernel now canonicalizes too, so the
            # no-fold path surfaces the native (canonical) order directly.
            return _wrap(val)
        obj = object.__new__(cls)
        # Held forms preserve the caller's argument order exactly (oracle:
        # Add(-8, w, evaluate=False).args == (-8, w)); the native lane may
        # reorder, so the surface args come from the construction tuple.
        obj._args = tuple(a if isinstance(a, Basic) else _wrap(_native_expr(a)) for a in args)
        obj._value = val
        return obj

    def __init__(self, *args: Any, evaluate: bool = True):
        pass

    @property
    def args(self) -> tuple["Basic", ...]:
        if hasattr(self, "_args"):
            return self._args
        return super().args

    def __neg__(self) -> "Expr":
        # Profile-correct vs SymPy 1.14.0 Add.__neg__: distribute over terms.
        # -(x - 1) must canonicalize to (1, -x), never an unfolded Mul(-1, Add).
        return Add(*(-arg for arg in self.args))


class Mul(Expr, AssocOp):
    __slots__ = ("_args",)

    def __new__(cls, *args: Any, evaluate: bool = True):
        if not args:
            return _ONE
        if len(args) == 1:
            return args[0] if isinstance(args[0], Basic) else _wrap(_native_expr(args[0]))
        if evaluate and cls is Mul:
            retained = _retained_decimal_arithmetic("mul", args)
            if retained is not None:
                return retained
        surface = _surface_arithmetic("mul", args, evaluate=evaluate, cls=cls)
        if surface is not None:
            return _fold_floats(surface) if evaluate else surface
        native_args = [_native_expr(arg) for arg in args]
        if evaluate and _literal_product_is_nan(native_args):
            return nan
        val = _native.Mul(*native_args, evaluate=evaluate).as_expr()
        if evaluate:
            return _fold_floats(_wrap(val))
        obj = object.__new__(cls)
        obj._args = tuple(a if isinstance(a, Basic) else _wrap(_native_expr(a)) for a in args)
        obj._value = val
        return obj

    def __init__(self, *args: Any, evaluate: bool = True):
        pass

    @property
    def args(self) -> tuple["Basic", ...]:
        if hasattr(self, "_args"):
            return self._args
        args = super().args
        # The native kernel orders an interned Float after the symbolic
        # factors; upstream's Mul keeps its Number coefficient first.
        if len(args) > 1 and not isinstance(args[0], Number) and any(isinstance(a, Float) for a in args):
            args = tuple([a for a in args if isinstance(a, Number)] + [a for a in args if not isinstance(a, Number)])
        return args

    def __neg__(self) -> "Expr":
        # Profile-correct vs SymPy 1.14.0 Mul.__neg__: flip the leading Number
        # factor; a leading zoo self-negates (zoo == -zoo); otherwise prepend -1.
        args = self.args
        if args and args[0] is zoo:
            return self
        if args and isinstance(args[0], Number):
            return Mul(-args[0], *args[1:])
        return Mul(Integer(-1), *args)


class Pow(Expr):
    __slots__ = ("_args",)

    @property
    def args(self) -> tuple["Basic", ...]:
        # A held power retains its actual surface children. Recovering a
        # custom function solely from its native name can select a different
        # same-named Python class and lose the caller's hook identity.
        try:
            return Pow.__dict__["_args"].__get__(self, Pow)
        except AttributeError:
            return super().args

    @property
    def base(self) -> "Expr":
        return self.args[0]

    @property
    def exp(self) -> "Expr":
        return self.args[1]

    def __new__(cls, base: Any, exponent: Any, evaluate: bool = True):
        if evaluate and cls is Pow:
            retained = _retained_decimal_arithmetic("pow", (base, exponent))
            if retained is not None:
                return retained
        surface = _surface_arithmetic("pow", (base, exponent), evaluate=evaluate, cls=cls)
        if surface is not None:
            return _fold_floats(surface) if evaluate else surface
        if evaluate:
            folded = _float_pow(base, exponent)
            if folded is not None:
                return folded
            folded = _assumption_pow(base, exponent)
            if folded is not None:
                return folded
            # SymPy 1.14.0 construction folds (bead
            # fra-shell-number-canonical-construction-qf6): 1**x -> 1,
            # x**0 -> 1, 0**0 -> 1, 0**positive -> 0, 0**negative -> zoo.
            base_int = _admitted_exact_int(base)
            exp_int = _admitted_exact_int(exponent)
            if base_int is not None and exp_int is not None:
                if base_int == 1:
                    return _ONE
                if exp_int == 0:
                    return _ONE
                if base_int == 0:
                    if exp_int > 0:
                        return _ZERO
                    if exp_int < 0:
                        return zoo
            if _is_imaginary_unit(base) and exp_int is not None:
                m = exp_int % 4
                if m == 0:
                    return _ONE
                elif m == 1:
                    return I
                elif m == 2:
                    return _NEGATIVE_ONE
                else:
                    return -I
            if isinstance(base, Mul) and exp_int is not None:
                if all(
                    getattr(f, "is_number", False)
                    or _is_imaginary_unit(f)
                    or _admitted_exact_int(f) is not None
                    for f in base.args
                ):
                    factors = [Pow(f, exponent, evaluate=True) for f in base.args]
                    return Mul(*factors)
            is_half = (
                exponent is S.Half
                or (isinstance(exponent, Rational) and exponent.p == 1 and exponent.q == 2)
            )
            if is_half:
                if base_int is not None:
                    if base_int >= 0:
                        r = math.isqrt(base_int)
                        if r * r == base_int:
                            return Integer(r)
                    else:
                        pos = -base_int
                        r = math.isqrt(pos)
                        if r * r == pos:
                            return Integer(r) * I
                        else:
                            return Pow(Integer(pos), S.Half) * I
                elif isinstance(base, Rational) and base.q > 0:
                    if base.p >= 0:
                        sp = math.isqrt(base.p)
                        sq = math.isqrt(base.q)
                        if sp * sp == base.p and sq * sq == base.q:
                            return Rational(sp, sq)
                    else:
                        pos_p = -base.p
                        sp = math.isqrt(pos_p)
                        sq = math.isqrt(base.q)
                        if sp * sp == pos_p and sq * sq == base.q:
                            return Rational(sp, sq) * I
        val = _native.Pow(
            _native_expr(base), _native_expr(exponent), evaluate=evaluate
        ).as_expr()
        if evaluate:
            return _wrap(val)
        obj = object.__new__(cls)
        obj._value = val
        Pow.__dict__["_args"].__set__(obj, (
            base if isinstance(base, Basic) else _wrap(_native_expr(base)),
            exponent if isinstance(exponent, Basic) else _wrap(_native_expr(exponent)),
        ))
        return obj

    def __init__(self, base: Any, exponent: Any, evaluate: bool = True):
        pass


class Derivative(Expr):
    __slots__ = ("_derivative_args",)

    def __new__(cls, expression: Any, *variables: Any, evaluate: bool = False):
        if evaluate:
            return diff(expression, *variables)
        from ._opaque_arithmetic import contains_opaque

        expression = sympify(expression)
        if not variables:
            variable = _infer_diff_variable(expression)
            if variable is None:
                return _ZERO
            variables = (variable,)
        cleaned_vars = _normalize_diff_args(*variables)
        if not cleaned_vars:
            return expression
        if type(expression) is Derivative:
            cleaned_vars = list(expression.variables) + cleaned_vars
            expression = expression.expr
            if len(cleaned_vars) > _MAX_DIFF_ORDER:
                raise ValueError("formal derivative exceeds the order limit")
        source_args = (expression, *cleaned_vars)
        opaque = any(contains_opaque(arg) for arg in source_args)
        val = (None if opaque else _native.Derivative(
            _native_expr(expression), *(_native_expr(var) for var in cleaned_vars), evaluate=False
        ).as_expr())
        obj = object.__new__(cls)
        Derivative.__dict__["_derivative_args"].__set__(obj, source_args)
        if opaque:
            Basic.__dict__["_surface_args"].__set__(obj, source_args)
        obj._value = val
        return obj

    def __init__(self, expression: Any, *variables: Any, evaluate: bool = False):
        pass

    @property
    def is_Derivative(self) -> bool:
        return True

    @property
    def args(self) -> tuple[Basic, ...]:
        try:
            return Derivative.__dict__["_derivative_args"].__get__(self, Derivative)
        except AttributeError:
            return Basic.__dict__["args"].__get__(self, Derivative)

    @property
    def func(self):
        return type(self)

    @property
    def expr(self) -> Any:
        return Derivative.__dict__["args"].__get__(self, Derivative)[0]

    @property
    def variables(self) -> tuple[Any, ...]:
        return Derivative.__dict__["args"].__get__(self, Derivative)[1:]

    @property
    def variable_count(self) -> tuple[tuple[Basic, int], ...]:
        groups = []
        for variable in self.variables:
            if groups and _aresame_surface(groups[-1][0], variable):
                groups[-1] = (variable, groups[-1][1] + 1)
            else:
                groups.append((variable, 1))
        return tuple(groups)

    @property
    def free_symbols(self) -> set[Symbol]:
        return self.expr.free_symbols

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.args == other.args

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.args))

    def as_finite_difference(self, points: Any = 1, x0: Any = None, wrt: Any = None) -> Any:
        from ..calculus.finite_diff import _as_finite_diff
        return _as_finite_diff(self, points=points, x0=x0, wrt=wrt)


class FunctionClass(type):
    """Metaclass for all SymPy Function classes."""

    def __repr__(cls) -> str:
        return cls.__name__


class Application(Expr):
    """Application of a mathematical function."""

    __slots__ = ()


class Function(Application, metaclass=FunctionClass):
    """Base class for applied mathematical functions."""

    __slots__ = ("_args",)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__name__ != "AppliedUndef" and not cls.__name__.startswith("_"):
            mod = getattr(cls, "__module__", "") or ""
            if mod.startswith("sympy.") and _closed_function_classes is None:
                _known_functions[cls.__name__] = cls
            else:
                _user_functions[cls.__name__] = cls

    def __new__(cls, *args: Any, **options: Any):
        if cls is Function:
            if not args or not isinstance(args[0], str):
                raise TypeError("Function name must be a string")
            if len(args) != 1:
                raise TypeError("Function takes exactly one function name")
            name = str.__str__(args[0])
            if not name:
                raise ValueError("Function name must be non-empty")
            if name == _FLOAT_INTERN or name.startswith(_DUMMY_PREFIX):
                raise ValueError("Function name collides with native intern encoding")
            # Native tag lookup is a lifting operation. Defining a Python
            # function never acquires intrinsic behavior from its spelling.
            return UndefinedFunction(name, **options)

        nargs_spec = (getattr(cls, "_nargs", None) if issubclass(type(cls), UndefinedFunction)
                      else getattr(cls, "nargs", None))
        if nargs_spec is not None:
            allowed_arities = {nargs_spec} if isinstance(nargs_spec, int) else set(nargs_spec)
            if len(args) not in allowed_arities:
                raise TypeError(f"{cls.__name__} takes {nargs_spec} arguments (got {len(args)})")

        # Sympify raw Python values first (fresh-eyes finding 3): upstream
        # sympifies every argument before dispatch, so user eval hooks and
        # the native lane both see shell expressions, never raw ints/floats.
        sympified = tuple(
            a
            if isinstance(a, Basic)
            else _wrap(_native_expr(a))
            if isinstance(a, (int, float, str))
            else a
            for a in args
        )
        evaluate = options.get("evaluate", True)

        # Classmethod eval hook — skipped for evaluate=False (finding 8).
        if evaluate:
            if (issubclass(cls, _NativeFunction) and not _has_user_override(cls, "eval")
                    and not any(_contains_opaque(arg) for arg in sympified)):
                evaluated = cls.eval(*sympified)
                if evaluated is not None:
                    return _wrap(_native_expr(evaluated))
            elif _has_user_override(cls, "eval"):
                target_key, args_key = _callback_effect_keys(cls, "eval", sympified)
                evaluated = _invoke_supervised_callback(
                    "eval",
                    target_key,
                    args_key,
                    cls.eval,
                    sympified,
                    input_exprs=sympified,
                )
                if evaluated is not None:
                    return evaluated if isinstance(evaluated, Basic) else sympify(evaluated)

        obj = object.__new__(cls)
        obj._args = sympified
        name = cls.__name__
        if (not _is_closed_function_class(cls)
                or any(_contains_opaque(arg) for arg in sympified)):
            obj._value = None
            return obj
        native_args = [_native_expr(arg) for arg in sympified]
        obj._value = _native.py_function(name, *native_args)
        return obj

    def __init__(self, *args: Any, **options: Any):
        pass

    @property
    def args(self) -> tuple[Basic, ...]:
        if hasattr(self, "_args"):
            return self._args
        return super().args

    @property
    def func(self):
        return type(self)

    def __repr__(self) -> str:
        return _str_expr(self)

    def __str__(self) -> str:
        return _str_expr(self)


class AppliedUndef(Function):
    """Base class for applied undefined functions."""

    __slots__ = ()

    # Supported declarations remain unknown until the defining class supplies
    # a fact. Keep these on the base so unknowns do not alter factory identity.
    is_algebraic = None
    is_antihermitian = None
    is_extended_negative = None
    is_extended_nonnegative = None
    is_extended_nonpositive = None
    is_extended_nonzero = None
    is_extended_positive = None
    is_extended_real = None
    is_hermitian = None
    is_noninteger = None
    is_polar = None
    is_transcendental = None

    def __new__(cls, *args: Any, **options: Any):
        if cls is AppliedUndef:
            if not args or not isinstance(args[0], str):
                raise TypeError("AppliedUndef requires function name as first argument")
            name = args[0]
            fn = Function(name)
            return fn(*args[1:])
        return super().__new__(cls, *args, **options)

    @property
    def nargs(self):
        return type(self).nargs



class _NativeFunction(Function):
    """Known function whose automatic evaluation is the native kernel's.

    Instances are ordinary Function applications with an exact class (so
    ``isinstance(e, sin)`` and ``e.func is sin`` hold); construction routes
    through the native ``eval`` rules (special values, parity, inverse
    compositions). Exact numeric arguments stay exact; a Float argument
    evaluates numerically at that Float's precision, as upstream does.
    """

    __slots__ = ()

    @classmethod
    def eval(cls, *args: Any) -> Any:
        if any(_contains_opaque(arg) for arg in args):
            return None
        native_args = [_native_expr(a) for a in args]
        if cls is _known_functions.get("Heaviside"):
            _require_closed_function_class(cls)
            if len(native_args) in (1, 2):
                value = cls._eval_known_sign(*(_wrap(arg) for arg in native_args))
                if value is not None:
                    return value
        value = _native.py_eval_function(cls.__name__, native_args)
        if value is not None:
            return _wrap(value)
        floats = [a for a in args if type(a) is Float]
        if floats and all(getattr(a, "is_number", False) for a in args):
            dps = max(f._dps for f in floats)
            held = Function.__new__(cls, *args, evaluate=False)
            try:
                return held.evalf(dps)
            except Exception:
                return None
        return None


_undefined_functions: dict[tuple, Any] = {}
_undefined_function_records: dict[int, tuple] = {}
_FUNCTION_ASSUMPTIONS = frozenset({
    "algebraic", "antihermitian", "commutative", "complex", "composite",
    "even", "extended_negative", "extended_nonnegative", "extended_nonpositive",
    "extended_nonzero", "extended_positive", "extended_real", "finite",
    "hermitian", "imaginary", "infinite", "integer", "irrational", "negative",
    "noninteger", "nonnegative", "nonpositive", "nonzero", "odd", "polar", "positive",
    "prime", "rational", "real", "transcendental", "zero",
})


def _function_assumption_closure(declarations):
    """Close scalar function facts without consulting global assumptions.

    Reuse the signed native-to-Python predicate adaptation. Additional rules
    express the Python finite/extended-real and parity partitions. Missing
    facts remain unknown; contradictions fail before publication or caching.
    These are shell declarations, never native mathematical proof receipts.
    """
    if not declarations:
        return {}
    from ..assumptions._query import NATIVE_PREDICATES, _consequences

    facts = dict(declarations)
    rules = []

    def implies(premises, conclusion):
        rules.append((premises, conclusion))
        if len(premises) == 1:
            name, truth = premises[0]
            other, value = conclusion
            rules.append((((other, not value),), (name, not truth)))

    def conjunction(name, *parts):
        for part in parts:
            implies(((name, True),), part)
        if len(parts) == 1:
            implies(parts, (name, True))

    for name in sorted(NATIVE_PREDICATES):
        positive, negative = _consequences(name)
        if name == "odd":
            # Python's constructor lattice obtains nonzero via integer parity
            # and realness. Keeping it as a primitive implication would also
            # infer odd=False from nonzero=False without the required domain.
            positive, negative = positive - {"nonzero"}, negative - {"zero"}
        for truth, consequences in ((True, positive), (False, negative)):
            for consequence in sorted(consequences):
                if consequence != name or not truth:
                    implies(((name, True),), (consequence, truth))
    for first, second in (
        ("complex", "commutative"), ("extended_real", "commutative"),
        ("real", "hermitian"), ("imaginary", "antihermitian"),
        ("imaginary", "complex"), ("composite", "integer"),
        ("composite", "positive"),
    ):
        implies(((first, True),), (second, True))
    for first, second in (("imaginary", "extended_real"), ("prime", "composite")):
        implies(((first, True),), (second, False))
    conjunction("finite", ("infinite", False))
    conjunction("real", ("extended_real", True), ("finite", True))
    conjunction("irrational", ("real", True), ("rational", False))
    conjunction("transcendental", ("complex", True), ("algebraic", False))
    conjunction("noninteger", ("extended_real", True), ("integer", False))
    conjunction("nonzero", ("real", True), ("zero", False))
    conjunction("nonnegative", ("real", True), ("negative", False))
    conjunction("nonpositive", ("real", True), ("positive", False))
    conjunction("positive", ("nonnegative", True), ("nonzero", True))
    conjunction("negative", ("nonpositive", True), ("nonzero", True))
    conjunction("extended_nonzero", ("extended_real", True), ("zero", False))
    conjunction("extended_nonnegative", ("extended_real", True), ("extended_negative", False))
    conjunction("extended_nonpositive", ("extended_real", True), ("extended_positive", False))
    conjunction("extended_positive", ("extended_nonnegative", True), ("extended_nonzero", True))
    conjunction("extended_negative", ("extended_nonpositive", True), ("extended_nonzero", True))
    for name in ("positive", "negative", "nonpositive", "nonnegative", "nonzero"):
        conjunction(name, ("extended_" + name, True), ("finite", True))
    # Constructor deduction is forward inference, not a SAT closure. A
    # missing domain may not be disproved merely by contraposing a multi-fact
    # rule: finite=True and positive=False do not set extended_positive=False
    # in the pinned constructor's declaration. These finite domain partitions
    # are the directed constructor rules from SymPy 1.14's old assumptions;
    # they intentionally do not implement arbitrary propositional inference.
    domain_rules = (
        ((("even", True), ("positive", True), ("prime", False)), ("composite", True)),
        ((("composite", False), ("positive", True), ("prime", False)), ("even", False)),
        ((("integer", True), ("odd", False)), ("even", True)),
        ((("extended_positive", False), ("extended_real", True), ("zero", False)), ("extended_negative", True)),
        ((("extended_nonpositive", True), ("extended_nonzero", True)), ("extended_negative", True)),
        ((("extended_negative", False), ("extended_real", True)), ("extended_nonnegative", True)),
        ((("extended_positive", False), ("extended_real", True)), ("extended_nonpositive", True)),
        ((("extended_real", True), ("zero", False)), ("extended_nonzero", True)),
        ((("extended_negative", False), ("extended_real", True), ("zero", False)), ("extended_positive", True)),
        ((("extended_nonnegative", True), ("extended_nonzero", True)), ("extended_positive", True)),
        ((("infinite", False), ("real", False)), ("extended_real", False)),
        ((("extended_negative", False), ("extended_positive", False), ("zero", False)), ("extended_real", False)),
        ((("extended_real", True), ("real", False)), ("infinite", True)),
        ((("rational", False), ("real", True)), ("irrational", True)),
        ((("positive", False), ("real", True), ("zero", False)), ("negative", True)),
        ((("nonpositive", True), ("nonzero", True)), ("negative", True)),
        ((("extended_negative", True), ("finite", True)), ("negative", True)),
        ((("extended_real", True), ("integer", False)), ("noninteger", True)),
        ((("negative", False), ("real", True)), ("nonnegative", True)),
        ((("extended_nonnegative", True), ("finite", True)), ("nonnegative", True)),
        ((("positive", False), ("real", True)), ("nonpositive", True)),
        ((("extended_nonpositive", True), ("finite", True)), ("nonpositive", True)),
        ((("extended_nonzero", True), ("finite", True)), ("nonzero", True)),
        ((("even", False), ("integer", True)), ("odd", True)),
        ((("composite", False), ("even", True), ("prime", False)), ("positive", False)),
        ((("negative", False), ("real", True), ("zero", False)), ("positive", True)),
        ((("nonnegative", True), ("nonzero", True)), ("positive", True)),
        ((("extended_positive", True), ("finite", True)), ("positive", True)),
        ((("composite", False), ("even", True), ("positive", True)), ("prime", True)),
        ((("negative", False), ("positive", False), ("zero", False)), ("real", False)),
        ((("extended_real", True), ("infinite", False)), ("real", True)),
        ((("extended_real", True), ("finite", True)), ("real", True)),
        ((("algebraic", False), ("complex", True)), ("transcendental", True)),
        ((("extended_negative", False), ("extended_positive", False), ("extended_real", True)), ("zero", True)),
        ((("negative", False), ("positive", False), ("real", True)), ("zero", True)),
        ((("extended_nonnegative", True), ("extended_nonpositive", True)), ("zero", True)),
        ((("nonnegative", True), ("nonpositive", True)), ("zero", True)),
    )
    rules.extend(domain_rules)
    changed = True
    while changed:
        changed = False
        _charge_nested_if_active(len(rules))
        for premises, (name, truth) in rules:
            if not all(facts.get(key) is value for key, value in premises):
                continue
            if name in facts and facts[name] is not truth:
                raise ValueError("inconsistent undefined-function assumptions")
            if name not in facts:
                facts[name] = truth
                changed = True
    return facts


def _freeze_function_option(value, depth=0, remaining=None):
    """Bounded immutable metadata identity, without invoking user hooks."""
    if remaining is None:
        remaining = [4096]
    remaining[0] -= 1
    if depth > 8 or remaining[0] < 0:
        raise ValueError("undefined-function metadata exceeds its work/depth limit")
    if type(value) in (type(None), bool, int, str, bytes):
        if (type(value) in (str, bytes) and len(value) > 4096
                or type(value) is int and value.bit_length() > 4096):
            raise ValueError("undefined-function metadata exceeds its size limit")
        return (type(value).__name__, value)
    if type(value) is tuple and len(value) <= 64:
        return ("tuple", tuple(_freeze_function_option(item, depth + 1, remaining) for item in value))
    raise NotImplementedError("undefined-function metadata requires bounded immutable built-in values")


def _undefined_function_options(options):
    if len(options) > 64:
        raise ValueError("undefined-function declaration exceeds its option limit")
    assumptions, metadata, original = {}, {}, {}
    arities = None
    arity_list = False
    for key, value in options.items():
        # A str subclass can override hashing/equality. Declaration tokens
        # must retain plain strings so later structural operations run no
        # callbacks from names supplied during construction.
        key = str.__str__(key)
        if len(key) > 256:
            raise ValueError("undefined-function option name exceeds its length limit")
        if key in _FUNCTION_ASSUMPTIONS:
            if key == "commutative" and value is None:
                raise ValueError("commutativity must be True or False")
            if value is not None:
                if type(value) not in (bool, int, float, str, bytes, tuple, list, dict, set, frozenset):
                    raise TypeError("undefined-function assumptions require built-in truth flags")
                assumptions[key] = _canonical_assumption_value(value)
            original[key] = None if value is None else assumptions[key]
        elif key == "nargs":
            if value is None:
                metadata[key] = None
                original[key] = None
                continue
            sequence = value if type(value) in (tuple, list) else (value,)
            if not sequence or len(sequence) > 64:
                raise ValueError("nargs requires one through 64 declared arities; use 0 for no arguments")
            numbers = []
            for item in sequence:
                if type(item) is int:
                    numbers.append(item)
                elif type(item) in (Integer, Zero, One, NegativeOne):
                    numbers.append(item.p)
                else:
                    raise ValueError("nargs requires exact integer arities")
            # Arity-set normalization must not erase the declaration: 2,
            # (2,), (2, 2) and [2] define different functions in SymPy 1.14.
            metadata[key] = tuple(numbers) if type(value) in (tuple, list) else numbers[0]
            arity_list = type(value) is list
            arities = tuple(sorted(set(numbers)))
            original[key] = metadata[key]
        else:
            if (key.startswith("_") or key.startswith("is_")
                    or any(key in base.__dict__ for base in Function.__mro__)):
                raise NotImplementedError("undefined-function options cannot replace implementation attributes")
            _freeze_function_option(value)
            metadata[key] = value
            original[key] = value
    facts = _function_assumption_closure(assumptions)
    # Implied commutativity is a class property, not a defining option;
    # an explicitly supplied commutative declaration remains observable.
    declared = {name: truth for name, truth in facts.items()
                if name != "commutative" or name in assumptions}
    normalized = tuple(sorted({**metadata, **declared}.items()))
    identity = tuple((name, ("list", _freeze_function_option(value))
                      if name == "nargs" and arity_list else _freeze_function_option(value))
                     for name, value in normalized)
    original = tuple(sorted(original.items()))
    cache_identity = tuple((name, ("list", _freeze_function_option(value))
                            if name == "nargs" and arity_list else _freeze_function_option(value))
                           for name, value in original)
    return arities, facts, normalized, identity, arity_list, original, cache_identity


def _undefined_function_semantic_identity(cls, *, require_hashable=False):
    """Immutable shell equality token for a genuine factory declaration.

    This never identifies a native term or grants native admission. Arbitrary
    class bodies cannot acquire it by copying names or private attributes.
    """
    record = _undefined_function_records.get(id(cls))
    if record is None or record[0] is not cls:
        return None
    if require_hashable and record[4]:
        raise TypeError("unhashable type: 'list'")
    return record[1], record[2]


class UndefinedFunction(FunctionClass):
    """Metaclass/callable for undefined functions like Function('f')."""

    def __new__(mcls, name: str, bases=(AppliedUndef,), namespace=None, **options):
        if namespace is not None or bases != (AppliedUndef,) or mcls is not UndefinedFunction:
            # A Python class body is never an undefined-function factory cache
            # hit, even if its name matches an earlier factory declaration.
            namespace = {} if namespace is None else dict(namespace)
            if "nargs" in namespace:
                namespace["_nargs"] = _undefined_function_options({"nargs": namespace.pop("nargs")})[0]
            return super().__new__(mcls, name, bases, namespace, **options)
        if not isinstance(name, str):
            raise TypeError("Function name must be a string")
        name = str.__str__(name)
        arities, facts, normalized, identity, arity_list, original, cache_identity = _undefined_function_options(options)
        key = (name, cache_identity)
        cached = _undefined_functions.get(key)
        if cached is not None:
            return cached
        namespace = {key: value for key, value in normalized if key not in _FUNCTION_ASSUMPTIONS}
        namespace.pop("nargs", None)
        kwargs = dict(normalized)
        if arity_list:
            kwargs["nargs"] = list(kwargs["nargs"])
        namespace.update({"is_" + key: value for key, value in facts.items()})
        namespace.update({
            "_nargs": arities, "_kwargs": kwargs,
            "_undefined_function_options": normalized,
            "_undefined_function_identity": identity,
            "_undefined_function_arity_list": arity_list,
        })
        cls = super().__new__(mcls, name, bases, namespace)
        cls.__module__ = "sympy.core.function"
        _undefined_functions[key] = cls
        _undefined_function_records[id(cls)] = (cls, name, identity, normalized, arity_list)
        return cls

    def __init__(cls, name: str, bases=(AppliedUndef,), namespace=None, **options):
        # __new__ validates and freezes declarations, and may return a cached
        # class. Normalize the single-name factory call to type's three-argument
        # form, which accepts keywords, preserving cooperative metaclass options
        # without applying the declaration again.
        super().__init__(name, bases, {} if namespace is None else namespace, **options)

    @property
    def nargs(cls):
        arities = getattr(cls, "_nargs", None)
        if arities is None:
            return S.Naturals0
        from ..sets.sets import FiniteSet

        return FiniteSet(*arities)

    def __repr__(cls) -> str:
        return cls.__name__

    def __eq__(cls, other: object) -> bool:
        return (type(other) is UndefinedFunction and cls.__name__ == other.__name__
                and getattr(cls, "_undefined_function_identity", ())
                == getattr(other, "_undefined_function_identity", ()))

    def __hash__(cls) -> int:
        if getattr(cls, "_undefined_function_arity_list", False):
            raise TypeError("unhashable type: 'list'")
        return hash(("UndefinedFunction", cls.__name__,
                     getattr(cls, "_undefined_function_identity", ())))


def _restore_undefined_function(name, options, arity_list=False):
    kwargs = dict(options)
    if arity_list:
        kwargs["nargs"] = list(kwargs["nargs"])
    return Function(name, **kwargs)


def _reduce_undefined_function(cls):
    record = _undefined_function_records.get(id(cls))
    if record is None or record[0] is not cls:
        # Preserve standard global-reference pickling for user subclasses.
        # Local classes still produce the ordinary pickle lookup failure.
        return cls.__qualname__
    return _restore_undefined_function, (
        record[1], record[3], record[4],
    )


copyreg.pickle(UndefinedFunction, _reduce_undefined_function)


def _restore_applied_undef(name: str, args: tuple[Any, ...]) -> AppliedUndef:
    return Function(name)(*args)


Tuple = Function("Tuple")


def _expand_symbol_range(name: str) -> list[str]:
    """Upstream range syntax: 'a:3' -> a0 a1 a2, 'x1:4' -> x1 x2 x3,
    'x:z' -> x y z, ':2' -> 0 1 (with an empty prefix)."""
    if ":" not in name:
        return [name]
    head, _, tail = name.partition(":")
    # split the numeric/letter start off the prefix
    i = len(head)
    while i > 0 and head[i - 1].isdigit():
        i -= 1
    prefix, start = head[:i], head[i:]
    stop_digits = tail.isdigit()
    if stop_digits or (tail == "" and start):
        lo = int(start) if start else 0
        hi = int(tail)
        return [f"{prefix}{k}" for k in range(lo, hi)]
    if len(head) >= 1 and len(tail) == 1 and tail.isalpha():
        lo_ch = head[-1]
        base = head[:-1]
        return [f"{base}{chr(c)}" for c in range(ord(lo_ch), ord(tail) + 1)]
    raise ValueError(f"invalid symbol range {name!r}")


def symbols(names: str | Iterable[str], **assumptions: Any):
    """Create one or more symbols (upstream ``symbols``).

    Names split on commas/whitespace; ``a:3``, ``x1:4`` and ``x:z`` ranges
    expand; ``cls=Function`` creates undefined functions; ``seq=True`` (or a
    trailing comma) always returns a tuple.
    """
    seq = bool(assumptions.pop("seq", False))
    cls = assumptions.pop("cls", Symbol)
    if isinstance(names, str):
        if names.strip().endswith(","):
            seq = True
        raw = [part for part in names.replace(",", " ").split() if part]
        parts: list[str] = []
        for part in raw:
            parts.extend(_expand_symbol_range(part))
    else:
        return type(names)(symbols(n, cls=cls, **assumptions) for n in names)
    if not parts:
        raise ValueError("at least one symbol name is required")
    result = tuple(cls(name, **assumptions) for name in parts)
    if len(result) == 1 and not seq and not any(":" in r for r in raw):
        return result[0]
    return result


def _require_symbol(value: Any) -> Symbol:
    if type(value) is Symbol or type(value) is Dummy:
        return value
    if isinstance(value, Symbol):
        raise NotImplementedError(
            "custom Symbol subclasses require a supervised Python override lane"
        )
    raise TypeError("differentiation variable must be a Symbol")


def _substitution_contains_decimal(*values: Any) -> bool:
    if "_EVALF_OWNERS" not in globals():
        return False
    from ._decimal_arithmetic import contains_decimal

    return contains_decimal(values)


def _aresame_surface(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        if (isinstance(a, Float) and isinstance(b, Float)
                and _substitution_contains_decimal(a, b)):
            from ._decimal_arithmetic import equal

            return equal(a, b) is True
        return False
    if _bound_algebraic_root_type is not None and type(a) is _bound_algebraic_root_type:
        return bool(a == b)
    if isinstance(a, Basic) and isinstance(b, Basic):
        if hasattr(a, "_args") or hasattr(b, "_args"):
            a_args = a.args
            b_args = b.args
            return len(a_args) == len(b_args) and all(_aresame_surface(x, y) for x, y in zip(a_args, b_args))
    return bool(a == b)


def _tree_has_bound_algebraic_root(node: Any) -> bool:
    """Find a genuine bound root constant without trusting a function name.

    Ordinary native trees keep their fast path. Numerical evaluation uses a
    separate admitted algebraic-value route; binder detection never replaces
    exact roots with rounded Float values.
    """
    root_type = _bound_algebraic_root_type
    if root_type is None or not isinstance(node, Basic):
        return False
    if type(node) is root_type:
        return True
    try:
        if not _native_expr(node).has_function(root_type.__name__):
            return False
    except (NotImplementedError, TypeError):
        pass
    stack = [node]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, Basic):
            continue
        if type(cur) is root_type:
            # The defining polynomial is bound, not another expression in
            # the surrounding free-symbol or substitution environment.
            return True
        stack.extend(cur.args)
    return False


def _node_has_custom_subs_or_eval(node: Any) -> bool:
    if not isinstance(node, Basic):
        return False
    cls = type(node)
    # Piecewise.subs owns condition identity. Generic native substitution
    # would also replace the legacy BooleanTrue atom when the caller replaces
    # a numeric Symbol("True"), or erase a symbolic guard's wrapper provenance.
    if cls is _known_functions.get("Piecewise"):
        return True
    if _has_user_override(cls, "_eval_subs") or _has_user_override(cls, "eval"):
        return True
    if (
        isinstance(node, Function)
        and not isinstance(node, (_NativeFunction, AppliedUndef))
        and not cls.__module__.startswith("sympy.")
    ):
        return True
    if cls in (Add, Mul) and hasattr(node, "_args"):
        return True
    return False


def _tree_requires_supervised_subs(node: Any) -> bool:
    if _bound_algebraic_root_type is not None and _tree_has_bound_algebraic_root(node):
        return True
    stack = [node]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, Basic):
            continue
        if _node_has_custom_subs_or_eval(cur):
            return True
        if type(cur) in (Add, Mul, Pow, Derivative) or isinstance(cur, Function):
            stack.extend(cur.args)
    return False


def _subs_supervised(node: Any, old_s: Basic, new_s: Basic) -> Basic:
    from ..logic.boolalg import BooleanFalse, BooleanTrue

    retained = tuple(_contains_opaque(value) for value in (node, old_s, new_s))
    boolean_replacement = type(new_s) is BooleanTrue or type(new_s) is BooleanFalse
    if retained[0] or retained[1] or (retained[2] and not boolean_replacement):
        from ._surface_transforms import substitute

        return substitute(node, old_s, new_s)
    if not isinstance(node, Basic):
        return node
    if _aresame_surface(node, old_s):
        return new_s
    cls = type(node)
    if _bound_algebraic_root_type is not None and cls is _bound_algebraic_root_type:
        return node
    if _has_user_override(cls, "_eval_subs"):
        target_key, args_key = _callback_effect_keys(cls, "_eval_subs", (node, old_s, new_s))
        rv = _invoke_supervised_callback(
            "_eval_subs",
            target_key,
            args_key,
            node._eval_subs,
            (old_s, new_s),
            input_exprs=(node, old_s, new_s),
        )
        if rv is not None:
            return rv if isinstance(rv, Basic) else sympify(rv)
    if cls.subs is not Basic.subs and cls.__module__.startswith("sympy."):
        return node.subs(old_s, new_s)
    if not _tree_requires_supervised_subs(node):
        if _substitution_contains_decimal(node, old_s, new_s):
            # The native tree has only IEEE previews. Keep the matched node
            # and replacement on the surface, including algebraic matches.
            from ._surface_transforms import substitute

            return substitute(node, old_s, new_s)
        try:
            return _wrap(_native_expr(node).subs(_native_expr(old_s), _native_expr(new_s)))
        except (NotImplementedError, TypeError):
            pass
    args = node.args
    if not args:
        return node
    new_args = []
    hit = False
    for a in args:
        na = _subs_supervised(a, old_s, new_s) if isinstance(a, Basic) else a
        if not _aresame_surface(na, a):
            hit = True
        new_args.append(na)
    if not hit:
        return node
    return node.func(*new_args)



def _node_has_custom_evalf_hook(node: Any) -> bool:
    if not isinstance(node, Basic):
        return False
    cls = type(node)
    return _has_user_override(cls, "_eval_evalf") or _has_user_override(cls, "_imp_")


def _tree_has_custom_evalf_hook(node: Any) -> bool:
    from ._opaque_arithmetic import stored_args

    stack = [(node, 0)]
    seen = set()
    while stack:
        cur, depth = stack.pop()
        if not isinstance(cur, Basic):
            continue
        if id(cur) in seen:
            continue
        if len(seen) >= 4096 or depth > 64:
            raise ValueError("evalf hook discovery exceeds its node or depth limit")
        seen.add(id(cur))
        if _node_has_custom_evalf_hook(cur):
            return True
        if type(cur) in (Add, Mul, Pow, Derivative) or isinstance(cur, Function):
            children = stored_args(cur)
            if children is None:
                if (type(cur) not in (Add, Mul, Pow, Derivative)
                        and not _is_closed_function_class(type(cur))):
                    continue
                native = _native_expr(cur)
                _native.CompiledFunction._validate_source(native)
                children = tuple(_wrap(child) for child in native.args)
            if len(children) > 4096 - len(seen) - len(stack):
                raise ValueError("evalf hook discovery exceeds its argument limit")
            stack.extend((child, depth + 1) for child in children)
    return False


def _eval_custom_evalf_tree(node: Any, n: int, prec: int) -> Any:
    if not isinstance(node, Basic):
        return node
    cls = type(node)
    if _has_user_override(cls, "_eval_evalf"):
        target_key, args_key = _callback_effect_keys(cls, "_eval_evalf", (node, prec))
        res = _invoke_supervised_callback(
            "_eval_evalf",
            target_key,
            args_key,
            node._eval_evalf,
            (prec,),
            input_exprs=(node,),
        )
        if res is not None:
            return res if isinstance(res, Basic) else sympify(res)
    if _has_user_override(cls, "_imp_"):
        eval_args = tuple(_eval_custom_evalf_tree(a, n, prec).evalf(n) if isinstance(a, Expr) else a for a in node.args)
        target_key, args_key = _callback_effect_keys(cls, "_imp_", eval_args)
        res = _invoke_supervised_callback(
            "_imp_",
            target_key,
            args_key,
            cls._imp_,
            eval_args,
            input_exprs=eval_args,
        )
        if res is not None:
            return res if isinstance(res, Basic) else Float(_admitted_python_float(res), n)
    if not _tree_has_custom_evalf_hook(node):
        return node
    new_args = [_eval_custom_evalf_tree(a, n, prec) for a in node.args]
    return node.func(*new_args)


def _node_has_custom_diff_hook(node: Any) -> bool:
    if not isinstance(node, Basic):
        return False
    cls = type(node)
    if _bound_algebraic_root_type is not None and cls is _bound_algebraic_root_type:
        # Use the existing outer-expression Dummy machinery, while the
        # empty free-symbol set makes this built-in constant's derivative
        # zero before any user callback is considered.
        return True
    return _has_user_override(cls, "_eval_derivative") or _has_user_override(cls, "fdiff")


def _tree_has_custom_diff_hook(node: Any) -> bool:
    stack = [node]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, Basic):
            continue
        if _node_has_custom_diff_hook(cur):
            return True
        if type(cur) in (Add, Mul, Pow, Derivative) or isinstance(cur, Function):
            stack.extend(cur.args)
    return False


def _check_admitted_surface_tree(node: Any) -> None:
    stack = [node]
    while stack:
        cur = stack.pop()
        if not isinstance(cur, Basic):
            continue
        cls = type(cur)
        if (
            cls not in _exact_surface_types()
            and not isinstance(cur, Function)
            and not cls.__module__.startswith("sympy.")
        ):
            if not getattr(cls, "_fsym_supervised_override", False):
                raise NotImplementedError(
                    "custom symbolic subclasses require a supervised Python override lane; "
                    "the native fast path accepts exact built-in classes only"
                )
        if cls in (Add, Mul, Pow, Derivative) or isinstance(cur, Function):
            stack.extend(cur.args)



def _replace_exact_node(tree: Any, target: Basic, replacement: Basic) -> Any:
    if not isinstance(tree, Basic):
        return tree
    if _aresame_surface(tree, target):
        return replacement
    args = tree.args
    if not args:
        return tree
    new_args = []
    changed = False
    for a in args:
        na = _replace_exact_node(a, target, replacement)
        if na is not a:
            changed = True
        new_args.append(na)
    if not changed:
        return tree
    if type(tree) in (Add, Mul, Pow):
        return tree.func(*new_args, evaluate=False)
    if isinstance(tree, Function):
        # These are temporary derivative placeholders, not new public
        # function arguments on which to run an evaluation callback.
        return tree.func(*new_args, evaluate=False)
    return tree.func(*new_args)


def _collect_top_custom_diff_nodes(node: Any, out: list[Basic]) -> None:
    if not isinstance(node, Basic):
        return
    if _node_has_custom_diff_hook(node):
        if not any(_aresame_surface(node, existing) for existing in out):
            out.append(node)
        return
    if type(node) in (Add, Mul, Pow, Derivative) or isinstance(node, Function):
        for a in node.args:
            _collect_top_custom_diff_nodes(a, out)


def _diff_custom_node(node: Basic, symbol: Symbol) -> Expr:
    if hasattr(node, "free_symbols") and symbol not in node.free_symbols:
        return _ZERO
    cls = type(node)
    if _has_user_override(cls, "_eval_derivative"):
        target_key, args_key = _callback_effect_keys(cls, "_eval_derivative", (node, symbol))
        raw = _invoke_supervised_callback(
            "_eval_derivative",
            target_key,
            args_key,
            node._eval_derivative,
            (symbol,),
            input_exprs=(node, symbol),
        )
        if raw is None:
            return Derivative(node, symbol, evaluate=False)
        return raw if isinstance(raw, Basic) else sympify(raw)
    if _has_user_override(cls, "fdiff"):
        terms = []
        for idx, arg in enumerate(node.args, start=1):
            d_arg = _diff_single_supervised(arg, symbol)
            if d_arg != _ZERO and not getattr(d_arg, "is_zero", False):
                target_key, args_key = _callback_effect_keys(cls, "fdiff", (node, idx))
                df_i = _invoke_supervised_callback(
                    "fdiff",
                    target_key,
                    args_key,
                    node.fdiff,
                    (idx,),
                    input_exprs=(node,),
                )
                if df_i is None:
                    if type(arg) not in (Symbol, Dummy):
                        # No valid partial derivative coordinate was supplied.
                        # Retain the complete source derivative; a composite
                        # argument is not an independent symbolic variable.
                        return Derivative(node, symbol, evaluate=False)
                    df_i = Derivative(node, arg, evaluate=False)
                elif not isinstance(df_i, Basic):
                    df_i = sympify(df_i)
                terms.append(d_arg * df_i)
        return Add(*terms) if terms else _ZERO
    return Derivative(node, symbol, evaluate=False)


def _diff_single_supervised(expr: Any, symbol: Symbol) -> Expr:
    from ._opaque_arithmetic import contains_opaque

    if contains_opaque(expr):
        from ._surface_calculus import differentiate

        return differentiate(expr, symbol)
    _check_admitted_surface_tree(expr)
    if not _tree_has_custom_diff_hook(expr):
        _charge_nested_if_active(_expr_node_count(expr))
        return _lift_native_result(_native_expr(expr).diff(_symbol_binding(symbol)), expr, symbol)
    if _node_has_custom_diff_hook(expr):
        return _diff_custom_node(expr, symbol)
    if type(expr) is Add:
        native_terms = []
        custom_terms = []
        for term in expr.args:
            if _tree_has_custom_diff_hook(term):
                custom_terms.append(term)
            else:
                native_terms.append(term)
        parts = []
        if native_terms:
            native_sum = Add(*native_terms, evaluate=False) if len(native_terms) > 1 else native_terms[0]
            _charge_nested_if_active(_expr_node_count(native_sum))
            parts.append(
                _lift_native_result(_native_expr(native_sum).diff(_symbol_binding(symbol)), native_sum, symbol)
            )
        for term in custom_terms:
            parts.append(_diff_single_supervised(term, symbol))
        return Add(*parts) if parts else _ZERO

    custom_nodes: list[Basic] = []
    _collect_top_custom_diff_nodes(expr, custom_nodes)
    dummies: list[tuple[Basic, Dummy]] = []
    outer = expr
    for idx, cnode in enumerate(custom_nodes):
        d = Dummy(f"custom_hook_{idx}")
        dummies.append((cnode, d))
        outer = _replace_exact_node(outer, cnode, d)

    _charge_nested_if_active(_expr_node_count(outer))
    d_outer_dx = _lift_native_result(_native_expr(outer).diff(_symbol_binding(symbol)), outer, symbol)
    for cnode, d in dummies:
        d_outer_dx = _subs_supervised(d_outer_dx, d, cnode)

    total_terms = [d_outer_dx] if d_outer_dx != _ZERO else []
    for cnode, d in dummies:
        _charge_nested_if_active(_expr_node_count(outer))
        d_outer_du = _lift_native_result(_native_expr(outer).diff(_symbol_binding(d)), outer, d)
        if d_outer_du != _ZERO and not getattr(d_outer_du, "is_zero", False):
            for c_other, d_other in dummies:
                d_outer_du = _subs_supervised(d_outer_du, d_other, c_other)
            d_cnode = _diff_custom_node(cnode, symbol)
            if d_cnode != _ZERO and not getattr(d_cnode, "is_zero", False):
                total_terms.append(d_outer_du * d_cnode)
    return Add(*total_terms) if total_terms else _ZERO


def _exact_integer_value(value: Any) -> int | None:
    if type(value) is int:
        return value
    if type(value) is Integer:
        return value.p
    return None


_MAX_DIFF_ORDER = 4096


def _infer_diff_variable(expression: Expr) -> Symbol | None:
    free = expression.free_symbols
    if len(free) == 1:
        return _require_symbol(next(iter(free)))
    if not free and expression.is_number:
        return None
    raise ValueError("supply a differentiation variable unless the expression "
                     "has exactly one free symbol or is a numeric constant")


def _diff_coordinate(value: Any) -> Basic:
    value = sympify(value)
    if isinstance(value, Symbol):
        return _require_symbol(value)
    if isinstance(value, AppliedUndef):
        return value
    if isinstance(value, Function):
        # A custom function may explicitly opt into independent coordinates.
        # Read declarations without running an arbitrary descriptor.
        for owner in type.__dict__["__mro__"].__get__(type(value)):
            namespace = type.__dict__["__dict__"].__get__(owner)
            if "_diff_wrt" in namespace:
                if namespace["_diff_wrt"] is True:
                    return value
                break
    if type(value) is Derivative and isinstance(value.expr, AppliedUndef):
        # A jet coordinate must remain a formal partial. Repeated or
        # composite occurrences would instead invoke the chain rule.
        arguments = value.expr.args
        for var in dict.fromkeys(value.variables):
            if not isinstance(var, Symbol):
                raise NotImplementedError("higher function-coordinate partials are unsupported")
            if sum(arg == var for arg in arguments) != 1 or any(
                var in arg.free_symbols for arg in arguments if arg != var
            ):
                break
        else:
            return value
    raise ValueError("cannot differentiate with respect to a non-symbolic "
                     "or dependent expression")


def _normalize_diff_args(*variables: Any) -> list[Basic]:
    """Admit every coordinate and total order before executing any derivative."""
    result = []
    index = 0
    while index < len(variables):
        variable = variables[index]
        index += 1
        count = 1
        if isinstance(variable, (tuple, list)):
            if len(variable) != 2:
                raise ValueError("a variable specification must be a (variable, order) pair")
            variable, count = variable
        elif index < len(variables) and isinstance(variables[index], (int, Integer)):
            count = variables[index]
            index += 1
        if type(count) in (Zero, One, NegativeOne, Integer):
            count = count.p
        if type(count) is not int or count < 0:
            raise ValueError("differentiation order must be a non-negative integer")
        if count > _MAX_DIFF_ORDER - len(result):
            raise ValueError("derivative exceeds the order limit")
        if count:
            result.extend([_diff_coordinate(variable)] * count)
    return result


def diff(expression: Any, *variables: Any, evaluate: bool = True) -> Expr:
    """Differentiate using native rules and supervised hooks, or keep a held derivative."""
    if not evaluate:
        return Derivative(expression, *variables, evaluate=False)
    result = sympify(expression)
    if not variables:
        variable = _infer_diff_variable(result)
        if variable is None:
            return _ZERO
        variables = (variable,)
    normalized_vars = _normalize_diff_args(*variables)
    owns_session = _active_callback_session() is None
    cm = supervised_callback_session() if owns_session else contextlib.nullcontext()
    with cm:
        for symbol in normalized_vars:
            if isinstance(symbol, Symbol):
                result = _diff_single_supervised(result, symbol)
                continue
            derivs = {d: Dummy(f"_deriv_{i}") for i, d in enumerate(result.atoms(Derivative)) if d != symbol}
            if derivs:
                result = result.subs(derivs)
            w = Dummy("_diff_target")
            subbed = result.subs(symbol, w)
            d_sub = diff(subbed, w)
            result = d_sub.subs(w, symbol)
            if derivs:
                result = result.subs({v: k for k, v in derivs.items()})
    return result


def diff_with_receipt(expression: Any, variable: Any) -> tuple[Expr, dict[str, Any]]:
    """Differentiate and return a replayable, independently verified receipt.

    The receipt is produced only after `fsym-calculus`'s derivation verifier
    accepts the claim; a refusal raises instead of returning anything.
    """
    if not isinstance(variable, Symbol):
        raise TypeError("a symbol variable is required for a verified receipt")
    native_result, receipt = _native_expr(expression).diff_with_receipt(
        _symbol_binding(variable)
    )
    return _lift_builtin_result(native_result), dict(receipt)


def replay_diff_receipt(receipt: dict[str, Any], *, expression=None, variable=None) -> bool:
    """Recheck a derivative; optionally require the receiver's exact statement.

    V2 retains the ordered native expression and typed coordinate, including
    distinct atoms with the same spelling. Legacy v1 receipts use their
    original printed-source verifier and cannot establish this extra binding.
    """
    if (expression is None) != (variable is None):
        raise TypeError("supply both expression and variable for bound receipt replay")
    if variable is not None and not isinstance(variable, Symbol):
        raise TypeError("a symbol variable is required for bound receipt replay")
    schema = receipt.get("schema")
    if schema == "fsym.diff.receipt.v2":
        fields = ("typed_statement", "rule", "rhs", "derivative")
        if any(type(receipt.get(key)) is not str for key in fields):
            return False
        trusted = _native.replay_typed_diff_receipt(
            *(receipt[key] for key in fields),
            _native_expr(expression) if expression is not None else None,
            _symbol_binding(variable) if variable is not None else None,
        )
        if trusted is None or receipt.keys() != trusted.keys():
            return False
        # JSON round trips turn the inventory's inner tuples into lists.
        pairs = receipt.get("symbols")
        if type(pairs) not in (list, tuple) or len(pairs) != len(trusted["symbols"]):
            return False
        if any(type(pair) not in (list, tuple) or len(pair) != 2
               or not all(type(item) is str for item in pair) or tuple(pair) != original
               for pair, original in zip(pairs, trusted["symbols"])):
            return False
        return all(type(receipt.get(key)) is type(value) and receipt[key] == value
                   for key, value in trusted.items() if key != "symbols")
    if schema != "fsym.diff.receipt.v1" or expression is not None or "typed_statement" in receipt:
        return False
    name = str(receipt["variable"])
    if receipt.get("variable_plain", True):
        binding = _native.SymbolBinding(name, [])
    else:
        binding = _native.SymbolBinding.from_identity(
            name, str(receipt["variable_identity"])
        )
    return bool(
        _native.verify_diff_receipt_expr(
            str(receipt["expr"]),
            binding,
            str(receipt["rule"]),
            str(receipt["rhs"]),
            str(receipt["derivative"]),
            [tuple(pair) for pair in receipt.get("symbols", ())],
        )
    )


def _expand_power_exp_pass(e: Any) -> Any:
    """power_exp hint: exp(a + b) -> exp(a)*exp(b), x**(a + b) -> x**a*x**b."""
    args = getattr(e, "args", ())
    if not args or not isinstance(e, (Add, Mul, Pow, Function)):
        return e
    if isinstance(e, Function) and getattr(e, "_struct_args", None) is not None:
        return e
    new_args = [_expand_power_exp_pass(a) for a in args]
    if new_args != list(args):
        e = e.func(*new_args)
        args = getattr(e, "args", ())
    if type(e).__name__ == "exp" and isinstance(args[0], Add):
        from ..functions import exp as _exp

        out = _ONE
        for t in args[0].args:
            out = out * _exp(t)
        return out
    if type(e) is Pow and isinstance(args[1], Add):
        out = _ONE
        for t in args[1].args:
            out = out * Pow(args[0], t)
        return out
    return e


def _expand_func_pass(e: Any) -> Any:
    """func hint: binomial(n, k) with integer k -> falling factorial / k!."""
    args = getattr(e, "args", ())
    if not args:
        return e
    new_args = [_expand_func_pass(a) for a in args]
    if new_args != list(args) and isinstance(e, (Add, Mul, Pow, Function)):
        e = e.func(*new_args)
        args = e.args
    if type(e).__name__ == "binomial" and isinstance(args[1], Integer) and args[1].p >= 0:
        n, k = args[0], args[1].p
        num = _ONE
        for i in range(k):
            num = num * (n - i)
        den = 1
        for i in range(2, k + 1):
            den *= i
        return expand(num / den)
    return e


def expand(expression: Any, deep: bool = True, modulus: Any = None, power_base: bool = True,
           power_exp: bool = True, mul: bool = True, log: bool = True,
           multinomial: bool = True, basic: bool = True, **hints: Any) -> Expr:
    """Upstream ``expand`` with hints: ``mul``/``multinomial`` (native),
    ``power_exp`` (exp(x + y) -> exp(x)*exp(y)), ``log`` (with ``force``
    or positivity), ``trig=True``, ``func=True``; hints iterate to a fixed
    point. Held Adds keep their oracle-pinned behavior."""
    if _contains_opaque(expression):
        from ._surface_transforms import expand as surface_expand

        return surface_expand(
            expression, deep=deep, modulus=modulus, power_base=power_base,
            power_exp=power_exp, mul=mul, log=log, multinomial=multinomial,
            basic=basic, **hints,
        )
    if isinstance(expression, Add) and hasattr(expression, "_args"):
        return _expand_held(expression)
    result = sympify(expression)
    force = bool(hints.get("force", False))
    for _ in range(6):
        previous = result
        if mul or multinomial:
            result = _lift_builtin_result(_native_expr(result).expand())
        if power_exp:
            result = _expand_power_exp_pass(result)
        if log:
            from ..simplify.simplify import expand_log as _expand_log

            result = _expand_log(result, force=force)
        if hints.get("trig", False):
            from ..simplify.simplify import expand_trig as _expand_trig

            result = _expand_trig(result)
        if hints.get("func", False):
            result = _expand_func_pass(result)
        if result == previous:
            break
    return result


def _expand_held(expression: Any) -> Expr:
    # Oracle-pinned (SymPy 1.14.0): expand of a held (evaluate=False) Add
    # expands arguments recursively and reconstructs the Add UNEVALUATED -
    # heldness survives expand for Add (expand(Add(x, x, evaluate=False))
    # -> Add(x, x)). Held Mul/Pow are the distribution targets themselves
    # and expand normally (expand(Mul(2, 3, evaluate=False)) -> 6).
    new_args = tuple(
        a.expand() if isinstance(a, Basic) else a for a in expression.args
    )
    # Oracle: the held reconstruction uses canonical term order -
    # non-numeric terms sorted, constants last ascending
    # (expand(Add(y, x, evaluate=False)) -> Add(x, y) held).
    held = Add(*new_args, evaluate=False)
    return Add(*_add_ordered_terms(held), evaluate=False)


def simplify(expression: Any) -> Expr:
    if _contains_opaque(expression):
        from ._surface_transforms import simplify as surface_simplify

        return surface_simplify(expression)
    return _lift_builtin_result(_native_expr(expression).simplify())


def simplify_no_trig(expression: Any) -> Expr:
    """Arithmetic-only simplification: no trigonometric rewrite rules."""
    return _lift_builtin_result(_native.py_simplify_no_trig(_native_expr(expression)))

def simplify_powsimp(expression: Any) -> Expr:
    """Powsimp-mode simplification: symbolic exponent merging, no trig."""
    return _lift_builtin_result(_native.py_simplify_powsimp(_native_expr(expression)))

def simplify_trig_only(expression: Any) -> Expr:
    """TrigOnly-mode simplification: trig folds, no exp combining."""
    return _lift_builtin_result(_native.py_simplify_trig_only(_native_expr(expression)))


class SympifyError(ValueError):
    """Exception raised when an expression cannot be sympified."""
    pass


_FLOAT_LITERAL_HINT = re.compile(r"\d\.|\.\d|\d[eE]")


def _extract_float_literals(text: str) -> tuple[str, dict]:
    """Decimal literals in ``text`` replaced by placeholder names (the
    native parser reads decimals as exact rationals; upstream sympify
    reads them as Floats). Returns the rewritten text and the
    placeholder -> literal map; the text is unchanged when it has none."""
    if not _FLOAT_LITERAL_HINT.search(text):
        return text, {}
    import io
    import tokenize

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return text, {}
    floats: dict = {}
    out = []
    for tok in tokens:
        if (tok.type == tokenize.NUMBER and ("." in tok.string or "e" in tok.string.lower())
                and not tok.string.lower().endswith("j")
                and not tok.string.lower().startswith(("0x", "0o", "0b"))):
            name = "_fsymflt%d_" % len(floats)
            floats[name] = tok.string
            out.append((tokenize.NAME, name))
        else:
            out.append((tok.type, tok.string))
    if not floats:
        return text, {}
    return tokenize.untokenize(out), floats


def sympify(
    a: Any,
    locals: dict[str, Any] | None = None,
    convert_xor: bool = True,
    strict: bool = False,
    rational: bool = False,
    evaluate: bool = True,
) -> Any:
    """Converts an arbitrary expression to a type that can be used in SymPy."""
    if isinstance(a, Basic):
        return a
    if isinstance(a, bool):
        return Integer(1) if a else Integer(0)
    if isinstance(a, int):
        return Integer(a)
    if isinstance(a, float):
        return Float(a)
    if hasattr(a, "_sympy_"):
        return a._sympy_()
    if isinstance(a, str):
        try:
            text, floats = _extract_float_literals(a)
            parsed = _parse_result(text)
            if floats:
                parsed = parsed.xreplace({
                    Symbol(name): (Rational(literal) if rational else Float(float(literal)))
                    for name, literal in floats.items()
                })
            if locals:
                # Names bound in ``locals`` replace the parsed atoms.
                rule = {}
                for name, value in locals.items():
                    if isinstance(value, Basic) and not isinstance(value, type):
                        rule[Symbol(name)] = value
                if rule:
                    parsed = parsed.xreplace(rule)
            return parsed
        except Exception as exc:
            if strict:
                raise SympifyError(f"cannot sympify {a!r}") from exc
            raise
    try:
        return _wrap(_native_expr(a))
    except Exception as exc:
        if strict:
            raise SympifyError(f"cannot sympify {a!r}") from exc
        raise


def sqrt(expression: Any, evaluate: bool = True) -> Expr:
    """The square root function or expression.

    Returns the principal square root of ``expression``. When ``evaluate=True``,
    exact square roots of integers and rationals are simplified, factors of the
    imaginary unit ``I`` are extracted for negative values, and square integer
    factors are pulled out.
    """
    if evaluate:
        arg = sympify(expression)
        arg_int = _admitted_exact_int(arg)
        if arg_int is not None:
            if arg_int == 0:
                return _ZERO
            if arg_int == 1:
                return _ONE
            if arg_int > 0:
                r = math.isqrt(arg_int)
                if r * r == arg_int:
                    return Integer(r)
                sq = 1
                rem = arg_int
                while rem % 4 == 0:
                    sq *= 2
                    rem //= 4
                d = 3
                while d * d <= rem and d <= 10000:
                    d2 = d * d
                    while rem % d2 == 0:
                        sq *= d
                        rem //= d2
                    d += 2
                if sq > 1:
                    return Mul(Integer(sq), Pow(Integer(rem), S.Half, evaluate=False))
                return Pow(arg, S.Half, evaluate=False)
            else:
                pos_sqrt = sqrt(Integer(-arg_int), evaluate=True)
                return Mul(Expr("I"), pos_sqrt)
        elif isinstance(arg, Rational):
            p = int(arg.p)
            q = int(arg.q)
            if p > 0 and q > 0:
                sp = math.isqrt(p)
                sq = math.isqrt(q)
                if sp * sp == p and sq * sq == q:
                    return Rational(sp, sq)
                if sq * sq == q:
                    return Mul(Rational(1, sq), sqrt(Integer(p), evaluate=True))
            elif p < 0 and q > 0:
                pos_sqrt = sqrt(Rational(-p, q), evaluate=True)
                return Mul(Expr("I"), pos_sqrt)
        return Pow(arg, S.Half, evaluate=True)
    return Pow(sympify(expression), S.Half, evaluate=False)


class Abs(_NativeFunction):
    """Absolute value; exact values and sign/coefficient extraction are native,
    assumption-known signs fold (Abs(p) = p for positive p)."""

    __slots__ = ()

    @classmethod
    def eval(cls, arg: Any) -> Any:
        try:
            if arg.is_nonnegative and not isinstance(arg, Rational):
                return arg
            if arg.is_nonpositive and not isinstance(arg, Rational):
                return -arg
        except Exception:
            pass
        return super().eval(arg)


def _ascii_pretty_lines(expression: Any) -> list[str]:
    """ASCII pretty lines: nonneg-integer powers lay the exponent above the
    base; everything else renders as the linear ASCII form. No unicode."""
    expr = expression
    if isinstance(expr, Expr) and type(expr) is Pow:
        base, exp = expr.args
        exp_text = str(exp)
        if exp_text.lstrip("-").isdigit() and int(exp_text) > 0:
            base_lines = _ascii_pretty_lines(base)
            width = max(len(line) for line in base_lines) + 1
            lines = [exp_text.rjust(width)]
            lines.extend(line.ljust(width) for line in base_lines)
            return lines
    return [str(expr)]


def pretty(expression: Any) -> str:
    """ASCII printer view (pinned-oracle default). Not a semantic identity."""
    return "\n".join(_ascii_pretty_lines(expression))


def _machin_pi_floor(total_digits: int) -> int:
    """floor(pi * 10**total_digits) via Machin's formula in pure integer
    arithmetic with 15 guard digits (bead
    fra-fra-native-evalf-precision-honesty-ke8)."""
    guard = 15
    scale = 10 ** (total_digits + guard)
    def atan_inv(x: int) -> int:
        total = 0
        k = 0
        term = scale // x
        x2 = x * x
        while term != 0:
            total += term if k % 2 == 0 else -term
            k += 1
            term = scale // ((2 * k + 1) * x * x2 ** k)
        return total
    return (16 * atan_inv(5) - 4 * atan_inv(239)) // 10 ** guard


_MAX_HONEST_DIGITS = 10_000
_F64_HONEST_DIGITS = 15


class _ExactDecimalFloat(Float):
    """A Float whose retained decimal payload is its arithmetic value.

    Admitted scalar operations round exact native arithmetic on that stored
    value at the greatest input Float precision. This does not recover the
    original symbolic constant or make the rounded value an enclosure.
    """

    __slots__ = ("_decimal",)

    # Override the legacy Float shortcuts before the original implementation
    # registry is captured. Reflected dispatch therefore preserves retained
    # values even when an ordinary Float is the left operand.
    __add__ = Expr.__add__
    __radd__ = Expr.__radd__
    __sub__ = Expr.__sub__
    __rsub__ = Expr.__rsub__
    __mul__ = Expr.__mul__
    __rmul__ = Expr.__rmul__
    __truediv__ = Expr.__truediv__
    __rtruediv__ = Expr.__rtruediv__

    def __eq__(self, other: object) -> bool:
        from ._decimal_arithmetic import UNHANDLED, equal

        result = equal(self, other)
        return Float.__eq__(self, other) if result is UNHANDLED else result

    def __hash__(self) -> int:
        from ._decimal_arithmetic import value_hash

        return value_hash(self)

    def __new__(cls, decimal: str, dps: int):
        obj = Basic.__new__(cls, decimal, dps)
        obj._decimal = decimal
        obj._dps = dps
        obj._value = _float_intern(_ieee_bits(float(decimal)))
        return obj

    # Float.__new__ can return this already constructed immutable atom.
    # It must not be initialized again with the original, unrounded input.
    __init__ = object.__init__

    def __reduce__(self):
        return _restore_decimal_float, (self._decimal, self._dps)

    def __int__(self) -> int:
        from ._decimal_arithmetic import truncate

        return truncate(self)

    def __str__(self) -> str:
        return self._decimal

    def __repr__(self) -> str:
        return self._decimal

    def __neg__(self) -> "Float":
        text = self._decimal
        if decimal.Decimal(text).is_zero():
            return _ExactDecimalFloat(text.lstrip("-"), self._dps)
        return _ExactDecimalFloat(text[1:] if text.startswith("-") else "-" + text, self._dps)

    def __abs__(self) -> "Float":
        return _ExactDecimalFloat(self._decimal.lstrip("-"), self._dps)

    def _srepr(self) -> str:
        return f"Float('{self._decimal}', precision={self._dps})"

    # The binary64 backing is only an arithmetic preview. Predicates on a
    # retained decimal describe that decimal, including exponents outside
    # binary64's finite, nonzero range.
    @property
    def is_zero(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value.is_zero()

    @property
    def is_nonzero(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else not value.is_zero()

    @property
    def is_positive(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value > 0

    @property
    def is_negative(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value < 0

    @property
    def is_nonnegative(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value >= 0

    @property
    def is_nonpositive(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value <= 0

    @property
    def is_real(self) -> bool | None:
        return None if decimal.Decimal(self._decimal).is_nan() else True

    @property
    def is_finite(self) -> bool:
        return decimal.Decimal(self._decimal).is_finite()

    @property
    def is_infinite(self) -> bool:
        return decimal.Decimal(self._decimal).is_infinite()

    @property
    def is_integer(self) -> bool | None:
        value = decimal.Decimal(self._decimal)
        return None if value.is_nan() else value.is_finite() and value == value.to_integral_value()

    def evalf(self, n: int = 15, *, budget: Any = None) -> "Float":
        if budget is not None:
            return _budgeted_evalf(self, n, budget)
        if type(n) is not int or n < 1:
            raise TypeError("evalf dps must be a positive int")
        if n == self._dps:
            return self
        _require_evalf_owners()
        capture = _EvalfSource()
        _original, native = capture.read(self)
        capture.unchanged()
        value = _native.evalf_complex_decimal_native(native, n)
        capture.unchanged()
        if value is None:
            raise NotImplementedError("retained decimal Float is outside the certified source lane")
        real, imaginary = value
        if imaginary != "0":
            raise RuntimeError("retained decimal Float evaluation produced a non-real value")
        result = _ExactDecimalFloat(_format_decimal(real, n), n)
        _charge_nested_if_active(1)
        capture.unchanged()
        return result


def _restore_decimal_float(text: str, dps: int) -> Float:
    return _ExactDecimalFloat(text, dps)


_ExactDecimalFloat.__name__ = "Float"
_ExactDecimalFloat.__qualname__ = "Float"
_ExactDecimalFloat.__module__ = "sympy.core.numbers"


def _format_decimal(sci: str, n: int) -> str:
    """Upstream Float str for n significant digits from 'd.ddde<E>'."""
    if sci == "0":
        return "0"
    mantissa, _, exp_text = sci.partition("e")
    exponent = int(exp_text)
    negative = mantissa.startswith("-")
    digits = mantissa.lstrip("-").replace(".", "")
    sign = "-" if negative else ""
    if -5 < exponent < n:
        if exponent >= 0:
            int_part = digits[: exponent + 1]
            frac = digits[exponent + 1:]
            return sign + int_part + ("." + frac if frac else "")
        return sign + "0." + "0" * (-exponent - 1) + digits
    body = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    return f"{sign}{body}e{'+' if exponent > 0 else '-'}{abs(exponent)}"


def _float_leaves_to_rational(node: Any) -> Any:
    if isinstance(node, _ExactDecimalFloat):
        try:
            fr = Fraction(node._decimal)
            return Rational(fr.numerator, fr.denominator)
        except Exception:
            pass
    if isinstance(node, Float):
        f = node._as_python_float()
        if math.isfinite(f):
            fr = Fraction(f)
            return Rational(fr.numerator, fr.denominator)
        return node
    if isinstance(node, Basic) and node.args:
        new_args = [_float_leaves_to_rational(a) for a in node.args]
        if any(na is not a for na, a in zip(new_args, node.args)):
            if type(node) in (Add, Mul):
                return type(node)(*new_args)
            if type(node) is Pow:
                return Pow(new_args[0], new_args[1])
            return node.func(*new_args)
    return node


class _UnsupportedEvalfSource(Exception):
    """Selection only: the original surface needs another evaluation lane."""


_EVALF_ABSENT = object()
_EVALF_BUDGET_TYPE = _native.EvaluationBudget
_EVALF_BUDGET_CHARGE = _EVALF_BUDGET_TYPE._charge
_EVALF_BUDGET_CHECKPOINT = _EVALF_BUDGET_TYPE._checkpoint
_EVALF_TYPES = (Expr, Integer, Rational, Zero, One, NegativeOne, Half,
                Add, Mul, Pow, Float, _ExactDecimalFloat)
_EVALF_SLOTS = tuple(
    (owner, name, owner.__dict__[name])
    for owner, names in (
        (Basic, ("_value", "_struct_args", "_surface_args")),
        (Add, ("_args",)), (Mul, ("_args",)), (Pow, ("_args",)),
        (Function, ("_args",)), (Float, ("_dps",)),
        (_ExactDecimalFloat, ("_decimal",)),
    ) for name in names
)
from ._function_capabilities import _owner_record as _evalf_owner_record

_EVALF_OWNERS = tuple(
    (owner, type.__dict__["__mro__"].__get__(owner), _evalf_owner_record(owner))
    for owner in (Basic, Atom, AtomicExpr, Number, AssocOp, *_EVALF_TYPES)
)


def _require_evalf_owners():
    from ._function_capabilities import _owner_matches

    for owner, expected_mro, expected in _EVALF_OWNERS:
        mro = type.__dict__["__mro__"].__get__(owner)
        if (len(mro) != len(expected_mro)
                or any(a is not b for a, b in zip(mro, expected_mro))
                or not _owner_matches(owner, expected)):
            raise NotImplementedError("complex evalf requires original built-in implementations")


class _EvalfSource:
    """Retain bounded original storage while lowering finite Float leaves.

    Native arithmetic is reconstructed with evaluation disabled. This keeps
    every original child, including poles beneath zero factors and exponents.
    No user getter, numeric conversion, printer or reconstruction hook runs.
    """

    def __init__(self, budget=None):
        self.budget = budget
        self.charge(8, 512, 6)
        self.nodes = 0
        self.stamps = []
        self.classes = []
        self.functions = []
        self.natives = []
        self.costs = {}

    def charge(self, steps=1, memory_bytes=0, allocations=0):
        if self.budget is not None:
            _EVALF_BUDGET_CHARGE(
                self.budget, steps, memory_bytes=memory_bytes, allocations=allocations,
            )

    def cost(self, native):
        """Borrowed, metered admission before any recursive native copy."""
        if self.budget is None:
            return None
        key = id(native)
        previous = self.costs.get(key)
        if previous is not None and previous[0] is native:
            return previous[1]
        self.charge(1, 160, 1)
        value = _native.CompiledFunction._evalf_source_cost(native, budget=self.budget)
        self.costs[key] = (native, value)
        return value

    def copy(self, native, count=1):
        if self.budget is not None:
            nodes, size, allocations = self.cost(native)
            # A full-tree reservation also covers .args' owned child trees.
            # Python wrapper/tuple allowances are logical charges, not RSS.
            self.charge(count * (nodes + size), count * (size + 96 * nodes),
                        count * (allocations + nodes + 1))

    def arguments(self, native):
        self.copy(native)
        return native.args

    def same(self, left, right):
        if self.budget is not None:
            a_nodes, a_bytes, _ = self.cost(left)
            b_nodes, b_bytes, _ = self.cost(right)
            self.charge(a_nodes + b_nodes + a_bytes + b_bytes)
        return left == right

    def function_cost(self, native):
        if self.budget is not None:
            nodes, _size, _allocations = self.cost(native)
            probes = 0
            if (not native.is_number and not native.is_symbol
                    and _function_capability_roster is not None):
                probes = len(_function_capability_roster._native_names)
            # Each registered tag performs a separate bounded borrowed walk.
            return ((probes + 1) * nodes, probes * nodes * 64,
                    probes * (nodes.bit_length() + 1))
        return 0, 0, 0

    def closed_functions(self, native):
        self.charge(*self.function_cost(native))
        _require_closed_native_functions(native)

    def touch(self, depth):
        self.charge(1, 96, 1)
        self.nodes += 1
        if self.nodes > 4096 or depth > 64:
            raise ValueError("complex evalf source exceeds its node or depth limit")
        _charge_nested_if_active(1)

    def retain(self, source, owner, name):
        self.charge(1, 96, 1)
        slot = next(slot for cls, key, slot in _EVALF_SLOTS if cls is owner and key == name)
        if type.__dict__["__dict__"].__get__(owner).get(name) is not slot:
            raise NotImplementedError("complex evalf source storage implementation changed")
        try:
            stored = slot.__get__(source, owner)
        except AttributeError:
            stored = _EVALF_ABSENT
        self.stamps.append((source, owner, name, slot, stored))
        return stored

    def unchanged(self):
        steps = len(_EVALF_OWNERS) + len(self.classes) + len(self.functions) + len(self.stamps) + 1
        memory = 128 * len(_EVALF_OWNERS)
        allocations = len(_EVALF_OWNERS)
        for native in self.natives:
            extra_steps, extra_memory, extra_allocations = self.function_cost(native)
            steps += extra_steps
            memory += extra_memory
            allocations += extra_allocations
        # Charge first: the native ledger seam may release the GIL. The
        # subsequent final storage check has no further ledger crossings.
        self.charge(steps, memory, allocations)
        _require_evalf_owners()
        for source, kind in self.classes:
            if type(source) is not kind:
                raise RuntimeError("complex evalf source class changed during evaluation")
        for owner in self.functions:
            _require_closed_function_class(owner)
        for native in self.natives:
            _require_closed_native_functions(native)
        for source, owner, name, slot, previous in self.stamps:
            if type.__dict__["__dict__"].__get__(owner).get(name) is not slot:
                raise RuntimeError("complex evalf source storage changed during evaluation")
            try:
                current = slot.__get__(source, owner)
            except AttributeError:
                current = _EVALF_ABSENT
            if current is not previous:
                raise RuntimeError("complex evalf source mutated during evaluation")

    def rebuild(self, native, children):
        self.charge(len(children) + 1, 96 * (len(children) + 1), len(children) + 1)
        self.copy(native)
        for child in children:
            # Constructors and as_expr each retain a native value.
            self.copy(child, 2)
        if native.is_add:
            return _native.Add(*children, evaluate=False).as_expr()
        if native.is_mul:
            return _native.Mul(*children, evaluate=False).as_expr()
        if native.is_pow:
            return _native.Pow(*children, evaluate=False).as_expr()
        return _native.py_function(native.func_name, *children)

    def floating(self, native):
        children = self.arguments(native)
        if native.func_name != _FLOAT_INTERN or len(children) != 1 or not children[0].is_integer:
            raise ValueError("complex evalf requires an exact Float payload")
        self.copy(children[0])
        bits = children[0].exact_numerator()
        if bits < 0 or bits.bit_length() > 64:
            raise ValueError("complex evalf requires an exact Float payload")
        return _bits_to_float(bits)

    def native(self, source, depth):
        self.touch(depth)
        self.cost(source)
        if source.is_number or source.is_symbol:
            return source
        self.copy(source)
        if source.func_name == _FLOAT_INTERN:
            value = self.floating(source)
            if not math.isfinite(value):
                raise _UnsupportedEvalfSource
            self.charge(128, 1024, 4)
            return _native.py_rational(*value.as_integer_ratio())
        children = self.arguments(source)
        if len(children) > 256:
            raise ValueError("complex evalf source exceeds its arity limit")
        if not children:
            return source
        return self.rebuild(source, [self.native(child, depth + 1) for child in children])

    def read(self, source, depth=0):
        self.touch(depth)
        kind = type(source)
        if self.budget is not None and kind is _bound_algebraic_root_type:
            raise _UnsupportedEvalfSource
        builtin = any(kind is owner for owner in _EVALF_TYPES)
        function = _is_registered_function_class(kind)
        if not builtin and not function:
            raise _UnsupportedEvalfSource
        self.charge(1, 96, 1)
        self.classes.append((source, kind))
        if function:
            _require_closed_function_class(kind)
            self.functions.append(kind)
        native = self.retain(source, Basic, "_value")
        retained = [self.retain(source, Basic, name) for name in ("_struct_args", "_surface_args")]
        if type(native) is not _native.Expr:
            raise ValueError("complex evalf built-in owner requires exact native storage")
        # Borrowed native preflight precedes .args and exact integer copies.
        if self.budget is None:
            _native.CompiledFunction._validate_source(native)
        else:
            self.cost(native)
        self.closed_functions(native)
        self.charge(1, 64, 1)
        self.natives.append(native)
        if any(kind is owner for owner in (Integer, Zero, One, NegativeOne)) and not native.is_integer:
            raise ValueError("complex evalf integer owner disagrees with its native value")
        if any(kind is owner for owner in (Rational, Half)) and not (native.is_integer or native.is_rational):
            raise ValueError("complex evalf rational owner disagrees with its native value")
        for owner, numerator, denominator in ((Zero, 0, 1), (One, 1, 1),
                                              (NegativeOne, -1, 1), (Half, 1, 2)):
            if kind is owner:
                self.copy(native)
                if (native.exact_numerator(), native.exact_denominator()) != (numerator, denominator):
                    raise ValueError("complex evalf singleton has an inconsistent native value")
        self.copy(native)
        tag = native.func_name
        if ((kind is Add and not native.is_add) or (kind is Mul and not native.is_mul)
                or (kind is Pow and not native.is_pow)):
            raise ValueError("complex evalf arithmetic owner disagrees with its native value")
        if function:
            name = type.__dict__["__name__"].__get__(kind)
            if ("Abs" if tag == "abs" else "log" if tag == "ln" else tag) != name:
                raise ValueError("complex evalf function owner disagrees with its native value")
        if kind is Float or kind is _ExactDecimalFloat:
            precision = self.retain(source, Float, "_dps")
            if type(precision) is not int or precision < 1:
                raise ValueError("complex evalf Float requires a positive exact precision")
            value = self.floating(native)
            if kind is _ExactDecimalFloat:
                text = self.retain(source, _ExactDecimalFloat, "_decimal")
                if type(text) is not str or len(text) > 4096:
                    raise ValueError("complex evalf decimal literal exceeds its size limit")
                self.charge(len(text) + 1, 8 * len(text) + 128, 4)
                try:
                    parsed = decimal.Decimal(text)
                except decimal.InvalidOperation as error:
                    raise ValueError("complex evalf requires a finite decimal literal") from error
                if not parsed.is_finite():
                    raise ValueError("complex evalf requires a finite decimal literal")
                decimal_tuple = parsed.as_tuple()
                if abs(decimal_tuple.exponent) > 4096:
                    raise ValueError("complex evalf decimal exponent exceeds its size limit")
                coefficient_digits = len(decimal_tuple.digits) + abs(decimal_tuple.exponent) + 1
                # Decimal-to-rational conversion includes powers of ten and
                # normalization; reserve quadratic logical integer work.
                self.charge(coefficient_digits * coefficient_digits,
                            32 * coefficient_digits + 256, 8)
                if float(text) != value:
                    raise ValueError("complex evalf decimal literal disagrees with its native value")
                value = Fraction(text)
            else:
                if not math.isfinite(value):
                    raise _UnsupportedEvalfSource
                self.charge(128, 1024, 4)
                value = Fraction(value)
            if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 16384:
                raise ValueError("complex evalf Float literal exceeds its bit limit")
            if any(children is not _EVALF_ABSENT and children is not None
                   and (type(children) is not tuple or children) for children in retained):
                raise ValueError("complex evalf Float has inconsistent retained arguments")
            bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
            self.charge(bits * bits + 1, bits * 4 + 256, 6)
            return native, _native.py_rational(value.numerator, value.denominator)
        if kind is Add or kind is Mul or kind is Pow or function:
            retained.append(self.retain(source, Function if function else kind, "_args"))
        expected = self.arguments(native)
        groups = []
        for children in retained:
            if children is _EVALF_ABSENT or children is None:
                continue
            if type(children) is not tuple or len(children) > 256 or len(children) != len(expected):
                raise ValueError("complex evalf source disagrees with its retained arguments")
            if not any(children is previous for previous in groups):
                groups.append(children)
        lowered = None
        for children in groups:
            values = [self.read(child, depth + 1) for child in children]
            if any(not self.same(original, expected_child) for (original, _), expected_child in zip(values, expected)):
                raise ValueError("complex evalf source disagrees with its retained arguments")
            if lowered is None:
                lowered = [value for _, value in values]
            elif any(not self.same(value, previous) for (_, value), previous in zip(values, lowered)):
                raise ValueError("complex evalf source disagrees with its retained decimal arguments")
        if lowered is None:
            result = self.native(native, depth)
        elif not expected:
            result = native
        else:
            result = self.rebuild(native, lowered)
        return native, result


def _assemble_decimal_pair(value, digits):
    """Lift already rounded component strings without numeric simplification."""
    real, imaginary = value
    real_part = _ExactDecimalFloat(_format_decimal(real, digits), digits) if real != "0" else _ZERO
    if imaginary == "0":
        return real_part
    imag_part = _ExactDecimalFloat(_format_decimal(imaginary, digits), digits)
    imag_term = Mul(imag_part, I, evaluate=False)
    return imag_term if real == "0" else Add(real_part, imag_term, evaluate=False)


def _budgeted_evalf(expression, digits, budget):
    """One explicit ledger for closed-source decimal evaluation and lifting.

    No user conversion, property or evaluation hook participates in this
    lane. Work reservations include borrowed native admission, recursive
    copies, capability walks, decimal normalization and result construction.
    Python object allowances are deterministic logical charges; CPython's
    allocator, collection and scheduler are not controlled by this ledger.
    """
    if type(budget) is not _EVALF_BUDGET_TYPE:
        raise TypeError("budget must be an EvaluationBudget or None")
    _EVALF_BUDGET_CHECKPOINT(budget)
    if type(digits) is not int:
        raise TypeError("budgeted evalf precision must be an exact built-in integer")
    if not 1 <= digits <= 1000:
        raise ValueError("budgeted evalf precision must be between 1 and 1000 digits")
    capture = _EvalfSource(budget)
    capture.charge(len(_EVALF_OWNERS) + 1, 128 * len(_EVALF_OWNERS), len(_EVALF_OWNERS))
    _require_evalf_owners()
    if type(expression) is int:
        bits = int.bit_length(expression)
        if bits > 4096:
            raise ValueError("budgeted evalf integer exceeds its 4096-bit source limit")
        capture.charge(bits + 1, (bits + 7) // 8 + 256, 4)
        expression = Integer(expression)
    elif type(expression) is float:
        if not math.isfinite(expression):
            raise ValueError("budgeted evalf requires a finite floating source")
        capture.charge(128, 1024, 4)
        expression = Float(expression)
    try:
        _original, native = capture.read(expression)
    except _UnsupportedEvalfSource:
        capture.unchanged()
        raise NotImplementedError("budgeted evalf requires an admitted closed numerical source") from None
    capture.unchanged()
    # Reserve the PyO3 tuple and string copies before native evaluation.
    capture.charge(2 * digits + 4, 4 * (digits + 64) + 128, 4)
    value = _native.evalf_complex_decimal_native(native, digits, budget=budget)
    capture.unchanged()
    if value is None:
        raise NotImplementedError("budgeted evalf source was not admitted by the native evaluator")
    # Includes decimal rendering, Float owners and held Add/Mul output nodes.
    capture.charge(2 * digits + 8, 16 * (digits + 64) + 2048, 16)
    result = _assemble_decimal_pair(value, digits)
    _charge_nested_if_active(1)
    capture.unchanged()
    return result


def _certified_complex_float(expression: Any, n: int) -> Any:
    """Round both components only after their enclosure endpoints agree.

    None means unsupported original syntax. Once the native grammar is
    admitted, domain, precision, resource and rounding failures propagate.
    The result contains rounded Float components, not a portable certificate.
    """
    if type(expression) is Float or type(expression) is _ExactDecimalFloat:
        return None
    _require_evalf_owners()
    capture = _EvalfSource()
    try:
        _original, native = capture.read(expression)
    except _UnsupportedEvalfSource:
        capture.unchanged()
        return None
    capture.unchanged()
    value = _native.evalf_complex_decimal_native(native, n)
    capture.unchanged()
    if value is None:
        return None
    result = _assemble_decimal_pair(value, n)
    _charge_nested_if_active(1)
    capture.unchanged()
    return result


def _certified_float(expression: Any, n: int) -> Any:
    """Correctly rounded Float of a real constant from a certified native
    ball enclosure, or None when the expression is outside that lane."""
    if not isinstance(expression, Basic) or isinstance(expression, Float):
        return None
    if _bound_algebraic_root_type is not None and type(expression) is _bound_algebraic_root_type:
        # N(root, d) must reach the root's exact refinement path before the
        # generic binary64 precision refusal. Nonreal roots keep their own
        # explicitly bounded evaluation policy.
        return expression.evalf(n)
    if _tree_has_custom_evalf_hook(expression):
        return None
    if _contains_opaque(expression):
        # Preserve the genuine algebraic-root lane without inspecting an
        # unknown surface owner's public args or free-symbol properties.
        from ._opaque_arithmetic import stored_args

        pending, seen, has_root = [(expression, 0)], set(), False
        while pending:
            node, depth = pending.pop()
            if len(seen) >= 4096 or depth > 64:
                raise ValueError("certified algebraic source exceeds its node/depth limit")
            if id(node) in seen:
                continue
            seen.add(id(node))
            cls = type(node)
            if _bound_algebraic_root_type is not None and cls is _bound_algebraic_root_type:
                has_root = True
                continue
            if (not any(cls is builtin for builtin in _exact_surface_types())
                    and not _is_closed_function_class(cls)):
                return None
            children = stored_args(node) or ()
            if len(children) > 4096 - len(seen) - len(pending):
                raise ValueError("certified algebraic source exceeds its argument limit")
            pending.extend((child, depth + 1) for child in children)
        if not has_root:
            return None
    try:
        if expression.free_symbols:
            return None
    except Exception:
        return None
    if _bound_algebraic_root_type is not None and _tree_has_bound_algebraic_root(expression):
        from ..polys.rootoftools import _algebraic_expression_value

        # A genuine-root expression cannot fall through to rounded Float
        # arithmetic when its exact domain or precision check fails.
        result = _algebraic_expression_value(expression, n)
        return _ExactDecimalFloat(_format_decimal(result.decimal, n), n)
    try:
        target = _float_leaves_to_rational(expression)
        sci = _native.evalf_decimal_native(_native_expr(target), int(n))
    except Exception:
        return None
    return _ExactDecimalFloat(_format_decimal(sci, n), n)


def N(expression: Any, n: Any = None, *, budget: Any = None) -> Basic:
    """Evaluate to a Float with justified significant decimal digits.

    Admitted real and complex constants use native enclosures, rounding
    real and imaginary components independently. Exact real roots and
    bounded rational expressions in them use checked algebraic refinement;
    ``pi`` retains its bounded Machin-series route. Unsupported expressions
    beyond the binary64-honest 15 digits raise rather than padding an f64.
    The returned rounded Float is not itself an enclosing interval.

    An explicit ``EvaluationBudget`` selects bounded evaluation of original
    closed real or complex sources, with 1..1000 significant digits. Source
    preparation, native refinement and output reservations consume that same
    reusable ledger. Cancellation and every refusal are terminal; unsupported
    custom hooks or algebraic-root wrappers do not enter an unbudgeted route.
    Reservations are deterministic logical work and allocation allowances,
    not measurements of CPython allocations or process memory. Cancellation
    is observed at preparation, native-kernel and publication safe points.
    """
    if budget is not None:
        return _budgeted_evalf(expression, _F64_HONEST_DIGITS if n is None else n, budget)
    explicit = n is not None
    if not explicit:
        n = _F64_HONEST_DIGITS
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"N precision must be an integer, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"N precision must be >= 1, got {n}")
    is_pi = type(expression) is Expr and str(expression) == "pi"
    if is_pi:
        if n > _MAX_HONEST_DIGITS:
            raise NotImplementedError(
                f"precision-honest N: pi is computed via a bounded Machin "
                f"series supporting at most {_MAX_HONEST_DIGITS} significant "
                f"digits; requested {n}"
            )
        # Upstream convention (pinned oracle): d significant digits, ROUNDED.
        m = _machin_pi_floor(n)
        rounded = (m + 5) // 10
        digits = str(rounded)
        if len(digits) != n:
            raise ValueError(f"pi digit stream length {len(digits)} != {n}")
        decimal = digits[0] + "." + digits[1:]
        return _ExactDecimalFloat(decimal, n)
    if isinstance(expression, Basic) and _tree_has_custom_evalf_hook(expression):
        return expression.evalf(n)
    certified = _certified_complex_float(expression, n)
    if certified is not None:
        return certified
    certified = _certified_float(expression, n)
    if certified is not None:
        return certified
    if isinstance(expression, Basic) and n > _F64_HONEST_DIGITS:
        raise NotImplementedError(
            f"precision-honest N: this shell evaluates through binary64 and "
            f"is honest to at most {_F64_HONEST_DIGITS} significant digits; "
            f"requested {n}. Refusing to emit unjustified digits."
        )
    if isinstance(expression, Basic):
        return expression.evalf(n)
    if hasattr(expression, "evalf") and not isinstance(expression, type):
        if n > _F64_HONEST_DIGITS:
            raise NotImplementedError(
                f"precision-honest N: this shell evaluates through binary64 and "
                f"is honest to at most {_F64_HONEST_DIGITS} significant digits; "
                f"requested {n}. Refusing to emit unjustified digits."
            )
        return expression.evalf(n)
    if n > _F64_HONEST_DIGITS:
        raise NotImplementedError(
            f"precision-honest N: this shell evaluates through binary64 and "
            f"is honest to at most {_F64_HONEST_DIGITS} significant digits; "
            f"requested {n}. Refusing to emit unjustified digits."
        )
    return Float(_admitted_python_float(expression), n)


from ._symbol_name import Str

Basic.__module__ = "sympy.core.basic"
Atom.__module__ = "sympy.core.basic"
Expr.__module__ = "sympy.core.expr"
AtomicExpr.__module__ = "sympy.core.expr"
Symbol.__module__ = "sympy.core.symbol"
Dummy.__module__ = "sympy.core.symbol"
Number.__module__ = "sympy.core.numbers"
Rational.__module__ = "sympy.core.numbers"
Integer.__module__ = "sympy.core.numbers"
Float.__module__ = "sympy.core.numbers"
Relational.__module__ = "sympy.core.relational"
Eq.__module__ = "sympy.core.relational"
Ne.__module__ = "sympy.core.relational"
Lt.__module__ = "sympy.core.relational"
Le.__module__ = "sympy.core.relational"
Gt.__module__ = "sympy.core.relational"
Ge.__module__ = "sympy.core.relational"
Add.__module__ = "sympy.core.add"
Mul.__module__ = "sympy.core.mul"
Pow.__module__ = "sympy.core.power"
Derivative.__module__ = "sympy.core.function"
FunctionClass.__module__ = "sympy.core.function"
Application.__module__ = "sympy.core.function"
Function.__module__ = "sympy.core.function"
UndefinedFunction.__module__ = "sympy.core.function"
AppliedUndef.__module__ = "sympy.core.function"
ComplexInfinity.__module__ = "sympy.core.numbers"
_SingletonRegistry.__module__ = "sympy.core.singleton"
S.__module__ = "sympy.core.singleton"
_restore_nary.__module__ = "sympy.core.basic"
_restore_pow.__module__ = "sympy.core.basic"
_restore_dummy.__module__ = "sympy.core.basic"
_restore_applied_undef.__module__ = "sympy.core.basic"
_restore_float.__module__ = "sympy.core.numbers"
sympify.__module__ = "sympy.core.sympify"
SympifyError.__module__ = "sympy.core.sympify"

import types as _types

for _mod_name, _mod_items in [
    ("sympy.core.basic", (Basic, Atom, _restore_nary, _restore_pow, _restore_dummy, _restore_applied_undef)),
    ("sympy.core.expr", (Expr, AtomicExpr)),
    ("sympy.core.symbol", (Symbol, Dummy, Str, symbols)),
    ("sympy.core.numbers", (Number, Rational, Integer, Zero, One, NegativeOne, Half, Float, ComplexInfinity, I, pi, E, oo, nan, _restore_float, _restore_zero, _restore_one, _restore_negative_one, _restore_half)),
    ("sympy.core.relational", (Relational, Eq, Ne, Lt, Le, Gt, Ge)),
    ("sympy.core.add", (Add,)),
    ("sympy.core.mul", (Mul,)),
    ("sympy.core.operations", (AssocOp,)),
    ("sympy.core.power", (Pow,)),
    ("sympy.core.function", (Function, UndefinedFunction, AppliedUndef, Derivative, Application, FunctionClass, diff)),
    ("sympy.core.sympify", (sympify, SympifyError)),
]:
    _mod = sys.modules.get(_mod_name)
    if _mod is None:
        _mod = _types.ModuleType(_mod_name)
        sys.modules[_mod_name] = _mod
    for _item in _mod_items:
        setattr(_mod, getattr(_item, "__name__", str(_item)), _item)

_singleton_mod = sys.modules.get("sympy.core.singleton")
if _singleton_mod is None:
    _singleton_mod = _types.ModuleType("sympy.core.singleton")
    sys.modules["sympy.core.singleton"] = _singleton_mod
_singleton_mod.S = S


__all__ = [
    "Abs",
    "Add",
    "Application",
    "AppliedUndef",
    "Atom",
    "AtomicExpr",
    "Basic",
    "ComplexInfinity",
    "Derivative",
    "Dummy",
    "E",
    "Eq",
    "Equality",
    "Expr",
    "Float",
    "Function",
    "FunctionClass",
    "Ge",
    "Gt",
    "Half",
    "I",
    "Integer",
    "Le",
    "Lt",
    "Mul",
    "Ne",
    "N",
    "Number",
    "Pow",
    "Rational",
    "S",
    "Symbol",
    "Tuple",
    "UndefinedFunction",
    "diff",
    "expand",
    "pretty",
    "simplify",
    "sqrt",
    "symbols",
    "sympify",
    "SympifyError",
    "zoo",
]
