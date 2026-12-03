"""Arithmetic over retained Python applications and closed native regions.

The slots used while normalizing an operation exist only in that operation.
They are replaced by the original Python objects before publication and never
become native semantic identities.  An expression containing such an object
has no native value: closed algorithms must explicitly refuse it.
"""

from __future__ import annotations

from fractions import Fraction
from functools import cmp_to_key

from . import (
    Add, Basic, Derivative, Dummy, Float, Function, Mul, Pow, Rational, Relational,
    Symbol, _exact_surface_types, _is_closed_function_class, _known_functions,
    _native, _wrap, sympify,
)

_VALUE = Basic.__dict__["_value"]
_SURFACE = Basic.__dict__["_surface_args"]
_STRUCT = Basic.__dict__["_struct_args"]
_FUNCTION_ARGS = Function.__dict__["_args"]
_RELATIONAL_SIDES = Relational.__dict__["_relational_sides"]
_SYMBOL_ASSUMPTIONS = Symbol.__dict__["_assumptions"]
_MRO = type.__dict__["__mro__"]
_DICT = type.__dict__["__dict__"]
_NAME = type.__dict__["__name__"]
_MAX_NODES = 16384
_MAX_DEPTH = 128
_HELD_FOURIER = ()
_MATRIX_ELEMENT = None


def _register_matrix_element(cls, identity, order):
    """Register the original scalar entry class, never a native matrix type."""
    global _MATRIX_ELEMENT
    if _MATRIX_ELEMENT is not None:
        raise RuntimeError("the MatrixElement scalar class is already registered")
    _MATRIX_ELEMENT = cls, identity, order


def _matrix_element_key(value):
    if _MATRIX_ELEMENT is None or type(value) is not _MATRIX_ELEMENT[0]:
        return None
    return _MATRIX_ELEMENT[1](value)


def _register_held_fourier(cls, instance_dict):
    """Capture the built-in forward and inverse held Fourier transforms.

    This record never grants a native capability. Integral-transform imports
    install it after the class exists, avoiding a core/import cycle and any
    later recovery of a class from its spelling or module namespace.
    """
    from ._function_capabilities import _owner_record

    global _HELD_FOURIER
    if len(_HELD_FOURIER) >= 2 or any(cls is record[0] for record in _HELD_FOURIER):
        raise RuntimeError("the held FourierTransform classes are already registered")
    owners = _MRO.__get__(cls)
    record = (
        cls, owners, instance_dict,
        tuple((owner, _owner_record(owner)) for owner in owners),
    )
    _HELD_FOURIER = (*_HELD_FOURIER, record)


def _admit_held_fourier(value):
    """Check exact ownership and retained state without invoking public hooks."""
    record = next((record for record in _HELD_FOURIER if type(value) is record[0]), None)
    if record is None:
        return False
    from ._function_capabilities import _owner_matches

    cls, owners, instance_dict, definitions = record
    current = _MRO.__get__(cls)
    if (len(current) != len(owners)
            or any(left is not right for left, right in zip(current, owners))
            or any(not _owner_matches(owner, definition) for owner, definition in definitions)):
        raise NotImplementedError("modified held FourierTransform implementations require a surface algebra")
    children = _slot(_STRUCT, value)
    namespace = instance_dict.__get__(value, cls)
    if (type(children) is not tuple or len(children) != 3
            or type(namespace) is not dict or len(namespace) > _MAX_NODES
            or any(type(key) is not str for key in namespace)
            or dict.get(namespace, "_args") is not children
            or _slot(_SURFACE, value) is not None
            or _slot(_VALUE, value) is not None):
        raise ValueError("held FourierTransform has inconsistent retained arguments")
    return True


def _require_commuting_fourier(children):
    """Reject noncommutative or stale typed children before scalar slotting."""
    from . import _symbol_from_binding

    pending = [(child, 0) for child in children]
    seen, symbols = set(), set()
    work = 0

    def check_symbol(symbol, source_binding=None):
        if type(symbol) is not Symbol and type(symbol) is not Dummy:
            raise NotImplementedError("held FourierTransform requires exact typed symbol owners")
        native = _slot(_VALUE, symbol)
        facts = _slot(_SYMBOL_ASSUMPTIONS, symbol)
        if (type(native) is not _native.Expr or not native.is_symbol
                or type(facts) is not dict or len(facts) > 64
                or any(type(name) is not str or type(truth) is not bool
                       for name, truth in facts.items())):
            raise ValueError("held FourierTransform requires canonical symbol declarations")
        binding = native.symbol_binding
        if source_binding is not None and (
            binding.name != source_binding.name or binding.plain != source_binding.plain
            or not binding.plain and binding.identity_hex != source_binding.identity_hex
        ):
            raise ValueError("held FourierTransform lost a typed symbol owner")
        if id(symbol) in symbols:
            return
        symbols.add(id(symbol))
        expected = _native.SymbolBinding(binding.name, [
            (name, "True" if truth else "False") for name, truth in facts.items()
        ])
        if (expected.plain != binding.plain
                or not expected.plain and expected.identity_hex != binding.identity_hex):
            raise ValueError("held FourierTransform symbol has inconsistent typed assumptions")
        if facts.get("commutative") is False:
            raise NotImplementedError("held FourierTransform arithmetic requires commuting scalar symbols")

    while pending:
        node, depth = pending.pop()
        work += 1
        if work > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("held FourierTransform source exceeds the arithmetic limit")
        if id(node) in seen:
            continue
        seen.add(id(node))
        if not _subclass(type(node), Basic):
            raise NotImplementedError("held FourierTransform requires symbolic surface children")
        if type(node) is Symbol or type(node) is Dummy:
            check_symbol(node)
        native = _slot(_VALUE, node)
        if type(native) is _native.Expr:
            _validate_native_region(native)
            bindings = native.free_symbol_bindings
            work += len(bindings)
            if work > _MAX_NODES:
                raise ValueError("held FourierTransform source exceeds the arithmetic limit")
            for binding in bindings:
                check_symbol(_symbol_from_binding(binding), binding)
        retained = stored_args(node)
        if retained is not None:
            if len(retained) > _MAX_NODES - work - len(pending):
                raise ValueError("held FourierTransform source exceeds the arithmetic limit")
            pending.extend((child, depth + 1) for child in retained)


def _subclass(cls, base):
    return any(parent is base for parent in _MRO.__get__(cls))


def _slot(descriptor, value):
    try:
        return descriptor.__get__(value, type(value))
    except AttributeError:
        return None


def stored_args(value):
    """Read retained children without invoking a user property or setter."""
    cls = type(value)
    if not _subclass(cls, Basic):
        return None
    children = _slot(_SURFACE, value)
    if children is None:
        if cls is Add or cls is Mul or cls is Pow:
            children = _slot(cls.__dict__["_args"], value)
        elif _subclass(cls, Function):
            children = _slot(_FUNCTION_ARGS, value)
        elif _subclass(cls, Relational):
            children = _slot(_RELATIONAL_SIDES, value)
        else:
            children = _slot(_STRUCT, value)
    if children is not None and type(children) is not tuple:
        raise ValueError("retained symbolic children must be an exact tuple")
    return children


def _custom_function(cls):
    return (_subclass(cls, Function)
            and not _is_closed_function_class(cls))


def contains_opaque(value):
    """Whether a surface graph requires Python-owned identity.

    The walk is bounded and cycle checked, including closed retained children.
    Exact native-only input is already in the native identity universe; this
    routine never recovers a Python class from a native function's name.
    """
    stack = [(value, False, 0)]
    active = set()
    seen = set()
    count = 0
    opaque = False
    while stack:
        node, leaving, depth = stack.pop()
        if not _subclass(type(node), Basic):
            continue
        identity = id(node)
        if leaving:
            active.remove(identity)
            seen.add(identity)
            continue
        if identity in active:
            raise ValueError("cyclic retained symbolic graph")
        if identity in seen:
            continue
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("retained symbolic graph exceeds the arithmetic limit")
        children = stored_args(node)
        cls = type(node)
        if (not any(cls is builtin for builtin in _exact_surface_types())
                and not _is_closed_function_class(cls)):
            opaque = True
        if _custom_function(cls) or _slot(_STRUCT, node) is not None:
            opaque = True
        if _slot(_VALUE, node) is None:
            opaque = True
        if children is not None:
            count += len(children)
            if count > _MAX_NODES:
                raise ValueError("retained symbolic graph exceeds the argument limit")
            active.add(identity)
            stack.append((node, True, depth))
            stack.extend((child, False, depth + 1) for child in reversed(children))
        else:
            seen.add(identity)
    return opaque


def _children(value):
    children = stored_args(value)
    if children is not None:
        return children
    native = _slot(_VALUE, value)
    if type(native) is not _native.Expr:
        raise NotImplementedError("symbolic source has no retained children or closed native value")
    _validate_native_region(native)
    return tuple(_wrap(child) for child in native.args)


def _validate_native_region(native):
    """Bound borrowed native input before cloning or Python class recovery."""
    from . import _FLOAT_INTERN, _lookup_known_function

    if type(native) is _native.Expr and native.is_symbol:
        # A typed symbol has no children to clone and no function class to
        # recover. Its already-owned name is not numerical compilation work:
        # ordinary f(symbol) arithmetic must preserve even a name which a
        # later numerical or ODE entry point refuses under its own limits.
        return
    _native.CompiledFunction._validate_source(native)
    pending = [native]
    while pending:
        current = pending.pop()
        if current.is_symbol or current.is_integer or current.is_rational:
            continue
        if current.is_add or current.is_mul or current.is_pow:
            pending.extend(current.args)
            continue
        name = current.func_name
        if name == "Constant":
            if not any(current == _native.Expr(literal) for literal in ("pi", "E", "I", "oo", "-oo", "zoo", "nan")):
                raise NotImplementedError("native function cannot impersonate a mathematical constant")
            continue
        if name not in ("diff", "Derivative", "Eq", "Ne", "Lt", "Le", "Gt", "Ge", _FLOAT_INTERN):
            cls = _lookup_known_function(name)
            if cls is None or not _is_closed_function_class(cls):
                raise NotImplementedError("native-only arithmetic cannot recover an opaque Python function class")
        pending.extend(current.args)


def _key(value, *, names=False, callback_identity=False):
    """Bounded structural keys; callback identity retains exact Python owners.

    Arithmetic equality can identify equivalent undefined-function declarations.
    A Python callback can inspect the actual class and current Symbol premises,
    so its local effect identity must preserve those additional observations.
    """
    from . import Expr, Half, Integer, NegativeOne, One, Zero, _FLOAT_INTERN

    memo = {}
    records = []
    interned = {}
    work = [0]

    def charge(depth):
        work[0] += 1
        if work[0] > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("opaque arithmetic structural work exceeds its limit")

    def label(cls):
        from . import _callback_class_identity, _undefined_function_semantic_identity

        if callback_identity:
            return _callback_class_identity(cls)
        declaration = _undefined_function_semantic_identity(cls)
        if declaration is not None:
            # Distinct factory calls may define equal undefined functions
            # (e.g. real=True with an explicitly redundant finite=True).
            # Preserve both Python classes while comparing their immutable
            # declarations. This does not change exact-class native admission.
            return ("undefined", declaration)
        # Class addresses are local equality keys only. They never cross into
        # native storage, serialization, receipts, or stable term identities.
        return _NAME.__get__(cls) if names else id(cls)

    def intern(record):
        found = interned.get(record)
        if found is None:
            found = len(records)
            records.append(record)
            interned[record] = found
        return found

    def callback_symbol(node, native):
        # Read the original slot directly: public assumptions properties and
        # subclass getters are arbitrary Python effects, not key construction.
        declarations = _slot(_SYMBOL_ASSUMPTIONS, node)
        if (type(declarations) is not dict or len(declarations) > 64
                or any(type(name) is not str or len(name) > 4096
                       or type(truth) is not bool
                       for name, truth in dict.items(declarations))):
            raise ValueError("callback symbol identity requires bounded exact declarations")
        if sum(len(name) for name in declarations) > 4096:
            raise ValueError("callback symbol declarations exceed the key byte limit")
        premises = tuple(sorted(dict.items(declarations)))
        return intern(("callback-symbol", label(type(node)), native, premises))

    def native_key(native, depth):
        charge(depth)
        tag = native.func_name
        if native.is_integer:
            number = native.exact_numerator()
            cls = Zero if number == 0 else One if number == 1 else NegativeOne if number == -1 else Integer
        elif native.is_rational:
            cls = Half if native.exact_numerator() == 1 and native.exact_denominator() == 2 else Rational
        elif native.is_symbol:
            # Dummy identities are represented by their already registered
            # shell object; lookup is typed and does not construct anything.
            from . import _symbol_from_binding
            owner = _symbol_from_binding(native.symbol_binding)
            cls = type(owner)
            if callback_identity:
                return callback_symbol(owner, native)
        elif tag == _FLOAT_INTERN:
            cls = Float
        else:
            cls = {"Add": Add, "Mul": Mul, "Pow": Pow, "diff": Derivative,
                   "Derivative": Derivative}.get(tag)
            if cls is None:
                known = _known_functions.get(tag)
                if known is None or not _is_closed_function_class(known):
                    # Unknown native functions remain native semantic leaves.
                    # Their full typed payload includes the function tag; a
                    # generic Expr class plus children would erase U vs V.
                    return intern(("leaf", label(Expr), native))
                cls = known
            children = native.args
            if children:
                return intern(("surface", label(cls), tuple(native_key(child, depth + 1) for child in children)))
        return intern(("leaf", label(cls), native))

    def visit(node, depth):
        charge(depth)
        identity = id(node)
        if identity in memo:
            return memo[identity]
        cls = type(node)
        if not _subclass(cls, Basic):
            raise NotImplementedError("opaque arithmetic requires symbolic surface arguments")
        if callback_identity and _MATRIX_ELEMENT is not None and cls is _MATRIX_ELEMENT[0]:
            # Matrix-entry equality has its own nested representation. Until
            # that envelope has a callback-specific serializer, it cannot be
            # converted to a key by rendering its nested native expressions.
            raise NotImplementedError("matrix-entry callback identity requires fresh supervision")
        matrix_entry = _matrix_element_key(node)
        if matrix_entry is not None:
            result = intern(("matrix-element", label(cls), matrix_entry))
            memo[identity] = result
            return result
        children = stored_args(node)
        if callback_identity and _subclass(cls, Symbol):
            native = _slot(_VALUE, node)
            if type(native) is not _native.Expr or not native.is_symbol:
                raise ValueError("callback symbol identity requires a typed native atom")
            result = callback_symbol(node, native)
            memo[identity] = result
            return result
        if cls is Float:
            precision = Float.__dict__["_dps"].__get__(node, Float)
            if type(precision) is not int or precision < 1:
                raise ValueError("Float identity requires a positive exact precision")
            native = _slot(_VALUE, node)
            if precision != 15 and type(native) is _native.Expr:
                # Lifted native Float children have the default precision.
                # Preserve the existing default key for this shared case.
                result = intern(("float-precision", precision, native))
                memo[identity] = result
                return result
        elif _subclass(cls, Float):
            from . import _ExactDecimalFloat

            if cls is _ExactDecimalFloat:
                # Callback identity must distinguish numbers with identical
                # IEEE previews. Use the admitted original rational payload.
                from ._decimal_arithmetic import _budget, _capture, _finish

                capture, lowered, _ = _capture((node,), _budget())
                if lowered is None:
                    raise ValueError("decimal callback identity requires a finite original value")
                precision = capture.retain(node, Float, "_dps")
                capture.copy(lowered[0])
                result = intern(("decimal", precision, lowered[0]))
                memo[identity] = _finish(capture, result)
                return result
        if children is not None:
            result = intern(("surface", label(cls), tuple(visit(child, depth + 1) for child in children)))
        else:
            native = _slot(_VALUE, node)
            if type(native) is not _native.Expr:
                raise NotImplementedError("opaque arithmetic requires symbolic surface arguments")
            if any(cls is builtin for builtin in (Add, Mul, Pow)) or _is_closed_function_class(cls):
                result = intern(("surface", label(cls), tuple(native_key(child, depth + 1) for child in native.args)))
            else:
                result = intern(("leaf", label(cls), native))
        memo[identity] = result
        return result

    root = visit(value, 0)
    # Integer child references make hashing and comparing a shared surface DAG
    # linear in the admitted graph, rather than expanding repeated subtrees.
    return tuple(records), root


def surface_equal(left, right):
    if type(left) is not type(right):
        from . import _undefined_function_semantic_identity

        declaration = _undefined_function_semantic_identity(type(left))
        if declaration is None or declaration != _undefined_function_semantic_identity(type(right)):
            return False
    contains_opaque(left)
    contains_opaque(right)
    _admit_source((left, right), check_identity=True)
    return _key(left) == _key(right)


def surface_hash(value):
    contains_opaque(value)
    _admit_source((value,), check_identity=True)
    # Distinct same-named classes may share a hash, as in the oracle;
    # equality still compares their exact class identities.
    return hash(_key(value, names=True))


def _order_parts(value):
    """One level of structural order, without user printers or hooks."""
    cls = type(value)
    if _matrix_element_key(value) is not None:
        return (6, "MatrixElement", _MATRIX_ELEMENT[2](value)), ()
    native = _slot(_VALUE, value)
    if _subclass(cls, Rational):
        return (0, Fraction(native.exact_numerator(), native.exact_denominator())), ()
    if cls is Float:
        return (0, value._as_python_float()), ()
    if _subclass(cls, Symbol):
        binding = native.symbol_binding
        return (1, binding.name, binding.identity_hex), ()
    if cls is Pow or cls is Mul or cls is Add:
        rank = 2 if cls is Pow else 3 if cls is Mul else 4
        children = _children(value)
        return (rank, len(children)), children
    if _subclass(cls, Function):
        children = _children(value)
        return (5, _NAME.__get__(cls), len(children)), children
    children = _children(value)
    if not children and type(native) is _native.Expr:
        # This is the rendering of an already closed native atom, never a
        # user printer and never an equality or lowering identity.
        return (1, str(native), ""), ()
    return (6, _NAME.__get__(cls), len(children)), children


def _ordered(children):
    # Comparing memoized child pairs avoids expanding shared function DAGs.
    # A structural ordering tie keeps input order, including distinct classes
    # with the same visible name and equal argument ordering keys.
    parts, compared = {}, {}
    work = [0]

    def compare(left, right):
        if left is right:
            return 0
        pair = (id(left), id(right))
        if pair in compared:
            return compared[pair]
        work[0] += 1
        if work[0] > _MAX_NODES:
            raise ValueError("opaque arithmetic ordering exceeds its work limit")
        for node in (left, right):
            if id(node) not in parts:
                parts[id(node)] = _order_parts(node)
        left_key, left_children = parts[id(left)]
        right_key, right_children = parts[id(right)]
        result = (left_key > right_key) - (left_key < right_key)
        if not result:
            for left_child, right_child in zip(left_children, right_children):
                result = compare(left_child, right_child)
                if result:
                    break
        compared[pair] = result
        compared[(pair[1], pair[0])] = -result
        return result

    return sorted(children, key=cmp_to_key(compare))


def _make(cls, children, *, held=False):
    obj = object.__new__(cls)
    _VALUE.__set__(obj, None)
    if held:
        cls.__dict__["_args"].__set__(obj, tuple(children))
    else:
        if cls is Add or cls is Mul:
            children = _ordered(children)
        _SURFACE.__set__(obj, tuple(children))
    return obj


def _admit_application(value):
    from . import _require_default_function_identity

    _require_default_function_identity()
    # The inherited Function contract is commutative. An explicit override
    # needs its own shell algebra; native commutative normalization cannot
    # silently reinterpret it. Inspect definitions without executing them.
    for cls in _MRO.__get__(type(value)):
        namespace = _DICT.__get__(cls)
        if ("__eq__" in namespace and namespace["__eq__"] is not Basic.__dict__["__eq__"]
                or "__hash__" in namespace and namespace["__hash__"] is not Basic.__dict__["__hash__"]
                or "_hashable_content" in namespace):
            raise NotImplementedError(
                "opaque arithmetic with custom equality or hashing needs a surface algebra"
            )
        if "is_commutative" in namespace:
            declaration = namespace["is_commutative"]
            from . import Expr
            if declaration is not True and declaration is not Expr.__dict__["is_commutative"]:
                raise NotImplementedError("opaque arithmetic with custom commutativity needs a surface algebra")
        if cls is Function:
            break


def _admit_source(values, *, check_identity):
    values = tuple(values)
    pending = [(value, "value", 0, False) for value in values]
    seen, active = set(), set()
    work = 0
    piecewise_syntax = None
    held_fourier = False
    while pending:
        node, role, depth, leaving = pending.pop()
        identity = (id(node), role)
        if leaving:
            active.remove(identity)
            seen.add(identity)
            continue
        work += 1
        if work > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("retained symbolic graph exceeds the arithmetic limit")
        if identity in active:
            raise ValueError("cyclic retained symbolic graph")
        if identity in seen:
            continue
        if role == "condition":
            # Only a retained Piecewise grants this syntactic position.
            # The checked reader preserves exact Boolean/relational owners
            # and never invokes truth conversion, public operands or hooks.
            tag, operands = piecewise_syntax.condition(node, _MAX_NODES)
            child_role = "condition" if tag in ("And", "Or", "Not") else "value"
            children = tuple((child, child_role) for child in operands)
        else:
            cls = type(node)
            if not _subclass(cls, Basic):
                raise NotImplementedError("opaque arithmetic requires symbolic surface arguments")
            matrix_entry = _matrix_element_key(node)
            if _subclass(cls, Function):
                if check_identity:
                    _admit_application(node)
            elif matrix_entry is not None:
                pass
            elif _admit_held_fourier(node):
                held_fourier = True
            elif not any(cls is builtin for builtin in _exact_surface_types()):
                raise NotImplementedError(
                    "custom symbolic subclasses require a supervised Python override lane; "
                    "the native fast path accepts exact built-in classes only"
                )
            if matrix_entry is not None:
                # Its parent belongs to matrix algebra. Admit the complete
                # typed entry as one scalar, never its noncommuting parent.
                children = ()
            elif not check_identity and cls is _known_functions.get("Piecewise"):
                # Held arithmetic retains the entire original node. Traverse
                # the same authoritative pair slot used by numerical capture,
                # rather than globally admitting ExprCondPair/Boolean objects.
                # Canonical normalization keeps its conservative refusal until
                # its structural identity keys support this complete syntax.
                if piecewise_syntax is None:
                    from ..utilities import _piecewise_numeric as piecewise_syntax
                children = tuple(
                    child
                    for expression, condition in piecewise_syntax.branches(node, _MAX_NODES)
                    for child in ((expression, "value"), (condition, "condition"))
                )
            else:
                children = tuple((child, "value") for child in (stored_args(node) or ()))
        if len(children) > _MAX_NODES - work - len(pending):
            raise ValueError("retained symbolic graph exceeds the argument limit")
        if children:
            active.add(identity)
            pending.append((node, role, depth, True))
            pending.extend((child, child_role, depth + 1, False)
                           for child, child_role in reversed(children))
        else:
            seen.add(identity)
    if held_fourier and check_identity:
        # Slotting a scalar transform also normalizes its sibling operands.
        # Admit the entire operation before a noncommutative factor can lose
        # its order, even when the transform itself has commuting children.
        _require_commuting_fourier(values)


def arithmetic(operator, values, *, evaluate=True, cls=None):
    """Normalize one mixed operation, or return None for a closed operation."""
    admitted = tuple(contains_opaque(value) for value in values)
    if not any(admitted):
        return None
    values = tuple(value if _subclass(type(value), Basic) else sympify(value) for value in values)
    _admit_source(values, check_identity=evaluate)
    target = cls or {"add": Add, "mul": Mul, "pow": Pow}[operator]
    if not evaluate:
        return _make(target, values, held=True)

    # The oracle processes already flattened arguments first and appends the
    # contents of nested associative operators to the pending queue. This
    # matters when distinct classes have equal visible ordering keys.
    if operator in ("add", "mul"):
        queue, flattened = list(values), []
        index = 0
        while index < len(queue):
            value = queue[index]
            index += 1
            if type(value) is target:
                queue.extend(_children(value))
            else:
                flattened.append(value)
            if len(queue) > _MAX_NODES:
                raise ValueError("opaque arithmetic exceeds the argument limit")
        values = tuple(flattened)

    constructor = {"add": _native.Add, "mul": _native.Mul, "pow": _native.Pow}[operator]
    return native_transform(values, lambda lowered: constructor(*lowered, evaluate=True).as_expr())


def native_transform(values, operation, *, multiple=False, atomize_functions=False):
    """Apply one closed native operation with owned, temporary application slots.

    Every input participates in admission and collision avoidance. The private
    caller supplies a native operation; no local application slot survives the
    returned surface graph or becomes a portable semantic identity. Polynomial
    callers may atomize every application and return an exact, bounded tuple
    of results; all outputs use this one slot environment.
    """
    values = tuple(values)
    for value in values:
        contains_opaque(value)
    _admit_source(values, check_identity=True)
    reserved = set()
    stack = list(values)
    seen = set()
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if len(seen) > _MAX_NODES:
            raise ValueError("opaque arithmetic exceeds the source limit")
        native = _slot(_VALUE, value)
        if type(native) is _native.Expr:
            _validate_native_region(native)
            reserved.update(binding.name for binding in native.free_symbol_bindings)
        children = stored_args(value)
        if children is not None:
            stack.extend(children)
    prefix = "__fsym_operation_slot_"
    slot_names = set()
    slot_index = [0]
    applications = []
    by_key = {}
    by_native = {}
    closed = {}
    composites = {}
    encoded = {}
    encode_work = [0]

    def encode(value):
        encode_work[0] += 1
        if encode_work[0] > _MAX_NODES:
            raise ValueError("opaque arithmetic normalization exceeds its work limit")
        if id(value) in encoded:
            return encoded[id(value)][1]
        kind = type(value)
        if atomize_functions and not (kind in (Add, Mul, Pow) or _subclass(kind, Function)):
            native = _slot(_VALUE, value)
            if type(native) is _native.Expr and native.args:
                # A generic Expr can own a closed native composite. Admission
                # above has already excluded unknown or modified function
                # tags, so lifting cannot recover a custom class by its name.
                recovered = _wrap(native)
                if type(recovered) is not kind:
                    result = encode(recovered)
                    encoded[id(value)] = (value, result)
                    return result
        if kind is Add or kind is Mul or kind is Pow:
            children = [encode(child) for child in _children(value)]
            if kind is Add:
                result = _native.Add(*children, evaluate=True).as_expr()
                # Native child traversal creates temporary shell wrappers.
                # Retain each owner for the entire operation so its address
                # cannot be recycled as the cache key of a different subtree.
                encoded[id(value)] = (value, result)
                if _slot(_SURFACE, value) is not None:
                    composites.setdefault(result, value)
                return result
            if kind is Mul:
                result = _native.Mul(*children, evaluate=True).as_expr()
                encoded[id(value)] = (value, result)
                if _slot(_SURFACE, value) is not None:
                    composites.setdefault(result, value)
                return result
            result = _native.Pow(*children, evaluate=True).as_expr()
            encoded[id(value)] = (value, result)
            if _slot(_SURFACE, value) is not None:
                composites.setdefault(result, value)
            return result
        if contains_opaque(value) or atomize_functions and _subclass(kind, Function):
            if not _subclass(kind, Function) and kind is not Derivative:
                if _matrix_element_key(value) is not None:
                    pass
                elif not _admit_held_fourier(value):
                    raise NotImplementedError(
                        "opaque arithmetic supports retained Function applications, "
                        "derivatives, matrix entries and built-in FourierTransform nodes"
                    )
                else:
                    _require_commuting_fourier(stored_args(value))
            if _subclass(kind, Function):
                _admit_application(value)
            key = _key(value)
            if key not in by_key:
                name = f"{prefix}{slot_index[0]:08d}"
                while name in reserved:
                    slot_index[0] += 1
                    name = f"{prefix}{slot_index[0]:08d}"
                slot_index[0] += 1
                slot_names.add(name)
                slot = _native.py_symbol(name)
                by_key[key] = slot
                by_native[slot] = value
                applications.append(value)
            result = by_key[key]
            encoded[id(value)] = (value, result)
            return result
        native = _slot(_VALUE, value)
        if type(native) is not _native.Expr:
            raise NotImplementedError("opaque arithmetic received an unsupported closed leaf")
        closed.setdefault(native, value)
        encoded[id(value)] = (value, native)
        return native

    lowered = [encode(value) for value in values]
    result = operation(lowered)
    if multiple:
        if type(result) is not tuple or len(result) > _MAX_NODES:
            raise TypeError("a multiple surface transformation must return a bounded exact tuple")
        results = result
    else:
        results = (result,)
    for value in results:
        if type(value) is not _native.Expr:
            raise TypeError("a closed surface transformation must return native expressions")
        _validate_native_region(value)

    def lift(value):
        encode_work[0] += 1
        if encode_work[0] > _MAX_NODES:
            raise ValueError("opaque arithmetic restoration exceeds its work limit")
        if value.is_symbol and value in by_native:
            return by_native[value]
        if value in closed:
            return closed[value]
        if value in composites:
            # Preserve already canonical surface subtrees. In particular,
            # distinct same-named applications can have tied ordering keys;
            # a native slot numbering must not reorder their callbacks.
            return composites[value]
        kind = Add if value.is_add else Mul if value.is_mul else Pow if value.is_pow else None
        if kind is not None:
            children = tuple(lift(child) for child in value.args)
            if any(contains_opaque(child) for child in children):
                return _make(kind, children)
            if any(binding.name in slot_names for binding in value.free_symbol_bindings):
                # Polynomial transforms may temporarily atomize a closed
                # builtin application too. Restore a wholly closed subtree
                # from its real operands, not its operation-local symbols.
                return kind(*children)
        # Never publish a closed region containing an operation-local slot.
        if any(binding.name in slot_names for binding in value.free_symbol_bindings):
            raise RuntimeError("opaque arithmetic failed to restore a local application slot")
        return _wrap(value)

    restored = tuple(lift(value) for value in results)
    return restored if multiple else restored[0]
