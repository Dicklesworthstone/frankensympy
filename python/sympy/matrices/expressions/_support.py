"""Bounded structural operations for the symbolic matrix shell.

Matrix expressions have no native scalar handle. MatrixElement alone may act
as an operation-local scalar atom, retaining its complete typed parent and
indices in the existing surface arithmetic lane.
"""

from ... import core
from ...core import Add, Basic, Dummy, Expr, Integer, Mul, S, Symbol
from ...core._symbol_name import Str
from ...core._opaque_arithmetic import _admit_source, _key, stored_args
from ..exceptions import ShapeError

_MAX_NODES = 4096
_MAX_DEPTH = 64
_MAX_ENTRIES = 4096
_MAX_WORK = 65536
_MAX_GUARD_WORK = 8_000_000
_MISSING = object()
_STRUCT = Basic.__dict__["_struct_args"]
_VALUE = Basic.__dict__["_value"]
_SURFACE = Basic.__dict__["_surface_args"]
_SYMBOL_FACTS = Symbol.__dict__["_assumptions"]
_SYMBOLIC = ()
_OWNERS = ()
_INTERFACES = ()
_MROS = ()


def install(classes):
    from ...core._function_capabilities import _implementation, _owner_record

    global _SYMBOLIC, _OWNERS, _INTERFACES, _MROS
    if _SYMBOLIC:
        raise RuntimeError("symbolic matrix implementations are already registered")
    _SYMBOLIC = tuple(classes)
    _OWNERS = tuple((cls, _owner_record(cls)) for cls in (*classes, Str))
    _MROS = tuple((cls, type.__dict__["__mro__"].__get__(cls))
                  for cls in (*classes, *explicit_classes()))
    owners = dict.fromkeys(owner for cls in (*classes, *explicit_classes())
                           for owner in type.__dict__["__mro__"].__get__(cls))
    names = ("arg", "base", "exp", "shape", "rows", "cols", "as_coeff_matrices",
             "doit", "expand", "inv", "inverse", "as_immutable", "__pow__", "__getitem__")
    _INTERFACES = tuple((owner, name,
                         _implementation(type.__dict__["__dict__"].__get__(owner).get(name)))
                        for owner in owners for name in names)


def require_owners():
    from ...core._function_capabilities import _implementation, _owner_matches

    if any(not _owner_matches(cls, record) for cls, record in _OWNERS):
        raise NotImplementedError("modified symbolic matrix implementations require an override lane")
    for cls, original in _MROS:
        current = type.__dict__["__mro__"].__get__(cls)
        if len(current) != len(original) or any(a is not b for a, b in zip(current, original)):
            raise NotImplementedError("modified matrix operation interfaces require an override lane")
    for owner, name, original in _INTERFACES:
        current = _implementation(type.__dict__["__dict__"].__get__(owner).get(name))
        if len(current) != len(original) or any(a is not b for a, b in zip(current, original)):
            raise NotImplementedError("modified matrix operation interfaces require an override lane")


def slot(descriptor, value):
    try:
        return descriptor.__get__(value, type(value))
    except AttributeError:
        return _MISSING


def explicit_classes():
    from ..dense import Matrix, ImmutableDenseMatrix
    from ..sparse import SparseMatrix, ImmutableSparseMatrix

    return Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix


def is_matrix(value):
    from .matexpr import MatrixExpr
    from ..dense import MatrixBase

    return isinstance(value, (MatrixExpr, MatrixBase))


def arguments(value):
    children = slot(_STRUCT, value)
    if type(children) is not tuple:
        raise ValueError("symbolic matrices require immutable structural arguments")
    if len(children) > _MAX_NODES:
        raise ValueError("symbolic matrix source exceeds the work limit")
    return children


def make(cls, args):
    obj = object.__new__(cls)
    _STRUCT.__set__(obj, tuple(args))
    _VALUE.__set__(obj, None)
    return obj


class Request:
    """One bounded operation, retaining original sources across callbacks."""

    def __init__(self, *roots):
        require_owners()
        self.remaining = _MAX_WORK
        self.guard_remaining = _MAX_GUARD_WORK
        self.records = []
        self.inverse_cache = {}
        pending = [(root, 0) for root in roots]
        seen = set()
        while pending:
            value, depth = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if len(seen) > _MAX_NODES or depth > _MAX_DEPTH:
                raise ValueError("symbolic matrix source exceeds the work/depth limit")
            cls = type(value)
            if cls in explicit_classes():
                shape = object.__getattribute__(value, "_matrix_shape")
                if (type(shape) is not tuple or len(shape) != 2
                        or any(type(n) is not int or n < 0 for n in shape)):
                    raise ValueError("invalid explicit matrix shape")
                if (shape[0] > _MAX_ENTRIES or shape[1] > _MAX_ENTRIES
                        or shape[0] * shape[1] > _MAX_ENTRIES):
                    raise ValueError("symbolic matrix explicit operand exceeds the entry limit")
                surface = object.__getattribute__(value, "_surface")
                native = object.__getattribute__(value, "_native_storage")
                generation = object.__getattribute__(value, "_mutation_generation")
                if surface is not None and type(surface) not in (tuple, dict):
                    raise ValueError("invalid explicit matrix retained storage")
                if surface is not None and len(surface) > _MAX_ENTRIES:
                    raise ValueError("symbolic matrix retained storage exceeds the entry limit")
                retained = tuple(dict.items(surface)) if type(surface) is dict else surface
                self.records.append(("matrix", value, cls, shape, surface, native, generation, retained))
                children = (() if surface is None else tuple(dict.values(surface))
                            if type(surface) is dict else surface)
            elif cls is Str:
                name = Str.__dict__["name"].__get__(value, Str)
                if type(name) is not str:
                    raise ValueError("matrix names require exact string metadata")
                self.records.append(("name", value, cls, name))
                children = ()
            elif isinstance(value, Basic):
                if cls in _SYMBOLIC:
                    children = arguments(value)
                else:
                    _admit_source((value,), check_identity=True)
                    children = stored_args(value) or ()
                slots = tuple(slot(descriptor, value) for descriptor in (_STRUCT, _VALUE, _SURFACE))
                facts = slot(_SYMBOL_FACTS, value) if cls in (Symbol, Dummy) else _MISSING
                if facts is not _MISSING:
                    if type(facts) is not dict or len(facts) > 64:
                        raise ValueError("invalid scalar symbol declarations")
                    saved_facts = tuple(dict.items(facts))
                else:
                    saved_facts = None
                self.records.append(("scalar", value, cls, slots, stored_args(value), facts, saved_facts))
            else:
                children = ()
            if len(children) > _MAX_NODES - len(seen) - len(pending):
                raise ValueError("symbolic matrix source exceeds the work limit")
            pending.extend((child, depth + 1) for child in children)
        self.cost = len(self.records) + 1

    def unchanged(self):
        require_owners()
        for record in self.records:
            tag, value, cls, *state = record
            if type(value) is not cls:
                raise RuntimeError("symbolic matrix source changed during evaluation")
            if tag == "matrix":
                shape, surface, native, generation, retained = state
                if (object.__getattribute__(value, "_matrix_shape") is not shape
                        or object.__getattribute__(value, "_surface") is not surface
                        or object.__getattribute__(value, "_native_storage") is not native
                        or object.__getattribute__(value, "_mutation_generation") != generation):
                    raise RuntimeError("explicit matrix changed during symbolic evaluation")
                if type(surface) is dict and (len(surface) != len(retained)
                        or any(dict.get(surface, key, _MISSING) is not item for key, item in retained)):
                    raise RuntimeError("explicit matrix retained cells changed during symbolic evaluation")
            elif tag == "name":
                if Str.__dict__["name"].__get__(value, Str) is not state[0]:
                    raise RuntimeError("matrix name changed during evaluation")
            else:
                slots, children, facts, saved_facts = state
                if (any(slot(descriptor, value) is not original for descriptor, original
                        in zip((_STRUCT, _VALUE, _SURFACE), slots))
                        or stored_args(value) is not children):
                    raise RuntimeError("symbolic matrix source changed during evaluation")
                if facts is not _MISSING and (slot(_SYMBOL_FACTS, value) is not facts
                        or len(facts) != len(saved_facts)
                        or any(dict.get(facts, key, _MISSING) is not item for key, item in saved_facts)):
                    raise RuntimeError("symbol declarations changed during matrix evaluation")

    def charge(self, amount=1):
        if amount < 0 or amount > self.remaining:
            raise ValueError("symbolic matrix operation exceeds the work limit")
        guards = 2 * self.cost
        if guards > self.guard_remaining:
            raise ValueError("symbolic matrix operation exceeds the source-check limit")
        self.remaining -= amount
        self.guard_remaining -= guards
        self.unchanged()
        core._charge_nested_if_active(amount + guards)
        self.unchanged()

    def finish(self, value):
        self.charge()
        return value


def integer(value):
    return core._admitted_exact_int(value)


def scalar(value):
    from .matexpr import MatrixElement

    if is_matrix(value):
        raise TypeError("Mix of Matrix and Scalar symbols")
    if type(value) in (int, float):
        value = core.sympify(value)
    if not isinstance(value, Expr):
        raise TypeError("matrix coefficients must be scalar expressions")
    _admit_source((value,), check_identity=True)
    if type(value) is MatrixElement:
        return value
    if value.is_commutative is not True:
        raise NotImplementedError("noncommutative scalars in MatMul are not supported.")
    pending, seen = [value], set()
    while pending:
        node = pending.pop()
        if id(node) in seen or type(node) is MatrixElement:
            continue
        seen.add(id(node))
        if len(seen) > _MAX_NODES:
            raise ValueError("matrix coefficient exceeds the source limit")
        native = slot(_VALUE, node)
        if type(native) is core._native.Expr:
            core._native.CompiledFunction._validate_source(native)
            for binding in native.free_symbol_bindings:
                symbol = core._symbol_from_binding(binding)
                if symbol.is_commutative is False:
                    raise NotImplementedError("noncommutative scalars in MatMul are not supported.")
        children = stored_args(node) or ()
        if len(children) > _MAX_NODES - len(seen) - len(pending):
            raise ValueError("matrix coefficient exceeds the source limit")
        pending.extend(children)
    return value


def dimension(value):
    value = scalar(value)
    if isinstance(value, core.Float):
        raise ValueError(f"The dimension specification {value} should be a nonnegative integer.")
    n = integer(value)
    if n is not None:
        if n < 0:
            raise ValueError(f"The dimension specification {value} should be a nonnegative integer.")
        return value
    if value.is_integer is False or value.is_negative is True:
        raise ValueError(f"The dimension specification {value} should be a nonnegative integer.")
    return value


def same_dimension(left, right):
    if left == right:
        return
    if integer(left) is not None and integer(right) is not None:
        raise ShapeError("Matrices are not aligned", left, right)
    raise NotImplementedError("symbolic matrix dimensions have undecided equality")


def matrix(value):
    from .matexpr import MatrixExpr

    if type(value) in _SYMBOLIC and isinstance(value, MatrixExpr):
        return value
    if type(value) in explicit_classes():
        request = Request(value)
        request.charge()
        result = value.as_immutable()
        return request.finish(result)
    if isinstance(value, MatrixExpr):
        raise NotImplementedError("custom matrix expression classes require an override lane")
    raise TypeError("a matrix expression or explicit matrix is required")


def shape(value):
    return tuple(Integer(n) if type(n) is int else n for n in value.shape)


def matrix_key(value):
    """Typed structural identity; no rendered expression is an identity."""
    require_owners()
    if type(value) in explicit_classes():
        request = Request(value)
        rows, cols = value.shape
        result = ("explicit", rows, cols, tuple(_key(value[i, j])
                   for i in range(rows) for j in range(cols)))
        request.unchanged()
        return result
    if type(value) is Str:
        return ("name", value.name)
    if type(value) in _SYMBOLIC:
        return (type(value), tuple(matrix_key(child) for child in arguments(value)))
    return ("scalar", _key(value))


def order_key(value):
    """Ordering only; class-sensitive equality uses matrix_key instead."""
    if type(value) is Str:
        return (0, value.name)
    if type(value) in _SYMBOLIC:
        return (3, type(value).__name__, tuple(order_key(a) for a in arguments(value)))
    if type(value) in explicit_classes():
        return (2, value.shape, tuple(order_key(a) for a in value))
    return (1, value.sort_key())


def element_key(value):
    from .matexpr import MatrixElement

    if type(value) is not MatrixElement:
        raise NotImplementedError("only original built-in matrix elements are scalar atoms")
    request = Request(*arguments(value))
    key = matrix_key(value)
    request.unchanged()
    return key


def entry(value, row, col, request, depth=0):
    from .matexpr import MatrixElement, MatrixSymbol
    from .matadd import MatAdd
    from .matmul import MatMul
    from .matpow import MatPow
    from .inverse import Inverse, inverse_entry
    from .special import Identity, ZeroMatrix
    from .transpose import Transpose

    if depth > _MAX_DEPTH:
        raise ValueError("matrix entry expansion exceeds its depth limit")
    request.charge()
    cls = type(value)
    if cls is MatrixSymbol:
        return MatrixElement(value, row, col)
    if cls is ZeroMatrix:
        return S.Zero
    if cls is Identity:
        i, j = integer(row), integer(col)
        if i is not None and j is not None:
            return Integer(int(i == j))
        if row == col:
            return S.One
        return MatrixElement(value, row, col)
    if cls is Transpose:
        return entry(value.arg, col, row, request, depth + 1)
    if cls is Inverse:
        return inverse_entry(value, row, col, request, depth)
    if cls in explicit_classes():
        i, j = integer(row), integer(col)
        return value[i, j] if i is not None and j is not None else MatrixElement(value, row, col)
    if cls is MatAdd:
        return Add(*(entry(child, row, col, request, depth + 1) for child in value.args))
    if cls is MatPow:
        exponent = integer(value.exp)
        if exponent == 0:
            return entry(Identity(value.rows), row, col, request, depth + 1)
        if abs(exponent) > _MAX_DEPTH:
            raise ValueError("matrix power entry expansion exceeds the work limit")
        factors = ((Inverse(value.base),) * -exponent if exponent < 0
                   else (value.base,) * exponent)
        coefficient = S.One
    elif cls is MatMul:
        coefficient, factors = value.as_coeff_matrices()
    else:
        raise NotImplementedError("entry expansion requires built-in matrix expressions")

    # A symbolic summation dimension retains the exact indexed matrix
    # expression. No finite expansion or dimension equality is invented.
    if any(integer(shape(factor)[1]) is None for factor in factors[:-1]):
        return MatrixElement(value, row, col)

    def dot(index, i, j):
        request.charge()
        if index == len(factors) - 1:
            return entry(factors[index], i, j, request, depth + 1)
        inner = integer(shape(factors[index])[1])
        if inner > request.remaining:
            raise ValueError("matrix entry expansion exceeds the work limit")
        terms = []
        for k in range(inner):
            terms.append(Mul(entry(factors[index], i, Integer(k), request, depth + 1),
                             dot(index + 1, Integer(k), j)))
        return Add(*terms)

    if len(factors) > _MAX_DEPTH:
        raise ValueError("matrix entry expansion exceeds its depth limit")
    return Mul(coefficient, dot(0, row, col))


def contains_elements(value):
    from .matexpr import MatrixElement, MatrixExpr

    pending = [value]
    seen = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if len(seen) > _MAX_NODES:
            raise ValueError("matrix element source exceeds the work limit")
        if type(node) is MatrixElement or isinstance(node, MatrixExpr):
            return True
        children = stored_args(node)
        if children is not None:
            if len(children) > _MAX_NODES - len(seen) - len(pending):
                raise ValueError("matrix element source exceeds the work limit")
            pending.extend(children)
    return False


def replace(expression, pairs, *, simultaneous=False, exact=False):
    from .matexpr import MatrixElement

    if len(pairs) > _MAX_NODES:
        raise ValueError("symbolic matrix substitution exceeds the rule limit")
    request = Request(expression, *(item for pair in pairs for item in pair))
    converted = []
    for old, new in pairs:
        request.charge()
        old = Symbol(old) if type(old) is str else old
        if not isinstance(old, (Basic, *explicit_classes())):
            old = scalar(old)
        if is_matrix(new):
            new = new if exact else matrix(new)
        elif not isinstance(new, Basic):
            new = scalar(new)
        converted.append((old, new))
        request.unchanged()

    def visit(node, rules, depth):
        if depth > _MAX_DEPTH:
            raise ValueError("symbolic matrix substitution exceeds the depth limit")
        request.charge()
        for old, new in rules:
            if node is old or type(node) is type(old) and node == old:
                if simultaneous and depth and is_matrix(old):
                    from .matadd import MatAdd
                    # SymPy 1.14's simultaneous substitution uses scalar
                    # placeholders: composite matrix substitutions refuse.
                    # Atomic replacement and scalar/index substitutions work;
                    # xreplace is the simultaneous exact matrix operation.
                    if type(expression) is MatAdd:
                        raise TypeError("Mix of Matrix and Scalar symbols")
                    raise NotImplementedError("noncommutative scalars in MatMul are not supported.")
                return new
        if type(node) is Str:
            return node
        if type(node) in explicit_classes():
            scalar_rules = [(old, new) for old, new in rules if not is_matrix(old)]
            return node.subs(scalar_rules, simultaneous=True) if scalar_rules else node
        if type(node) in _SYMBOLIC:
            original = arguments(node)
            children = tuple(visit(child, rules, depth + 1) for child in original)
            if all(left is right for left, right in zip(original, children)):
                return node
            if type(node) is MatrixElement:
                parent, row, col = children
                if is_matrix(parent):
                    if type(parent) in explicit_classes() and (integer(row) is None or integer(col) is None):
                        return MatrixElement(parent, row, col)
                    return parent[row, col]
            return type(node)(*children)
        if not isinstance(node, Basic):
            return node
        if not contains_elements(node):
            scalar_rules = [(old, new) for old, new in rules if not is_matrix(old)]
            if not scalar_rules:
                return node
            return node.xreplace(dict(scalar_rules)) if exact else node.subs(scalar_rules, simultaneous=True)
        original = stored_args(node) or ()
        children = tuple(visit(child, rules, depth + 1) for child in original)
        return node if all(a is b for a, b in zip(original, children)) else type(node)(*children)

    result = expression
    if simultaneous or exact:
        result = visit(result, converted, 0)
    else:
        for pair in converted:
            result = visit(result, [pair], 0)
    return request.finish(result)


def substitution(expression, args, options, *, exact=False):
    options = dict(options)
    simultaneous = options.pop("simultaneous", False)
    if options:
        raise TypeError("unsupported matrix substitution options")
    if len(args) == 2 and not exact:
        pairs = [(args[0], args[1])]
    elif len(args) == 1 and type(args[0]) is dict:
        if len(args[0]) > _MAX_NODES:
            raise ValueError("symbolic matrix substitution exceeds the rule limit")
        pairs = list(dict.items(args[0]))
    elif len(args) == 1 and type(args[0]) in (tuple, list):
        if len(args[0]) > _MAX_NODES:
            raise ValueError("symbolic matrix substitution exceeds the rule limit")
        pairs = list(args[0])
    else:
        raise TypeError("substitution requires a mapping, pairs, or (old, new)")
    if any(type(pair) not in (tuple, list) or len(pair) != 2 for pair in pairs):
        raise TypeError("substitution entries must be pairs")
    return replace(expression, pairs, simultaneous=simultaneous, exact=exact)


def scalar_dispatch(operator, values, *, evaluate=True):
    from .matadd import MatAdd
    from .matmul import MatMul
    from .matpow import MatPow

    from .matexpr import MatrixExpr

    if not any(isinstance(value, MatrixExpr) for value in values):
        return NotImplemented
    if operator == "add":
        return MatAdd(*values, evaluate=evaluate)
    if operator == "mul":
        return MatMul(*values, evaluate=evaluate)
    if operator == "pow":
        return MatPow(*values, evaluate=evaluate)
    raise NotImplementedError("unsupported symbolic matrix operation")
