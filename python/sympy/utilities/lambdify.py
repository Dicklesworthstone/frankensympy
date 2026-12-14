"""Typed numerical callables without printing or executing expression source.

``lambdify(..., modules="math")`` preserves Python scalar arithmetic types.
``compile_numeric`` and ``modules="frankensympy"`` select the bounded native
finite-real binary64 engine; matrix outputs in that preview API are nested
lists. ``compile_residual_system`` additionally checks symbolic Jacobian proofs.
Piecewise expressions evaluate only their selected branch; comparisons in the
native engine use approximate binary64 values. Binary64 results are approximate,
not certified interval enclosures or exact-real branch decisions.
"""

from __future__ import annotations

import math
import operator
from itertools import islice

from ..core import (
    Abs, Add, Basic, Dummy, Expr, Float, Function, Integer, Mul, Pow, Rational, Symbol,
    _ExactDecimalFloat, _FLOAT_INTERN, _admitted_python_float, _bits_to_float,
    _exact_ratio, _exact_surface_types,
    _native, _native_expr, _require_closed_function_class,
    _require_closed_native_function_tag, _require_closed_native_functions,
    _require_symbol, _surface_binding_key, _symbol_binding, _wrap,
)

from ._piecewise_numeric import (
    Piecewise as _Piecewise, branches as _piecewise_branches,
    condition as _piecewise_condition,
)
from ._portable_program import load_portable_residual_system

__all__ = [
    "EvaluationBudget", "EvaluationBudgetExceeded", "EvaluationCancelled", "NumericRootCandidate",
    "NumericParametricRootCandidate", "NumericLeastSquaresCandidate",
    "NumericParametricLeastSquaresCandidate",
    "compile_numeric", "compile_residual_system", "load_residual_system",
    "load_portable_residual_system", "lambdify",
]

EvaluationBudget = _native.EvaluationBudget
EvaluationBudgetExceeded = _native.EvaluationBudgetExceeded
EvaluationCancelled = _native.EvaluationCancelled

_MAX_VARIABLES = 256
_MAX_OUTPUTS = 4096
_MAX_NODES = 65_536
_MAX_DENSE_JACOBIAN_VALUES = 65_536
_MAX_DEPTH = 64
_MAX_CONTAINER_DEPTH = 32
_MAX_LITERAL_BITS = 4096
_MAX_INTEGER_RESULT_BITS = 65_536
_MAX_BATCH_ROWS = 4096
_MAX_BATCH_VALUES = 262_144
_MAX_VERIFIED_PROGRAM_BYTES = 16 * 1024 * 1024
_BASIC_VALUE = Basic.__dict__["_value"]
_SURFACE_ARGS = Basic.__dict__["_surface_args"]
_FUNCTION_ARGS = Function.__dict__["_args"]
# Native source tags already emitted by the admitted shell classes. These are
# an IR vocabulary, never names used to recover a Python class. In particular,
# ln/abs/sqrt are not additional source aliases: opaque classes can use them.
_CLOSED_NATIVE_FUNCTIONS = {
    "sin": "sin", "cos": "cos", "tan": "tan", "sinc": "sinc",
    "cot": "cot", "sec": "sec", "csc": "csc",
    "asin": "asin", "acos": "acos", "atan": "atan", "atan2": "atan2",
    "acot": "acot", "asec": "asec", "acsc": "acsc",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "coth": "coth", "sech": "sech", "csch": "csch",
    "asinh": "asinh", "acosh": "acosh", "atanh": "atanh",
    "acoth": "acoth", "asech": "asech", "acsch": "acsch",
    "exp": "exp", "log": "log", "Abs": "Abs", "Min": "Min", "Max": "Max",
    "floor": "floor", "ceiling": "ceiling", "gamma": "gamma",
    "erf": "erf", "erfc": "erfc", "factorial": "factorial",
}


def _check_evaluation_budget(budget):
    if budget is not None:
        if type(budget) is not EvaluationBudget:
            raise TypeError("budget must be an EvaluationBudget or None")
        budget._checkpoint()
    return budget


def _batch_arguments(layout, rows, variable_count, output_count):
    if type(rows) not in (list, tuple):
        raise TypeError("numeric batch must be an exact built-in list or tuple")
    count = len(rows)
    if (count > _MAX_BATCH_ROWS
            or count * max(variable_count, output_count, 1) > _MAX_BATCH_VALUES):
        raise ValueError("numeric batch exceeds the row or total input/output value limit")
    # Index a fixed admitted range: another caller growing a mutable input
    # list cannot turn the shell's conversion into an unbounded iterator.
    result = [_call_arguments(layout, rows[index], native=True) for index in range(count)]
    if len(rows) != count:
        raise ValueError("numeric batch length changed during input conversion")
    return result


class _FunctionTable:
    """An exact-identity map that cannot invoke a changed metaclass hash."""

    __slots__ = ("_entries",)

    def __init__(self, entries):
        self._entries = entries

    def items(self):
        return self._entries

    def __iter__(self):
        return (entry[0] for entry in self._entries)

    def __contains__(self, cls):
        return any(cls is key for key, _ in self._entries)

    def __getitem__(self, cls):
        for key, value in self._entries:
            if cls is key:
                return value
        raise KeyError("unregistered numerical function class")


def _math_cot(value):
    return 1 / math.tan(value)


def _math_sec(value):
    return 1 / math.cos(value)


def _math_csc(value):
    return 1 / math.sin(value)


def _math_sinc(value):
    return 1 if value == 0 else math.sin(value) / value


def _math_coth(value):
    # Preserve the pinned math printer's arithmetic and exceptions. The
    # explicit native backend separately uses stable finite-real intrinsics.
    positive, negative = math.exp(value), math.exp(-value)
    return (positive + negative) / (positive - negative)


def _math_sech(value):
    positive, negative = math.exp(value), math.exp(-value)
    return 1 / (0.5 * positive + 0.5 * negative)


def _math_csch(value):
    positive, negative = math.exp(value), math.exp(-value)
    return 1 / (0.5 * positive - 0.5 * negative)


def _math_acot(value):
    if not math.isfinite(value):
        raise ValueError("math domain error")
    if value == 0:
        return math.pi / 2
    if abs(value) <= 1:
        return math.copysign(math.pi / 2, value) - math.atan(value)
    return math.atan(1 / value)


def _math_acoth(value):
    if not math.isfinite(value) or abs(value) <= 1:
        raise ValueError("math domain error")
    magnitude = abs(value)
    if magnitude <= 2:
        # Preserve the distance to a pole before rounding a reciprocal.
        return math.copysign(0.5 * math.log1p(2 / (magnitude - 1)), value)
    return math.atanh(1 / value)


def _math_asec(value):
    if not math.isfinite(value) or abs(value) < 1:
        raise ValueError("math domain error")
    magnitude = abs(value)
    # Factoring the norm retains |x|-1 near the closed real endpoints.
    norm = math.sqrt((magnitude - 1) / magnitude) * math.sqrt(1 + 1 / magnitude)
    return math.atan2(norm, 1 / value)


def _math_acsc(value):
    if not math.isfinite(value) or abs(value) < 1:
        raise ValueError("math domain error")
    magnitude = abs(value)
    norm = math.sqrt((magnitude - 1) / magnitude) * math.sqrt(1 + 1 / magnitude)
    return math.atan2(1 / value, norm)


def _math_asech(value):
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("math domain error")
    # acosh(1/x), without overflowing the reciprocal of a tiny real x.
    norm = math.sqrt(1 - value) * math.sqrt(1 + value)
    return math.log1p(norm) - math.log(value)


def _math_acsch(value):
    if not math.isfinite(value) or value == 0:
        raise ValueError("math domain error")
    magnitude = abs(value)
    if magnitude <= 1:
        result = math.log1p(math.hypot(magnitude, 1)) - math.log(magnitude)
    else:
        result = math.asinh(1 / magnitude)
    return math.copysign(result, value)


def _require_numeric_function_arity(name, size):
    if name in ("Min", "Max"):
        if size < 1:
            raise ValueError(f"{name} requires at least one numerical argument")
        return
    if name == "LambertW":
        if size not in (1, 2):
            raise ValueError("LambertW requires one argument and an optional literal branch 0 or -1")
        return
    expected = 2 if name == "atan2" else 1
    if size != expected:
        arguments = "two numerical arguments" if expected == 2 else "one numerical argument"
        raise ValueError(f"{name} requires exactly {arguments}")


def _require_lambert_numeric_branch(value):
    """Retain a literal branch without coercion, evaluation or user hooks."""
    cls = type(value)
    if cls is int:
        if value in (0, -1):
            return _native.py_integer(value)
    else:
        native = None
        if cls is _native.Expr:
            native = value
        elif any(cls is builtin for builtin in _exact_surface_types()) and isinstance(value, Integer):
            native = _BASIC_VALUE.__get__(value, Basic)
        if type(native) is _native.Expr:
            # Validate before inspecting an integer payload. A held expression,
            # Float, assumed-integer Symbol or custom Integer subclass cannot
            # turn an approximate/conditional branch into a literal index.
            _native.CompiledFunction._validate_source(native)
            # Native equality borrows integer limbs; branch admission never
            # materializes a Python integer from the source payload.
            if native.is_integer and (native == _native.py_integer(0)
                                      or native == _native.py_integer(-1)):
                return native
    raise ValueError("LambertW requires a literal integer branch 0 or -1")


def _functions():
    # Exact classes, never class names supplied by a user subclass.
    from ..functions.elementary.trigonometric import (
        sin, cos, tan, cot, sec, csc, sinc, asin, acos, atan, acot, asec, acsc, atan2,
    )
    from ..functions.elementary.hyperbolic import (
        sinh, cosh, tanh, coth, sech, csch, asinh, acosh, atanh, acoth, asech, acsch,
    )
    from ..functions.elementary.exponential import exp, log
    from ..functions.elementary.integers import floor, ceiling
    from ..functions.elementary.miscellaneous import Min, Max
    from ..functions.special.gamma_functions import gamma
    from ..functions.special.error_functions import erf, erfc
    from ..functions.combinatorial.factorials import factorial

    return _FunctionTable((
        (sin, ("sin", math.sin)), (cos, ("cos", math.cos)), (tan, ("tan", math.tan)),
        (cot, ("cot", _math_cot)), (sec, ("sec", _math_sec)), (csc, ("csc", _math_csc)),
        (sinc, ("sinc", _math_sinc)),
        (asin, ("asin", math.asin)), (acos, ("acos", math.acos)), (atan, ("atan", math.atan)),
        (acot, ("acot", _math_acot)), (asec, ("asec", _math_asec)),
        (acsc, ("acsc", _math_acsc)),
        (atan2, ("atan2", math.atan2)),
        (sinh, ("sinh", math.sinh)), (cosh, ("cosh", math.cosh)), (tanh, ("tanh", math.tanh)),
        (coth, ("coth", _math_coth)), (sech, ("sech", _math_sech)),
        (csch, ("csch", _math_csch)),
        (asinh, ("asinh", math.asinh)), (acosh, ("acosh", math.acosh)),
        (atanh, ("atanh", math.atanh)), (exp, ("exp", math.exp)), (log, ("log", math.log)),
        (acoth, ("acoth", _math_acoth)), (asech, ("asech", _math_asech)),
        (acsch, ("acsch", _math_acsch)),
        # Preserve the registered source tag through receipts and transport.
        # The native compiler admits Abs directly; lowering it to the opaque
        # Python spelling "abs" would lose exact class and structural identity.
        (Abs, ("Abs", abs)),
        (Min, ("Min", lambda *values: min(values))),
        (Max, ("Max", lambda *values: max(values))),
        (floor, ("floor", math.floor)), (ceiling, ("ceiling", math.ceil)),
        (gamma, ("gamma", math.gamma)), (erf, ("erf", math.erf)), (erfc, ("erfc", math.erfc)),
        (factorial, ("factorial", math.factorial)),
    ))


def _native_function_name(cls, functions):
    """Resolve an exact surface class to a checked finite-real kernel tag."""
    from ..functions.elementary.exponential import LambertW

    # Python's math backend has no Lambert W. Its table remains independent
    # of the native-only function even when both compilers share a shell.
    name = ("LambertW" if cls is LambertW else
            next((spec[0] for builtin, spec in functions.items() if cls is builtin), None))
    if name is not None:
        _require_closed_function_class(cls)
    return name


def _charge(count, depth, *, container=False):
    count[0] += 1
    if count[0] > _MAX_NODES or depth > (_MAX_CONTAINER_DEPTH if container else _MAX_DEPTH):
        raise ValueError("numeric expression or container exceeds the node/depth limit")


def _argument_layout(args):
    variables, count = [], [0]

    def visit(value, depth):
        _charge(count, depth, container=True)
        if type(value) in (list, tuple):
            if len(value) > _MAX_VARIABLES:
                raise ValueError("numeric argument list exceeds the variable limit")
            return tuple(visit(child, depth + 1) for child in value)
        symbol = _require_symbol(value)
        if len(variables) >= _MAX_VARIABLES:
            raise ValueError("numeric argument list exceeds the variable limit")
        if symbol in variables:
            raise ValueError("duplicate typed numerical variable")
        variables.append(symbol)
        return None

    root = args if type(args) in (list, tuple) else (args,)
    return visit(root, 0), variables


def _call_arguments(layout, supplied, *, native):
    flat = []

    def visit(shape, value):
        if shape is not None:
            if type(value) not in (tuple, list) or len(value) != len(shape):
                raise TypeError("numerical arguments do not match the declared argument structure")
            for child, item in zip(shape, value):
                visit(child, item)
            return
        if native:
            if type(value) is str:
                raise TypeError("native numerical inputs must be real numbers, not strings")
            flat.append(value._as_python_float() if type(value) is _ExactDecimalFloat
                        else _admitted_python_float(value))
        elif type(value) in (bool, int, float, complex):
            if type(value) is int and value.bit_length() > _MAX_LITERAL_BITS:
                raise ValueError("numeric input integer exceeds the bit limit")
            flat.append(value)
        elif type(value) in _exact_surface_types() and isinstance(value, Integer):
            flat.append(value.p)
        elif type(value) in _exact_surface_types() and isinstance(value, Rational):
            flat.append(value.p / value.q)
        elif type(value) in (Float, _ExactDecimalFloat):
            flat.append(value._as_python_float())
        else:
            raise TypeError("math numerical inputs must be built-in numbers or admitted numeric atoms")

    visit(layout, supplied)
    return flat


def _numeric_matrix_snapshot(value, *, sparse_coordinates=False):
    """Capture exact matrix cells without entering Python class-name lifting."""
    from ..matrices import ImmutableSparseMatrix, Matrix, SparseMatrix

    from ..matrices.sparse import _REDUCTION_NATIVE_MEMBERS

    sparse = type(value) is SparseMatrix or type(value) is ImmutableSparseMatrix
    if sparse_coordinates and not sparse:
        raise TypeError("stored coordinates require an exact sparse matrix")
    owner = SparseMatrix if sparse else Matrix
    # Read the owning slots rather than _native: shell-only matrices have
    # real retained cells, but deliberately have no native algebra handle.
    storage_slot = owner.__dict__["_native_storage"]
    shape_slot = owner.__dict__["_matrix_shape"]
    surface_slot = owner.__dict__["_surface"]
    generation_slot = owner.__dict__["_mutation_generation"]
    matrix = storage_slot.__get__(value, owner)
    shape = shape_slot.__get__(value, owner)
    surface = surface_slot.__get__(value, owner)
    generation = generation_slot.__get__(value, owner)
    if type(generation) is not int or generation < 0:
        raise ValueError("numeric matrix has an invalid mutation generation")
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(dimension) is not int or dimension < 0 for dimension in shape)):
        raise ValueError("numeric matrix has an invalid retained shape")
    rows, columns = shape
    size = rows * columns
    if max(rows, columns) > _MAX_OUTPUTS or (not sparse_coordinates and size > _MAX_OUTPUTS):
        raise ValueError("numeric matrix exceeds the output limit")
    if matrix is not None:
        # Borrow the complete native source before indexing can clone cells.
        # A retained surface is not permission to skip admission of a native
        # payload which the matrix also claims to carry.
        if sparse_coordinates and type(matrix) is not _native.SparseMatrix:
            raise TypeError("stored coordinates require exact native sparse storage")
        _native.CompiledFunction._validate_matrix_source(matrix, stored_only=sparse_coordinates)
        native_shape = (_REDUCTION_NATIVE_MEMBERS["shape"].__get__(matrix, type(matrix))
                        if sparse_coordinates else matrix.shape)
        if native_shape != shape:
            raise ValueError("numeric matrix native and retained shapes differ")
    if sparse and surface is not None:
        if type(surface) is not dict or len(surface) > size:
            raise ValueError("numeric sparse matrix has an invalid retained source snapshot")
        count = len(surface)
        if count > _MAX_OUTPUTS:
            raise ValueError("numeric sparse matrix exceeds the stored-entry limit")
        # A bounded coordinate copy preserves the original Python objects.
        # Reading through native getters would lose custom class identity.
        try:
            coordinates = tuple(islice(dict.items(surface), count + 1))
        except RuntimeError:
            raise ValueError("numeric matrix changed during its source snapshot") from None
        if len(coordinates) != count or len(surface) != count:
            raise ValueError("numeric matrix changed during its source snapshot")
        for key, _ in coordinates:
            if (type(key) is not tuple or len(key) != 2
                    or any(type(index) is not int for index in key)
                    or not (0 <= key[0] < rows and 0 <= key[1] < columns)):
                raise ValueError("numeric sparse matrix has an invalid retained coordinate")
        if sparse_coordinates:
            entries = tuple(sorted(coordinates, key=lambda item: item[0]))
        else:
            cells = [0] * size
            for (row, column), entry in coordinates:
                cells[row * columns + column] = entry
            entries = tuple(cells)
    elif surface is not None:
        if (type(surface) is not list and type(surface) is not tuple) or len(surface) != size:
            raise ValueError("numeric matrix has an invalid retained source snapshot")
        try:
            entries = tuple(surface[index] for index in range(size))
        except IndexError:
            raise ValueError("numeric matrix changed during its source snapshot") from None
        if len(surface) != size:
            raise ValueError("numeric matrix changed during its source snapshot")
    else:
        if matrix is None:
            raise ValueError("numeric matrix has neither native nor retained cells")
        if sparse_coordinates:
            stored = _REDUCTION_NATIVE_MEMBERS["todok"](matrix)
            entries = tuple(sorted(stored.items(), key=lambda item: item[0]))
        else:
            entries = tuple(matrix[(row, column)] for row in range(rows) for column in range(columns))
    current_generation = generation_slot.__get__(value, owner)
    changed = (storage_slot.__get__(value, owner) is not matrix
               or shape_slot.__get__(value, owner) is not shape
               or surface_slot.__get__(value, owner) is not surface
               or type(current_generation) is not int
               or current_generation != generation
               or (sparse_coordinates and surface is not None and (
                   len(surface) != count or any(
                       key is not previous_key or entry is not previous_entry
                       for (key, entry), (previous_key, previous_entry)
                       in zip(dict.items(surface), coordinates)
                   )
               ))
               or (matrix is not None and not sparse_coordinates and matrix.shape != shape))
    if changed:
        raise ValueError("numeric matrix changed during its source snapshot")
    return rows, columns, entries


def _outputs(expression, convert, *, native):
    from ..matrices import Matrix, ImmutableDenseMatrix, ImmutableSparseMatrix, SparseMatrix

    leaves, count = [], [0]

    def visit(value, depth):
        _charge(count, depth, container=True)
        cls = type(value)
        if cls is list or cls is tuple:
            if len(value) > _MAX_OUTPUTS:
                raise ValueError("numeric output container exceeds the output limit")
            return (type(value), tuple(visit(child, depth + 1) for child in value))
        if any(cls is kind for kind in (Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix)):
            if not native:
                raise NotImplementedError("matrix numerical outputs require modules='frankensympy'")
            rows, columns, entries = _numeric_matrix_snapshot(value)
            return (list, tuple(
                (list, tuple(visit(entries[row * columns + column], depth + 2)
                             for column in range(columns)))
                for row in range(rows)
            ))
        if len(leaves) >= _MAX_OUTPUTS:
            raise ValueError("numeric program exceeds the output limit")
        index = len(leaves)
        leaves.append(convert(value))
        return index

    return visit(expression, 0), leaves


def _restore_outputs(shape, values):
    if type(shape) is int:
        return values[shape]
    container, children = shape
    return container(_restore_outputs(child, values) for child in children)


def _literal(value):
    if type(value) is bool:
        return value
    if type(value) in (int, float, complex):
        return value
    if type(value) in (Float, _ExactDecimalFloat):
        return value._as_python_float()
    if type(value) in _exact_surface_types() and isinstance(value, Integer):
        return value.p
    if type(value) in _exact_surface_types() and isinstance(value, Rational):
        return value.p / value.q
    return None


def _constant(value):
    native = _native_expr(value)
    for name, result in (("pi", math.pi), ("E", math.e), ("I", 1j),
                         ("oo", math.inf), ("-oo", -math.inf), ("nan", math.nan)):
        # Fixed constant tokens establish typed constants; expression printers
        # and user-controlled source strings never enter this path.
        if native == _native.Expr(name):
            return result
    raise NotImplementedError("unsupported typed numerical constant")


def _native_numeric_source(source, count, depth, *, inexact=None, opaque_tags=()):
    """Normalize bounded native syntax without reconstructing Python objects.

    The caller has counted the root. Borrowed admission precedes every .args,
    function-name or integer-payload clone; descendants then share the original
    shell count/depth ledger. Opaque callback names cannot recover a Python
    class in a native subtree, even if they also name an intrinsic.
    """
    if type(source) is not _native.Expr:
        raise TypeError("native numerical source must be an exact native expression")
    _native.CompiledFunction._validate_source(source)

    def require_unambiguous(tag):
        if tag in opaque_tags:
            raise NotImplementedError(
                "native-only custom function source has no retained exact Python class; use held surface forms"
            )

    def visit_condition(node, level):
        _charge(count, level)
        tag, operands = _piecewise_condition(node, _MAX_NODES)
        if tag in ("True", "False"):
            return _native.Expr(tag)
        require_unambiguous(tag)
        if tag in ("And", "Or", "Not"):
            children = [visit_condition(child, level + 1) for child in operands]
        else:
            children = [visit(child, level + 1) for child in operands]
        return _native.py_function(tag, *children)

    def visit(node, level, *, counted=False):
        if not counted:
            _charge(count, level)
        if node.is_number or node.is_symbol:
            return node
        if node.is_add:
            kind, name = "add", None
        elif node.is_mul:
            kind, name = "mul", None
        elif node.is_pow:
            kind, name = "pow", None
        else:
            tag = node.func_name
            require_unambiguous(tag)
            if tag == "Piecewise":
                lowered = []
                for value, condition in _piecewise_branches(node, _MAX_NODES):
                    _charge(count, level + 1)
                    lowered.append(_native.py_function(
                        "Tuple", visit(value, level + 2), visit_condition(condition, level + 2),
                    ))
                return _native.py_function("Piecewise", *lowered)
            if tag == _FLOAT_INTERN:
                children = node.args
                if len(children) != 1 or not children[0].is_integer:
                    raise ValueError("malformed floating literal in numerical source")
                _charge(count, level + 1)
                bits = children[0].exact_numerator()
                if type(bits) is not int or bits < 0 or bits.bit_length() > 64:
                    raise ValueError("malformed floating literal in numerical source")
                value = _bits_to_float(bits)
                if not math.isfinite(value):
                    raise ValueError("native numerical literals must be finite")
                if inexact is not None:
                    inexact[0] = True
                return _native.py_rational(*value.as_integer_ratio())
            # Lambert W belongs to the native real kernel. Keep the Python
            # math backend's separate function roster and behavior unchanged.
            name = "LambertW" if tag == "LambertW" else _CLOSED_NATIVE_FUNCTIONS.get(tag)
            if name is None:
                raise NotImplementedError("custom or opaque objects have no closed numerical lowering")
            _require_closed_native_function_tag(tag)
            kind = "function"
        children = node.args
        if kind == "function":
            if name in ("LambertW", "Min", "Max"):
                _require_numeric_function_arity(name, len(children))
            elif len(children) != (2 if name == "atan2" else 1):
                raise ValueError("native numerical function has the wrong number of arguments")
        if kind == "function" and name == "LambertW" and len(children) == 2:
            _charge(count, level + 1)
            branch = _require_lambert_numeric_branch(children[1])
            lowered = [visit(children[0], level + 1), branch]
        else:
            lowered = [visit(child, level + 1) for child in children]
        if kind == "add":
            return _native.Add(*lowered, evaluate=False).as_expr()
        if kind == "mul":
            return _native.Mul(*lowered, evaluate=False).as_expr()
        if kind == "pow":
            return _native.Pow(*lowered, evaluate=False).as_expr()
        return _native.py_function(name, *lowered)

    return visit(source, depth, counted=True)


def _numeric_condition_source(value, functions, count, depth, *, inexact=None):
    _charge(count, depth)
    tag, operands = _piecewise_condition(value, _MAX_NODES)
    if tag in ("True", "False"):
        return _native.Expr(tag)
    if tag in ("And", "Or", "Not"):
        children = [_numeric_condition_source(child, functions, count, depth + 1, inexact=inexact)
                    for child in operands]
    else:
        children = [_numeric_source(child, functions, count, depth + 1, inexact=inexact)
                    for child in operands]
    return _native.py_function(tag, *children)


def _numeric_source(value, functions, count, depth=0, *, inexact=None):
    _charge(count, depth)
    cls = type(value)
    if inexact is not None and any(cls is builtin for builtin in (float, Float, _ExactDecimalFloat)):
        inexact[0] = True
    if any(cls is builtin for builtin in (int, float, bool, Float, _ExactDecimalFloat)):
        if cls is _ExactDecimalFloat:
            ratio = value._as_python_float().as_integer_ratio()
        else:
            ratio = _exact_ratio(value)
        if ratio is None:
            raise ValueError("native numerical literals must be finite")
        p, q = ratio
        if max(abs(p).bit_length(), q.bit_length()) > _MAX_LITERAL_BITS:
            raise ValueError("numeric literal exceeds the bit limit")
        return _native.py_rational(p, q)
    if cls is _native.Expr:
        return _native_numeric_source(value, count, depth, inexact=inexact)
    if cls is _Piecewise:
        lowered = []
        for branch_value, condition in _piecewise_branches(value, _MAX_NODES):
            _charge(count, depth + 1)
            lowered.append(_native.py_function(
                "Tuple", _numeric_source(branch_value, functions, count, depth + 2, inexact=inexact),
                _numeric_condition_source(condition, functions, count, depth + 2, inexact=inexact),
            ))
        return _native.py_function("Piecewise", *lowered)
    function = _native_function_name(cls, functions)
    if not any(cls is builtin for builtin in _exact_surface_types()) and function is None:
        raise NotImplementedError("custom or opaque objects have no closed numerical lowering")
    if cls is Add or cls is Mul or cls is Pow or function is not None:
        descriptor = cls.__dict__.get("_args") if function is None else _FUNCTION_ARGS
        try:
            arguments = _SURFACE_ARGS.__get__(value, Basic)
        except AttributeError:
            arguments = None
        if arguments is None:
            try:
                arguments = descriptor.__get__(value, cls) if descriptor is not None else None
            except AttributeError:
                arguments = None
        if arguments is None:
            return _native_numeric_source(_BASIC_VALUE.__get__(value, Basic), count, depth, inexact=inexact)
        if type(arguments) is not tuple or len(arguments) > _MAX_NODES:
            raise ValueError("numeric source requires bounded exact stored arguments")
        if function is not None:
            _require_numeric_function_arity(function, len(arguments))
        if function == "LambertW" and len(arguments) == 2:
            _charge(count, depth + 1)
            branch = _require_lambert_numeric_branch(arguments[1])
            children = [_numeric_source(arguments[0], functions, count, depth + 1, inexact=inexact),
                        branch]
        else:
            children = [_numeric_source(arg, functions, count, depth + 1, inexact=inexact)
                        for arg in arguments]
        if cls is Add:
            return _native.Add(*children, evaluate=False).as_expr()
        if cls is Mul:
            return _native.Mul(*children, evaluate=False).as_expr()
        if cls is Pow:
            return _native.Pow(*children, evaluate=False).as_expr()
        return _native.py_function(function, *children)
    # Exact numeric atoms and constants already carry typed native payloads.
    # Unsupported operators are refused by the native compiler.
    native = _BASIC_VALUE.__get__(value, Basic)
    if native is None:
        raise NotImplementedError("custom or opaque objects have no closed numerical lowering")
    return _native_numeric_source(native, count, depth, inexact=inexact)


def compile_numeric(args, expression, *, budget=None):
    """Compile reusable finite-real binary64 scalar, list, tuple or matrix output.

    Arguments are typed Symbols/Dummies, optionally nested in lists/tuples.
    Invocation inputs are built-in real numbers or admitted numeric atoms.
    Every invocation returns ordinary Python floats; matrices return nested
    lists. Unknown symbols, opaque hooks, unsupported native functions,
    nonfinite intermediates and excessive resources refuse explicitly.

    Pass ``budget=EvaluationBudget(...)`` here and when calling the result to
    share cumulative native source-copy, compilation, independent bytecode
    admission and evaluation costs across programs. Compilation releases the
    interpreter during native work and cooperatively observes cancellation.
    Failures retain consumed work; cancellation is irreversible. Omission uses
    one bounded private compilation ledger; it does not attach that ledger to
    later evaluations.
    ``evaluate_batch(rows, budget=...)`` accepts a list/tuple of positional
    argument lists/tuples and returns all rows together, or raises without
    publishing partial rows. Batches have at most 4096 rows and 262144 flat
    input/output values. Python source capture, bounded bridge structural
    preflight and CPython allocation overhead remain outside native accounting.
    The same budget can also meter compiled residual enclosure and root certification.
    """
    from .source_certification import _source_budget

    budget = _source_budget(budget)
    layout, variables = _argument_layout(args)
    functions, count = _functions(), [0]
    shape, sources = _outputs(
        expression, lambda value: _numeric_source(value, functions, count), native=True,
    )
    program = _native.CompiledFunction(
        sources, [_symbol_binding(v) for v in variables], budget=budget,
    )

    def compiled(*values, budget=None):
        _check_evaluation_budget(budget)
        inputs = _call_arguments(layout, values, native=True)
        result = _restore_outputs(shape, program.evaluate(inputs, budget=budget))
        _check_evaluation_budget(budget)
        return result

    def evaluate_batch(rows, *, budget=None):
        _check_evaluation_budget(budget)
        inputs = _batch_arguments(layout, rows, program.variable_count, program.output_count)
        outputs = program.evaluate_batch(inputs, budget=budget)
        result = [_restore_outputs(shape, values) for values in outputs]
        _check_evaluation_budget(budget)
        return result

    compiled.__doc__ = "Typed finite-real binary64 callable; outputs are approximate."
    compiled.native_program = program
    compiled.evaluate_batch = evaluate_batch
    _check_evaluation_budget(budget)
    return compiled


class NumericRootCandidate:
    """Immutable approximate result from a pinned numerical consumer.

    ``root`` contains finite binary64 coordinates in ``variables`` order.
    ``residual_norm`` is the re-evaluated infinity norm of the original
    residual program. Neither convergence nor this diagnostic proves a root
    exists, is unique, or satisfies the variables' declared assumptions.
    """

    __slots__ = ("_root", "_variables", "_residual_norm", "_iterations", "_backend")

    def __init__(self, root, variables, residual_norm, iterations, backend):
        if hasattr(self, "_root"):
            raise AttributeError("numerical root candidates are immutable")
        object.__setattr__(self, "_root", tuple(root))
        object.__setattr__(self, "_variables", tuple(variables))
        object.__setattr__(self, "_residual_norm", residual_norm)
        object.__setattr__(self, "_iterations", iterations)
        object.__setattr__(self, "_backend", backend)

    def __setattr__(self, name, value):
        raise AttributeError("numerical root candidates are immutable")

    def __delattr__(self, name):
        raise AttributeError("numerical root candidates are immutable")

    @property
    def root(self):
        return self._root

    @property
    def variables(self):
        """The caller's captured Symbol/Dummy objects, in coordinate order."""
        return self._variables

    @property
    def residual_norm(self):
        return self._residual_norm

    @property
    def iterations(self):
        return self._iterations

    @property
    def backend(self):
        return self._backend

    @property
    def evidence(self):
        return "approximate"

    def __repr__(self):
        return (f"NumericRootCandidate(root={self.root!r}, residual_norm={self.residual_norm!r}, "
                f"iterations={self.iterations!r}, backend={self.backend!r})")


class NumericParametricRootCandidate:
    """Immutable approximate unknown root at fixed, source-bound parameters.

    The native proposal owns the original checked residual system. variables
    retains the captured typed coordinate owners: the unknown prefix has the
    same length as root, and the remaining suffix are parameters. The dense
    route keeps one unknown per residual; the sparse route permits rectangular
    systems. No substitution or recompilation changes the original domains.

    parameter_values records the actual finite binary64 values used, including
    any rounding from exact numeric inputs. No existence, uniqueness, rounding
    error, declared-assumption or uniform parameter-family claim is made.
    """

    __slots__ = ("_proposal", "_native_system", "_variables")

    def __init__(self, proposal, native_system, variables):
        if hasattr(self, "_proposal"):
            raise AttributeError("parametric root candidates are immutable")
        if type(proposal) is not _native.NumericParametricRootProposal:
            raise TypeError("an immutable native parametric root proposal is required")
        if type(native_system) is not _native.VerifiedResidualSystem:
            raise TypeError("an immutable native residual system is required")
        if native_system is not proposal.system:
            raise ValueError("parametric root proposal belongs to a different residual system")
        from ._certified_numeric import _sequence
        variables = _sequence(variables, native_system.variable_count, "parametric variables")
        bindings = tuple(_native_expr(_require_symbol(axis)).symbol_binding for axis in variables)
        if any(binding is None for binding in bindings):
            raise ValueError("parametric variables must retain native symbol atoms")
        supplied = tuple(_surface_binding_key(binding) for binding in bindings)
        expected = tuple(_surface_binding_key(axis) for axis in native_system.variables)
        if supplied != expected:
            raise ValueError("parametric variables do not match the captured typed coordinate order")
        object.__setattr__(self, "_proposal", proposal)
        object.__setattr__(self, "_native_system", native_system)
        object.__setattr__(self, "_variables", variables)

    def __setattr__(self, name, value):
        raise AttributeError("parametric root candidates are immutable")

    def __delattr__(self, name):
        raise AttributeError("parametric root candidates are immutable")

    @property
    def native_system(self):
        """The immutable original compiled system that generated this proposal."""
        return self._native_system

    @property
    def root(self):
        """Approximate coordinates in unknown_variables order."""
        return self._proposal.root

    @property
    def variables(self):
        """All original coordinate owners, unknowns followed by parameters."""
        return self._variables

    @property
    def unknown_variables(self):
        return self._variables[:self._proposal.unknown_count]

    @property
    def parameters(self):
        return self._variables[self._proposal.unknown_count:]

    @property
    def parameter_values(self):
        """The fixed binary64 values actually used, in parameters order."""
        return self._proposal.parameter_values

    @property
    def residual_norm(self):
        return self._proposal.residual_norm

    @property
    def iterations(self):
        return self._proposal.iterations

    @property
    def backend(self):
        return self._proposal.backend

    @property
    def evidence(self):
        return "approximate"

    def __repr__(self):
        return (f"NumericParametricRootCandidate(root={self.root!r}, "
                f"parameter_values={self.parameter_values!r}, "
                f"residual_norm={self.residual_norm!r}, iterations={self.iterations!r})")


class NumericLeastSquaresCandidate:
    """Immutable approximate stationary point of half the squared residual norm.

    The full residual vector and freshly evaluated gradient are diagnostics.
    A stationary point can be a saddle or local maximum, and a nonzero
    residual is not a root. This object supplies no minimum, uniqueness,
    root-existence, rounding-error or declared-assumption certificate.
    """

    __slots__ = (
        "_point", "_variables", "_residuals", "_cost", "_gradient_norm",
        "_iterations", "_evaluations", "_termination", "_backend",
    )

    def __init__(self, point, variables, residuals, cost, gradient_norm,
                 iterations, evaluations, termination, backend="frankennumpy_qr"):
        if hasattr(self, "_point"):
            raise AttributeError("least-squares candidates are immutable")
        object.__setattr__(self, "_point", tuple(point))
        object.__setattr__(self, "_variables", tuple(variables))
        object.__setattr__(self, "_residuals", tuple(residuals))
        object.__setattr__(self, "_cost", cost)
        object.__setattr__(self, "_gradient_norm", gradient_norm)
        object.__setattr__(self, "_iterations", iterations)
        object.__setattr__(self, "_evaluations", evaluations)
        object.__setattr__(self, "_termination", termination)
        object.__setattr__(self, "_backend", backend)

    def __setattr__(self, name, value):
        raise AttributeError("least-squares candidates are immutable")

    def __delattr__(self, name):
        raise AttributeError("least-squares candidates are immutable")

    @property
    def point(self):
        return self._point

    @property
    def variables(self):
        """The caller's captured Symbol/Dummy objects in coordinate order."""
        return self._variables

    @property
    def residuals(self):
        """Every original residual in source order, including nonzero rows."""
        return self._residuals

    @property
    def cost(self):
        """One half the sum of squared binary64 residuals."""
        return self._cost

    @property
    def gradient_norm(self):
        """Infinity norm of the binary64 J-transpose-r at point."""
        return self._gradient_norm

    @property
    def iterations(self):
        return self._iterations

    @property
    def evaluations(self):
        """Source/Jacobian evaluations, including rejected and final checks."""
        return self._evaluations

    @property
    def termination(self):
        return self._termination

    @property
    def backend(self):
        return self._backend

    @property
    def evidence(self):
        return "approximate"

    def __repr__(self):
        return (f"NumericLeastSquaresCandidate(point={self.point!r}, cost={self.cost!r}, "
                f"gradient_norm={self.gradient_norm!r}, iterations={self.iterations!r})")


class NumericParametricLeastSquaresCandidate(NumericLeastSquaresCandidate):
    """Immutable stationary proposal in unknown coordinates at fixed parameters.

    The native proposal owns the original checked residual system and the
    actual binary64 parameter values. variables contains every captured typed
    coordinate; point is ordered by unknown_variables. gradient_norm measures
    only the unknown-coordinate gradient of the full residual cost. Fixed
    parameter derivatives still undergo their original domain checks.

    A small unknown gradient establishes no root, minimum, uniqueness, exact
    rounding or uniform parameter-family certificate.
    """

    __slots__ = ("_proposal", "_native_system", "_source_variables")

    def __init__(self, proposal, native_system, variables):
        if hasattr(self, "_proposal"):
            raise AttributeError("parametric least-squares candidates are immutable")
        if type(proposal) is not _native.NumericParametricLeastSquaresProposal:
            raise TypeError("an immutable native parametric least-squares proposal is required")
        if type(native_system) is not _native.VerifiedResidualSystem:
            raise TypeError("an immutable native residual system is required")
        if native_system is not proposal.system:
            raise ValueError("parametric least-squares proposal belongs to a different residual system")
        from ._certified_numeric import _sequence
        variables = _sequence(variables, native_system.variable_count, "parametric variables")
        bindings = tuple(_native_expr(_require_symbol(axis)).symbol_binding for axis in variables)
        if any(binding is None for binding in bindings):
            raise ValueError("parametric variables must retain native symbol atoms")
        supplied = tuple(_surface_binding_key(binding) for binding in bindings)
        expected = tuple(_surface_binding_key(axis) for axis in native_system.variables)
        if supplied != expected:
            raise ValueError("parametric variables do not match the captured typed coordinate order")
        super().__init__(
            proposal.point, variables[:proposal.unknown_count], proposal.residuals,
            proposal.cost, proposal.gradient_norm, proposal.iterations,
            proposal.evaluations, proposal.termination, proposal.backend,
        )
        object.__setattr__(self, "_proposal", proposal)
        object.__setattr__(self, "_native_system", native_system)
        object.__setattr__(self, "_source_variables", variables)

    @property
    def native_system(self):
        """The immutable original program retained by this proposal."""
        return self._native_system

    @property
    def variables(self):
        """All captured typed coordinate owners, unknowns then fixed parameters."""
        return self._source_variables

    @property
    def unknown_variables(self):
        return self._variables

    @property
    def parameters(self):
        return self._source_variables[self._proposal.unknown_count:]

    @property
    def parameter_values(self):
        """Actual finite binary64 values used in parameters order."""
        return self._proposal.parameter_values

    def __repr__(self):
        return (f"NumericParametricLeastSquaresCandidate(point={self.point!r}, "
                f"parameter_values={self.parameter_values!r}, cost={self.cost!r}, "
                f"gradient_norm={self.gradient_norm!r}, iterations={self.iterations!r})")


class _ResidualCallable:
    """Python argument layout around an immutable checked native system."""

    __slots__ = ("_layout", "_native_system", "_variables", "_has_inexact_source", "_assumptions", "_sources")

    def __init__(self, layout, native, variables, inexact, assumptions, sources):
        if hasattr(self, "_native_system"):
            raise AttributeError("compiled residual systems are immutable")
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_native_system", native)
        object.__setattr__(self, "_variables", tuple(variables))
        object.__setattr__(self, "_has_inexact_source", inexact)
        object.__setattr__(self, "_assumptions", assumptions)
        object.__setattr__(self, "_sources", tuple(sources))

    def __setattr__(self, name, value):
        raise AttributeError("compiled residual systems are immutable")

    @property
    def native_system(self):
        return self._native_system

    @property
    def variables(self):
        """Original argument objects, in the flat order used by box coordinates."""
        return self._variables

    @property
    def jacobian_pattern(self):
        """Immutable row-major (residual, variable) structural nonzero coordinates.

        A stored derivative can evaluate to zero at a particular point. Its
        coordinate stays present, so the layout is stable between evaluations.
        """
        return tuple(self.native_system.jacobian_pattern)

    @property
    def jacobian_column_colors(self):
        """Immutable map from flat variable index to its compressed column."""
        return tuple(self.native_system.jacobian_column_colors)

    @property
    def jacobian_color_count(self):
        """Number of columns in each row returned by evaluate_compressed."""
        return self.native_system.jacobian_color_count

    def to_bytes(self, *, budget=None):
        """Return a bounded, versioned bundle for :func:`load_residual_system`.

        The immutable bytes retain exact native residuals, typed variables,
        symbolic derivative proofs and checked derivative bytecode. Loading
        replays proof admission and requires the caller's expected residuals
        and argument declarations. Python objects, argument layout, root
        receipts and evaluation budgets are not stored. The historical
        version-one Python envelope and 16 MiB limit are preserved. Encoding
        and the returned byte buffer consume one supplied ``EvaluationBudget``
        or one private bounded ledger. Use ``to_portable_bytes`` for the
        distinct context-bound format shared with native Sessions.
        """
        from .source_certification import _source_budget

        budget = _source_budget(budget)
        data = self.native_system.to_bytes(budget=budget)
        _check_evaluation_budget(budget)
        return data

    def to_portable_bytes(self, *, budget=None):
        """Export a residual/Jacobian candidate for Python and native Sessions.

        The canonical format retains the original typed sources, derivative
        proofs and bytecode under the empty ambient context, with a 1 MiB
        limit. ``load_portable_residual_system`` and the native Session replay
        API require the receiver's own exact sources and ordered variables
        before independently admitting the retained evidence. Root receipts,
        Python objects, argument nesting and execution state are not stored.

        Native encoding and the returned byte buffer consume the supplied
        cumulative ``EvaluationBudget``; omission uses one bounded private
        ledger. Cancellation or failure publishes no bytes. The existing
        ``to_bytes`` representation remains available for legacy loaders.
        """
        from .source_certification import _source_budget

        budget = _source_budget(budget)
        data = self.native_system.to_portable_bytes(budget=budget)
        _check_evaluation_budget(budget)
        return data

    def replay_root_certificate(self, data, *, budget=None):
        """Recheck portable root-proof bytes against this program's frozen source.

        The independent verifier checks the original residuals and the whole
        encoded box; compiled evaluators and stored acceptance flags have no
        proof authority. Source order, typed identities, context, canonical
        encoding and captured assumptions must match. Work is cumulative in
        one EvaluationBudget. Invalid input, cancellation or exhaustion returns
        no RootBoxReceipt and leaves this immutable program available.

        Use ``receipt.to_bytes()`` on a result of ``solve_certified`` or
        ``certify_root_box`` to obtain an artifact. The native proof format is
        bounded to 1 MiB and uses the default empty ambient context.
        Historical Abs-to-abs source tags undergo independent old-source and
        canonical-source replay; returned receipts re-export canonical Abs.
        """
        from ._root_certificate import replay_program
        return replay_program(self, data, budget=budget)

    def refine_root_certificate(self, proof, *, max_width, max_steps=16, budget=None):
        """Refine one certified root until every coordinate enclosure fits max_width.

        Supply a RootBoxReceipt or its portable bytes and a positive exact int,
        Rational or Fraction for the absolute width. The initial proof is
        independently replayed against this program's captured sources, symbols
        and assumptions, even when its enclosure already meets the target.
        The returned RootBoxReceipt proves the same root inside the original
        domain and can be exported and replayed on its own.

        Up to 0..32 nested exact-box proposals (default 16) share one work
        budget with replay. Precision increases up to 128 digits when progress
        stalls. An unmet width raises RootSearchError with stage "refinement".
        Cancellation and resource errors propagate. Zero steps only tests the
        width of the replayed certificate.
        """
        from ._root_refinement import refine_root_certificate
        return refine_root_certificate(self, proof, max_width, max_steps, budget)

    def _check_dense_output(self):
        if (self.native_system.residual_count * self.native_system.variable_count
                > _MAX_DENSE_JACOBIAN_VALUES):
            raise ValueError("dense Jacobian output exceeds the 65536-value limit")

    def evaluate(self, *values, budget=None):
        """Return residuals and at most 65536 dense Jacobian values.

        Oversized dense output refuses before converting inputs or consuming
        an evaluation budget. Sparse evaluation and products remain available.
        """
        self._check_dense_output()
        _check_evaluation_budget(budget)
        return self.native_system.evaluate(
            _call_arguments(self._layout, values, native=True), budget=budget,
        )

    def residuals(self, *values, budget=None):
        _check_evaluation_budget(budget)
        return self.native_system.residuals(
            _call_arguments(self._layout, values, native=True), budget=budget,
        )

    def jacobian(self, *values, budget=None):
        self._check_dense_output()
        _check_evaluation_budget(budget)
        return self.native_system.jacobian(
            _call_arguments(self._layout, values, native=True), budget=budget,
        )

    def evaluate_sparse(self, *values, budget=None):
        """Return (residual values, sparse Jacobian values), all approximate.

        Derivative values follow ``jacobian_pattern`` without allocating dense
        rows. Every original residual and stored derivative is evaluated before
        publication, preserving their domains even when an entry is zero.
        A supplied ``EvaluationBudget`` covers native input snapshots, both
        evaluation stages and output storage cumulatively. Consumed work is
        retained on failure or cancellation. Python objects remain outside
        that ledger. Compilation can use the same ledger through
        ``compile_residual_system(..., budget=...)``.
        """
        _check_evaluation_budget(budget)
        inputs = _call_arguments(self._layout, values, native=True)
        return self.native_system.evaluate_sparse(inputs, budget=budget)

    def evaluate_compressed(self, *values, budget=None):
        """Return residuals and approximate Jacobian rows grouped by column color.

        For each (r, c) in jacobian_pattern, the derivative is stored at
        rows[r][jacobian_column_colors[c]]. Columns sharing a color have no
        structural nonzeros in common rows. Empty color slots contain zero.
        Unlisted (r, c) entries are structurally zero, even if another column
        occupies their color slot in that row.

        Every original residual and stored derivative must pass its domain
        checks. The 65536-value limit applies to rows times colors. A caller's
        EvaluationBudget covers native inputs, evaluation and row assembly.
        """
        if self.native_system.residual_count * self.jacobian_color_count > _MAX_DENSE_JACOBIAN_VALUES:
            raise ValueError("compressed Jacobian output exceeds the 65536-value limit")
        _check_evaluation_budget(budget)
        inputs = _call_arguments(self._layout, values, native=True)
        return self.native_system.evaluate_compressed(inputs, budget=budget)

    def jacobian_vector_product(self, direction, *values, budget=None):
        """Return J(x) times a flat direction without forming dense Jacobian rows.

        ``direction`` is an exact list/tuple with one finite real entry per
        variable in ``variables`` order, including for nested arguments.
        The result has one value per residual. Original residuals and all
        stored derivatives are checked even for an all-zero direction.
        Native snapshots, evaluation and multiplication share one supplied
        budget. Invalid inputs, nonfinite arithmetic and domain failures
        raise without publishing partial values. Results remain approximate.
        """
        _check_evaluation_budget(budget)
        size = self.native_system.variable_count
        if type(direction) not in (list, tuple) or len(direction) != size:
            raise TypeError("Jacobian direction must be a list/tuple with one entry per variable")
        vector = _call_arguments((None,) * size, direction, native=True)
        inputs = _call_arguments(self._layout, values, native=True)
        return self.native_system.jacobian_vector_product(inputs, vector, budget=budget)

    def jacobian_transpose_vector_product(self, weights, *values, budget=None):
        """Return J(x) transposed times flat residual weights without dense rows.

        ``weights`` is an exact list/tuple with one finite real entry per
        residual in the captured source order. The result follows ``variables``
        order. Every residual and stored derivative is checked, including
        when all weights are zero. Native work and storage share one supplied
        budget, failures publish no partial values, and outputs are approximate.
        """
        _check_evaluation_budget(budget)
        size = self.native_system.residual_count
        if type(weights) not in (list, tuple) or len(weights) != size:
            raise TypeError("Jacobian weights must be a list/tuple with one entry per residual")
        vector = _call_arguments((None,) * size, weights, native=True)
        inputs = _call_arguments(self._layout, values, native=True)
        return self.native_system.jacobian_transpose_vector_product(inputs, vector, budget=budget)

    def evaluate_batch(self, rows, *, budget=None):
        """Return complete residual/Jacobian pairs for a bounded batch atomically.

        Each row is a list/tuple of positional arguments with the declared
        nesting. A supplied budget is cumulative across every row and both
        derivative stages; a later failure publishes no earlier row.
        Each Jacobian has at most 65536 values, and the batch retains its
        separate 262144 total input/output value limit. Both shape limits
        refuse before input conversion or native buffer allocation.
        """
        self._check_dense_output()
        _check_evaluation_budget(budget)
        size = self.native_system.variable_count
        outputs = self.native_system.residual_count * (size + 1)
        inputs = _batch_arguments(self._layout, rows, size, outputs)
        return self.native_system.evaluate_batch(inputs, budget=budget)

    def solve_candidate(self, initial, *, backend="frankennumpy", tol=None,
                        maxiter=None, max_step_norm=None, budget=None):
        """Generate an approximate root with an explicitly selected numerical backend.

        Dense backends require a square system. ``initial`` is a finite
        real scalar for one variable or a flat vector in ``variables`` order,
        including programs whose ordinary evaluation arguments are nested.

        ``frankennumpy`` uses the checked symbolic Jacobian and the pinned
        dense linear solver for 1..16 variables. Its defaults are
        ``tol=1e-12``, ``maxiter=64`` and
        ``max_step_norm=1e6``; the iteration limit may be 0..1024. A zero limit
        only checks the initial point. ``frankenscipy`` runs the pinned fsolve
        with its finite-difference Jacobian, at most 200 iterations and a
        residual tolerance of 1e-10. ``frankenscipy_analytic`` uses the pinned
        nonlinear driver with the independently checked sparse Jacobian and
        NumPy linear solves. Its fixed adapter controls also permit at most
        200 iterations and require a final residual norm at most 1e-10.
        Both SciPy adapters refuse explicit non-None tol, maxiter or
        max_step_norm overrides. The analytic route checks derivative domains
        during initialization and accepted updates. Its Armijo merit requires
        a finite sum of squared residuals; each admitted linear solve is dense
        with at most 16 variables. It does not substitute finite differences
        when a derivative or linear solve refuses.

        ``sparse`` admits 1..256 variables and 1..4096 residual rows, including
        underdetermined systems. It uses checked sparse Jacobian values with
        damped LSQR directions. It shares the FrankenNumPy route's
        controls and defaults, while retaining sparse storage throughout the
        iteration. ``max_step_norm`` clips each proposed direction's infinity
        norm before backtracking. At most six damping strengths, 512 LSQR
        iterations per direction and 32 line-search trials per direction are
        attempted.
        Existing source, differentiation-work and stored-operation caps remain.
        A freshly evaluated original residual infinity norm must be <= tol;
        least-squares stationarity, a tiny step or a singular Jacobian cannot
        by themselves authorize a returned root candidate. Rank-deficient
        systems can succeed when the original residual criterion is met.
        Underdetermined results are single approximate points, without
        uniqueness, minimum-norm or complete-family claims. Coordinates
        absent from every residual retain their initial values.
        Initial and final source/derivative failures are terminal; mathematical
        trial-domain failures may backtrack within the same cumulative budget.
        No backend silently falls back to another algorithm.

        The immutable ``NumericRootCandidate`` remains approximate. Use
        ``solve_certified`` for an independently checked local-root claim on
        its separately bounded 1..16-variable domain.
        One supplied EvaluationBudget spans native input buffers, all source
        evaluations and conservative donor work allowances. Cancellation is
        cooperative between synchronous donor kernels, without a wall-time
        promise. Python containers remain outside that ledger; compilation
        accepts the same explicit budget through ``compile_residual_system``.
        """
        from ..solvers.numerical import _candidate_initial, _candidate_options, _candidate_shape

        if type(backend) is not str or backend != "sparse":
            _check_evaluation_budget(budget)
        tol, maxiter, max_step_norm = _candidate_options(
            backend, tol, maxiter, max_step_norm, allow_python=False,
        )
        _candidate_shape(self, backend)
        if backend == "sparse":
            _check_evaluation_budget(budget)
        values = _candidate_initial(self, initial, backend=backend)
        root, norm, iterations = self.native_system.solve_candidate(
            values, backend=backend, tol=tol, maxiter=maxiter,
            max_step_norm=max_step_norm, budget=budget,
        )
        result = NumericRootCandidate(root, self.variables, norm, iterations, backend)
        _check_evaluation_budget(budget)
        return result

    def solve_parametric_candidate(self, initial, parameters, *, backend="dense",
                                   tol=None, maxiter=None, max_step_norm=None, budget=None):
        """Solve unknown coordinates while keeping the declared parameters fixed.

        The default backend="dense" keeps one unknown per residual: the first
        m compiled variables are unknowns and the remaining variables are
        parameters, matching certify_parametric_root_box. Both groups must be
        nonempty, with at most 16 total variables.

        backend="sparse" determines the unknown prefix length from initial,
        independently of the residual count. It supports 1..4096 rows and up
        to 256 combined unknown and parameter coordinates, including under-
        and overdetermined systems. Both groups remain nonempty. initial and
        parameters are flat built-in lists/tuples in their respective order;
        a one-coordinate group also accepts a scalar.

        The frozen full-source program is reused across parameter values.
        Every iteration evaluates the original residuals and all checked
        derivative domains at the combined point. Only unknown Jacobian columns
        drive the selected solver; parameters never become optimization
        variables. No source substitution or recompilation occurs.

        Controls match solve_candidate's FrankenNumPy route: tol=1e-12,
        maxiter=64 (0..1024) and max_step_norm=1e6. A zero iteration limit only
        checks the initial point. The dense route refuses oversized steps or
        singular nonconverged Jacobians. The sparse route uses damped LSQR,
        clips steps and backtracks on mathematical trial-domain refusals, just
        as solve_candidate(backend="sparse"). A nonzero stationary residual
        never authorizes a root, and unused unknowns retain their initial values.
        Operational errors remain terminal; no alternative backend or finite
        differences are selected.

        NumericParametricRootCandidate retains the immutable source owner,
        original typed coordinate objects and actual binary64 parameter values.
        A fresh residual infinity norm at most tol permits only an approximate
        proposal, including at a singular root. Use certify_parametric_root_box
        with explicit exact boxes for an independent local or uniform claim.
        One supplied EvaluationBudget spans input snapshots, all iterations,
        source evaluations, donor work and final publication; failures retain
        consumed work and cancellation is cooperative around native kernels.
        """
        from ..solvers.numerical import _candidate_options

        _check_evaluation_budget(budget)
        if type(backend) is not str:
            raise TypeError("parametric root backend must be an exact built-in string")
        if backend not in ("dense", "sparse"):
            raise ValueError("parametric root backend must be dense or sparse")
        if type(tol) is bool or type(max_step_norm) is bool:
            raise TypeError("parametric root numeric controls cannot be Boolean")
        initial = initial if type(initial) in (list, tuple) else (initial,)
        total = self.native_system.variable_count
        unknowns = len(initial) if backend == "sparse" else self.native_system.residual_count
        maximum = _MAX_VARIABLES if backend == "sparse" else 16
        if not 1 <= unknowns < total <= maximum:
            raise ValueError(
                "sparse parametric roots require nonempty unknown and parameter groups "
                "and at most 256 total variables" if backend == "sparse" else
                "parametric root proposals require one unknown per residual, at least one "
                "parameter, and at most 16 total variables"
            )
        tol, maxiter, max_step_norm = _candidate_options(
            "frankennumpy", tol, maxiter, max_step_norm, allow_python=False,
        )
        parameters = parameters if type(parameters) in (list, tuple) else (parameters,)
        initial = _call_arguments((None,) * unknowns, initial, native=True)
        parameters = _call_arguments((None,) * (total - unknowns), parameters, native=True)
        _check_evaluation_budget(budget)
        proposal = self.native_system.solve_parametric_candidate(
            initial, parameters, backend=backend, tol=tol, maxiter=maxiter,
            max_step_norm=max_step_norm, budget=budget,
        )
        result = NumericParametricRootCandidate(proposal, self.native_system, self.variables)
        _check_evaluation_budget(budget)
        return result

    def solve_parametric_least_squares(
            self, initial, parameters, *, backend="sparse", gtol=None,
            maxiter=None, max_step_norm=None, budget=None):
        """Fit an unknown prefix while holding the remaining coordinates fixed.

        The unknown count is the length of initial, independently of the row
        count. Both groups must be nonempty, with at most 256 combined declared
        coordinates and 4096 residual rows. Scalar inputs are accepted for
        one-coordinate groups. backend="sparse" is the supported route, using
        the same damped LSQR and Armijo controls as solve_least_squares.

        The original frozen residual and every derivative domain are evaluated
        at the combined point before retaining unknown Jacobian columns. Fixed
        parameters are never optimized, substituted into source or recompiled.
        Every original row contributes its full unit-weight squared residual.
        Rank-deficient and underdetermined systems are permitted; unused
        unknowns keep their initial values.

        Only a fresh unknown-gradient infinity norm at most gtol authorizes an
        approximate stationary candidate. Its immutable native source owner,
        typed variable groups, parameter values, full residuals and cost remain
        available. A nonzero residual is permitted, and a stationary point may
        be a saddle or maximum. No root or minimum certificate is granted.

        Defaults are gtol=1e-10, maxiter=64 (0..1024), max_step_norm=1e6. The
        step limit clips directions before bounded backtracking. Initial/final
        source failures and all operational errors remain terminal. One supplied
        EvaluationBudget covers native input snapshots, projection, every source
        evaluation/LSQR/trial and publication without resetting consumed work.
        """
        from ..solvers.numerical import _candidate_options

        _check_evaluation_budget(budget)
        if type(backend) is not str:
            raise TypeError("parametric least-squares backend must be an exact built-in string")
        if backend != "sparse":
            raise ValueError("parametric least-squares backend must be sparse")
        if type(gtol) is bool or type(max_step_norm) is bool:
            raise TypeError("parametric least-squares numeric controls cannot be Boolean")
        initial = initial if type(initial) in (list, tuple) else (initial,)
        total = self.native_system.variable_count
        unknowns = len(initial)
        if not 1 <= unknowns < total <= _MAX_VARIABLES:
            raise ValueError(
                "sparse parametric least squares requires nonempty unknown and parameter "
                "groups and at most 256 total variables"
            )
        gtol, maxiter, max_step_norm = _candidate_options(
            "frankennumpy", 1e-10 if gtol is None else gtol, maxiter,
            max_step_norm, allow_python=False,
        )
        parameters = parameters if type(parameters) in (list, tuple) else (parameters,)
        initial = _call_arguments((None,) * unknowns, initial, native=True)
        parameters = _call_arguments((None,) * (total - unknowns), parameters, native=True)
        _check_evaluation_budget(budget)
        proposal = self.native_system.solve_parametric_least_squares(
            initial, parameters, backend=backend, gtol=gtol, maxiter=maxiter,
            max_step_norm=max_step_norm, budget=budget,
        )
        result = NumericParametricLeastSquaresCandidate(proposal, self.native_system, self.variables)
        _check_evaluation_budget(budget)
        return result

    def solve_parametric_certified(
            self, initial, parameter_box, *, unknown_radii, tol=None, maxiter=None,
            max_step_norm=None, precision=32, budget=None):
        """Solve at the parameter midpoint and certify the entire exact family.

        The first m variables for m residuals are unknowns; the remaining
        variables are parameters, with 1 <= m < total variables <= 16.
        parameter_box is a flat list/tuple of exact rational bound pairs in
        parameter order. Point intervals are allowed and retained exactly.
        unknown_radii supplies one positive exact rational radius per unknown
        as a flat list/tuple. Neither box is silently widened or retried.

        The pinned FrankenNumPy solver proposes an unknown point at the
        binary64 approximation of the exact parameter midpoint. Its controls
        and initial argument follow solve_parametric_candidate. Each proposed
        unknown is converted exactly from binary64, and the caller's radii
        form one closed box around that center. The original-source verifier
        checks this entire unknown box against the unchanged exact parameter
        box, using an independently proposed exact inverse preconditioner.
        Captured typed assumptions must hold throughout the final boxes;
        they are not imposed on the initial numerical guess.

        Only an accepted ParametricRootBoxReceipt is returned. It certifies
        one unique nonsingular unknown root for every parameter value in the
        declared box and can independently enclose parameter sensitivities.
        It gives no exact symbolic solution function or requested coordinate
        accuracy guarantee. RootSearchError distinguishes numerical proposal
        failure from rejection of the single certificate; neither returns a
        floating candidate. Cancellation, allocation and resource exceptions
        keep their operational types.

        One supplied EvaluationBudget, or one bounded private ledger when
        omitted, covers exact input preparation, midpoint conversion, numeric
        solving, independent full-family verification and final publication.
        Floating source literals, unsupported captured assumptions, malformed
        exact boxes and invalid radii refuse before numerical iteration.
        """
        from ._parametric_root import solve_parametric_certified
        return solve_parametric_certified(
            self, initial, parameter_box, unknown_radii, tol, maxiter,
            max_step_norm, precision, budget=budget,
        )

    def least_squares_objective(self, *, weights=None, budget=None):
        """Compile ``1/2 * sum(weight * original_residual**2)``.

        Weights default to one per row. Pass an exact list or tuple of
        nonnegative integers, rationals or fractions.Fraction in residual
        order. A zero-weight observation keeps its original domain checks.

        Native composition retains every original row, including held domain
        obligations, and independently checks the objective's gradient and
        complete Hessian. The Hessian includes residual-curvature terms;
        it is not restricted to the Gauss-Newton approximation ``J.T * J``.

        The resulting objective supports the existing value, gradient and
        Hessian products, minimization candidates, ``minimize_certified``
        and exact box checks. Certification may establish a local minimum of
        a nonzero-residual fit when its separate original-source obligations
        succeed. Composition alone does not certify a minimizer or a root.

        Ordered typed coordinates, argument nesting, frozen residual source,
        captured assumptions and the approximate-source marker are reused
        without reading mutable caller objects again. The complete composed
        objective is bounded to 256 source nodes and depth 16, and retains the
        objective compiler's other limits. One supplied EvaluationBudget or
        one private bounded ledger funds composition, proof checking and final
        publication. No numerical approximation or backend fallback is used.
        """
        from ._least_squares_objective import least_squares_objective
        return least_squares_objective(self, weights=weights, budget=budget)

    def solve_bounded_least_squares(self, initial, bounds, *, gtol=None, maxiter=None,
                                   max_step_norm=None, budget=None):
        """Fit the original residuals inside explicit coordinate bounds.

        ``bounds`` is a flat list/tuple of (lower, upper) pairs in variables
        order. None denotes an unbounded endpoint; -oo/+oo and correctly
        signed floating infinities are also admitted. Equal finite endpoints
        fix a coordinate. The initial point must already lie in the box.
        Endpoint values are converted to binary64 and the returned candidate
        retains those actual values and the immutable original program.

        This explicit sparse route admits 1..256 variables and 1..4096 rows,
        including rectangular/rank-deficient systems. Masked LSQR directions,
        projected Armijo trials and a projected-gradient direction keep every
        evaluated point feasible. There is no dense Jacobian or normal matrix.
        Controls default to gtol=1e-10, maxiter=64 and max_step_norm=1e6;
        maxiter is 0..1024. Each iteration tries up to six LSQR directions
        (up to 512 inner steps each) and one projected-gradient direction,
        with up to 32 trial evaluations per direction.

        Success requires a fresh projected-gradient infinity norm <= gtol.
        Fixed coordinates and outward gradients at exact active bounds are
        suppressed; interior coordinates retain their full gradient. The
        immutable NumericBoundedLeastSquaresCandidate reports both this norm
        and the original full gradient norm, every residual, cost and work
        counts. It is approximate constrained stationarity, with no root or
        minimum certificate; stationary maxima and saddles can also qualify.

        All original residual and derivative domains are checked even for
        fixed/active coordinates. Operational errors are terminal. One supplied
        EvaluationBudget, or one private bounded ledger, spans native input
        preparation, all rejected trials, linear work and final publication.
        Python object allocation is outside that ledger.
        """
        from ._bounded_least_squares import solve_bounded_least_squares

        return solve_bounded_least_squares(
            self, initial, bounds, gtol, maxiter, max_step_norm, budget,
        )

    def solve_least_squares(self, initial, *, backend="dense", gtol=None, maxiter=None,
                           max_step_norm=None, budget=None):
        """Find an approximate stationary point of the full least-squares cost.

        ``backend="dense"`` retains the checked symbolic Jacobian and pinned
        FrankenNumPy Householder QR, with 1..16 variables and between
        variable_count and 64 residuals. A numerically rank-deficient Jacobian
        refuses unless the point already meets the stationarity criterion.

        ``backend="sparse"`` uses native damped LSQR directions from stored
        Jacobian values, without constructing a dense Jacobian or normal
        matrix. It admits 1..256 variables and 1..4096 residuals, including
        underdetermined and rank-deficient systems. Existing compilation and
        source bounds still apply: at most 65536 source nodes, stored residual
        and structural-derivative operations, and differentiation-work units.
        Work is bounded using each row's source nodes and declared dependencies,
        so unused coordinates do not introduce dense compilation work.
        A permitted shape can still exceed these source limits.
        There is no claim of a unique or minimum-norm solution.

        initial is a scalar for one variable or a flat built-in list/tuple
        in variables order, independently of the evaluation argument layout.
        Every residual has unit weight; no row rescaling changes the objective.

        Both routes use column equilibration and bounded Armijo backtracking.
        Controls default to gtol=1e-10, maxiter=64 and max_step_norm=1e6.
        The iteration limit is 0..1024; the step limit clips the infinity norm
        before at most 32 line-search trials per direction. The sparse route
        tries at most six damping strengths per nonlinear iteration, with up
        to 512 LSQR steps for each. At the objective's rounding scale, a slight
        cost increase is allowed only while the fresh gradient strictly improves.

        Success requires a freshly evaluated infinity norm of J-transpose-r
        at most gtol. A small step or unchanged cost alone cannot succeed.
        The immutable NumericLeastSquaresCandidate reports all residuals,
        half their squared norm, gradient norm and evaluation counts. It can
        represent a nonzero-residual stationary point, including a saddle or
        maximum; it carries no root or minimum certificate. Its backend is
        "frankennumpy_qr" for the dense route or "sparse_lsqr" for the sparse route.

        Initial, trial and final evaluations retain every original source
        and derivative domain. A domain-invalid or overflowing trial backtracks;
        invalid initial/final values, malformed artifacts, allocation failures
        and operational errors remain terminal. Native buffers, rejected trials,
        solver work and publication share one supplied EvaluationBudget.
        Cancellation is cooperative around synchronous solver work. Python
        objects and compilation are outside that ledger, and no fallback resets
        consumed work.
        """
        from ..solvers.numerical import _candidate_options

        _check_evaluation_budget(budget)
        if type(backend) is not str:
            raise TypeError("least-squares backend must be an exact built-in string")
        if backend not in ("dense", "sparse"):
            raise ValueError("least-squares backend must be dense or sparse")
        columns = self.native_system.variable_count
        rows = self.native_system.residual_count
        if backend == "sparse":
            if not 1 <= columns <= _MAX_VARIABLES or not 1 <= rows <= _MAX_OUTPUTS:
                raise ValueError(
                    "sparse least squares requires 1..256 variables and 1..4096 residuals"
                )
        elif not 1 <= columns <= 16 or not columns <= rows <= 64:
            raise ValueError(
                "least squares requires 1..16 variables and variable_count..64 residuals"
            )
        gtol, maxiter, max_step_norm = _candidate_options(
            "frankennumpy", 1e-10 if gtol is None else gtol, maxiter,
            max_step_norm, allow_python=False,
        )
        values = initial if type(initial) in (list, tuple) else (initial,)
        inputs = _call_arguments((None,) * columns, values, native=True)
        point, residuals, cost, gradient, iterations, evaluations, termination = (
            self.native_system.solve_least_squares(
                inputs, backend=backend, gtol=gtol, maxiter=maxiter,
                max_step_norm=max_step_norm, budget=budget,
            )
        )
        result = NumericLeastSquaresCandidate(
            point, self.variables, residuals, cost, gradient,
            iterations, evaluations, termination,
            "sparse_lsqr" if backend == "sparse" else "frankennumpy_qr",
        )
        _check_evaluation_budget(budget)
        return result

    def enclose(self, box, *, precision=32, budget=None):
        """Independently enclose residuals and their Jacobian on a closed real box.

        Bounds are exact int, Rational or fractions.Fraction values; float
        bounds and floating source literals refuse. ``box`` lists lower/upper
        pairs in flat variable order, even for nested ordinary arguments.
        Supported declared assumptions must hold throughout the box. The core
        checks the original source's C1 domain independently of compiled and
        symbolic derivative instructions. Up to 16 variables, 64 residuals and
        precision 8..128 digits are supported. No root claim is made.
        A supplied ``EvaluationBudget`` counts native interval work and exact
        input preparation cumulatively and permits cooperative cancellation.
        """
        from ._certified_numeric import enclose
        return enclose(self, box, precision, budget=budget)

    def certify_root_box(self, box, *, center=None, preconditioner=None, precision=32, budget=None):
        """Prove one unique nonsingular real root in this closed coordinate box.

        Exact input rules match ``enclose``. The system must be square with
        1..16 variables and every coordinate must have positive width. Center
        defaults to the exact midpoint. A manual exact preconditioner is an
        untrusted proposal; otherwise bounded rational elimination proposes an
        inverse of a midpoint Jacobian enclosure. Acceptance depends only on
        independent whole-box C1 checks, strict Krawczyk inclusion and an exact
        contraction bound below one. This makes no claim about other boxes.
        ``budget`` is shared by preconditioner preparation and independent
        interval verification; a rejected witness does not refund work.
        """
        from ._certified_numeric import certify_root_box
        return certify_root_box(self, box, center, preconditioner, precision, budget=budget)

    def certify_parametric_root_box(
            self, unknown_box, parameter_box, *, center=None, preconditioner=None,
            precision=32, budget=None):
        """Certify a unique root for every value in an exact parameter box.

        For m residuals, the first m compiled variables are the unknowns;
        all remaining variables are parameters. At least one of each and at
        most 16 total variables are required. Unknown coordinates have
        positive width; parameter coordinates may be fixed point intervals.
        Both boxes use exact rational bounds and captured typed assumptions.

        An omitted center uses the unknown-box midpoint. An omitted inverse
        preconditioner is proposed by exact rational elimination of the
        unknown Jacobian at that center and the parameter midpoint. The
        independent original-source verifier retains the full parameter box
        in its residuals and derivatives and requires uniform strict
        Krawczyk inclusion and contraction. The returned immutable receipt
        encloses every parameter-dependent root inside unknown_box; it makes
        no claim outside that box or of an exact symbolic solution function.

        One supplied EvaluationBudget, or one bounded private ledger when
        omitted, covers preparation, the inverse proposal, full-family
        verification and final cancellation. Inconclusive verification,
        unsupported domains and operational failures return no receipt.
        """
        from ._parametric_root import certify_parametric_root_box
        return certify_parametric_root_box(
            self, unknown_box, parameter_box, center, preconditioner, precision, budget=budget,
        )

    def cover_parametric_roots_certified(
            self, unknown_box, parameter_box, *, precision=32, max_leaves=512, budget=None):
        """Certify a unique root throughout a complete parameter box.

        For m residuals, the first m compiled variables are unknowns and the
        remaining variables are parameters. Exact bounds, positive-width
        unknown coordinates, fixed parameter coordinates and captured typed
        assumptions follow certify_parametric_root_box.

        Automatic native search subdivides only the parameter box, proposing
        exact midpoint preconditioners for each sub-box. Independent replay
        checks the complete closed dyadic partition and every original-source
        uniform root proof. Every leaf uses the same original unknown box;
        uniqueness therefore agrees on shared parameter faces. No parameter
        region may be omitted or returned as an accepted partial cover.

        The immutable result contains accepted leaf receipts and a root hull
        for the entire family. It makes no claim outside the unknown box,
        of an exact solution formula, or of a requested coordinate accuracy.
        Precision is 8..128 digits and max_leaves is 1..1024. One supplied
        EvaluationBudget, or one bounded private ledger, covers preparation,
        all search attempts, independent replay and final cancellation.
        """
        from ._parametric_cover import cover_parametric_roots_certified
        return cover_parametric_roots_certified(
            self, unknown_box, parameter_box, precision, max_leaves, budget=budget,
        )

    def begin_root_isolation(self, box, *, precision=32, max_leaves=512, budget=None):
        """Start a resumable complete-root search on an exact finite box.

        The immutable source, ordered typed coordinates and captured symbol
        assumptions remain fixed. Exact bounds follow ``enclose``; the system
        must be square with 1..16 variables and positive-width coordinates.
        Precision is 8..128 digits and max_leaves is 1..1024.

        ``RootIsolationSearch.advance(max_cells)`` attempts a bounded number
        of cell transitions. Its progress describes candidate work only.
        Once ready, ``finish()`` independently checks the complete cover and
        alone returns a ``RootIsolationReceipt``. Singular or boundary roots,
        unresolved cells and resource exhaustion never grant completeness.

        One supplied EvaluationBudget, or one private bounded ledger, covers
        exact-input preparation, every advance, checkpoint and final replay.
        It cannot be replaced between steps. ``checkpoint()`` returns native
        Session-compatible candidate bytes for ``restore_root_isolation``.
        Save before exhausting or cancelling the ledger; export is metered.
        """
        from ._root_isolation_search import begin_root_isolation
        return begin_root_isolation(self, box, precision, max_leaves, budget=budget)

    def restore_root_isolation(self, data, box, *, precision=32, max_leaves=512, budget=None):
        """Restore an untrusted checkpoint against this system and exact box.

        ``data`` must be exact built-in bytes, at most 1 MiB, from the native
        root-isolation checkpoint format. The receiver supplies the expected
        original residuals through this compiled system, the ordered typed
        coordinates, exact domain, precision and max_leaves. Every binding
        must match; held source operations and symbol assumptions are retained.
        Python argument nesting is not part of the mathematical coordinates.

        Native replay reconstructs pending cells and independently checks the
        prefix before returning candidate progress. It restores consumed
        intrinsic search counters; it does not authenticate remote budget
        history or restore Python state. Replay and all future operations use
        one supplied EvaluationBudget or one private bounded ledger. Reusing
        a live ledger preserves its spend; an exhausted ledger is not reset.
        No serialized flag can grant a receipt: ``finish()`` must still pass
        the independent complete-cover verifier with the receiving budget.
        """
        from ._root_isolation_search import restore_root_isolation
        return restore_root_isolation(self, data, box, precision, max_leaves, budget=budget)

    def isolate_roots_certified(self, box, *, precision=32, max_leaves=512, budget=None):
        """Discover and certify every nonsingular real root in a finite box.

        No initial guess is required. Exact bounds and captured assumptions
        follow enclose; the system must be square with 1..16 variables and
        every coordinate must have positive width. The immutable result
        contains a tuple of RootBoxReceipt objects and an exact root_count.
        Zero roots proves the entire declared domain is root-free.

        Native search proposes rational root boxes and a complete partition.
        The independent verifier checks every root against the original
        source, proves the root boxes distinct, and checks every partition
        leaf is either root-free or contained in an accepted root box.
        Root boxes can cross internal subdivision faces. Singular roots,
        roots on the outer boundary, or unresolved regions prevent a complete
        receipt; a partial collection is never returned as complete.

        Precision is fixed at 8..128 digits and max_leaves is 1..1024. Search
        and independent verification share one supplied EvaluationBudget,
        including failed cells and final cancellation checks. The returned
        root enclosures carry no requested coordinate tolerance, exact
        symbolic-coordinate claim, or assertion outside the declared box.
        """
        from ._root_isolation import isolate_roots_certified
        return isolate_roots_certified(self, box, precision, max_leaves, budget=budget)

    def solve_certified(self, initial, *, tol=None, maxiter=None,
                        backend="python", max_step_norm=None,
                        precision=32, max_attempts=12, max_width=None, budget=None):
        """Search for and independently certify one nonsingular real root.

        ``initial`` is a finite-real scalar for one variable or a flat vector
        in ``variables`` order, even when ordinary arguments are nested. The
        captured exact source, typed symbols and assumptions stay fixed across
        candidate generation and certification. The system must be square
        with 1..16 variables. A bounded numerical candidate only proposes exact
        rational boxes; native domain, inclusion and contraction checks alone
        authorize the returned ``RootBoxReceipt``. Failed searches raise
        ``RootSearchError`` and never return an uncertified candidate.

        ``backend="python"`` preserves the scaled QR/Newton search with
        default ``tol=1e-12`` and ``maxiter=200``. ``frankennumpy``,
        ``frankenscipy`` and ``frankenscipy_analytic`` select the real pinned
        consumers; ``sparse`` uses native damped LSQR. Their controls are
        documented by ``solve_candidate``. The certification bound remains
        16 variables for every backend. None selects each backend's
        defaults; the Python backend rejects ``max_step_norm`` and SciPy
        rejects all non-None solver-control overrides. No backend fallback
        occurs. Source eligibility and captured assumptions are checked before
        candidate work, and every backend uses the same root-box verifier.

        Certification tries at most 1..24 boxes (default 12), increasing
        precision from the requested 8..128 digits up to 128. This is a local
        root claim, without global completeness. See ``nsolve_certified`` for
        the search contract. A supplied ``EvaluationBudget`` spans candidate
        iterations, rejected boxes and precision escalation without resetting
        its counters. Donor cancellation remains cooperative between kernels.

        An optional positive exact ``max_width`` requires a proven absolute
        width for each root coordinate. Up to 16 subsequent refinement
        trials share the candidate and verification budget.
        """
        from ..solvers.numerical import _solve_compiled_certified
        return _solve_compiled_certified(
            self, initial, tol=tol, maxiter=maxiter, precision=precision,
            max_attempts=max_attempts, backend=backend,
            max_step_norm=max_step_norm, max_width=max_width, budget=budget,
        )


def compile_residual_system(residuals, args, *, budget=None):
    """Compile a residual system with independently checked symbolic derivatives.

    Residual containers flatten in row-major order. Derivative proofs and
    bytecode provenance are checked once; numerical values remain binary64
    approximations. Unsupported derivatives and functions refuse at compile time.
    Separate ``enclose`` and ``certify_root_box`` methods use the original exact
    source and independent interval arithmetic. Floating source literals remain
    usable for approximate evaluation but cannot enter those certified methods.
    ``evaluate_sparse`` returns residuals and structural derivative values in
    ``jacobian_pattern`` order. ``jacobian_vector_product`` and
    ``jacobian_transpose_vector_product`` apply the checked Jacobian without
    dense output. These paths retain every original-source and stored-derivative
    domain check, including for zero directions or weights. Compilation stores
    residual programs and structural derivatives without a dense Jacobian
    mirror. Its public limits are 256 variables, 4096 residuals, 65536 source
    nodes, 65536 stored operations and 65536 differentiation-work units.
    A row contributes its source-node count times its number of distinct
    declared dependencies, or once its node count when no variable occurs.
    Dense ``evaluate``, ``jacobian`` and ``evaluate_batch`` separately refuse
    Jacobians with more than 65536 values before converting numeric inputs.
    The optional ``EvaluationBudget`` covers native source snapshots, sparse
    dependency planning, symbolic differentiation, independent derivative proof
    and bytecode admission, and executable-plan construction cumulatively.
    Reuse it for evaluation, products, certified enclosure and root-box methods.
    Cancellation and resource failures publish no partial program, retaining
    consumed work. The native compiler releases the interpreter and checks
    cancellation at cooperative safe points. Python source capture, bounded
    bridge structural preflight and Python object/result-container allocation
    remain outside native accounting. Omission uses one bounded private
    compilation ledger; later calls do not inherit it. This shared ledger does
    not provide a separate protected verifier allowance.
    """
    from .source_certification import _source_budget

    budget = _source_budget(budget)
    prepared = _residual_source(residuals, args)
    layout, variables, bindings, assumptions, sources, inexact = prepared
    native = _native.VerifiedResidualSystem(sources, bindings, budget=budget)
    result = _ResidualCallable(layout, native, variables, inexact, assumptions, sources)
    _check_evaluation_budget(budget)
    return result


def _residual_source(residuals, args):
    """Capture caller-owned layout, typed declarations and exact source once."""
    layout, variables = _argument_layout(args)
    from ._certified_numeric import bound_assumptions
    bindings = [_symbol_binding(v) for v in variables]
    assumptions = bound_assumptions(variables, bindings)
    functions, count, inexact = _functions(), [0], [False]
    _, sources = _outputs(
        residuals, lambda value: _numeric_source(value, functions, count, inexact=inexact), native=True,
    )
    return layout, variables, bindings, assumptions, sources, inexact[0]


def load_residual_system(data, *, residuals, args, budget=None):
    """Replay a saved residual program and bind it to explicitly expected source.

    ``data`` must be exact built-in ``bytes``. Historical version-one Python
    bundles retain their 16 MiB limit and exact export representation. Raw
    canonical residual candidates are also accepted up to 1 MiB; re-export
    through ``to_bytes`` uses the historical Python envelope. Context-bound
    Session artifacts use the separate ``load_portable_residual_system`` API.
    The decoder first bounds the payload and binds the expected typed source,
    then independently rechecks retained symbolic derivative proofs,
    omitted zero derivatives, sparsity and bytecode before publication.
    Corrupt data, incompatible schemas and mismatched source raise ValueError.

    Historical Python files that lowered the registered Abs class to ``abs``
    are independently admitted against that exact old lowering, then their
    retained proofs are replayed against the canonical Abs source. Re-export
    upgrades those function tags; other historical bytes keep their existing
    representation. No arbitrary function-name alias is admitted.

    The caller must supply both ``residuals`` and ``args``. Their exact
    lowered source and ordered typed symbols must match the bundle, including
    held operations and assumption identities. No Python symbols are created
    from serialized names. Recreate declared Symbols explicitly when loading in a
    fresh process; Dummy identities must already match and are never remapped.
    Argument nesting is taken from the supplied ``args``.

    Assumptions and the floating-source guard are recaptured from the caller's
    objects. Floating residual literals remain approximate-only even if their
    native rational representation matches the file. An explicitly supplied
    exact Rational source is treated as that exact source. No serialized
    boolean can grant proof acceptance or enable root certification.

    The result supports the same evaluation, batching, enclosure and certified
    root search methods as ``compile_residual_system``. Native decoding,
    source admission, proof checking and publication share one cumulative
    ``EvaluationBudget``; an omitted budget uses one private bounded ledger.
    The same ledger can fund later numerical calls. Bounded Python source
    capture and CPython overhead remain outside it. This restores a checked
    program, with no stored root receipt or running execution state.
    """
    from .source_certification import _source_budget

    budget = _source_budget(budget)
    if type(data) is not bytes:
        raise TypeError("verified program data must be exact built-in bytes")
    if len(data) > _MAX_VERIFIED_PROGRAM_BYTES:
        raise ValueError("verified program data exceeds the 16 MiB byte limit")
    prepared = _residual_source(residuals, args)
    layout, variables, bindings, assumptions, sources, inexact = prepared
    _check_evaluation_budget(budget)
    from ._legacy_absolute_transport import load_program
    native = load_program(data, sources, bindings, budget)
    result = _ResidualCallable(layout, native, variables, inexact, assumptions, sources)
    _check_evaluation_budget(budget)
    return result


_MATH_COMPARISONS = {
    "Equality": operator.eq, "Unequality": operator.ne,
    "StrictLessThan": operator.lt, "LessThan": operator.le,
    "StrictGreaterThan": operator.gt, "GreaterThan": operator.ge,
}


def _math_condition(value, positions, functions, count, program, depth):
    _charge(count, depth)
    tag, operands = _piecewise_condition(value, _MAX_NODES)
    if tag in ("True", "False"):
        program.append(("constant", tag == "True"))
    elif tag == "Not":
        _math_condition(operands[0], positions, functions, count, program, depth + 1)
        program.append(("not",))
    elif tag in ("And", "Or"):
        is_and = tag == "And"
        if not operands:
            program.append(("constant", is_and))
            return
        shortcuts = []
        for child in operands[:-1]:
            _math_condition(child, positions, functions, count, program, depth + 1)
            if not is_and:
                program.append(("not",))
            shortcuts.append(len(program))
            program.append(("jump_if_false", None))
        _math_condition(operands[-1], positions, functions, count, program, depth + 1)
        if shortcuts:
            end = len(program)
            program.append(("jump", None))
            shortcut = len(program)
            program.append(("constant", not is_and))
            for index in shortcuts:
                program[index] = ("jump_if_false", shortcut)
            program[end] = ("jump", len(program))
    else:
        for operand in operands:
            _math_program(operand, positions, functions, count, program, depth + 1)
        program.append(("function", _MATH_COMPARISONS[tag], 2))


def _math_piecewise(value, positions, functions, count, program, depth):
    ends = []
    for branch_value, condition in _piecewise_branches(value, _MAX_NODES):
        _charge(count, depth + 1)
        _math_condition(condition, positions, functions, count, program, depth + 2)
        next_branch = len(program)
        program.append(("jump_if_false", None))
        _math_program(branch_value, positions, functions, count, program, depth + 2)
        ends.append(len(program))
        program.append(("jump", None))
        program[next_branch] = ("jump_if_false", len(program))
    # SymPy 1.14.0's math printer returns None when no branch matches.
    program.append(("constant", None))
    for end in ends:
        program[end] = ("jump", len(program))


def _math_native_program(source, positions, functions, count, program, depth):
    """Interpret admitted native syntax without reconstructing Python classes.

    In particular, even a registered Function such as gamma can own a held
    Piecewise. Lifting that Function would recursively call the Piecewise and
    relational constructors before their condition capabilities were checked.
    """
    _native.CompiledFunction._validate_source(source)
    _require_closed_native_functions(source)

    def visit(node, level, *, counted=False):
        if not counted:
            _charge(count, level)
        if node.is_symbol:
            if node not in positions:
                raise ValueError("numerical expression contains an unbound typed symbol")
            program.append(("variable", positions[node]))
            return
        if node.is_integer or node.is_rational:
            numerator = node.exact_numerator()
            denominator = node.exact_denominator()
            if max(abs(numerator).bit_length(), denominator.bit_length()) > _MAX_LITERAL_BITS:
                raise ValueError("numeric literal exceeds the bit limit")
            literal = numerator if denominator == 1 else numerator / denominator
            program.append(("constant", literal))
            return
        if node.is_add:
            kind, function = "add", None
        elif node.is_mul:
            kind, function = "multiply", None
        elif node.is_pow:
            kind, function = "power", None
        else:
            tag = node.func_name
            if tag == "Piecewise":
                _math_piecewise(node, positions, functions, count, program, level)
                return
            if tag == "Constant":
                program.append(("constant", _constant(node)))
                return
            if tag == _FLOAT_INTERN:
                children = node.args
                if len(children) != 1 or not children[0].is_integer:
                    raise ValueError("malformed floating literal in numerical source")
                _charge(count, level + 1)
                bits = children[0].exact_numerator()
                if type(bits) is not int or bits < 0 or bits.bit_length() > 64:
                    raise ValueError("malformed floating literal in numerical source")
                program.append(("constant", _bits_to_float(bits)))
                return
            native_name = _CLOSED_NATIVE_FUNCTIONS.get(tag)
            if native_name is None:
                raise NotImplementedError("custom or opaque objects have no closed numerical lowering")
            _require_closed_native_function_tag(tag)
            function = next((spec[1] for _, spec in functions.items() if spec[0] == native_name), None)
            if function is None:
                raise NotImplementedError(
                    f"{native_name} requires the explicit native numerical backend"
                )
            kind = "function"
        children = node.args
        if kind == "function":
            _require_numeric_function_arity(native_name, len(children))
        for child in children:
            visit(child, level + 1)
        if kind == "function":
            program.append((kind, function, len(children)))
        else:
            program.append((kind, len(children)))

    visit(source, depth, counted=True)


def _math_program(value, positions, functions, count, program, depth=0):
    _charge(count, depth)
    cls = type(value)
    if cls is _Piecewise:
        _math_piecewise(value, positions, functions, count, program, depth)
        return
    if cls is _native.Expr:
        _math_native_program(value, positions, functions, count, program, depth)
        return
    if cls in functions:
        _require_closed_function_class(cls)
    if any(cls is builtin for builtin in _exact_surface_types()) or cls in functions:
        try:
            native = _BASIC_VALUE.__get__(value, Basic)
        except AttributeError:
            native = None
        if native is not None:
            _require_closed_native_functions(native)
            if cls is Expr:
                _math_native_program(native, positions, functions, count, program, depth)
                return
    literal = _literal(value)
    if literal is not None:
        if type(literal) is int and literal.bit_length() > _MAX_LITERAL_BITS:
            raise ValueError("numeric literal exceeds the bit limit")
        program.append(("constant", literal))
        return
    if cls not in _exact_surface_types() and cls not in functions:
        raise NotImplementedError("custom or opaque objects require an explicit numerical callback contract")
    if cls in (Symbol, Dummy):
        binding = _BASIC_VALUE.__get__(value, Basic)
        if binding not in positions:
            raise ValueError("numerical expression contains an unbound typed symbol")
        program.append(("variable", positions[binding]))
        return
    if cls not in (Add, Mul, Pow) and cls not in functions:
        raise NotImplementedError("unsupported typed expression for the math numerical backend")
    # Stored source avoids reconstructing Piecewise conditions through public
    # relational constructors when it is nested inside arithmetic or functions.
    try:
        arguments = _SURFACE_ARGS.__get__(value, Basic)
    except AttributeError:
        arguments = None
    if arguments is None:
        descriptor = _FUNCTION_ARGS if cls in functions else cls.__dict__.get("_args")
        try:
            arguments = descriptor.__get__(value, cls) if descriptor is not None else None
        except AttributeError:
            arguments = None
    if arguments is None:
        native = _BASIC_VALUE.__get__(value, Basic)
        _native.CompiledFunction._validate_source(native)
        arguments = native.args
    if type(arguments) is not tuple or len(arguments) > _MAX_NODES:
        raise ValueError("numeric source requires bounded exact stored arguments")
    if cls in functions:
        _require_numeric_function_arity(functions[cls][0], len(arguments))
    for child in arguments:
        _math_program(child, positions, functions, count, program, depth + 1)
    if cls is Add:
        program.append(("add", len(arguments)))
    elif cls is Mul:
        program.append(("multiply", len(arguments)))
    elif cls is Pow:
        program.append(("power", 2))
    else:
        program.append(("function", functions[cls][1], len(arguments)))


def _evaluate_math(program, inputs):
    stack = []
    position = 0
    while position < len(program):
        instruction = program[position]
        position += 1
        kind = instruction[0]
        if kind == "constant":
            stack.append(instruction[1])
        elif kind == "variable":
            stack.append(inputs[instruction[1]])
        elif kind == "jump":
            position = instruction[1]
        elif kind == "jump_if_false":
            if not stack.pop():
                position = instruction[1]
        elif kind == "not":
            stack.append(not stack.pop())
        else:
            arity = instruction[-1]
            values = stack[-arity:] if arity else []
            if arity:
                del stack[-arity:]
            if kind == "function":
                if instruction[1] is math.factorial and values[0] > _MAX_LITERAL_BITS:
                    raise ValueError("numeric factorial exceeds the integer work limit")
                stack.append(instruction[1](*values))
            elif kind == "power":
                base, exponent = values
                if (type(base) in (int, bool) and type(exponent) in (int, bool)
                        and exponent >= 0 and abs(base) > 1
                        and (abs(base).bit_length() - 1) * exponent > _MAX_INTEGER_RESULT_BITS):
                    raise ValueError("numeric power exceeds the integer result limit")
                stack.append(operator.pow(*values))
            else:
                result = 0 if kind == "add" else 1
                operation = operator.add if kind == "add" else operator.mul
                for value in values:
                    if (kind == "multiply" and type(result) is int and type(value) is int
                            and result and value
                            and result.bit_length() + value.bit_length() > _MAX_INTEGER_RESULT_BITS):
                        raise ValueError("numeric product exceeds the integer result limit")
                    result = operation(result, value)
                stack.append(result)
            if type(stack[-1]) is int and stack[-1].bit_length() > _MAX_INTEGER_RESULT_BITS:
                raise ValueError("numeric result exceeds the integer bit limit")
    return stack[0]


def lambdify(args, expression, modules="math"):
    """Build a typed callable for ``math`` or the explicit native preview backend.

    The math backend preserves Python scalar arithmetic, including integer
    results and the usual math exceptions. It supports scalar/list/tuple output
    and lazy Piecewise branches with comparisons and And/Or/Not conditions. A
    math Piecewise with no matching branch returns None, matching SymPy 1.14.0.
    The ``frankensympy`` backend is :func:`compile_numeric` and always uses
    finite real binary64 arithmetic. Module dictionaries, arbitrary callbacks,
    and other numerical backends require separate contracts and are refused.
    """
    if type(modules) in (list, tuple):
        if len(modules) != 1:
            raise NotImplementedError("exactly one supported numerical backend is required")
        modules = modules[0]
    if modules is math:
        modules = "math"
    if modules is None:
        modules = "math"
    if type(modules) is not str or modules not in ("math", "frankensympy"):
        raise NotImplementedError("supported numerical backends are 'math' and 'frankensympy'")
    if modules == "frankensympy":
        return compile_numeric(args, expression)
    layout, variables = _argument_layout(args)
    # Exact native symbol keys carry the complete typed identity. Raw native
    # source can then resolve declared coordinates without constructing Symbols.
    positions = {_BASIC_VALUE.__get__(symbol, Basic): index for index, symbol in enumerate(variables)}
    functions, count = _functions(), [0]

    def compile_one(value):
        program = []
        _math_program(value, positions, functions, count, program)
        return tuple(program)

    shape, programs = _outputs(expression, compile_one, native=False)

    def evaluate(*values):
        inputs = _call_arguments(layout, values, native=False)
        outputs = [_evaluate_math(program, inputs) for program in programs]
        return _restore_outputs(shape, outputs)

    evaluate.__doc__ = "Typed math callable; no expression source code is executed."
    return evaluate
