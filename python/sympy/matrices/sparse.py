"""Sparse matrix implementations for FrankenSymPy compatibility (WS05, WS10)."""

from __future__ import annotations

import sys
from operator import index as _index
from collections import OrderedDict
from types import MemberDescriptorType
from typing import Any, Dict, Tuple
from ..core import (
    Basic, Expr, Half, Integer, NegativeOne, One, Rational, Symbol,
    Tuple as _SymbolicTuple, Zero,
    _active_callback_session, _native, _native_expr, _wrap, _SYMBOL_CACHE, _surface_symbols,
)
from .dense import Matrix, MatrixBase, ImmutableDenseMatrix, _cells_have_decimal, _matrix_dimensions, _surface_entry

_NativeSparseMatrix = _native.SparseMatrix
_NATIVE_SPARSE_CONSTRUCTION = (_NativeSparseMatrix.__new__, _NativeSparseMatrix.__init__)
_STRUCTURAL_NATIVE_NNZ = type.__dict__["__dict__"].__get__(_NativeSparseMatrix)["nnz"]
_SPARSE_SCALAR_CONJUGATE = Expr.conjugate


# Sparse dimensions do not impose a dense-area bound. Only explicit cells and
# operations which actually enumerate that area carry storage/work limits.
_MAX_SPARSE_ENTRIES = 262_144
_MAX_SPARSE_PRODUCTS = 1_000_000
_ZERO = Integer(0)
_REDUCTION_ATOMS = (Integer, Rational, Zero, One, NegativeOne, Half)
_REDUCTION_VALUE_SLOT = Basic.__dict__["_value"]
_REDUCTION_MRO = type.__dict__["__mro__"]
_REDUCTION_DICT = type.__dict__["__dict__"]
_REDUCTION_NATIVE_EXPR = _native.Expr
_REDUCTION_NATIVE_EQUAL = _REDUCTION_NATIVE_EXPR.__eq__
_REDUCTION_NATIVE_ZERO = _REDUCTION_VALUE_SLOT.__get__(_ZERO, Basic)
_AFFINE_NATIVE_SYMBOL = _native.py_symbol
_AFFINE_SYMBOL_ASSUMPTIONS = Symbol.__dict__["_assumptions"]
_REDUCTION_NATIVE_MEMBERS = {
    name: _REDUCTION_DICT.__get__(_NativeSparseMatrix)[name]
    for name in (
        "shape", "nnz", "is_exact_rational", "todok", "to_dense",
        "rref", "rank", "nullspace", "columnspace", "solve", "gauss_jordan_solve",
        "solve_least_squares", "pinv", "minimum_norm_least_squares",
        "least_squares_family", "validate_least_squares_parameters",
    )
}
_TRIANGULAR_SOLVE = _REDUCTION_DICT.__get__(_NativeSparseMatrix)["triangular_solve"]
_SOLVE_NATIVE_DENSE = _native.Matrix
_SOLVE_DENSE_MEMBERS = {
    name: _REDUCTION_DICT.__get__(_SOLVE_NATIVE_DENSE)[name]
    for name in ("shape", "is_exact_rational", "flat", "to_sparse",
                 "validate_sparse_least_squares_parameters")
}
_REDUCTION_STORAGE_NAMES = (
    "_native_storage", "_matrix_shape", "_surface", "_mutation_generation",
)


def _sparse_dimensions(rows, cols):
    rows, cols = int(rows), int(cols)
    if rows < 0 or cols < 0:
        raise OverflowError("can't convert negative int to unsigned")
    if rows > 2*sys.maxsize + 1 or cols > 2*sys.maxsize + 1:
        raise OverflowError("sparse matrix dimension does not fit the native size type")
    return rows, cols


def _is_exact_zero(value):
    """Recognize the exact zero singleton without consulting expression hooks."""
    return value is _ZERO


def _require_decimal_zero_product(value, *, zero_left):
    # Use the scalar lane directly. A matrix must not lower its retained
    # coefficient to binary64 or invoke a custom multiplication hook just
    # to decide whether it can omit an implicit zero.
    from ..core._decimal_arithmetic import arithmetic

    operands = (_ZERO, value) if zero_left else (value, _ZERO)
    if not _is_exact_zero(arithmetic("mul", operands)):
        raise NotImplementedError("sparse multiplication requires a zero implicit product")


def _stored_entries(entries):
    if len(entries) > _MAX_SPARSE_ENTRIES:
        raise ValueError("sparse matrix exceeds the stored-entry limit")
    return entries


def _admit_native_cell(value):
    # Exact atomic kinds cannot fabricate a Python function class. They also
    # remain valid symbolic inputs beyond the numerical compiler's bit limits.
    if value.is_symbol or value.is_integer or value.is_rational:
        return
    from ..core._opaque_arithmetic import _validate_native_region

    _validate_native_region(value)


def _sparse_entry(value):
    if type(value) is _native.Expr:
        _admit_native_cell(value)
    return _surface_entry(value)


def _capture_sources(*matrices):
    return tuple((matrix, matrix._mutation_generation, matrix._surface,
                  matrix._native_storage, matrix._matrix_shape)
                 for matrix in matrices)


def _check_sources(sources):
    for matrix, generation, surface, native, shape in sources:
        if (matrix._mutation_generation != generation
                or matrix._surface is not surface
                or matrix._native_storage is not native
                or matrix._matrix_shape != shape):
            raise RuntimeError("Matrix mutated during callback traversal")


def _checked_entry(value, sources):
    _check_sources(sources)
    result = _sparse_entry(value)
    # A callback's result can itself carry an effectful _sympy_ converter.
    _check_sources(sources)
    return result


def _structural_sources(*matrices):
    """Freeze retained coordinates before inspecting effectful selectors."""
    sources = _capture_sources(*matrices)
    retained = []
    for matrix, _, surface, _, shape in sources:
        if (type(shape) is not tuple or len(shape) != 2
                or any(type(size) is not int or size < 0 for size in shape)):
            raise ValueError("invalid sparse structural source shape")
        _sparse_dimensions(*shape)
        if isinstance(matrix, SparseMatrix) and surface is not None:
            if type(surface) is not dict:
                raise ValueError("invalid sparse structural stored cells")
            _stored_entries(surface)
            for coordinate in surface:
                if (type(coordinate) is not tuple or len(coordinate) != 2
                        or any(type(index) is not int for index in coordinate)
                        or not (0 <= coordinate[0] < shape[0]
                                and 0 <= coordinate[1] < shape[1])):
                    raise ValueError("invalid sparse structural stored coordinate")
            retained.append(dict(surface))
        else:
            retained.append(None)
    _check_sources(sources)
    return sources, tuple(retained)


def _check_structural_sources(snapshot):
    sources, retained = snapshot
    _check_sources(sources)
    for source, previous in zip(sources, retained):
        if previous is not None:
            surface = source[2]
            if (len(surface) != len(previous)
                    or any(surface.get(key) is not value for key, value in previous.items())):
                raise RuntimeError("Matrix retained cells mutated during structural selection")


def _structural_integer(value):
    # The shell's exact Integer currently has no __index__. Do not admit
    # float/string/__int__-only coercions that would silently truncate indices.
    return int(value) if isinstance(value, Integer) else _index(value)


def _structural_index(value, dimension):
    try:
        value = _structural_integer(value)
    except TypeError:
        raise IndexError("Invalid matrix index") from None
    if value < 0:
        value += dimension
    if not 0 <= value < dimension:
        raise IndexError("Matrix index out of bounds")
    return value


def _structural_sequence(value):
    # As in the pinned profile, generators and unordered containers are not
    # selectors. Bounded sequence-like objects (including Tuple) are allowed.
    # Basic exposes stub sequence methods even on scalar expressions. Only
    # the actual registered Tuple owner is a shell sequence; a function name
    # is not an authority to reinterpret a scalar or a custom Python class.
    if isinstance(value, Basic):
        return isinstance(value, _SymbolicTuple)
    return (not isinstance(value, (str, bytes, bytearray, dict, set, frozenset))
            and hasattr(value, "__len__") and hasattr(value, "__getitem__"))


def _range_count(values):
    # len(range(...)) overflows at sys.maxsize, although sparse dimensions
    # can legitimately exceed it. No range element is enumerated here.
    if values.step > 0:
        return max(0, (values.stop - values.start - 1)//values.step + 1)
    return max(0, (values.start - values.stop - 1)//(-values.step) + 1)


def _structural_slice(value, dimension):
    bounds = tuple(None if part is None else _structural_integer(part)
                   for part in (value.start, value.stop, value.step))
    return range(*slice(*bounds).indices(dimension))


class _SparseAxisSelection:
    """Compressed arithmetic selectors or bounded repeated-coordinate maps."""

    __slots__ = ("size", "_dimension", "_span", "_positions")

    def __init__(self, selector, dimension, *, scalar=False, sliced=False):
        self._dimension = dimension
        self._span = None
        self._positions = None
        if isinstance(selector, slice):
            if not sliced:
                raise TypeError("rowsList and colsList must be iterable")
            span = _structural_slice(selector, dimension)
        elif type(selector) is range:
            span = selector
        elif scalar and not _structural_sequence(selector):
            index = _structural_index(selector, dimension)
            span = range(index, index + 1)
        else:
            if not _structural_sequence(selector):
                raise TypeError("rowsList and colsList must be iterable")
            if len(selector) > _MAX_SPARSE_ENTRIES:
                raise ValueError("sparse selector exceeds the stored-entry limit")
            values = []
            for value in selector:
                if len(values) >= _MAX_SPARSE_ENTRIES:
                    raise ValueError("sparse selector exceeds the stored-entry limit")
                values.append(value)
            if values and all(isinstance(value, bool) for value in values):
                values = [index for index, value in enumerate(values) if value]
            self.size = len(values)
            self._positions = {}
            for output, value in enumerate(values):
                coordinate = _structural_index(value, dimension)
                self._positions.setdefault(coordinate, []).append(output)
            return
        count = _range_count(span)
        if count:
            last = span.start + (count - 1)*span.step
            if min(span.start, last) < -dimension or max(span.start, last) >= dimension:
                raise IndexError("Matrix index out of bounds")
        self.size = count
        self._span = span

    def positions(self, coordinate):
        if self._positions is not None:
            return self._positions.get(coordinate, ())
        # A range may select both k and k-dimension; those are two distinct
        # output positions. Keep both, in their original selector order.
        span = self._span
        return tuple(sorted((value - span.start)//span.step
                            for value in (coordinate, coordinate - self._dimension)
                            if value in span))


def _structural_entries(matrix):
    """Copy stored values without inventing owners for native-only functions."""
    native = matrix._native_storage
    if matrix._surface is None:
        if native.shape != matrix.shape:
            raise ValueError("native and retained matrix shapes differ")
        if isinstance(matrix, SparseMatrix):
            return _stored_entries(native.todok()), True
        return _stored_entries(native.to_sparse().todok()), True
    if isinstance(matrix, SparseMatrix):
        return _stored_entries(matrix._operation_entries()), False
    surface = matrix._surface
    rows, cols = matrix.shape
    if type(surface) is not tuple or len(surface) != rows*cols:
        raise ValueError("dense retained cells do not match the matrix shape")
    _stored_entries(surface)
    return {divmod(index, cols): value for index, value in enumerate(surface)
            if not _is_exact_zero(value)}, False


def _lift_structural_entries(entries):
    # Admit the entire selected native region before lifting the first cell.
    # In particular, a bare function name cannot recover a Python subclass.
    for value in entries.values():
        _admit_native_cell(value)
    return {coordinate: _wrap(value) for coordinate, value in entries.items()}


def _stack_structure(cls, matrices, *, horizontal):
    """Shared bounded block assembly for the dense and sparse public classes."""
    if not matrices:
        return cls(0, 0, {} if issubclass(cls, SparseMatrix) else [])
    if len(matrices) > _MAX_SPARSE_ENTRIES:
        raise ValueError("matrix stack exceeds the operand limit")
    bases = []
    for matrix in matrices:
        lineage = _REDUCTION_MRO.__get__(type(matrix))
        base = next((owner for owner in lineage
                     if owner is SparseMatrix or owner is Matrix), None)
        if base is None:
            raise TypeError("matrix stacks require Matrix operands")
        bases.append(base)
    if len(matrices) == 1:
        return matrices[0]
    # Do not invoke replaceable accessors before retained sources are frozen.
    # Ordinary subclasses and join overrides still work; custom storage
    # access needs its own supervised lane instead of a silent bypass.
    for matrix, base in zip(matrices, bases):
        slots = next(item[2] for item in _REDUCTION_RESULT_LAYOUTS if item[0] is base)
        if (not _reduction_default_access(type(matrix))
                or any(_reduction_binding(type(matrix), name) is not slot
                       for name, slot in zip(_REDUCTION_STORAGE_NAMES, slots))):
            raise NotImplementedError("matrix stack requires original storage accessors")
    # Bound the input snapshots as well as the eventual stored result.
    # Dense explicit zeros consume traversal work; sparse absent cells do not.
    sources = _capture_sources(*matrices)
    work = len(matrices)
    for source, base in zip(sources, bases):
        _, generation, surface, native, shape = source
        if (type(shape) is not tuple or len(shape) != 2
                or any(type(size) is not int or size < 0 for size in shape)
                or type(generation) is not int or generation < 0):
            raise ValueError("invalid matrix stack source metadata")
        _sparse_dimensions(*shape)
        if surface is not None:
            expected_type = dict if base is SparseMatrix else tuple
            if type(surface) is not expected_type:
                raise ValueError("matrix stack requires original retained storage")
            work += len(surface)
        else:
            native_type = _NativeSparseMatrix if base is SparseMatrix else _SOLVE_NATIVE_DENSE
            shape_slot = (_REDUCTION_NATIVE_MEMBERS if base is SparseMatrix
                          else _SOLVE_DENSE_MEMBERS)["shape"]
            namespace = _REDUCTION_DICT.__get__(native_type)
            if (type(native) is not native_type
                    or not _reduction_default_access(native_type)
                    or namespace.get("shape") is not shape_slot
                    or base is SparseMatrix and namespace.get("nnz") is not _STRUCTURAL_NATIVE_NNZ):
                raise NotImplementedError("matrix stack requires original native count interfaces")
            if shape_slot.__get__(native, native_type) != shape:
                raise ValueError("native and retained matrix shapes differ")
            work += (_STRUCTURAL_NATIVE_NNZ.__get__(native, native_type)
                     if base is SparseMatrix else shape[0]*shape[1])
        if work > _MAX_SPARSE_PRODUCTS:
            raise ValueError("matrix stack exceeds the structural work limit")
    _check_sources(sources)
    snapshot = _structural_sources(*matrices)
    _check_sources(sources)
    first = matrices[0]
    owner = type(first)
    base = SparseMatrix if isinstance(first, SparseMatrix) else Matrix
    join_name = "row_join" if horizontal else "col_join"
    join = getattr(owner, join_name)
    originals = next(item for item in _STRUCTURAL_STACK_BINDINGS if item[0] is base)
    original_join = originals[1] if horizontal else originals[2]
    builtin_classes = (SparseMatrix, ImmutableSparseMatrix, Matrix, ImmutableDenseMatrix)
    fast = (all(any(type(matrix) is candidate for candidate in builtin_classes)
                for matrix in matrices)
            and join is original_join
            and getattr(owner, "_new") is originals[3])
    if fast:
        layout = next(item for item in _REDUCTION_RESULT_LAYOUTS if item[0] is owner)
        fast = all(_reduction_binding(owner, name) is original
                   for name, original in layout[3])
    _check_structural_sources(snapshot)
    if not fast:
        # Preserve the pinned first-type dispatch, including replacements on
        # exact builtin classes. A hook cannot silently change a later input.
        result = first
        for other in matrices[1:]:
            result = join(result, other)
            _check_structural_sources(snapshot)
        return result

    rows, cols = snapshot[0][0][4]
    offsets = [(0, 0)]
    for source in snapshot[0][1:]:
        other_rows, other_cols = source[4]
        if horizontal:
            if cols == 0:
                rows = other_rows
            if rows != other_rows:
                raise ValueError(
                    f"Shape mismatch for row_join: {rows} vs {other_rows} rows"
                )
            offsets.append((0, cols))
            cols += other_cols
        else:
            if rows == 0:
                cols = other_cols
            if cols != other_cols:
                raise ValueError(
                    f"Shape mismatch for col_join: {cols} vs {other_cols} columns"
                )
            offsets.append((rows, 0))
            rows += other_rows
        _sparse_dimensions(rows, cols)
    if base is Matrix:
        _matrix_dimensions(rows, cols)
    blocks = []
    stored = 0
    for matrix in matrices:
        entries, native_only = _structural_entries(matrix)
        stored += len(entries)
        if stored > _MAX_SPARSE_ENTRIES:
            raise ValueError("matrix stack exceeds the stored-entry limit")
        blocks.append((entries, native_only))
    _check_structural_sources(snapshot)
    native_only = all(native or not entries for entries, native in blocks)
    result_entries = {}
    for (entries, native), (row_offset, col_offset) in zip(blocks, offsets):
        if native and not native_only:
            entries = _lift_structural_entries(entries)
            _check_structural_sources(snapshot)
        for (row, col), value in entries.items():
            result_entries[(row + row_offset, col + col_offset)] = value
    if base is SparseMatrix:
        return first._finish_structure(rows, cols, result_entries, native_only, snapshot)
    flat = [(_REDUCTION_NATIVE_ZERO if native_only else _ZERO)]*(rows*cols)
    for (row, col), value in result_entries.items():
        flat[row*cols + col] = value
    _check_structural_sources(snapshot)
    if native_only:
        result = first._new(_SOLVE_NATIVE_DENSE(rows, cols, flat))
    else:
        result = first._new(rows, cols, flat)
    _check_structural_sources(snapshot)
    return result


def _reduction_options(iszerofunc=None, simplify=False):
    # Exact rational reduction has no undecidable zero tests. Callbacks still
    # have observable Python effects and must never be silently discarded.
    if iszerofunc is not None or type(simplify) is not bool:
        raise NotImplementedError(
            "sparse row reduction with custom zero or simplification callbacks "
            "requires a supervised override lane"
        )


def _reduction_binding(cls, name):
    """Resolve a descriptor without invoking a supplied attribute accessor."""
    for owner in _REDUCTION_MRO.__get__(cls):
        namespace = _REDUCTION_DICT.__get__(owner)
        if name in namespace:
            return namespace[name]
    return None


def _reduction_default_access(cls):
    return (_reduction_binding(cls, "__getattribute__") is object.__getattribute__
            and _reduction_binding(cls, "__getattr__") is None)


def _rational_source_snapshot(matrix, *, dense=False, context="sparse row reduction"):
    """Capture closed literal cells without consulting replaceable accessors."""
    base = Matrix if dense else SparseMatrix
    accepted = (Matrix, ImmutableDenseMatrix) if dense else (SparseMatrix, ImmutableSparseMatrix)
    if not any(type(matrix) is cls for cls in accepted):
        return None
    namespace = _REDUCTION_DICT.__get__(base)
    slots = tuple(namespace.get(name) for name in _REDUCTION_STORAGE_NAMES)
    if any(type(slot) is not MemberDescriptorType
           or slot.__objclass__ is not base or slot.__name__ != name
           for name, slot in zip(_REDUCTION_STORAGE_NAMES, slots)):
        raise NotImplementedError(f"{context} requires original storage descriptors")
    if (not _reduction_default_access(type(matrix))
            or any(_reduction_binding(type(matrix), name) is not slot
                   for name, slot in zip(_REDUCTION_STORAGE_NAMES, slots))):
        raise NotImplementedError(f"{context} requires original matrix accessors")
    native, shape, surface, generation = (
        slot.__get__(matrix, base) for slot in slots
    )
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)
            or type(generation) is not int or generation < 0):
        raise ValueError(f"{context} has an invalid source snapshot")
    if native is None:
        return None
    native_type = _SOLVE_NATIVE_DENSE if dense else _NativeSparseMatrix
    members = _SOLVE_DENSE_MEMBERS if dense else _REDUCTION_NATIVE_MEMBERS
    native_namespace = _REDUCTION_DICT.__get__(native_type)
    if (not _reduction_default_access(native_type)
            or any(native_namespace.get(name) is not descriptor
                   for name, descriptor in members.items())):
        raise NotImplementedError(f"{context} requires original native interfaces")
    if (type(native) is not native_type
            or members["shape"].__get__(native, native_type) != shape):
        raise ValueError(f"{context} native and retained shapes differ")
    if not members["is_exact_rational"].__get__(native, native_type):
        return None
    atoms = []
    retained = None
    if surface is not None:
        storage_type = tuple if dense else dict
        if type(surface) is not storage_type or len(surface) > _MAX_SPARSE_ENTRIES:
            raise ValueError(f"{context} has an invalid stored-cell snapshot")
        if dense and len(surface) != shape[0]*shape[1]:
            raise ValueError(f"{context} retained cells do not match its shape")
        if Basic.__dict__.get("_value") is not _REDUCTION_VALUE_SLOT:
            raise NotImplementedError(f"{context} requires original scalar storage")
        retained = tuple(surface) if dense else dict(surface)
        entries = members["flat"](native) if dense else members["todok"](native)
        cells = enumerate(retained) if dense else retained.items()
        for coordinate, entry in cells:
            if not dense and (type(coordinate) is not tuple or len(coordinate) != 2
                    or any(type(index) is not int for index in coordinate)
                    or not (0 <= coordinate[0] < shape[0] and 0 <= coordinate[1] < shape[1])):
                raise ValueError(f"{context} has an invalid stored coordinate")
            if not any(type(entry) is atom for atom in _REDUCTION_ATOMS):
                raise NotImplementedError(
                    f"checked {context} requires literal exact rational entries"
                )
            if (not _reduction_default_access(type(entry))
                    or _reduction_binding(type(entry), "_value") is not _REDUCTION_VALUE_SLOT):
                raise NotImplementedError(f"{context} requires original scalar accessors")
            value = _REDUCTION_VALUE_SLOT.__get__(entry, Basic)
            stored = entries[coordinate] if dense else entries.get(coordinate, _REDUCTION_NATIVE_ZERO)
            if (type(value) is not _REDUCTION_NATIVE_EXPR
                    or _REDUCTION_NATIVE_EQUAL(value, stored) is not True):
                raise RuntimeError("Matrix retained cells differ from the native snapshot")
            atoms.append((entry, value))
        if not dense and any(coordinate not in retained for coordinate in entries):
            raise RuntimeError("Matrix retained cells differ from the native snapshot")
    snapshot = (matrix, base, slots, native, shape, surface, generation, retained, atoms, dense)
    return native, snapshot


def _check_rational_source(snapshot):
    matrix, base, slots, native, shape, surface, generation, retained, atoms, dense = snapshot
    current = tuple(slot.__get__(matrix, base) for slot in slots)
    if (current[0] is not native or current[1] is not shape
            or current[2] is not surface or type(current[3]) is not int
            or current[3] != generation):
        raise RuntimeError("Matrix mutated during sparse linear algebra")
    if retained is not None:
        changed = (any(current is not old for current, old in zip(surface, retained))
                   if dense else any(surface.get(coordinate) is not entry
                                     for coordinate, entry in retained.items()))
        if (len(surface) != len(retained) or changed
                or any(_REDUCTION_VALUE_SLOT.__get__(entry, Basic) is not value
                       for entry, value in atoms)):
            raise RuntimeError("Matrix retained cells mutated during sparse linear algebra")


def _checked_sparse_reduction(matrix, operation):
    """Run the rational lane only against an intact, closed source snapshot."""
    captured = _rational_source_snapshot(matrix)
    if captured is None:
        return None
    native, snapshot = captured
    # Once native generation starts, all failures are terminal. In particular
    # resource exhaustion must not trigger a dense retry with a fresh budget.
    result = _REDUCTION_NATIVE_MEMBERS[operation](native)
    _check_rational_source(snapshot)
    return result


def _checked_sparse_lift(native, cls):
    """Publish checked cells without dispatching through mutable constructors."""
    layout = next((item for item in _REDUCTION_RESULT_LAYOUTS if item[0] is cls), None)
    if layout is None:
        raise NotImplementedError("checked sparse results require a built-in matrix class")
    _, base, slots, hooks = layout
    if (type(cls) is not type or not _reduction_default_access(cls)
            or any(_reduction_binding(cls, name) is not slot
                   for name, slot in zip(_REDUCTION_STORAGE_NAMES, slots))
            or any(_reduction_binding(cls, name) is not original
                   for name, original in hooks)):
        raise NotImplementedError("checked sparse results require original result construction interfaces")
    if type(native) is not _NativeSparseMatrix:
        raise TypeError("checked sparse result requires exact native sparse storage")
    shape = _REDUCTION_NATIVE_MEMBERS["shape"].__get__(native, _NativeSparseMatrix)
    payload = native
    if base is Matrix:
        _matrix_dimensions(*shape)
        payload = _REDUCTION_NATIVE_MEMBERS["to_dense"](native)
    result = object.__new__(cls)
    for slot, value in zip(slots, (payload, shape, None, 0)):
        slot.__set__(result, value)
    return result


def _triangular_solve(matrix, rhs, *, lower):
    from ..core import _charge_nested_if_active
    from ._pseudoinverse import (
        _check_ingress, _ingress_snapshot, _needs_gaussian, gaussian_triangular_solve,
    )
    from .exceptions import NonSquareMatrixError, ShapeError

    context = "triangular solve"
    session = _active_callback_session()
    # Both original owners precede the first reentrant budget checkpoint.
    inputs = [_ingress_snapshot(value, context) for value in (matrix, rhs)]
    if any(item is None for item in inputs):
        raise TypeError("triangular solve requires built-in matrix operands")
    (rows, columns), (rhs_rows, rhs_columns) = [item[2][1] for item in inputs]
    if rows != columns:
        raise NonSquareMatrixError("Matrix must be square.")
    if rows != rhs_rows:
        raise ShapeError("Matrices size mismatch.")
    if max(rows, rhs_columns) > 8192:
        raise ValueError("triangular solve dimensions exceed 8192")

    def unchanged():
        if _active_callback_session() is not session:
            raise RuntimeError("triangular solve request changed during evaluation")
        if _REDUCTION_DICT.__get__(_NativeSparseMatrix).get("triangular_solve") is not _TRIANGULAR_SOLVE:
            raise NotImplementedError("triangular solve requires the original native solver")
        for item in inputs:
            _check_ingress(item)

    # Charge dense conversion by area and sparse admission by stored cells.
    work = 1
    for item in inputs:
        native, (height, width), surface, _ = item[2]
        if item[1] is Matrix:
            work += height * width
        elif native is not None:
            work += _STRUCTURAL_NATIVE_NNZ.__get__(native, _NativeSparseMatrix)
        if surface is not None:
            work += len(surface)
    _charge_nested_if_active(work)
    unchanged()
    if _needs_gaussian(matrix) or _needs_gaussian(rhs):
        return gaussian_triangular_solve(matrix, rhs, lower, session, inputs)

    sources = []
    for item in inputs:
        dense = item[1] is Matrix
        original = _rational_source_snapshot(item[0], dense=dense, context=context)
        if original is None:
            raise NotImplementedError("triangular solve requires literal exact rational entries")
        sources.append(original)

    def check_sources():
        unchanged()
        for _, snapshot in sources:
            _check_rational_source(snapshot)

    check_sources()
    left, right = [
        _SOLVE_DENSE_MEMBERS["to_sparse"](native) if item[1] is Matrix else native
        for item, (native, _) in zip(inputs, sources)
    ]
    solution = _TRIANGULAR_SOLVE(left, right, lower, session=session)
    check_sources()
    if (type(solution) is not _NativeSparseMatrix
            or _REDUCTION_NATIVE_MEMBERS["shape"].__get__(
                solution, _NativeSparseMatrix) != (rows, rhs_columns)):
        raise RuntimeError("triangular solve returned invalid solution storage")
    cells = (rows * rhs_columns if inputs[0][1] is Matrix
             else _STRUCTURAL_NATIVE_NNZ.__get__(solution, _NativeSparseMatrix))
    _charge_nested_if_active(1 + cells)
    check_sources()
    result = _checked_sparse_lift(solution, type(matrix))
    check_sources()
    return result


def _affine_symbol_interfaces():
    if (type(Symbol) is not type or not _reduction_default_access(Symbol)
            or any(_reduction_binding(Symbol, name) is not original
                   for name, original in _AFFINE_SYMBOL_INTERFACES)):
        raise NotImplementedError("affine parameters require original Symbol interfaces")


def _affine_parameter_symbols(parameters, *, allow_fresh=False):
    """Bind native tau atoms to intact cached symbols without scalar callbacks."""
    rows, cols = _REDUCTION_NATIVE_MEMBERS["shape"].__get__(parameters, _NativeSparseMatrix)
    entries = _REDUCTION_NATIVE_MEMBERS["todok"](parameters)
    count = rows*cols
    if count > _MAX_SPARSE_ENTRIES or len(entries) != count:
        raise RuntimeError("native affine parameter matrix has invalid storage")
    if not count:
        return ()
    _affine_symbol_interfaces()
    if type(_SYMBOL_CACHE) is not dict or type(_surface_symbols) is not OrderedDict:
        raise NotImplementedError("affine parameters require original symbol registries")
    from ..solvers import _sparse_linear as symbols

    if allow_fresh:
        # Read typed symbol descriptors, never printed expressions. Polynomial
        # RHS data can already own tau0, so the native generator skips every
        # original coordinate name before publishing independent parameters.
        symbols._interfaces()
    previous_suffix = -1
    bindings = []
    for index in range(count):
        native = entries.get(divmod(index, cols))
        name = f"tau{index}"
        if allow_fresh:
            if type(native) is not _REDUCTION_NATIVE_EXPR:
                raise RuntimeError("native affine parameter identity is invalid")
            name, identity = symbols._binding_key(native)
            suffix = name[3:]
            if (identity is not None or not name.startswith("tau")
                    or not suffix or len(suffix) > 7
                    or not suffix.isascii() or not suffix.isdecimal()):
                raise RuntimeError("native affine parameter name is invalid")
            number = int(suffix)
            if (suffix != str(number) or not previous_suffix < number < count + 8):
                raise RuntimeError("native affine parameter sequence is invalid")
            previous_suffix = number
        expected = _AFFINE_NATIVE_SYMBOL(name)
        if (type(native) is not _REDUCTION_NATIVE_EXPR
                or _REDUCTION_NATIVE_EQUAL(native, expected) is not True):
            raise RuntimeError("native affine parameter identity is invalid")
        cached = dict.get(_SYMBOL_CACHE, (name, ()))
        registered = OrderedDict.get(_surface_symbols, (name, None))
        if cached is not None and registered is not None and cached is not registered:
            raise RuntimeError("affine parameter registries disagree")
        symbol = cached if cached is not None else registered
        if symbol is None:
            symbol = object.__new__(Symbol)
            _REDUCTION_VALUE_SLOT.__set__(symbol, native)
            _AFFINE_SYMBOL_ASSUMPTIONS.__set__(symbol, {})
        if type(symbol) is not Symbol:
            raise NotImplementedError("affine parameter cache requires exact Symbol atoms")
        symbols._require_atomic_storage(symbol)
        value = _REDUCTION_VALUE_SLOT.__get__(symbol, Basic)
        assumptions = _AFFINE_SYMBOL_ASSUMPTIONS.__get__(symbol, Symbol)
        if (type(value) is not _REDUCTION_NATIVE_EXPR
                or _REDUCTION_NATIVE_EQUAL(value, expected) is not True
                or type(assumptions) is not dict or len(assumptions) != 0):
            raise RuntimeError("cached affine parameter differs from its native identity")
        bindings.append((name, symbol, value, assumptions, cached, registered))
    # Validate the complete cache before publishing any new parameter owner.
    for name, symbol, value, assumptions, cached, registered in bindings:
        if (dict.get(_SYMBOL_CACHE, (name, ())) is not cached
                or OrderedDict.get(_surface_symbols, (name, None)) is not registered):
            raise RuntimeError("affine parameter registry mutated during construction")
    for name, symbol, _, _, _, _ in bindings:
        dict.__setitem__(_SYMBOL_CACHE, (name, ()), symbol)
        OrderedDict.__setitem__(_surface_symbols, (name, None), symbol)
    return tuple(bindings)


def _check_affine_parameters(bindings):
    if not bindings:
        return
    from ..solvers import _sparse_linear as symbols

    _affine_symbol_interfaces()
    for name, symbol, value, assumptions, _, _ in bindings:
        if type(symbol) is not Symbol:
            raise RuntimeError("affine parameter class mutated during construction")
        symbols._require_atomic_storage(symbol)
        if (_REDUCTION_VALUE_SLOT.__get__(symbol, Basic) is not value
                or _AFFINE_SYMBOL_ASSUMPTIONS.__get__(symbol, Symbol) is not assumptions
                or len(assumptions) != 0
                or dict.get(_SYMBOL_CACHE, (name, ())) is not symbol
                or OrderedDict.get(_surface_symbols, (name, None)) is not symbol):
            raise RuntimeError("affine parameters mutated during construction")


def _checked_gauss_jordan_solve(matrix, rhs, freevar=False):
    """Shared dense/sparse affine entry point over one checked sparse family."""
    if type(freevar) is not bool:
        raise TypeError("freevar must be a bool value")
    accepted = (Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix)
    if not any(type(matrix) is cls for cls in accepted):
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    if not any(type(rhs) is cls for cls in accepted):
        raise TypeError("gauss_jordan_solve requires a built-in Matrix right-hand side")
    from ._row_reduction import affine_if_needed

    checked = affine_if_needed(matrix, rhs, freevar)
    if checked is not None:
        return checked
    dense_left = type(matrix) is Matrix or type(matrix) is ImmutableDenseMatrix
    dense_right = type(rhs) is Matrix or type(rhs) is ImmutableDenseMatrix
    left = _rational_source_snapshot(matrix, dense=dense_left, context="exact affine solve")
    right = _rational_source_snapshot(rhs, dense=dense_right, context="exact affine solve")
    if left is None or right is None:
        raise ValueError("exact affine solve supports exact rational entries only")
    coefficients, source_snapshot = left
    rhs_native, rhs_snapshot = right
    rows, unknowns = source_snapshot[4]
    rhs_rows, rhs_columns = rhs_snapshot[4]
    if rows != rhs_rows:
        raise ValueError("The matrices have incompatible number of rows")
    if rhs_columns == 0 and unknowns:
        # The pinned API refuses this surface, with different internal errors
        # depending on rank. Keep the existing explicit bounded refusal.
        raise ValueError("exact affine solve requires a nonempty right-hand side")
    if dense_left:
        coefficients = _SOLVE_DENSE_MEMBERS["to_sparse"](coefficients)
    if dense_right:
        rhs_native = _SOLVE_DENSE_MEMBERS["to_sparse"](rhs_native)
    _check_rational_source(source_snapshot)
    _check_rational_source(rhs_snapshot)
    native_namespace = _REDUCTION_DICT.__get__(_NativeSparseMatrix)
    if (not _reduction_default_access(_NativeSparseMatrix)
            or any(native_namespace.get(name) is not descriptor
                   for name, descriptor in _REDUCTION_NATIVE_MEMBERS.items())):
        raise NotImplementedError("exact affine solve requires original native interfaces")
    family = _REDUCTION_NATIVE_MEMBERS["gauss_jordan_solve"](coefficients, rhs_native)
    _check_rational_source(source_snapshot)
    _check_rational_source(rhs_snapshot)
    if family is None:
        raise ValueError("Linear system has no solution")
    solution_native, parameters_native, free_columns = family
    shape = _REDUCTION_NATIVE_MEMBERS["shape"]
    if (shape.__get__(solution_native, _NativeSparseMatrix) != (unknowns, rhs_columns)
            or shape.__get__(parameters_native, _NativeSparseMatrix) != (len(free_columns), rhs_columns)):
        raise RuntimeError("native affine family has invalid output shapes")
    bindings = _affine_parameter_symbols(parameters_native)
    solution = _checked_sparse_lift(solution_native, type(matrix))
    parameters = _checked_sparse_lift(parameters_native, type(matrix))
    _check_rational_source(source_snapshot)
    _check_rational_source(rhs_snapshot)
    _check_affine_parameters(bindings)
    return ((solution, parameters, list(free_columns)) if freevar
            else (solution, parameters))


class SparseMatrix(MatrixBase):
    """Shell-owned sparse cells with a native snapshot for closed expressions."""

    __slots__ = ("_native_storage", "_matrix_shape", "_surface", "_mutation_generation")

    def __init__(self, *args: Any):
        self._mutation_generation = 0
        if len(args) == 1:
            arg = args[0]
            if type(arg) is _NativeSparseMatrix:
                self._native = arg
                return
            if isinstance(arg, SparseMatrix):
                self._native_storage = arg._native_storage
                self._matrix_shape = arg._matrix_shape
                self._surface = None if arg._surface is None else dict(arg._surface)
                return
            if isinstance(arg, Matrix):
                if arg._surface is None and arg._native_storage is not None:
                    self._native = arg._native_storage.to_sparse()
                    return
                self._install_surface(arg.rows, arg.cols, {
                    (r, c): arg[r, c] for r in range(arg.rows) for c in range(arg.cols)
                })
                return
            if isinstance(arg, (list, tuple)):
                if not arg:
                    self._install_surface(0, 0, {})
                    return
                if isinstance(arg[0], (list, tuple)):
                    rows, cols = len(arg), len(arg[0])
                    _matrix_dimensions(rows, cols)
                    if any(len(row) != cols for row in arg):
                        raise ValueError("Row length mismatch in sparse matrix constructor")
                    self._install_surface(rows, cols, {
                        (r, c): value for r, row in enumerate(arg) for c, value in enumerate(row)
                    })
                else:
                    _stored_entries(arg)
                    self._install_surface(len(arg), 1, {(r, 0): value for r, value in enumerate(arg)})
                return
            raise TypeError(f"Cannot construct SparseMatrix from {type(arg)}")
        if len(args) == 2:
            rows, cols = _sparse_dimensions(*args)
            self._install_surface(rows, cols, {})
            return
        if len(args) != 3:
            raise TypeError(f"SparseMatrix constructor takes 1, 2, or 3 arguments, got {len(args)}")
        rows, cols = _sparse_dimensions(*args[:2])
        source = args[2]
        if isinstance(source, dict):
            _stored_entries(source)
            self._install_surface(rows, cols, source)
        elif isinstance(source, (list, tuple)):
            if len(source) != rows*cols:
                raise ValueError("sparse matrix shape does not match its flat storage")
            _stored_entries(source)
            self._install_surface(rows, cols, {
                divmod(index, cols): value for index, value in enumerate(source)
            })
        elif callable(source):
            # A callback is invoked for every cell, so this constructor really
            # does have dense work even when its eventual result has few cells.
            _matrix_dimensions(rows, cols)
            self._install_surface(rows, cols, {
                (r, c): source(r, c) for r in range(rows) for c in range(cols)
            })
        else:
            raise TypeError("Third argument to SparseMatrix must be a dict, sequence, or callable")

    @property
    def _native(self):
        if self._native_storage is None:
            raise NotImplementedError(
                "sparse matrix contains opaque Python expressions; this operation requires closed native cells"
            )
        return self._native_storage

    @_native.setter
    def _native(self, value):
        if type(value) is not _NativeSparseMatrix:
            raise TypeError("sparse native storage must be an exact native SparseMatrix")
        self._native_storage = value
        self._matrix_shape = value.shape
        self._surface = None

    def _install_surface(self, rows, cols, entries, *, mutate=False,
                         expected_generation=None, expected_sources=None,
                         expected_structure=None):
        """Prepare every retained cell and native admission before publication."""
        from ..core._opaque_arithmetic import contains_opaque

        rows, cols = _sparse_dimensions(rows, cols)
        _stored_entries(entries)
        retained = {}
        opaque = False
        for coordinate, value in entries.items():
            if not isinstance(coordinate, tuple) or len(coordinate) != 2:
                raise TypeError("sparse coordinates must be (row, col) pairs")
            row, col = map(int, coordinate)
            if not (0 <= row < rows and 0 <= col < cols):
                raise IndexError("Matrix index out of bounds")
            value = _sparse_entry(value)
            # Never ask a custom expression's equality/printing/assumptions
            # hooks whether it is zero. A held or unknown zero stays retained.
            if _is_exact_zero(value):
                continue
            opaque = contains_opaque(value) or opaque
            retained[(row, col)] = value
        # Upstream sparse storage groups by the first occurrence of each row,
        # then by first-seen columns in that row. This determines applyfunc's
        # callback order without sorting or traversing the implicit zeros.
        grouped = {}
        for (row, col), value in retained.items():
            grouped.setdefault(row, {})[col] = value
        retained = {(row, col): value for row, values in grouped.items()
                    for col, value in values.items()}
        native = None
        if not opaque:
            native = _NativeSparseMatrix(rows, cols, {
                coordinate: _native_expr(value) for coordinate, value in retained.items()
            })
        if expected_generation is not None and self._mutation_generation != expected_generation:
            raise RuntimeError("SparseMatrix mutated during callback traversal")
        if expected_sources is not None:
            _check_sources(expected_sources)
        if expected_structure is not None:
            _check_structural_sources(expected_structure)
        self._native_storage = native
        self._matrix_shape = (rows, cols)
        self._surface = retained
        if mutate:
            self._mutation_generation += 1

    def _new(self, *args):
        return type(self)(*args)

    def _operation_entries(self):
        """Capture stored cells, admitting native-only regions before lifting."""
        if self._surface is not None:
            return dict(self._surface)
        entries = self._native_storage.todok()
        for value in entries.values():
            _admit_native_cell(value)
        return {coordinate: _wrap(value) for coordinate, value in entries.items()}

    def _finish_operation(self, rows, cols, entries, sources, cls=None):
        _check_sources(sources)
        result = (type(self) if cls is None else cls)(rows, cols, entries)
        _check_sources(sources)
        return result

    def _algebra_class(self, other):
        if isinstance(self, ImmutableSparseMatrix):
            return type(self)
        if isinstance(other, ImmutableSparseMatrix):
            return type(other)
        return type(self)

    @property
    def mutation_generation(self):
        return self._mutation_generation

    @property
    def shape(self) -> Tuple[int, int]:
        return self._matrix_shape

    @property
    def rows(self) -> int:
        return self._matrix_shape[0]

    @property
    def cols(self) -> int:
        return self._matrix_shape[1]

    @property
    def nnz(self) -> int:
        return len(self._surface) if self._surface is not None else self._native_storage.nnz

    @property
    def is_square(self) -> bool:
        return self.rows == self.cols

    @property
    def is_zero_matrix(self) -> bool:
        return self.nnz == 0 or all(v == 0 for v in self.todok().values())

    @property
    def is_identity(self) -> bool:
        return bool(self.to_dense().is_identity)

    @property
    def is_symmetric(self) -> bool:
        return bool(self.to_dense().is_symmetric)

    @property
    def is_anti_symmetric(self) -> bool:
        return bool(self.to_dense().is_anti_symmetric)

    @property
    def is_skew_symmetric(self) -> bool:
        return self.is_anti_symmetric

    @property
    def is_diagonal(self) -> bool:
        return bool(self.to_dense().is_diagonal)

    def is_nilpotent(self) -> bool:
        return bool(self.to_dense().is_nilpotent())

    @property
    def T(self) -> "SparseMatrix":
        return self.transpose()

    def transpose(self) -> "SparseMatrix":
        if self._surface is None:
            return self._new(self._native_storage.transpose())
        return self._new(self.cols, self.rows, {(c, r): value for (r, c), value in self.todok().items()})

    def _conjugated(self, *, transpose=False):
        """Conjugate a frozen sparse source without visiting absent cells."""
        from ..core import (
            _active_callback_session, _charge_nested_if_active,
            _expr_node_count, supervised_callback_session,
        )
        from ..core._opaque_arithmetic import contains_opaque, stored_args

        _charge_nested_if_active()
        snapshot = _structural_sources(self)
        sources = snapshot[0]
        rows, cols = sources[0][4]
        entries = _stored_entries(self._operation_entries())
        _check_structural_sources(snapshot)
        if len(entries) > _MAX_SPARSE_PRODUCTS:
            raise ValueError("sparse conjugation exceeds the stored-work limit")

        # Ordinary scalar conjugation keeps its existing implementation.
        # Unknown Python occurrences are supervised separately and never
        # memoized merely because the same object appears in two cells.
        effectful = {
            coordinate: (contains_opaque(value)
                         or not _reduction_default_access(type(value))
                         or _reduction_binding(type(value), "conjugate")
                         is not _SPARSE_SCALAR_CONJUGATE)
            for coordinate, value in entries.items()
        }
        _check_structural_sources(snapshot)

        def transform(session):
            result = {}
            for (row, col), value in entries.items():
                _charge_nested_if_active()
                # An earlier callback can change a later scalar's graph or
                # class. Re-admit each occurrence before choosing its lane.
                needs_callback = (
                    effectful[(row, col)] or contains_opaque(value)
                    or not _reduction_default_access(type(value))
                    or _reduction_binding(type(value), "conjugate")
                    is not _SPARSE_SCALAR_CONJUGATE
                )
                _check_structural_sources(snapshot)

                def conjugate_cell():
                    return _checked_entry(value.conjugate(), sources)

                if needs_callback:
                    # Count retained inputs through their actual storage,
                    # without consulting a custom public args descriptor.
                    pending, seen, visited = [value], set(), 0
                    while pending:
                        _charge_nested_if_active()
                        visited += 1
                        if visited > 8192:
                            raise ValueError("sparse conjugation input exceeds the node limit")
                        node = pending.pop()
                        if id(node) in seen:
                            continue
                        seen.add(id(node))
                        if isinstance(node, Basic):
                            children = stored_args(node) or ()
                            if len(pending) + len(children) > 8192 - visited:
                                raise ValueError("sparse conjugation input exceeds the node limit")
                            pending.extend(children)
                    cell = session.invoke_fresh(
                        "conjugate", "sparse-matrix-entry", len(seen),
                        conjugate_cell, (), _expr_node_count,
                    )
                else:
                    cell = conjugate_cell()
                _check_structural_sources(snapshot)
                coordinate = (col, row) if transpose else (row, col)
                result[coordinate] = cell

            _charge_nested_if_active()
            shape = (cols, rows) if transpose else (rows, cols)
            matrix = self._finish_operation(*shape, result, sources)
            _check_structural_sources(snapshot)
            _charge_nested_if_active()
            return matrix

        session = _active_callback_session()
        if session is None and any(effectful.values()):
            with supervised_callback_session() as session:
                return transform(session)
        return transform(session)

    def conjugate(self):
        """Return the entrywise conjugate, preserving sparse storage and class."""
        return self._conjugated()

    @property
    def C(self):
        return self.conjugate()

    def adjoint(self):
        """Return the conjugate transpose in one stored-coordinate traversal."""
        return self._conjugated(transpose=True)

    @property
    def H(self):
        return self.adjoint()

    @property
    def is_hermitian(self):
        """Decide Hermitian symmetry, retaining None for unknown scalar facts."""
        from ..core import _charge_nested_if_active
        from ..core._opaque_arithmetic import contains_opaque

        _charge_nested_if_active()
        snapshot = _structural_sources(self)
        rows, cols = snapshot[0][0][4]
        if rows != cols:
            _check_structural_sources(snapshot)
            _charge_nested_if_active()
            return False
        adjoint = self.adjoint()
        _check_structural_sources(snapshot)
        left = _stored_entries(self._operation_entries())
        right = _stored_entries(adjoint._operation_entries())
        unknown = False
        for coordinate in left.keys() | right.keys():
            _charge_nested_if_active()
            value, other = left.get(coordinate, _ZERO), right.get(coordinate, _ZERO)
            if value is other:
                continue
            if contains_opaque(value) or contains_opaque(other):
                unknown = True
                continue
            difference = _checked_entry(value - other, snapshot[0])
            _check_structural_sources(snapshot)
            if contains_opaque(difference):
                unknown = True
                continue
            zero = difference.is_zero
            _check_structural_sources(snapshot)
            _charge_nested_if_active()
            if zero is False:
                return False
            if zero is not True:
                unknown = True
        _check_structural_sources(snapshot)
        _charge_nested_if_active()
        return None if unknown else True

    def trace(self) -> Any:
        if not self.is_square:
            raise ValueError(f"Matrix must be square: shape is {self.rows}x{self.cols}")
        if (self._surface is None
                or self._native_storage is not None and self._native_storage.is_exact_rational):
            return _sparse_entry(self._native_storage.trace())
        from ..core import Add

        sources = _capture_sources(self)
        result = Add(*(value for (row, col), value in self._surface.items()
                       if row == col))
        _check_sources(sources)
        return result

    def to_dense(self) -> Matrix:
        _matrix_dimensions(self.rows, self.cols)
        cls = ImmutableDenseMatrix if isinstance(self, ImmutableSparseMatrix) else Matrix
        if self._surface is None:
            return cls(self._native_storage.to_dense())
        entries = self.todok()
        return cls(self.rows, self.cols, [
            entries.get((r, c), _ZERO) for r in range(self.rows) for c in range(self.cols)
        ])

    def as_mutable(self) -> "SparseMatrix":
        return SparseMatrix(self)

    def as_immutable(self) -> "ImmutableSparseMatrix":
        return ImmutableSparseMatrix(self)

    def exp(self) -> "SparseMatrix":
        """Return a checked exact Q(i) exponential with bounded result fill.

        The result preserves this matrix class. Rational linear/quadratic
        spectral factors of the realification supply a complete normalized
        fundamental matrix. Real inputs have dimension at most eight, complex
        inputs at most four. No dense source conversion is needed. Unsupported
        spectra and exhausted work refuse explicitly.
        """
        from ._exponential import _checked_exponential

        return _checked_exponential(self, sparse=True)

    def charpoly(self, x=None):
        """Return det(xI-A) from checked polynomial cells or rational blocks."""
        from ._charpoly import characteristic_polynomial, polynomial_characteristic_polynomial

        checked = polynomial_characteristic_polynomial(self, x)
        if checked is not None:
            return checked
        return characteristic_polynomial(self, x, dense=False)

    def eigenvals(self):
        """Return exact eigenvalues and algebraic multiplicities by diagonal block."""
        from ._charpoly import eigenvalue_multiplicities

        return eigenvalue_multiplicities(self, dense=False)

    def det(self, method: Any = None) -> Any:
        from ._determinant import determinant_if_needed

        exact = determinant_if_needed(self)
        if exact is not None:
            return exact
        if self._native.is_exact_rational:
            return _wrap(self._native.det())
        if self.rows > 8 and self.rows == self.cols:
            value = self._native.univariate_polynomial_det()
            if value is not None:
                return _wrap(value)
        return self.to_dense().det(method=method)

    def inv(self, method: Any = None, **kwargs: Any) -> "SparseMatrix":
        from ..core import _active_callback_session
        from ._pseudoinverse import _needs_gaussian, inverse_if_exact

        if _active_callback_session() is not None or _needs_gaussian(self):
            exact = inverse_if_exact(self)
            if exact is not None:
                return exact
        if self._native.is_exact_rational:
            return self.solve(SparseMatrix.eye(self.rows))
        return self._new(self.to_dense().inv(method=method, **kwargs))

    def solve(self, b: Any) -> "SparseMatrix":
        """Solve a square system, with original-source checks over exact Q(i).

        Literal-rational sources retain the sparse elimination lane. Built-in
        complex coefficient/RHS matrices use the bounded exact checker through
        32 axes, preserving the pinned result class and original source owners.
        Polynomial coefficients with nonzero constant determinant use the same
        bounded source checks, without conditional parameter divisions.
        """
        from ._pseudoinverse import _needs_gaussian, _polynomial_rhs, solve_exact
        from ._row_reduction import _selected

        if (any(type(self) is cls for cls in (SparseMatrix, ImmutableSparseMatrix))
                and any(type(b) is cls for cls in
                        (Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix))
                and (_selected(self) or _selected(b)
                     or _needs_gaussian(self) and _polynomial_rhs(self, _active_callback_session())
                     or _needs_gaussian(b) and _polynomial_rhs(b, _active_callback_session()))):
            return solve_exact(self, b)
        # SparseMatrix.solve and LUsolve have different rectangular contracts
        # in the pinned profile. The native solve also serves LUsolve below.
        if self.rows < self.cols:
            raise ValueError("Under-determined system.")
        if self.rows > self.cols:
            raise ValueError(
                "For over-determined system, M, having more rows than columns, "
                "try M.solve_least_squares(rhs)."
            )
        if isinstance(b, SparseMatrix):
            sparse_rhs = b
        elif isinstance(b, Matrix):
            sparse_rhs = b.to_sparse()
        elif not hasattr(b, "to_dense"):
            sparse_rhs = SparseMatrix(Matrix(b))
        else:
            sparse_rhs = SparseMatrix(b.to_dense())
        if self._native.is_exact_rational and sparse_rhs._native.is_exact_rational:
            solution = self._native.solve(sparse_rhs._native)
            if (type(self) is SparseMatrix
                    and any(type(b) is cls for cls in
                            (Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix))):
                return _checked_sparse_lift(solution, type(b))
            return self._new(solution)
        return self._new(self.to_dense().solve(sparse_rhs.to_dense()))

    def LUdecomposition(self, iszerofunc=None, simpfunc=None, rankcheck=False):
        """Return exact sparse LU factors and their ordered row-swap list."""
        from ._lu import lu_decomposition

        return lu_decomposition(self, iszerofunc=iszerofunc,
                                simpfunc=simpfunc, rankcheck=rankcheck)

    def lu(self):
        """Return checked sparse ``(P, L, U)`` factors over exact Q(i)."""
        from ._lu import lu_decomposition

        return lu_decomposition(self, permutation_matrix=True)

    def QRdecomposition(self):
        """Return checked sparse thin QR factors over exact Q(i).

        Q has Hermitian-orthonormal columns and R retains every original
        column, including dependent ones. Both factors preserve this class,
        with shapes (rows, rank) and (rank, columns). Original sparse storage
        is admitted before a bounded dense computation through 32 axes and
        4096-bit rational components; active requests share one budget.
        """
        from ._qr import gaussian_qr

        return gaussian_qr(self)

    def qr(self):
        return self.QRdecomposition()

    def LDLdecomposition(self, hermitian=True):
        """Return checked positive-definite Q(i) Hermitian factors through 32 axes."""
        from ._hermitian import decomposition_if_needed

        result = decomposition_if_needed(self, hermitian=hermitian)
        if result is None:
            raise NotImplementedError(
                "sparse LDL requires closed exact Hermitian entries and hermitian=True")
        return result

    def ldl(self, hermitian=True):
        return self.LDLdecomposition(hermitian=hermitian)

    def cholesky(self, hermitian=True):
        """Return the checked positive-diagonal Hermitian Cholesky factor."""
        from ._hermitian import decomposition_if_needed

        result = decomposition_if_needed(self, cholesky=True, hermitian=hermitian)
        if result is None:
            raise NotImplementedError(
                "sparse Cholesky requires closed exact Hermitian entries and hermitian=True")
        return result

    def LDLsolve(self, rhs):
        """Solve a full-column-rank exact system, minimizing tall residuals.

        Square systems return the unique exact solution. Tall systems use
        the checked Hermitian normal equations, including complex RHS data.
        Results retain this coefficient class; deficient rank is refused.
        """
        from ._factor_solve import solve

        return solve(self, rhs)

    def cholesky_solve(self, rhs):
        """Return the unique exact Hermitian least-squares solution.

        The coefficient matrix may be square or tall and need not itself
        be Hermitian or positive definite. Closed Q(i) data and active
        requests use the source-bound checker through 32 axes.
        """
        from ._factor_solve import solve

        return solve(self, rhs)

    def LUsolve(self, b: Any):
        """Solve a square or consistent tall exact system, keeping RHS class.

        Closed rational inputs use checked sparse elimination without a dense
        intermediate. Underdetermined, inconsistent, and rank-deficient
        systems are refused; no arbitrary free parameters are introduced.
        Original Q(i) coefficient/RHS sources use the bounded checked unique
        solve through 32 axes, sharing the active request through publication.
        """
        if not any(type(self) is cls for cls in (SparseMatrix, ImmutableSparseMatrix)):
            raise NotImplementedError("custom matrix subclasses require a supervised override lane")
        rhs_sparse = any(type(b) is cls for cls in (SparseMatrix, ImmutableSparseMatrix))
        if not rhs_sparse and not any(type(b) is cls for cls in (Matrix, ImmutableDenseMatrix)):
            raise TypeError("LUsolve requires a built-in Matrix right-hand side")
        from ._pseudoinverse import _needs_gaussian, _polynomial_rhs, solve_exact
        from ._row_reduction import _selected

        if (_selected(self) or _selected(b)
                or _needs_gaussian(self) and _polynomial_rhs(self, _active_callback_session())
                or _needs_gaussian(b) and _polynomial_rhs(b, _active_callback_session())):
            return solve_exact(self, b, lu=True)
        left = _rational_source_snapshot(self, context="sparse LUsolve")
        right = _rational_source_snapshot(b, dense=not rhs_sparse, context="sparse LUsolve")
        if left is None or right is None:
            # Preserve the existing bounded square symbolic lane. Rectangular
            # symbolic pivots require a separate supervised solve contract.
            if self.rows != self.cols:
                raise NotImplementedError("rectangular sparse LUsolve requires exact rational entries")
            result = self.solve(b)
            return type(b)(result) if rhs_sparse else type(b)(result.to_dense())
        coefficients, source_snapshot = left
        rhs, rhs_snapshot = right
        rows, unknowns = source_snapshot[4]
        rhs_rows, _ = rhs_snapshot[4]
        if rows != rhs_rows:
            raise ValueError("The matrices have incompatible number of rows")
        if rows < unknowns:
            raise NotImplementedError("Underdetermined systems not supported.")
        if not rhs_sparse:
            rhs = _SOLVE_DENSE_MEMBERS["to_sparse"](rhs)
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        solution = _REDUCTION_NATIVE_MEMBERS["solve"](coefficients, rhs)
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        result = _checked_sparse_lift(solution, type(b))
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        return result

    def solve_least_squares(self, rhs, method="LDL"):
        """Minimize exact residuals, using Hermitian products for complex data.

        LDL and CH use the checked rational normal-equation lane and require
        full column rank. They preserve the RHS class for mutable coefficients
        and return immutable sparse results for immutable coefficients. PINV
        returns the complete checked family, including deficient rank, using
        pinv_solve's fresh parameters and pinned class promotion. Rational
        coefficient storage stays sparse. Exact Q(i) inputs use the bounded
        32-axis dense checker after original-source admission.
        """
        if type(method) is not str:
            raise TypeError("least-squares method must be a string")
        if method == "PINV":
            return _sparse_pinv_solve(self, rhs)
        if method not in ("LDL", "CH"):
            raise NotImplementedError("sparse least squares supports LDL, CH and PINV methods")
        if not any(type(self) is cls for cls in (SparseMatrix, ImmutableSparseMatrix)):
            raise NotImplementedError("custom matrix subclasses require a supervised override lane")
        rhs_sparse = any(type(rhs) is cls for cls in (SparseMatrix, ImmutableSparseMatrix))
        if not rhs_sparse and not any(type(rhs) is cls for cls in (Matrix, ImmutableDenseMatrix)):
            raise TypeError("solve_least_squares requires a built-in Matrix right-hand side")
        from . import _pseudoinverse as _exact

        if _exact._needs_gaussian(self) or _exact._needs_gaussian(rhs):
            return _exact.solve_least_squares(self, rhs)
        left = _rational_source_snapshot(self, context="sparse least squares")
        right = _rational_source_snapshot(rhs, dense=not rhs_sparse, context="sparse least squares")
        if left is None or right is None:
            raise ValueError("sparse least squares supports exact rational entries only")
        coefficients, source_snapshot = left
        rhs_native, rhs_snapshot = right
        rows, unknowns = source_snapshot[4]
        rhs_rows, rhs_columns = rhs_snapshot[4]
        if rows != rhs_rows:
            raise ValueError("The matrices have incompatible number of rows")
        if not rhs_sparse:
            rhs_native = _SOLVE_DENSE_MEMBERS["to_sparse"](rhs_native)
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        solution = _REDUCTION_NATIVE_MEMBERS["solve_least_squares"](coefficients, rhs_native)
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        if (_REDUCTION_NATIVE_MEMBERS["shape"].__get__(solution, _NativeSparseMatrix)
                != (unknowns, rhs_columns)):
            raise RuntimeError("native sparse least-squares result has an invalid shape")
        result_class = ImmutableSparseMatrix if type(self) is ImmutableSparseMatrix else type(rhs)
        result = _checked_sparse_lift(solution, result_class)
        _check_rational_source(source_snapshot)
        _check_rational_source(rhs_snapshot)
        return result

    def gauss_jordan_solve(self, B, freevar=False):
        """Return the complete checked exact-rational family, retaining sparsity.

        All right-hand sides share one elimination and one complete nullspace.
        The solution and parameter matrices retain this coefficient class;
        each RHS receives its own independent row-major tau parameters.
        """
        return _checked_gauss_jordan_solve(self, B, freevar)

    def pinv(self, method="RD"):
        """Return a checked exact Moore-Penrose pseudoinverse.

        Rational sparse rank decomposition and four independent Penrose
        checks support singular and rectangular matrices without dense
        coefficient storage. RD returns a mutable dense result for a nonzero
        mutable rational matrix and an immutable sparse result for immutable
        input. A zero matrix retains its sparse class. Exact
        Q(i) inputs use a bounded 32-axis dense checker and retain their
        original sparse class; no sparse scaling claim applies to that lane.
        """
        if not any(type(self) is cls for cls in (SparseMatrix, ImmutableSparseMatrix)):
            raise NotImplementedError("custom matrix subclasses require a supervised override lane")
        from . import _pseudoinverse as _exact

        if _exact._needs_gaussian(self):
            return _exact.sparse_pseudoinverse(self, method)
        captured = _rational_source_snapshot(self, context="sparse pseudoinverse")
        if captured is None:
            raise ValueError("sparse pseudoinverse supports exact rational entries only")
        coefficients, source_snapshot = captured
        is_zero = _REDUCTION_NATIVE_MEMBERS["nnz"].__get__(coefficients, _NativeSparseMatrix) == 0
        # The upstream zero-matrix case precedes method selection, including
        # for zero-dimensional matrices. Avoid inspecting a supplied method
        # object in that case.
        if not is_zero:
            if type(method) is not str:
                raise ValueError("invalid pinv method")
            if method == "ED":
                raise NotImplementedError("sparse pseudoinverse currently supports the RD method")
            if method != "RD":
                raise ValueError(f"invalid pinv method {method!r}")
        _check_rational_source(source_snapshot)
        inverse = _REDUCTION_NATIVE_MEMBERS["pinv"](coefficients)
        _check_rational_source(source_snapshot)
        rows, columns = source_snapshot[4]
        if (_REDUCTION_NATIVE_MEMBERS["shape"].__get__(inverse, _NativeSparseMatrix)
                != (columns, rows)):
            raise RuntimeError("native sparse pseudoinverse has an invalid shape")
        result_class = type(self) if is_zero or type(self) is ImmutableSparseMatrix else Matrix
        result = _checked_sparse_lift(inverse, result_class)
        _check_rational_source(source_snapshot)
        return result

    def pinv_solve(self, B, arbitrary_matrix=None):
        """Return every exact least-squares minimizer as X0 + N*W.

        The minimum-norm particular and full kernel projector are checked
        independently against the original sparse A and B. A zero supplied W
        selects the minimum-norm solution; otherwise fresh Dummy parameters
        follow the pinned transposed-grid ordering. All four built-in dense
        and sparse RHS/parameter classes are supported with pinned promotion.

        Rational coefficients and proof products stay sparse within the native
        bounds. Exact Q(i) inputs enter a bounded dense checker through 32 axes
        after each original source has been admitted.
        Parameter forests admit at most 4096 nodes and depth 64, and projection
        admits at most one million stored scalar products. Undefined original
        parameters are rejected even when the projector would erase them.
        """
        return _sparse_pinv_solve(self, B, arbitrary_matrix)

    def rref(self, iszerofunc=None, simplify=False, pivots=True, normalize_last=True):
        """Checked rational reduction, with the profile's dense final result.

        The elimination stays sparse. SymPy 1.14 returns a mutable dense RREF
        for rational sparse inputs, even when the input is immutable; only
        that final representation is subject to the dense storage bound.
        """
        _reduction_options(iszerofunc, simplify)
        if type(pivots) is not bool or type(normalize_last) is not bool:
            raise TypeError("pivots and normalize_last must be bool values")
        from ._row_reduction import reduction_if_needed

        complex_result = reduction_if_needed(self, "rref", simplify=simplify)
        if complex_result is not None:
            return complex_result if pivots else complex_result[0]
        checked = _checked_sparse_reduction(self, "rref")
        if checked is not None:
            reduced, pivot_columns = checked
            result = _checked_sparse_lift(reduced, Matrix)
        else:
            reduced, pivot_columns = self.to_dense().rref(
                simplify=simplify, normalize_last=normalize_last,
            )
            # Nonrational inputs use the existing bounded symbolic lane and
            # retain their sparse mutable/immutable class, as in the profile.
            result = self._new(reduced.to_sparse())
        return (result, tuple(pivot_columns)) if pivots else result

    def rank(self, iszerofunc=None, simplify=False):
        """Return exact rational rank without materializing implicit zeros."""
        _reduction_options(iszerofunc, simplify)
        from ._row_reduction import reduction_if_needed

        checked = reduction_if_needed(self, "rank", simplify=simplify)
        if checked is not None:
            return checked
        checked = _checked_sparse_reduction(self, "rank")
        return self.to_dense().rank() if checked is None else checked

    def nullspace(self, simplify=False, iszerofunc=None):
        """Return a complete sparse basis in increasing free-column order."""
        _reduction_options(iszerofunc, simplify)
        from ._row_reduction import reduction_if_needed

        checked = reduction_if_needed(self, "nullspace", simplify=simplify)
        if checked is not None:
            return checked
        checked = _checked_sparse_reduction(self, "nullspace")
        if checked is not None:
            return [_checked_sparse_lift(vector, type(self)) for vector in checked]
        return [self._new(vector.to_sparse()) for vector in self.to_dense().nullspace()]

    def columnspace(self, simplify=False):
        """Return original sparse pivot columns, retaining this matrix class."""
        _reduction_options(simplify=simplify)
        checked = _checked_sparse_reduction(self, "columnspace")
        if checked is not None:
            return [_checked_sparse_lift(vector, type(self)) for vector in checked]
        return [self._new(vector.to_sparse()) for vector in self.to_dense().columnspace()]

    colspace = columnspace

    def _finish_structure(self, rows, cols, entries, native_only, snapshot):
        _check_structural_sources(snapshot)
        if native_only:
            result = self._new(_NativeSparseMatrix(rows, cols, entries))
        else:
            result = self._finish_operation(rows, cols, entries, snapshot[0])
        _check_structural_sources(snapshot)
        return result

    def _extract_structure(self, rows, cols, snapshot, *, scalar=False, sliced=False):
        source_rows, source_cols = snapshot[0][0][4]
        selected_rows = _SparseAxisSelection(rows, source_rows, scalar=scalar, sliced=sliced)
        selected_cols = _SparseAxisSelection(cols, source_cols, scalar=scalar, sliced=sliced)
        _check_structural_sources(snapshot)
        shape = _sparse_dimensions(selected_rows.size, selected_cols.size)
        entries, native_only = _structural_entries(self)
        _check_structural_sources(snapshot)
        count = 0
        for row, col in entries:
            count += len(selected_rows.positions(row))*len(selected_cols.positions(col))
            if count > _MAX_SPARSE_ENTRIES:
                raise ValueError("sparse selection exceeds the stored-entry limit")
        result = {}
        for (row, col), value in entries.items():
            for output_row in selected_rows.positions(row):
                for output_col in selected_cols.positions(col):
                    result[(output_row, output_col)] = value
        return self._finish_structure(*shape, result, native_only, snapshot)

    def col(self, j: int) -> "SparseMatrix":
        return self._extract_structure(slice(None), j, _structural_sources(self),
                                       scalar=True, sliced=True)

    def row(self, i: int) -> "SparseMatrix":
        return self._extract_structure(i, slice(None), _structural_sources(self),
                                       scalar=True, sliced=True)

    def _join_structure(self, other, *, horizontal):
        if not isinstance(other, (SparseMatrix, Matrix)):
            raise TypeError("sparse joins require a Matrix")
        snapshot = _structural_sources(self, other)
        left_rows, left_cols = snapshot[0][0][4]
        right_rows, right_cols = snapshot[0][1][4]
        if horizontal:
            if left_cols == 0:
                left_rows = right_rows
            if left_rows != right_rows:
                raise ValueError(
                    f"Shape mismatch for row_join: {left_rows} vs {right_rows} rows"
                )
            shape = _sparse_dimensions(left_rows, left_cols + right_cols)
        else:
            if left_rows == 0:
                left_cols = right_cols
            if left_cols != right_cols:
                raise ValueError(
                    f"Shape mismatch for col_join: {left_cols} vs {right_cols} columns"
                )
            shape = _sparse_dimensions(left_rows + right_rows, left_cols)
        left, left_native = _structural_entries(self)
        right, right_native = _structural_entries(other)
        _check_structural_sources(snapshot)
        if len(left) + len(right) > _MAX_SPARSE_ENTRIES:
            raise ValueError("sparse join exceeds the stored-entry limit")
        # An empty retained side carries no scalar owner that needs lifting.
        native_only = (left_native or not left) and (right_native or not right)
        if not native_only:
            if left_native:
                left = _lift_structural_entries(left)
            if right_native:
                right = _lift_structural_entries(right)
        result = dict(left)
        for (row, col), value in right.items():
            coordinate = (row, col + left_cols) if horizontal else (row + left_rows, col)
            result[coordinate] = value
        return self._finish_structure(*shape, result, native_only, snapshot)

    def col_join(self, other: Any) -> "SparseMatrix":
        """Stack stored rows, preserving this class and every scalar owner."""
        return self._join_structure(other, horizontal=False)

    def row_join(self, other: Any) -> "SparseMatrix":
        """Join stored columns without materializing either sparse rectangle."""
        return self._join_structure(other, horizontal=True)

    def extract(self, rowsList: Any, colsList: Any) -> "SparseMatrix":
        """Select ordered, repeated or boolean-mask axes using stored cells."""
        return self._extract_structure(rowsList, colsList, _structural_sources(self))


    def _insert_structure(self, position, other, *, horizontal):
        if not isinstance(other, (SparseMatrix, Matrix)):
            raise TypeError("sparse insertion requires a Matrix")
        snapshot = _structural_sources(self, other)
        left_rows, left_cols = snapshot[0][0][4]
        right_rows, right_cols = snapshot[0][1][4]
        # The pinned contract copies the RHS for either zero left axis and
        # does not inspect the position or require matching dimensions.
        if left_rows == 0 or left_cols == 0:
            right, native_only = _structural_entries(other)
            return self._finish_structure(
                right_rows, right_cols, right, native_only, snapshot,
            )
        try:
            if isinstance(position, bool):
                raise TypeError
            position = _structural_integer(position)
        except TypeError:
            raise ValueError("insertion position must be an integer") from None
        _check_structural_sources(snapshot)
        extent = left_cols if horizontal else left_rows
        if position < 0:
            position += extent
        position = min(extent, max(0, position))
        if horizontal:
            if left_rows != right_rows:
                raise ValueError(
                    f"Shape mismatch for col_insert: {left_rows} vs {right_rows} rows"
                )
            shape = _sparse_dimensions(left_rows, left_cols + right_cols)
        else:
            if left_cols != right_cols:
                raise ValueError(
                    f"Shape mismatch for row_insert: {left_cols} vs {right_cols} columns"
                )
            shape = _sparse_dimensions(left_rows + right_rows, left_cols)
        left, left_native = _structural_entries(self)
        right, right_native = _structural_entries(other)
        _check_structural_sources(snapshot)
        if len(left) + len(right) > _MAX_SPARSE_ENTRIES:
            raise ValueError("sparse insertion exceeds the stored-entry limit")
        native_only = (left_native or not left) and (right_native or not right)
        if not native_only:
            if left_native:
                left = _lift_structural_entries(left)
            if right_native:
                right = _lift_structural_entries(right)
        result = {}
        for (row, col), value in left.items():
            if horizontal:
                coordinate = (row, col + right_cols if col >= position else col)
            else:
                coordinate = (row + right_rows if row >= position else row, col)
            result[coordinate] = value
        for (row, col), value in right.items():
            coordinate = (row, col + position) if horizontal else (row + position, col)
            result[coordinate] = value
        return self._finish_structure(*shape, result, native_only, snapshot)

    def row_insert(self, pos, other):
        """Insert stored rows at a clamped position, retaining this class."""
        return self._insert_structure(pos, other, horizontal=False)

    def col_insert(self, pos, other):
        """Insert stored columns without scanning the sparse rectangle."""
        return self._insert_structure(pos, other, horizontal=True)

    @classmethod
    def hstack(cls, *args):
        """Assemble columns with the first operand's class and scalar owners."""
        return _stack_structure(cls, args, horizontal=True)

    @classmethod
    def vstack(cls, *args):
        """Assemble rows with the first operand's class and scalar owners."""
        return _stack_structure(cls, args, horizontal=False)

    def copy(self) -> "SparseMatrix":
        return self._new(self)

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        result = self.copy()
        memo[id(self)] = result
        return result

    def __reduce__(self):
        return type(self), (self.rows, self.cols, self.todok())

    def evalf(self, n: int = 15, **options: Any) -> "SparseMatrix":
        from ..core import N

        return self.applyfunc(lambda value: N(value, n, **options))

    n = evalf

    @property
    def free_symbols(self) -> Any:
        sources = _capture_sources(self)
        symbols = set()
        for value in self._operation_entries().values():
            symbols.update(value.free_symbols)
            _check_sources(sources)
        return symbols

    def subs(self, *args: Any, **kwargs: Any) -> "SparseMatrix":
        return self.applyfunc(lambda value: value.subs(*args, **kwargs))

    def applyfunc(self, f: Any) -> "SparseMatrix":
        """Apply f to stored cells in insertion order, keeping implicit zeros.

        This follows the sparse callback contract even when f(0) is nonzero:
        no invocation is made for an absent coordinate.
        """
        if not callable(f):
            raise TypeError("applyfunc requires a callable")
        sources = _capture_sources(self)
        rows, cols = self.shape
        entries = self._operation_entries()
        result = {}
        for coordinate, value in entries.items():
            result[coordinate] = _checked_entry(f(value), sources)
        return self._finish_operation(rows, cols, result, sources)

    def simplify(self) -> "SparseMatrix":
        from ..core import simplify

        return self.applyfunc(simplify)

    def diff(self, *args: Any) -> "SparseMatrix":
        from ..core import diff

        return self.applyfunc(lambda value: diff(value, *args))

    def integrate(self, *args: Any) -> "SparseMatrix":
        from ..integrals import integrate

        return self.applyfunc(lambda value: integrate(value, *args))

    def jacobian(self, X) -> "SparseMatrix":
        """Differentiate a vector using stored cells and supervised scalar rules."""
        from ..core import diff

        if self.rows != 1 and self.cols != 1:
            raise TypeError("self must be a row or a column matrix")
        sources = _capture_sources(self)
        if isinstance(X, (Matrix, SparseMatrix)):
            xrows, xcols = X.shape
            sources += _capture_sources(X)
            if xrows != 1 and xcols != 1:
                raise TypeError("X must be a row or a column matrix")
            variable_count = xrows*xcols
            if variable_count > _MAX_SPARSE_ENTRIES:
                raise ValueError("sparse Jacobian variable count exceeds the stored-entry limit")
            if (self.nnz + 1)*variable_count > _MAX_SPARSE_PRODUCTS:
                raise ValueError("sparse Jacobian exceeds the differentiation work limit")
            if isinstance(X, SparseMatrix):
                values = X._operation_entries()
                raw_variables = tuple(values.get(divmod(index, xcols), _ZERO)
                                      for index in range(variable_count))
            elif X._surface is not None:
                raw_variables = tuple(X._surface)
            else:
                native_values = tuple(X._native_storage[index]
                                      for index in range(variable_count))
                for value in native_values:
                    _admit_native_cell(value)
                raw_variables = tuple(_wrap(value) for value in native_values)
        elif isinstance(X, (list, tuple)):
            if not X:
                raise TypeError("X must be a row or a column matrix")
            if isinstance(X[0], (list, tuple)):
                xrows, xcols = len(X), len(X[0])
                if xrows != 1 and xcols != 1:
                    raise TypeError("X must be a row or a column matrix")
                variable_count = xrows*xcols
                if variable_count > _MAX_SPARSE_ENTRIES:
                    raise ValueError("sparse Jacobian variable count exceeds the stored-entry limit")
                if any(not isinstance(row, (list, tuple)) or len(row) != xcols for row in X):
                    raise ValueError("Row length mismatch in Jacobian variables")
                raw_variables = tuple(value for row in X for value in row)
            else:
                variable_count = len(X)
                if variable_count > _MAX_SPARSE_ENTRIES:
                    raise ValueError("sparse Jacobian variable count exceeds the stored-entry limit")
                raw_variables = tuple(X)
            if (self.nnz + 1)*variable_count > _MAX_SPARSE_PRODUCTS:
                raise ValueError("sparse Jacobian exceeds the differentiation work limit")
        else:
            raise TypeError("X must be a row or a column matrix")

        variables = tuple(_checked_entry(value, sources) for value in raw_variables)
        # Implicit zero residuals still require valid differentiation targets.
        # Use the scalar protocol, including Function/Derivative coordinates,
        # even when this sparse vector has no stored residual expressions.
        for variable in variables:
            _checked_entry(diff(_ZERO, variable), sources)
        rows, cols = _sparse_dimensions(self.rows*self.cols, len(variables))
        entries = self._operation_entries()
        result = {}
        # Jacobian construction visits logical residual rows, unlike applyfunc's
        # insertion-order traversal. Missing residuals have only zero partials.
        for (row, col), value in sorted(entries.items()):
            output_row = row*self.cols + col
            for output_col, variable in enumerate(variables):
                derivative = _checked_entry(diff(value, variable), sources)
                if not _is_exact_zero(derivative):
                    result[(output_row, output_col)] = derivative
                    _stored_entries(result)
        return self._finish_operation(rows, cols, result, sources)

    def todok(self) -> Dict[Tuple[int, int], Any]:
        """Copy stored coordinates only, preserving each actual surface object."""
        if self._surface is not None:
            return dict(self._surface)
        return {coordinate: _wrap(value) for coordinate, value in self._native_storage.todok().items()}

    def __len__(self) -> int:
        return self.rows*self.cols

    def _coordinate(self, key):
        sources = _capture_sources(self)
        rows, cols = sources[0][4]
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Matrix index must be a 2-tuple (row, col)")
            row = _structural_index(key[0], rows)
            col = _structural_index(key[1], cols)
        else:
            position = _structural_integer(key)
            if position < 0:
                position += rows*cols
            if not 0 <= position < rows*cols:
                raise IndexError("Matrix index out of bounds")
            row, col = divmod(position, cols)
        _check_sources(sources)
        return row, col

    def __getitem__(self, key: Any) -> Any:
        key_type = type(key)
        plain = key_type is int or key_type is bool
        if key_type is tuple:
            plain = len(key) == 2 and all(
                type(axis) is int or type(axis) is bool for axis in key
            )
        # Even isinstance may inspect a supplied __class__ property. Only
        # exact builtin scalar keys can precede the original-source snapshot.
        snapshot = None if plain else _structural_sources(self)
        if isinstance(key, slice):
            rows, cols = snapshot[0][0][4]
            indices = _structural_slice(key, rows*cols)
            _check_structural_sources(snapshot)
            if _range_count(indices) > _MAX_SPARSE_ENTRIES:
                raise ValueError("sparse flat slice exceeds the stored-entry limit")
            entries, native_only = _structural_entries(self)
            _check_structural_sources(snapshot)
            if native_only:
                selected = {coordinate: value for coordinate, value in entries.items()
                            if coordinate[0]*cols + coordinate[1] in indices}
                entries = _lift_structural_entries(selected)
            result = [entries.get(divmod(index, cols), _ZERO) for index in indices]
            _check_structural_sources(snapshot)
            return result
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Matrix index must be a 2-tuple (row, col)")
            if snapshot is not None:
                selected = any(isinstance(axis, slice) or _structural_sequence(axis)
                               for axis in key)
                _check_structural_sources(snapshot)
                if selected:
                    return self._extract_structure(*key, snapshot, scalar=True, sliced=True)
        if snapshot is not None:
            _check_structural_sources(snapshot)
        sources = _capture_sources(self)
        coordinate = self._coordinate(key)
        if snapshot is not None:
            _check_structural_sources(snapshot)
        if self._surface is not None:
            result = self._surface.get(coordinate, _ZERO)
        else:
            result = _sparse_entry(self._native_storage[coordinate])
        _check_sources(sources)
        if snapshot is not None:
            _check_structural_sources(snapshot)
        return result

    def __setitem__(self, key: Any, value: Any) -> None:
        snapshot = _structural_sources(self)
        coordinate = self._coordinate(key)
        _check_structural_sources(snapshot)
        entries = self._operation_entries()
        _check_structural_sources(snapshot)
        entries[coordinate] = value
        self._install_surface(
            *snapshot[0][0][4], entries, mutate=True,
            expected_sources=snapshot[0], expected_structure=snapshot,
        )

    def _native_algebra(self, other):
        if self._native_storage is None or other._native_storage is None:
            return False
        # Preserve native-only provenance and the established exact rational
        # fast paths. Other retained cells keep their original surface objects.
        return (self._surface is None and other._surface is None
                or self._native_storage.is_exact_rational
                and other._native_storage.is_exact_rational
                and all(matrix._surface is None or not _cells_have_decimal(matrix._surface.values())
                        for matrix in (self, other)))

    def _combine(self, other, subtract=False):
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        cls = self._algebra_class(other)
        if self._native_algebra(other):
            result = (self._native_storage - other._native_storage if subtract
                      else self._native_storage + other._native_storage)
            return cls(result)
        sources = _capture_sources(self, other)
        left, right = self._operation_entries(), other._operation_entries()
        _stored_entries(left.keys() | right.keys())
        result = dict(left)
        for coordinate, value in right.items():
            if coordinate in left:
                value = left[coordinate] - value if subtract else left[coordinate] + value
            elif subtract:
                value = -value
            result[coordinate] = _checked_entry(value, sources)
        return self._finish_operation(self.rows, self.cols, result, sources, cls)

    def __add__(self, other: Any) -> "SparseMatrix":
        from .expressions import MatrixExpr, MatAdd

        if isinstance(other, MatrixExpr):
            return MatAdd(self, other, evaluate=True)
        if isinstance(other, SparseMatrix):
            return self._combine(other)
        if isinstance(other, Matrix):
            if ((type(self) is SparseMatrix or type(self) is ImmutableSparseMatrix)
                    and (type(other) is Matrix or type(other) is ImmutableDenseMatrix)):
                from ._mixed_products import combine

                return combine(self, other)
            return self.to_dense() + other
        raise TypeError(f"Cannot add SparseMatrix and {type(other)}")

    def __sub__(self, other: Any) -> "SparseMatrix":
        from .expressions import MatrixExpr, MatAdd

        if isinstance(other, MatrixExpr):
            return MatAdd(self, -other, evaluate=True)
        if isinstance(other, SparseMatrix):
            return self._combine(other, subtract=True)
        if isinstance(other, Matrix):
            if ((type(self) is SparseMatrix or type(self) is ImmutableSparseMatrix)
                    and (type(other) is Matrix or type(other) is ImmutableDenseMatrix)):
                from ._mixed_products import combine

                return combine(self, other, subtract=True)
            return self.to_dense() - other
        raise TypeError(f"Cannot subtract {type(other)} from SparseMatrix")

    def __neg__(self) -> "SparseMatrix":
        return self * -1

    def __matmul__(self, other: Any) -> Any:
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(self, other, evaluate=True)
        if isinstance(other, Matrix):
            from ._mixed_products import matmul

            return matmul(self, other)
        if not isinstance(other, SparseMatrix):
            raise TypeError(f"Cannot matmul SparseMatrix and {type(other)}")
        if self.cols != other.rows:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        cls = self._algebra_class(other)
        if self._native_algebra(other):
            return cls(self._native_storage @ other._native_storage)
        sources = _capture_sources(self, other)
        rows, cols = _sparse_dimensions(self.rows, other.cols)
        left, right = self._operation_entries(), other._operation_entries()
        right_rows = {}
        for (row, col), value in right.items():
            right_rows.setdefault(row, []).append((col, value))
        work = sum(len(right_rows.get(inner, ())) for _, inner in left)
        if work > _MAX_SPARSE_PRODUCTS:
            raise ValueError("sparse multiplication exceeds the term-product limit")

        # Bound both work and potential output fill before any scalar operator.
        terms = {}
        for row, inner in left:
            for col, _ in right_rows.get(inner, ()):
                terms.setdefault((row, col), [])
                _stored_entries(terms)
        # A missing factor may be dropped only if it annihilates the actual
        # decimal-bearing expression. Count occupied inner-axis slots instead
        # of visiting the potentially enormous rectangle of implicit zeros.
        if (len(right) < other.rows*other.cols or len(left) < self.rows*self.cols) and (
                _cells_have_decimal(left.values()) or _cells_have_decimal(right.values())):
            from ._mixed_products import _require_zero_product

            if len(right) < other.rows*other.cols:
                for (_, inner), value in left.items():
                    if len(right_rows.get(inner, ())) < cols:
                        _require_zero_product(value, raw=False, zero_left=False)
                        _check_sources(sources)
            if len(left) < self.rows*self.cols:
                left_columns = {}
                for _, inner in left:
                    left_columns[inner] = left_columns.get(inner, 0) + 1
                for (inner, _), value in right.items():
                    if left_columns.get(inner, 0) < rows:
                        _require_zero_product(value, raw=False, zero_left=True)
                        _check_sources(sources)
        for (row, inner), left_value in left.items():
            for col, right_value in right_rows.get(inner, ()):
                terms[(row, col)].append(_checked_entry(left_value*right_value, sources))

        from ..core import Add

        result = {coordinate: _checked_entry(Add(*values), sources)
                  for coordinate, values in terms.items()}
        return self._finish_operation(rows, cols, result, sources, cls)

    def _scale(self, other, *, left=False):
        from ..core._opaque_arithmetic import contains_opaque

        sources = _capture_sources(self)
        scalar = _checked_entry(other, sources)
        retained_scalar = _cells_have_decimal((scalar,))
        if retained_scalar and self.nnz < self.rows*self.cols:
            # An implicit cell cannot store a held or indeterminate product.
            # Probe one original zero without visiting the dense rectangle.
            _require_decimal_zero_product(scalar, zero_left=not left)
        if not retained_scalar and not contains_opaque(scalar):
            native_scalar = _native_expr(scalar)
            if (self._native_storage is not None
                    and (self._surface is None
                         or self._native_storage.is_exact_rational
                         and not _cells_have_decimal(self._surface.values())
                         and (native_scalar.is_integer or native_scalar.is_rational))):
                return self._new(self._native_storage*native_scalar)
            if self.nnz < self.rows*self.cols:
                # Preserve the native refusal for indeterminate implicit
                # zero products such as 0*oo, with a constant-size probe.
                _NativeSparseMatrix.zeros(1, 1)*native_scalar
        result = {}
        for coordinate, value in self._operation_entries().items():
            product = scalar*value if left else value*scalar
            result[coordinate] = _checked_entry(product, sources)
        return self._finish_operation(self.rows, self.cols, result, sources)

    def __mul__(self, other: Any) -> Any:
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(self, other, evaluate=True)
        if isinstance(other, (SparseMatrix, Matrix)):
            return self.__matmul__(other)
        if isinstance(other, (Expr, Basic, int, float)):
            return self._scale(other)
        raise TypeError(f"Cannot multiply SparseMatrix and {type(other)}")

    def __rmul__(self, other: Any) -> Any:
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(other, self, evaluate=True)
        if isinstance(other, (Expr, Basic, int, float)):
            return self._scale(other, left=True)
        if isinstance(other, (SparseMatrix, Matrix)):
            return other.__matmul__(self)
        raise TypeError(f"Cannot multiply {type(other)} and SparseMatrix")

    def __pow__(self, n):
        """Checked exact Q(i) integer powers through dimension 32.

        Zero and negative powers retain original source admission. The bounded
        dense native view is created only after the sparse source is admitted.
        """
        from ._power import power

        return power(self, n)

    @classmethod
    def eye(cls, n: int) -> "SparseMatrix":
        return cls(_NativeSparseMatrix.eye(int(n)))

    @classmethod
    def zeros(cls, r: int, c: Any = None) -> "SparseMatrix":
        if c is None:
            c = r
        rows, cols = _sparse_dimensions(r, c)
        return cls(_NativeSparseMatrix.zeros(rows, cols))

    @classmethod
    def ones(cls, r: int, c: Any = None) -> "SparseMatrix":
        if c is None:
            c = r
        rows, cols = _sparse_dimensions(r, c)
        if rows*cols > _MAX_SPARSE_ENTRIES:
            raise ValueError("sparse matrix exceeds the stored-entry limit")
        return cls(rows, cols, [1] * (rows*cols))

    def __repr__(self) -> str:
        return f"SparseMatrix({self.rows}, {self.cols}, {self.todok()})"

    def __str__(self) -> str:
        return self.__repr__()

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, SparseMatrix):
            if self.shape != other.shape:
                return False
            left, right = self.todok(), other.todok()
            return all(left.get(key, _ZERO) == right.get(key, _ZERO) for key in left.keys() | right.keys())
        if isinstance(other, MatrixBase):
            if isinstance(other, Matrix):
                from ._mixed_products import equal

                return equal(self, other)
            if hasattr(other, "to_dense"):
                return self.to_dense() == other.to_dense()
            return self.to_dense() == other
        return False


class ImmutableSparseMatrix(SparseMatrix):
    """Immutable sparse snapshot retaining the original symbolic objects."""

    def __init__(self, *args):
        if hasattr(self, "_matrix_shape"):
            raise TypeError("Cannot reinitialize an immutable matrix")
        super().__init__(*args)

    def __setitem__(self, key, value):
        raise TypeError("Cannot set an item on an immutable matrix")

    def __hash__(self):
        entries = self._native_storage.todok() if self._native_storage is not None else self._surface
        return hash((self.shape, tuple((r, c, value) for (r, c), value in sorted(entries.items()))))

    def copy(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def as_immutable(self):
        return self


MutableSparseMatrix = SparseMatrix

__all__ = ["MutableSparseMatrix", "SparseMatrix", "ImmutableSparseMatrix"]

# Capture complete result layouts after both sparse classes exist. Checked
# results bypass _new and constructor dispatch; changed construction hooks
# are refused instead of being silently invoked or discarded.
_REDUCTION_RESULT_LAYOUTS = tuple(
    (cls, base,
     tuple(_REDUCTION_DICT.__get__(base)[name] for name in _REDUCTION_STORAGE_NAMES),
     tuple((name, _reduction_binding(cls, name))
           for name in ("__new__", "__init__", "__setattr__", "__delattr__", "_native")))
    for cls, base in (
        (Matrix, Matrix), (ImmutableDenseMatrix, Matrix),
        (SparseMatrix, SparseMatrix), (ImmutableSparseMatrix, SparseMatrix),
    )
)

_AFFINE_SYMBOL_INTERFACES = tuple(
    (name, _reduction_binding(Symbol, name))
    for name in ("__new__", "__init__", "__setattr__", "__delattr__", "_value", "_assumptions",
                 "_struct_args", "_surface_args", "args")
)

# One-pass block assembly may bypass repeated joins only while their original
# dispatch and construction hooks remain in place.
_STRUCTURAL_STACK_BINDINGS = (
    (SparseMatrix, SparseMatrix.row_join, SparseMatrix.col_join, SparseMatrix._new),
    (Matrix, Matrix.row_join, Matrix.col_join, Matrix._new),
)

# Freeze scalar interfaces at module initialization, before a first call can
# observe replacement constructors or arithmetic implementations.
from ._sparse_family import pinv_solve as _sparse_pinv_solve
