"""Source-bound exact Q(i) exponentials with cumulative request accounting."""

from ..core import _active_callback_session, _charge_nested_if_active, _native
from . import _definiteness as _source

_DICT = type.__dict__["__dict__"]
_NAMES = ("shape", "has_gaussian_rational_syntax", "validate_hermitian_inertia_source", "exp")
_NATIVE = dict(_source._NATIVE)
_METHODS = {base: tuple(_DICT.__get__(native)[name] for name in _NAMES)
            for base, native in _NATIVE.items()}


def _interfaces():
    _source._interfaces()
    if (_native.Matrix is not _NATIVE[_source.Matrix]
            or _native.SparseMatrix is not _NATIVE[_source.SparseMatrix]
            or _native.Expr is not _source._NATIVE_EXPR):
        raise NotImplementedError("matrix exponential requires original native classes")
    for base, native in _NATIVE.items():
        namespace = _DICT.__get__(native)
        if any(namespace.get(name) is not method
               for name, method in zip(_NAMES, _METHODS[base])):
            raise NotImplementedError("matrix exponential requires original native interfaces")


def _owners(entries):
    """Capture retained owners before the first reentrant request checkpoint.

    This bounded walk reads only original slots and exact retained tuples.
    Native-only children are recovered by the separately metered source binder.
    """
    pending = [(entry, 0) for entry in entries]
    records = []
    while pending:
        value, depth = pending.pop()
        if len(records) >= 4096 or depth > 64:
            raise ValueError("matrix exponential source exceeds its expression envelope")
        cls = type(value)
        if not any(cls is builtin for builtin in (*_source._SYMBOLIC, _source._IMAGINARY_TYPE)):
            return None
        argument = _source._ARGUMENT_SLOTS.get(cls)
        slots = _source._SCALAR_SLOTS + (() if argument is None else (argument,))
        stored = tuple(_source._slot(slot, value) for slot in slots)
        records.append((value, cls, slots, stored))
        retained = []
        for candidate in stored[1:]:
            if candidate is not None:
                if type(candidate) is not tuple:
                    raise ValueError("matrix exponential requires exact retained argument tuples")
                if not any(candidate is previous for previous in retained):
                    retained.append(candidate)
        count = sum(map(len, retained))
        if len(records) + len(pending) + count > 4096:
            raise ValueError("matrix exponential source exceeds its expression envelope")
        pending.extend((child, depth + 1) for children in retained for child in children)
    return tuple(records)


def _checked_exponential(matrix, *, sparse):
    classes = ((_source.SparseMatrix, _source.ImmutableSparseMatrix) if sparse
               else (_source.Matrix, _source.ImmutableDenseMatrix))
    original_class = type(matrix)
    if not any(original_class is cls for cls in classes):
        if sparse:
            raise NotImplementedError("sparse exponential requires a built-in matrix class")
        return None
    _interfaces()
    base = _source.SparseMatrix if sparse else _source.Matrix
    slots = _source._SLOTS[base]
    state = tuple(slot.__get__(matrix, base) for slot in slots)
    native, shape, surface, generation = state
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)
            or type(generation) is not int or generation < 0):
        raise ValueError("matrix exponential has an invalid source snapshot")
    rows, columns = shape
    if rows != columns:
        raise ValueError("Matrix exponential only defined for square matrices")
    if rows > 8:
        if sparse:
            raise ValueError("checked sparse matrix exponential supports dimension at most eight")
        return None
    retained = surface
    if surface is None:
        entries = ()
    elif sparse:
        if type(surface) is not dict or len(surface) > rows*columns:
            raise ValueError("matrix exponential has an invalid stored-cell snapshot")
        for key in dict.keys(surface):
            if (type(key) is not tuple or len(key) != 2
                    or any(type(index) is not int for index in key)
                    or not (0 <= key[0] < rows and 0 <= key[1] < columns)):
                raise ValueError("matrix exponential has an invalid stored coordinate")
        retained = dict(surface)
        entries = tuple(dict.values(retained))
    else:
        if type(surface) is not tuple or len(surface) != rows*columns:
            raise ValueError("matrix exponential has an invalid retained-cell snapshot")
        entries = surface
    owners = _owners(entries)
    if owners is None or native is None:
        if sparse:
            raise NotImplementedError("checked sparse matrix exponential requires closed exact Q(i) entries")
        return None
    native_type = _NATIVE[base]
    native_shape, syntax, preflight, calculate = _METHODS[base]
    if type(native) is not native_type or native_shape.__get__(native, native_type) != shape:
        raise ValueError("matrix exponential native and retained shapes differ")
    session = _active_callback_session()
    scalars = ()

    def unchanged():
        _interfaces()
        if _active_callback_session() is not session:
            raise RuntimeError("matrix exponential request owner changed")
        if type(matrix) is not original_class:
            raise RuntimeError("matrix exponential source class changed")
        for value, cls, scalar_slots, stored in owners:
            if type(value) is not cls or any(
                    _source._slot(slot, value) is not previous
                    for slot, previous in zip(scalar_slots, stored)):
                raise RuntimeError("matrix exponential scalar owner or source changed")
        _source._unchanged(matrix, base, state, retained, scalars)

    _charge_nested_if_active(rows*columns + len(owners) + 1)
    unchanged()
    admitted = syntax(native, session=session)
    unchanged()
    if admitted is not True:
        if admitted is not False:
            raise RuntimeError("matrix exponential received invalid syntax admission")
        if sparse:
            raise NotImplementedError("checked sparse matrix exponential requires exact Q(i) entries")
        return None
    # Only the syntax selector chooses the existing symbolic route. Once exact
    # source admission begins, domain/resource/cancellation failures are terminal.
    if preflight(native, session=session) is not None:
        raise RuntimeError("matrix exponential received invalid source admission")
    unchanged()
    if surface is not None:
        scalars = _source._closed(entries, gaussian=True)
        if scalars is None:
            raise NotImplementedError("matrix exponential requires original Q(i) scalar owners")
        unchanged()
        _source._bind_gaussian(native, base, retained, scalars)
        unchanged()
    output = calculate(native, session=session)
    unchanged()
    if type(output) is not native_type or native_shape.__get__(output, native_type) != shape:
        raise RuntimeError("matrix exponential received an invalid result shape")
    # Publish through original storage descriptors: no replaceable constructor,
    # _new hook or public sparse conversion runs after the checked native result.
    result = object.__new__(original_class)
    for slot, value in zip(slots, (output, shape, None, 0)):
        slot.__set__(result, value)
    _charge_nested_if_active()
    unchanged()
    return result
