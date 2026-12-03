"""Complete checked Q(i)/polynomial matrix pairs in caller-owned coordinates.

This boundary retains both original matrix orientations and every requested
coordinate before the first reentrant charge. Native generation, independent
checking and named rendering share one request; Python only lifts the accepted
closed polynomial grammar into a FiniteSet with the original Symbol owners.
"""

from ..core import (
    Add, Basic, Dummy, I, Mul, Pow, Symbol,
    _active_callback_session, _charge_nested_if_active,
)
from ..matrices import _pseudoinverse as _exact
from . import _sparse_linear as _linear


_CONTEXT = "checked polynomial linsolve"
_OPERATION = 25
_MAX_AXES = 32
_IMAGINARY_TYPE = type(I)
_IMAGINARY_NATIVE = _linear._REDUCTION_VALUE_SLOT.__get__(I, Basic)
_POWER_ARGS = Pow.__dict__["_args"]


def _interfaces():
    _linear._interfaces()
    _exact._interfaces(_OPERATION, _CONTEXT, _exact._source.Matrix)
    if (type(I) is not _IMAGINARY_TYPE
            or _linear._REDUCTION_VALUE_SLOT.__get__(I, Basic) is not _IMAGINARY_NATIVE
            or _linear._reduction_binding(Pow, "_args") is not _POWER_ARGS):
        raise RuntimeError("polynomial linear-system scalar owners changed")
    _linear._require_atomic_storage(I)


def _coordinate_records(values, columns):
    """Bound borrowed atoms before binding their names or assumptions."""
    if len(values) != columns:
        raise ValueError("Number of symbols does not match the linear-system columns")
    for variable in values:
        if type(variable) not in (Symbol, Dummy):
            raise TypeError("linear-system coordinates must be exact Symbol or Dummy atoms")
        _linear._require_atomic_storage(variable)
        value = _linear._REDUCTION_VALUE_SLOT.__get__(variable, Basic)
        if (type(value) is not _linear._REDUCTION_NATIVE_EXPR
                or _exact._source._POLYNOMIAL_NATIVE[0].__get__(
                    value, _linear._REDUCTION_NATIVE_EXPR) is not True):
            raise RuntimeError("linear-system coordinate has invalid original storage")
        # This borrowed probe bounds native names before symbol_binding can
        # copy them. It does not construct a new source or grant acceptance.
        _exact._source._POLYNOMIAL_NATIVE[1](value)
        facts = _linear._ASSUMPTIONS_SLOT.__get__(variable, Symbol)
        if (type(facts) is not dict or len(facts) > 64
                or any(type(name) is not str or len(name) > 256 or type(fact) is not bool
                       for name, fact in dict.items(facts))):
            raise ValueError("linear-system coordinates require bounded literal assumptions")
        if type(variable) is Dummy:
            name, number = (slot.__get__(variable, Dummy) for slot in _linear._DUMMY_SLOTS)
            if (type(name) is not str or len(name) > 4096
                    or type(number) not in (int, bool) or int.bit_length(number) > 4096):
                raise ValueError("linear-system Dummy identity exceeds its bounds")
    return _linear._coordinates(values, columns)


def _check_records(records):
    for record in records:
        for snapshot in (record[:6], record[6]):
            expected = Symbol if snapshot[5] is None else Dummy
            if type(snapshot[0]) is not expected:
                raise RuntimeError("linear-system coordinate class mutated during the solve")
    _linear._check_coordinates(records)


def _lift(value, owners):
    """Use original descriptors and owners; no constructors or printers."""
    _charge_nested_if_active()
    if type(value) is not _linear._REDUCTION_NATIVE_EXPR:
        raise RuntimeError("native polynomial linear solution contains an invalid expression")
    kind = _linear._EXPR_MEMBERS["func_name"].__get__(value, _linear._REDUCTION_NATIVE_EXPR)
    if kind == "Constant":
        if _linear._REDUCTION_NATIVE_EQUAL(value, _IMAGINARY_NATIVE) is not True:
            raise RuntimeError("native polynomial linear solution contains an unsupported constant")
        return I
    if kind not in ("Add", "Mul", "Pow"):
        return _linear._lift_scalar(value, owners)
    children = _linear._EXPR_MEMBERS["args"].__get__(value, _linear._REDUCTION_NATIVE_EXPR)
    if kind == "Pow":
        if len(children) != 2:
            raise RuntimeError("native polynomial linear power has invalid arity")
        base, exponent = children
        base_kind = _linear._EXPR_MEMBERS["func_name"].__get__(base, _linear._REDUCTION_NATIVE_EXPR)
        exponent_kind = _linear._EXPR_MEMBERS["func_name"].__get__(exponent, _linear._REDUCTION_NATIVE_EXPR)
        degree = (_linear._EXPR_MEMBERS["exact_numerator"](exponent)
                  if exponent_kind == "Integer" else None)
        if base_kind != "Symbol" or type(degree) is not int or not 1 <= degree <= 64:
            raise RuntimeError("native polynomial linear power is outside its admitted grammar")
        cls, slot = Pow, _POWER_ARGS
    else:
        cls = Add if kind == "Add" else Mul
        slot = _linear._ARITHMETIC_ARGS_SLOTS[cls]
    lifted = tuple(_lift(child, owners) for child in children)
    result = object.__new__(cls)
    _linear._REDUCTION_VALUE_SLOT.__set__(result, value)
    slot.__set__(result, lifted)
    return result


def checked_linsolve(system, supplied):
    """Select a built-in matrix pair with explicit coordinates before solving.

    UNSUPPORTED is returned only before a mathematical algorithm is entered.
    The ordinary literal-rational sparse lane keeps its existing source bounds.
    No-coordinate calls retain their separate automatic-parameter policy.
    """
    if (not supplied or type(system) not in (tuple, list) or len(system) != 2
            or any(type(matrix) not in _linear._MATRIX_CLASSES for matrix in system)):
        return _linear.UNSUPPORTED
    if len(supplied) == 1 and type(supplied[0]) in (tuple, list):
        variables = supplied[0]
    elif len(supplied) == 1 and issubclass(type(supplied[0]), (tuple, list)):
        # A custom coordinate iterator belongs to the existing supervised or
        # generic boundary, not this closed source snapshot.
        return _linear.UNSUPPORTED
    else:
        variables = supplied
    if not variables:
        return _linear.UNSUPPORTED
    matrix, rhs = system
    matrix_type, rhs_type = type(matrix), type(rhs)
    session = _active_callback_session()
    if (session is None and not _exact._needs_gaussian(matrix)
            and not _exact._needs_gaussian(rhs)):
        return _linear.UNSUPPORTED

    left_ingress = _exact._ingress_snapshot(matrix, _CONTEXT)
    right_ingress = _exact._ingress_snapshot(rhs, _CONTEXT)
    if left_ingress[2][0] is None or right_ingress[2][0] is None:
        return _linear.UNSUPPORTED
    rows, columns = left_ingress[2][1]
    rhs_rows, rhs_columns = right_ingress[2][1]
    if max(rows, columns, rhs_rows, rhs_columns) > _MAX_AXES:
        raise ValueError("checked polynomial linsolve supports at most 32 axes")
    if len(variables) != columns:
        raise ValueError("Number of symbols does not match the linear-system columns")
    _interfaces()
    left_scalars, left_work = _exact._capture_scalar_ingress(left_ingress, _CONTEXT)
    right_scalars, right_work = _exact._capture_scalar_ingress(right_ingress, _CONTEXT)
    # A bounded slice also limits copying if another owner changes a list
    # between the count check and this snapshot.
    coordinate_values = tuple(variables[:columns])
    records = _coordinate_records(coordinate_values, columns)
    system_type, variables_type = type(system), type(variables)

    def ingress_unchanged():
        _interfaces()
        if _active_callback_session() is not session:
            raise RuntimeError("linear-system request changed during the solve")
        if type(matrix) is not matrix_type or type(rhs) is not rhs_type:
            raise RuntimeError("linear-system matrix classes mutated during the solve")
        if (type(system) is not system_type or len(system) != 2
                or system[0] is not matrix or system[1] is not rhs
                or type(variables) is not variables_type or len(variables) != len(coordinate_values)
                or any(current is not original for current, original in zip(variables, coordinate_values))):
            raise RuntimeError("linear-system input containers mutated during the solve")
        left_scalars()
        right_scalars()
        _check_records(records)

    # All original matrices, coordinate owners and mutable containers have
    # snapshots before this first hook. A consistent rebind cannot rebase them.
    _charge_nested_if_active(1 + left_work + right_work + sum(
        4*len(record[4][0]) + 1 + sum(4*len(name) + 1 for name, _ in record[3])
        for record in records))
    ingress_unchanged()

    def syntax(ingress, polynomial=False):
        dense = ingress[1] is _exact._source.Matrix
        method = (_exact._METHODS[21 if polynomial else 9] if dense else
                  _exact._SPARSE_METHODS[5 if polynomial else 4])
        result = method(ingress[2][0], session=session)
        ingress_unchanged()
        return result

    if not syntax(left_ingress):
        if session is not None:
            raise NotImplementedError("active checked linsolve requires constant Q(i) coefficients")
        return _linear.UNSUPPORTED
    polynomial = not syntax(right_ingress)
    if polynomial and not syntax(right_ingress, polynomial=True):
        if session is not None:
            raise NotImplementedError("active checked linsolve requires polynomial or Q(i) RHS data")
        return _linear.UNSUPPORTED
    transpose_rhs = rhs_rows == 1 and rhs_columns == rows and (rhs_rows, rhs_columns) != (rows, 1)
    if not ((rhs_rows == rows and rhs_columns == 1) or transpose_rhs):
        raise ValueError("Incompatible dimensions for (A, b) in linsolve")

    # Admitted coordinates are formal commuting finite scalars. Assumption
    # identities are retained, without solving extra inequalities on them.
    coordinate_forest = _exact._source._closed(
        coordinate_values, gaussian=True, polynomial=True, source_guard=ingress_unchanged)
    ingress_unchanged()
    if coordinate_forest is None:
        raise NotImplementedError("checked linsolve requires commuting, non-infinite coordinates")
    left, _, left_unchanged = _exact._capture(
        matrix, session, _OPERATION, _CONTEXT, allow_sparse=True,
        force_gaussian=True, ingress=left_ingress, source_guard=ingress_unchanged)
    ingress_unchanged()
    left_unchanged()
    right, _, right_unchanged, rhs_records = _exact._capture_with_symbols(
        rhs, session, _OPERATION, _CONTEXT, allow_sparse=True,
        force_gaussian=True, polynomial_rhs=polynomial, ingress=right_ingress,
        source_guard=ingress_unchanged)

    def unchanged():
        ingress_unchanged()
        left_unchanged()
        right_unchanged()
        _check_records(rhs_records)

    unchanged()
    _charge_nested_if_active(1 + len(records) + len(rhs_records))
    unchanged()
    requested_keys = {record[4] for record in records}
    if any(record[4] in requested_keys for record in rhs_records):
        raise NotImplementedError("checked linsolve coordinates overlap original RHS parameters")
    native_coordinates = tuple(record[1] for record in records)
    family = _exact._METHODS[_OPERATION](
        left, right, native_coordinates, transpose_rhs=transpose_rhs, session=session)
    unchanged()
    if family is None:
        _charge_nested_if_active()
        unchanged()
        return _linear._EMPTY_SET
    if type(family) is not tuple or len(family) != 2:
        raise RuntimeError("native polynomial linsolve returned an invalid family")
    solution, free = family
    if (type(solution) is not _exact._NATIVE
            or _exact._METHODS[0].__get__(solution, _exact._NATIVE) != (columns, 1)
            or type(free) is not list or len(free) > columns
            or any(type(column) is not int or not 0 <= column < columns for column in free)
            or any(left >= right for left, right in zip(free, free[1:]))):
        raise RuntimeError("native polynomial linsolve returned invalid free coordinates or shape")

    owners = {}
    for record in rhs_records:
        owners.setdefault(record[4], (record[0], record[1]))
    owners.update({records[column][4]: (records[column][0], records[column][1]) for column in free})
    _charge_nested_if_active(columns + 1)
    unchanged()
    entries = _exact._source._NATIVE_CELLS[_exact._source.Matrix][1](solution)
    if type(entries) is not list or len(entries) != columns:
        raise RuntimeError("native polynomial linsolve returned incomplete coordinate storage")
    if any(_linear._REDUCTION_NATIVE_EQUAL(entries[column], records[column][1]) is not True
           for column in free):
        raise RuntimeError("native polynomial linsolve changed an independent coordinate")
    # Bound each borrowed scalar before any recursive child lifting. This is
    # the existing 4096-node/64-depth public polynomial expression envelope.
    sizes = tuple(_exact._source._POLYNOMIAL_NATIVE[1](value) for value in entries)
    _charge_nested_if_active(6*sum(sizes) + columns + 1)
    unchanged()
    native_values = tuple(entries)
    values = tuple(_lift(value, owners) for value in native_values)
    result = _linear._solution_set(values, native_values)
    # Charge before the final guards so a reentrant publication hook cannot
    # publish changed sources or coordinate owners.
    _charge_nested_if_active()
    unchanged()
    return result
