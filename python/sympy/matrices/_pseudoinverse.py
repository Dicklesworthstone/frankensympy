"""Source-bound exact linear systems and pseudoinverses over Q(i).

The complex lanes share the original Gaussian scalar admission used by matrix
definiteness. Native results are checked against the original complex sources,
using Hermitian identities rather than a transpose-only normal equation.
The bounded complex lanes and active callback requests support at most 32 rows
and columns. Sparse complex sources enter a bounded dense native view only
after admission. Ordinary literal-rational calls retain their existing bounds.
"""

from collections import OrderedDict

from ..core import _active_callback_session, _charge_nested_if_active, _wrap
from . import _definiteness as _source


_NATIVE = _source._NATIVE[_source.Matrix]
_NAMES = ("shape", "is_exact_rational", "validate_gaussian_pseudoinverse_source",
          "pinv", "solve_least_squares", "least_squares_family", "to_sparse",
          "solve", "inv", "has_gaussian_rational_syntax", "gaussian_qr",
          "gaussian_rref", "gaussian_nullspace", "gaussian_gauss_jordan_solve",
          "gaussian_lu", "lu", "gaussian_det", "gaussian_ldl", "gaussian_cholesky", "ldl",
          "gaussian_power", "has_polynomial_rhs_syntax", "validate_polynomial_rhs_source",
          "gaussian_triangular_solve", "polynomial_triangular_solve", "polynomial_linsolve",
          "polynomial_power", "polynomial_det", "polynomial_charpoly")
_METHODS = tuple(_source._DICT.__get__(_NATIVE)[name] for name in _NAMES)
_CLASSES = (_source.Matrix, _source.ImmutableDenseMatrix)
_SPARSE_CLASSES = (_source.SparseMatrix, _source.ImmutableSparseMatrix)
_SPARSE_NATIVE = _source._NATIVE[_source.SparseMatrix]
_SPARSE_NAMES = ("shape", "is_exact_rational", "validate_gaussian_pseudoinverse_source",
                 "to_dense", "has_gaussian_rational_syntax",
                 "has_polynomial_rhs_syntax", "validate_polynomial_rhs_source")
_SPARSE_METHODS = tuple(_source._DICT.__get__(_SPARSE_NATIVE)[name] for name in _SPARSE_NAMES)
_INGRESS_FREE_BINDINGS = _source._DICT.__get__(_source._NATIVE_EXPR)["free_symbol_bindings"]
_INGRESS_BINDING_TYPE = _source._native.SymbolBinding
_INGRESS_BINDING_NAMES = ("name", "plain", "identity_hex")
_INGRESS_BINDING_FIELDS = tuple(_source._DICT.__get__(_INGRESS_BINDING_TYPE)[name]
                                for name in _INGRESS_BINDING_NAMES)


def _interfaces(operation, context, base):
    _source._interfaces()
    namespace = _source._DICT.__get__(_NATIVE)
    required = ((0, 1, 2, operation, 6) if operation in (3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 23, 24, 25, 26)
                else (0, 1, 2, operation))
    if operation in (8, 11, 12, 13, 16, 17, 18, 20, 23):
        required += (9,)
    if operation in (7, 8, 13, 24, 25, 26, 27, 28):
        required += (9, 21, 22)
    if any(namespace.get(_NAMES[index]) is not _METHODS[index]
           for index in required):
        raise NotImplementedError("%s requires original native interfaces" % context)
    if base is _source.SparseMatrix:
        namespace = _source._DICT.__get__(_SPARSE_NATIVE)
        if any(namespace.get(name) is not method
               for name, method in zip(_SPARSE_NAMES, _SPARSE_METHODS)):
            raise NotImplementedError("%s requires original sparse native interfaces" % context)


def _needs_gaussian(matrix):
    """Inspect original borrowed storage to select one lane for both inputs."""
    dense = any(type(matrix) is cls for cls in _CLASSES)
    sparse = any(type(matrix) is cls for cls in _SPARSE_CLASSES)
    if not dense and not sparse:
        return True
    base = _source.Matrix if dense else _source.SparseMatrix
    native_type = _NATIVE if dense else _SPARSE_NATIVE
    methods = _METHODS if dense else _SPARSE_METHODS
    slots = _source._SLOTS[base]
    native = slots[0].__get__(matrix, base)
    surface = slots[2].__get__(matrix, base)
    if type(native) is not native_type or (
            surface is not None and type(surface) is not (tuple if dense else dict)):
        return True
    cells = surface if dense or surface is None else dict.values(surface)
    return not methods[1].__get__(native, native_type) or (
        surface is not None and any(
            not any(type(entry) is atom for atom in _source._ATOMS) for entry in cells))


def _ingress_snapshot(matrix, context):
    """Retain built-in storage before the first reentrant request charge.

    The established rational lane admits larger sparse matrices. Reuse its
    stored-entry bound here; polynomial/Gaussian source admission still applies
    its stricter dimension and expression limits before any scalar lift.
    """
    from .sparse import _MAX_SPARSE_ENTRIES

    dense = any(type(matrix) is cls for cls in _CLASSES)
    sparse = any(type(matrix) is cls for cls in _SPARSE_CLASSES)
    if not dense and not sparse:
        # Legacy rational subclasses retain their existing supervised/view
        # checks; capturing their custom accessors here would change that lane.
        return None
    base = _source.Matrix if dense else _source.SparseMatrix
    native_type = _NATIVE if dense else _SPARSE_NATIVE
    methods = _METHODS if dense else _SPARSE_METHODS
    state = tuple(slot.__get__(matrix, base) for slot in _source._SLOTS[base])
    native, shape, surface, generation = state
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)
            or type(generation) is not int or generation < 0):
        raise ValueError("%s has an invalid source snapshot" % context)
    if native is not None and (
            type(native) is not native_type
            or methods[0].__get__(native, native_type) != shape):
        raise ValueError("%s requires intact native matrix storage" % context)
    if surface is not None:
        if (type(surface) is not (tuple if dense else dict)
                or len(surface) > _MAX_SPARSE_ENTRIES):
            raise ValueError("%s has an invalid stored-cell snapshot" % context)
        if native is not None and (
                len(surface) != shape[0]*shape[1] if dense
                else len(surface) > shape[0]*shape[1]):
            raise ValueError("%s retained cells do not match its shape" % context)
        if sparse and any(
                type(key) is not tuple or len(key) != 2
                or any(type(index) is not int for index in key)
                or not (0 <= key[0] < shape[0] and 0 <= key[1] < shape[1])
                for key in surface):
            # Reject foreign keys before copying or the unchanged check can
            # invoke their hash/equality methods.
            raise ValueError("%s has an invalid retained sparse coordinate" % context)
    retained = dict(surface) if sparse and surface is not None else surface
    return matrix, base, state, retained


def _check_ingress(snapshot):
    if snapshot is not None:
        _source._unchanged(*snapshot)

def _capture_scalar_ingress(snapshot, context):
    """Retain bounded original scalar owners before any reentrant charge.

    Read stored children directly and native-only regions through their typed
    bindings. Registry lookup never constructs or rebinds a missing owner.
    This storage snapshot does not grant mathematical source admission.
    """
    if snapshot is None:
        return (lambda: None), 0
    from .. import core
    from ..solvers import _sparse_linear as symbols

    matrix, base, state, retained = snapshot
    matrix_class = type(matrix)
    _interfaces(13, context, base)
    symbols._interfaces()
    registry = core._surface_symbols
    if type(registry) is not OrderedDict:
        raise ValueError("%s requires the original typed symbol registry" % context)

    def binding_interfaces():
        if (_source._DICT.__get__(_source._NATIVE_EXPR).get("free_symbol_bindings")
                is not _INGRESS_FREE_BINDINGS
                or _source._native.SymbolBinding is not _INGRESS_BINDING_TYPE
                or any(_source._DICT.__get__(_INGRESS_BINDING_TYPE).get(name) is not slot
                       for name, slot in zip(_INGRESS_BINDING_NAMES, _INGRESS_BINDING_FIELDS))):
            raise NotImplementedError("%s requires original typed binding interfaces" % context)

    binding_interfaces()
    native = state[0]
    dense = base is _source.Matrix
    # Syntax probes borrow the original native graph. No callback session is
    # entered until both source forests and their declared owners are retained.
    scan_native = native is not None and (
        _METHODS[21] if dense else _SPARSE_METHODS[5])(native, session=None)
    if retained is not None and len(retained) > 4096:
        raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
    entries = (() if retained is None else
               retained if dense else dict.values(retained))
    pending = [(entry, 0) for entry in entries]
    records = []
    registry_records = {}
    seen = set()
    work = 1
    expanded = 0

    def retain_native_owners(value, depth):
        nonlocal work, expanded
        # Bound names and the borrowed graph before copying typed bindings.
        size = _source._POLYNOMIAL_NATIVE[1](value)
        expanded += size
        if expanded > 4096 * 65:
            raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
        work += size + 1
        bindings = _INGRESS_FREE_BINDINGS.__get__(value, _source._NATIVE_EXPR)
        if len(bindings) > 4096:
            raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
        for binding in bindings:
            if type(binding) is not _INGRESS_BINDING_TYPE:
                raise RuntimeError("%s returned an invalid typed symbol binding" % context)
            name = _INGRESS_BINDING_FIELDS[0].__get__(binding, _INGRESS_BINDING_TYPE)
            plain = _INGRESS_BINDING_FIELDS[1].__get__(binding, _INGRESS_BINDING_TYPE)
            identity = (None if plain else
                        _INGRESS_BINDING_FIELDS[2].__get__(binding, _INGRESS_BINDING_TYPE))
            key = name, identity
            work += 4*len(name) + 1
            owner = OrderedDict.get(registry, key)
            if owner is not None:
                original = registry_records.setdefault(key, owner)
                if original is not owner:
                    raise RuntimeError("%s typed symbol registry mutated during capture" % context)
                if id(owner) not in seen:
                    if len(seen) + len(pending) >= 4096:
                        raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
                    pending.append((owner, depth))

    if retained is None and scan_native:
        # This native-only source has no Python scalar roots. Bound its cells
        # before the existing original descriptor copies their native handles.
        (_METHODS[22] if dense else _SPARSE_METHODS[6])(native, session=None)
        native_entries = _source._NATIVE_CELLS[base][1](native)
        for value in (native_entries if dense else dict.values(native_entries)):
            retain_native_owners(value, 0)
    while pending:
        value, depth = pending.pop()
        work += 1
        if depth > 64:
            raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
        if id(value) in seen:
            continue
        seen.add(id(value))
        if len(seen) > 4096:
            raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
        cls = type(value)
        if not any(cls is owner for owner in (*_source._SYMBOLIC, _source._IMAGINARY_TYPE)):
            records.append((value, cls, (), (), None, ()))
            continue
        argument_slot = _source._ARGUMENT_SLOTS.get(cls)
        slots = _source._SCALAR_SLOTS + (() if argument_slot is None else (argument_slot,))
        stored = tuple(_source._slot(slot, value) for slot in slots)
        declared, facts = None, ()
        if cls is _source.Symbol or cls is _source.Dummy:
            declared = _source._DECLARATIONS.__get__(value, _source.Symbol)
            if (type(declared) is not dict or len(declared) > 64
                    or any(type(name) is not str or len(name) > 256 or type(fact) is not bool
                           for name, fact in dict.items(declared))):
                raise ValueError("%s requires bounded original symbol declarations" % context)
            facts = tuple(dict.items(declared))
            work += sum(4*len(name) + 1 for name, _ in facts)
        children = []
        for candidate in stored[1:]:
            if candidate is None:
                continue
            if type(candidate) is not tuple:
                raise ValueError("%s requires exact retained argument tuples" % context)
            if not any(candidate is earlier for earlier in children):
                children.append(candidate)
        count = sum(map(len, children))
        if count > 4096 - len(seen) - len(pending):
            raise ValueError("%s scalar ingress exceeds its expression envelope" % context)
        pending.extend((child, depth + 1) for group in children for child in group)
        if not children and scan_native and type(stored[0]) is _source._NATIVE_EXPR:
            retain_native_owners(stored[0], depth)
        if cls is _source.Dummy:
            slots += symbols._DUMMY_SLOTS
            stored += tuple(_source._slot(slot, value) for slot in symbols._DUMMY_SLOTS)
        work += len(slots)
        records.append((value, cls, slots, stored, declared, facts))
    records = tuple(records)
    registry_records = tuple(registry_records.items())

    def unchanged():
        if type(matrix) is not matrix_class:
            raise RuntimeError("%s matrix class mutated during the solve" % context)
        _check_ingress(snapshot)
        binding_interfaces()
        symbols._interfaces()
        if (core._surface_symbols is not registry
                or any(OrderedDict.get(registry, key) is not owner for key, owner in registry_records)):
            raise RuntimeError("%s typed symbol registry mutated during the solve" % context)
        for value, cls, slots, stored, declared, facts in records:
            if type(value) is not cls:
                raise RuntimeError("%s scalar class mutated during the solve" % context)
            if any(_source._slot(slot, value) is not previous
                   for slot, previous in zip(slots, stored)):
                raise RuntimeError("%s scalar storage mutated during the solve" % context)
            if declared is not None:
                current = _source._DECLARATIONS.__get__(value, _source.Symbol)
                if (current is not declared or type(current) is not dict
                        or len(current) != len(facts)
                        or any(type(name) is not str or type(fact) is not bool
                               for name, fact in dict.items(current))
                        or any(dict.get(current, name) is not fact for name, fact in facts)):
                    raise RuntimeError("%s symbol assumptions mutated during the solve" % context)

    unchanged()
    return unchanged, work



def _polynomial_rhs(matrix, session, *, ingress=None):
    """Select the polynomial grammar before solving, without copying cells.

    A false syntax result selects the established exact numeric path. Every
    resource, cancellation, malformed-storage or later domain error is terminal.
    """
    dense = any(type(matrix) is cls for cls in _CLASSES)
    sparse = any(type(matrix) is cls for cls in _SPARSE_CLASSES)
    if not dense and not sparse:
        return False
    base = _source.Matrix if dense else _source.SparseMatrix
    ingress = _ingress_snapshot(matrix, "exact linear solve") if ingress is None else ingress
    if ingress[0] is not matrix:
        raise RuntimeError("exact linear solve received a different ingress owner")
    _interfaces(7, "exact linear solve", base)
    _check_ingress(ingress)
    state, retained = ingress[2:]
    native, _shape, _surface, _generation = state
    if native is None:
        return False
    gaussian = _METHODS[9] if dense else _SPARSE_METHODS[4]
    polynomial = _METHODS[21] if dense else _SPARSE_METHODS[5]
    selected = not gaussian(native, session=session) and polynomial(native, session=session)
    if _active_callback_session() is not session:
        raise RuntimeError("exact linear solve request changed during selection")
    _source._unchanged(matrix, base, state, retained)
    return selected


def _capture(matrix, session, operation, context, *, allow_sparse=False,
             force_gaussian=False, polynomial_rhs=False, ingress=None, source_guard=None):
    """Bind one original source and retain its publication-time check."""
    native, shape, unchanged, _ = _capture_with_symbols(
        matrix, session, operation, context, allow_sparse=allow_sparse,
        force_gaussian=force_gaussian, polynomial_rhs=polynomial_rhs, ingress=ingress,
        source_guard=source_guard)
    return native, shape, unchanged


def _capture_with_symbols(matrix, session, operation, context, *, allow_sparse=False,
                          force_gaussian=False, polynomial_rhs=False, ingress=None, source_guard=None):
    """Also expose the retained typed symbol records for a closed result lift.

    Records come from the same original forest and owner checks as the matrix
    snapshot. Consumers can keep original RHS owners without another traversal
    or a registry-only reconstruction of equal, but distinct, Dummy objects.
    """
    ingress = _ingress_snapshot(matrix, context) if ingress is None else ingress
    if ingress is not None and ingress[0] is not matrix:
        raise RuntimeError("%s received a different ingress owner" % context)

    def check_source():
        _check_ingress(ingress)
        if source_guard is not None:
            source_guard()

    _charge_nested_if_active()
    check_source()
    dense = any(type(matrix) is cls for cls in _CLASSES)
    sparse = allow_sparse and any(type(matrix) is cls for cls in _SPARSE_CLASSES)
    if not dense and not sparse:
        raise NotImplementedError("%s requires a built-in dense Matrix" % context)
    base = _source.Matrix if dense else _source.SparseMatrix
    native_type = _NATIVE if dense else _SPARSE_NATIVE
    methods = _METHODS if dense else _SPARSE_METHODS
    _interfaces(operation, context, base)
    state = ingress[2]
    native, shape, surface, generation = state
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)
            or type(generation) is not int or generation < 0):
        raise ValueError("%s has an invalid source snapshot" % context)
    if native is None and operation == 7:
        raise NotImplementedError(
            "matrix contains opaque Python expressions; this operation requires closed native cells")
    if (type(native) is not native_type
            or methods[0].__get__(native, native_type) != shape):
        raise ValueError("%s requires intact native matrix storage" % context)
    rows, columns = shape
    storage_type = tuple if dense else dict
    if surface is not None and (type(surface) is not storage_type
            or (len(surface) != rows*columns if dense else len(surface) > rows*columns)):
        raise ValueError("%s retained cells do not match its shape" % context)
    if sparse and surface is not None and any(
            type(key) is not tuple or len(key) != 2
            or any(type(index) is not int for index in key)
            or not (0 <= key[0] < rows and 0 <= key[1] < columns)
            for key in surface):
        raise ValueError("%s has an invalid retained sparse coordinate" % context)

    # Select from the original source grammar. A held rational value may still
    # contain an undefined pole and cannot enter the literal-rational shortcut.
    preflighted = session is not None or force_gaussian or polynomial_rhs
    preflight = ((_METHODS[22] if dense else _SPARSE_METHODS[6])
                 if polynomial_rhs else methods[2])
    if preflighted:
        preflight(native, session=session)
        check_source()
    cells = surface if dense or surface is None else dict.values(surface)
    literal = methods[1].__get__(native, native_type) and (
        surface is None or all(any(type(entry) is atom for atom in _source._ATOMS)
                               for entry in cells)
    )
    rational_snapshot = None
    symbol_records = ()
    scalars = ()
    retained = ingress[3]
    if literal:
        _charge_nested_if_active(rows*columns + 1)
        check_source()
        captured = _source._rational_source_snapshot(matrix, dense=dense, context=context)
        check_source()
        if captured is None:
            raise RuntimeError("%s lost its original rational source" % context)
        native, rational_snapshot = captured
        if sparse:
            retained = rational_snapshot[7]
    else:
        # Bound the complete original native graph before copying its cells.
        if not preflighted:
            preflight(native, session=session)
            check_source()
        if polynomial_rhs:
            from ..solvers import _sparse_linear as symbols

            # Validate typed-binding descriptors before lifting or asking the
            # retained forest to read any symbol declarations.
            symbols._interfaces()
        if surface is not None or polynomial_rhs:
            if surface is None:
                # Native-only polynomial values still need their registered
                # Symbol/Dummy owners and declarations. Admission above bounds
                # this copy before any expression children can be lifted.
                _charge_nested_if_active(rows*columns + 1)
                check_source()
                entries = _source._NATIVE_CELLS[base][1](native)
                retained = (tuple(_wrap(entry) for entry in entries) if dense else
                            {key: _wrap(entry) for key, entry in entries.items()})
            scalars = _source._closed(
                retained if dense else dict.values(retained), gaussian=True,
                polynomial=polynomial_rhs, source_guard=check_source)
            if scalars is None:
                raise NotImplementedError(
                    "%s requires closed exact commuting polynomial cells" % context
                    if polynomial_rhs else "%s requires closed exact Gaussian-rational cells" % context)
            if polynomial_rhs:
                # Reuse the exact linear-system symbol boundary: it binds
                # declarations, registry owners and both Dummy identity slots.
                # Check each supplied owner, even repeated equal Dummies.
                records = []
                for scalar, *_ in scalars:
                    if type(scalar) not in (_source.Symbol, _source.Dummy):
                        continue
                    if type(scalar) is _source.Dummy:
                        name, number = (slot.__get__(scalar, _source.Dummy)
                                        for slot in symbols._DUMMY_SLOTS)
                        if (type(name) is not str or len(name) > 1024
                                or type(number) not in (int, bool)
                                or int.bit_length(number) > 4096):
                            raise ValueError("polynomial RHS Dummy identity exceeds its bounds")
                    records.extend(symbols._coordinates((scalar,), 1))
                    check_source()
                symbol_records = tuple(records)
                _source._bind_gaussian(native, base, retained, scalars, polynomial=True)
            else:
                _source._bind_gaussian(native, base, retained, scalars)
            check_source()

    def unchanged():
        check_source()
        _interfaces(operation, context, base)
        if _active_callback_session() is not session:
            raise RuntimeError("%s request changed during evaluation" % context)
        if rational_snapshot is not None:
            _source._check_rational_source(rational_snapshot)
        if symbol_records:
            symbols._interfaces()
            symbols._check_coordinates(symbol_records)
        _source._unchanged(matrix, base, state, retained, scalars)

    if sparse:
        unchanged()
        _charge_nested_if_active(rows*columns + 1)
        check_source()
        converted = _SPARSE_METHODS[3](native)
        unchanged()
        if (type(converted) is not _NATIVE
                or _METHODS[0].__get__(converted, _NATIVE) != shape):
            raise RuntimeError("%s returned an invalid dense RHS snapshot" % context)
        return converted, shape, unchanged, symbol_records
    unchanged()
    return native, shape, unchanged, symbol_records


def _publish(native, shape, cls, unchanged, context):
    if (type(native) is not _NATIVE
            or _METHODS[0].__get__(native, _NATIVE) != shape):
        raise RuntimeError("%s returned invalid output storage or shape" % context)
    _charge_nested_if_active()
    # Move accepted native storage through original slots, without invoking
    # replaced constructors or _new callbacks during result publication.
    result = object.__new__(cls)
    for slot, value in zip(_source._SLOTS[_source.Matrix], (native, shape, None, 0)):
        slot.__set__(result, value)
    _charge_nested_if_active()
    unchanged()
    return result


def _legacy_rational_view(matrix, operation, context):
    """Preserve inherited standalone literal-rational subclass operations.

    A plain subclass keeps its original result constructor. Borrowed original
    slots are exposed through a built-in view solely for the existing rational
    snapshot checks. Overridden input accessors and the new complex/held
    subclass cases cannot enter this preselected legacy lane.
    """
    if any(type(matrix) is cls for cls in _CLASSES + _SPARSE_CLASSES):
        return matrix, lambda: None
    if _active_callback_session() is not None:
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    cls = type(matrix)
    parents = _source._MRO.__get__(cls)
    dense = any(parent is _source.Matrix for parent in parents)
    sparse = any(parent is _source.SparseMatrix for parent in parents)
    base = _source.Matrix if dense else _source.SparseMatrix
    if not (dense or sparse) or type(cls) is not type(base):
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    _interfaces(operation, context, base)
    namespace = _source._DICT.__get__(base)
    for name in (*_source._NAMES, "_native", "shape", "rows", "cols"):
        if _source._reduction_binding(cls, name) is not namespace[name]:
            raise NotImplementedError("custom matrix subclasses require original input accessors")
    for name in ("__getattribute__", "__getattr__"):
        if (_source._reduction_binding(cls, name)
                is not _source._reduction_binding(base, name)):
            raise NotImplementedError("custom matrix subclasses require original input accessors")
    accesses = tuple((name, _source._reduction_binding(cls, name)) for name in
                     (*_source._NAMES, "_native", "shape", "rows", "cols",
                      "__getattribute__", "__getattr__"))
    constructor = _source._implementation(_source._reduction_binding(cls, "_new"))
    slots = _source._SLOTS[base]
    state = tuple(slot.__get__(matrix, base) for slot in slots)
    native, _shape, surface, _generation = state
    native_type = _NATIVE if dense else _SPARSE_NATIVE
    methods = _METHODS if dense else _SPARSE_METHODS
    if type(native) is not native_type:
        raise NotImplementedError("custom matrix subclasses require intact native matrix storage")
    native_rows, native_columns = methods[0].__get__(native, native_type)
    source_cells = native_rows * native_columns
    if surface is not None and (
            type(surface) is not (tuple if dense else dict)
            or (len(surface) != source_cells if dense else len(surface) > source_cells)):
        raise ValueError("custom matrix subclass retained cells do not match its native shape")
    retained = dict(surface) if sparse and type(surface) is dict else surface
    owners = []
    for owner in parents:
        if owner is base:
            break
        owners.append((owner, _source._owner_record(owner)))

    def unchanged():
        current = _source._MRO.__get__(cls)
        current_constructor = _source._implementation(_source._reduction_binding(cls, "_new"))
        if (len(current) != len(parents)
                or any(a is not b for a, b in zip(current, parents))
                or any(_source._reduction_binding(cls, name) is not original
                       for name, original in accesses)
                or len(current_constructor) != len(constructor)
                or any(a is not b for a, b in zip(current_constructor, constructor))
                or any(not _source._owner_matches(owner, recorded) for owner, recorded in owners)):
            raise RuntimeError("Matrix subclass changed during exact evaluation")
        _source._unchanged(matrix, base, state, retained)

    cells = dict.values(surface) if sparse and type(surface) is dict else surface
    literal = (type(native) is native_type
               and methods[1].__get__(native, native_type)
               and (surface is None or (type(surface) is (tuple if dense else dict) and all(
                   any(type(value) is atom for atom in _source._ATOMS) for value in cells))))
    if not literal:
        # Preserve previous symbolic inverse/reduction lanes for a plain subclass;
        # this syntactic decision precedes all exact algorithm execution.
        if operation in (8, 11, 12, 16, 17, 18, 20) and dense and type(native) is _NATIVE:
            exact = _METHODS[9](native, session=_active_callback_session())
            unchanged()
            if not exact:
                return matrix, unchanged
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    view = object.__new__(base)
    for slot, value in zip(slots, state):
        slot.__set__(view, value)
    return view, unchanged


def pseudoinverse(matrix):
    """Return a pseudoinverse only for the retained original matrix."""
    session = _active_callback_session()
    native, (rows, columns), unchanged = _capture(matrix, session, 3, "pseudoinverse")
    unchanged()
    inverse = _METHODS[3](native, session=session)
    unchanged()
    return _publish(inverse, (columns, rows), type(matrix), unchanged, "pseudoinverse")


def sparse_pseudoinverse(matrix, method):
    """Publish a checked Q(i) inverse while preserving the sparse class.

    Literal rational inputs keep the separate sparse rank-decomposition lane.
    This extension preflights all original complex cells before conversion;
    the native checker establishes all four Hermitian Penrose identities.
    """
    from ._row_reduction import _publish as publish_matrix

    if type(method) is not str:
        raise ValueError("invalid pinv method")
    if method == "ED":
        raise NotImplementedError("sparse pseudoinverse currently supports the RD method")
    if method != "RD":
        raise ValueError(f"invalid pinv method {method!r}")
    session = _active_callback_session()
    context = "sparse complex pseudoinverse"
    native, (rows, columns), unchanged = _capture(
        matrix, session, 3, context, allow_sparse=True, force_gaussian=True)
    unchanged()
    inverse = _METHODS[3](native, session=session)
    unchanged()
    return publish_matrix(inverse, (columns, rows), type(matrix), unchanged, context)


def solve_least_squares(matrix, rhs):
    """Return the unique Hermitian least-squares solution for original A/B."""
    _charge_nested_if_active()
    session = _active_callback_session()
    gaussian = session is not None or _needs_gaussian(matrix) or _needs_gaussian(rhs)
    left, (_, columns), left_unchanged = _capture(
        matrix, session, 4, "least squares", allow_sparse=True, force_gaussian=gaussian)
    right, (_, rhs_columns), right_unchanged = _capture(
        rhs, session, 4, "least squares", allow_sparse=True, force_gaussian=gaussian)

    def unchanged():
        left_unchanged()
        right_unchanged()

    unchanged()
    solution = _METHODS[4](left, right, session=session)
    unchanged()
    if any(type(matrix) is cls for cls in _SPARSE_CLASSES):
        from ._row_reduction import _publish as publish_matrix

        result_class = (_source.ImmutableSparseMatrix
                        if type(matrix) is _source.ImmutableSparseMatrix else type(rhs))
        return publish_matrix(solution, (columns, rhs_columns), result_class,
                              unchanged, "least squares")
    return _publish(solution, (columns, rhs_columns), type(matrix), unchanged, "least squares")


def gaussian_triangular_solve(matrix, rhs, lower, session, inputs):
    """Bind original Q(i) or polynomial cells and retain the coefficient class."""
    from ._row_reduction import _publish as publish_matrix

    context = "triangular solve"
    polynomial = []
    for ingress in inputs:
        _, base, state, _ = ingress
        _interfaces(23, context, base)
        _check_ingress(ingress)
        syntax = _METHODS[9] if base is _source.Matrix else _SPARSE_METHODS[4]
        if state[0] is None:
            raise NotImplementedError("triangular solve requires exact polynomial or Gaussian-rational entries")
        selected = not syntax(state[0], session=session)
        if selected:
            _interfaces(24, context, base)
            admit = _METHODS[21] if base is _source.Matrix else _SPARSE_METHODS[5]
            if not admit(state[0], session=session):
                raise NotImplementedError("triangular solve requires exact polynomial or Gaussian-rational entries")
        polynomial.append(selected)

    operation = 24 if any(polynomial) else 23

    def capture(value, index):
        return _capture(value, session, operation, context, allow_sparse=True,
                        force_gaussian=True, polynomial_rhs=polynomial[index], ingress=inputs[index])

    left, (rows, _), left_unchanged = capture(matrix, 0)
    right, (_, columns), right_unchanged = capture(rhs, 1)

    def unchanged():
        left_unchanged()
        right_unchanged()

    unchanged()
    solution = _METHODS[operation](left, right, lower, session=session)
    unchanged()
    result = publish_matrix(solution, (rows, columns), type(matrix), unchanged, context)
    unchanged()
    return result


def solve_exact(matrix, rhs, *, lu=False):
    """Return the unique exact solution of both retained original sources.

    The Q(i) and polynomial lanes check a left inverse and the full original
    residual. Square polynomial coefficient matrices require a nonzero constant
    determinant; conditional symbolic divisions are refused. Failure is
    terminal, including inconsistency and request exhaustion.
    """
    original_matrix, original_rhs = matrix, rhs
    if not any(parent is _source.Matrix or parent is _source.SparseMatrix
               for parent in _source._MRO.__get__(type(rhs))):
        raise TypeError("solve requires a built-in Matrix right-hand side")
    left_ingress = _ingress_snapshot(matrix, "exact linear solve")
    right_ingress = _ingress_snapshot(rhs, "exact linear solve")
    left_scalars, right_scalars = (lambda: None), (lambda: None)
    left_work, right_work = 0, 0
    if (left_ingress is not None and right_ingress is not None
            and (_needs_gaussian(matrix) or _needs_gaussian(rhs))):
        # Retain both original scalar forests before any reentrant charge.
        # Literal-rational calls keep their larger established source bounds.
        left_scalars, left_work = _capture_scalar_ingress(left_ingress, "exact linear solve")
        right_scalars, right_work = _capture_scalar_ingress(right_ingress, "exact linear solve")
    session = _active_callback_session()

    def ingress_unchanged():
        if _active_callback_session() is not session:
            raise RuntimeError("exact linear solve request changed during evaluation")
        _check_ingress(left_ingress)
        _check_ingress(right_ingress)
        left_scalars()
        right_scalars()

    _charge_nested_if_active(1 + left_work + right_work)
    ingress_unchanged()
    matrix, matrix_owner_unchanged = _legacy_rational_view(matrix, 7, "exact linear solve")
    rhs, rhs_owner_unchanged = _legacy_rational_view(rhs, 7, "exact linear solve")
    ingress_unchanged()
    gaussian = session is not None or _needs_gaussian(matrix) or _needs_gaussian(rhs)
    polynomial_coefficients = gaussian and _polynomial_rhs(matrix, session, ingress=left_ingress)
    ingress_unchanged()
    polynomial = gaussian and _polynomial_rhs(rhs, session, ingress=right_ingress)
    ingress_unchanged()
    if gaussian and (original_matrix is not matrix or original_rhs is not rhs):
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    left, (rows, columns), left_unchanged = _capture(
        matrix, session, 7, "exact linear solve", allow_sparse=True, force_gaussian=gaussian,
        polynomial_rhs=polynomial_coefficients, ingress=left_ingress,
        source_guard=ingress_unchanged)
    ingress_unchanged()
    right, (rhs_rows, rhs_columns), right_unchanged = _capture(
        rhs, session, 7, "exact linear solve", allow_sparse=True, force_gaussian=gaussian,
        polynomial_rhs=polynomial, ingress=right_ingress, source_guard=ingress_unchanged)
    ingress_unchanged()
    if rows != rhs_rows:
        raise ValueError("The matrices have incompatible number of rows")
    if rows != columns:
        if not lu and any(type(original_matrix) is cls for cls in _SPARSE_CLASSES):
            if rows < columns:
                raise ValueError("Under-determined system.")
            raise ValueError(
                "For over-determined system, M, having more rows than columns, "
                "try M.solve_least_squares(rhs).")
        if lu and rows < columns:
            raise NotImplementedError("Underdetermined systems not supported.")
        if not lu and columns != 0 and rhs_columns == 0:
            raise ValueError("Matrix det == 0; not invertible.")

    def unchanged():
        ingress_unchanged()
        matrix_owner_unchanged()
        rhs_owner_unchanged()
        left_unchanged()
        right_unchanged()

    unchanged()
    solution = _METHODS[7](left, right, session=session)
    unchanged()
    shape = (columns, rhs_columns)
    # Built-in LUsolve follows the RHS class for every shape/storage kind;
    # square legacy dense subclasses keep their established _new constructor.
    # Ordinary sparse solve promotes mutable coefficients to the RHS class,
    # while immutable sparse coefficients retain their own class.
    if any(type(original_matrix) is cls for cls in _SPARSE_CLASSES):
        owner = (original_rhs if lu or type(original_matrix) is _source.SparseMatrix
                 else original_matrix)
    else:
        owner = (original_rhs if lu
                 and (rows != columns or any(type(original_matrix) is known for known in _CLASSES))
                 and any(type(original_rhs) is known for known in _CLASSES + _SPARSE_CLASSES)
                 else original_matrix)
    cls = type(owner)
    if not any(cls is known for known in _CLASSES + _SPARSE_CLASSES):
        # Keep the legacy subclass's construction hook, then recheck every
        # original input in case that hook had effects during publication.
        result = owner._new(solution)
        _charge_nested_if_active()
        unchanged()
        return result
    if not any(cls is candidate for candidate in _SPARSE_CLASSES):
        return _publish(solution, shape, cls, unchanged, "exact linear solve")
    if (type(solution) is not _NATIVE
            or _METHODS[0].__get__(solution, _NATIVE) != shape):
        raise RuntimeError("exact linear solve returned invalid output storage or shape")
    _charge_nested_if_active(columns * rhs_columns + 1)
    sparse = _METHODS[6](solution)
    if (type(sparse) is not _SPARSE_NATIVE
            or _SPARSE_METHODS[0].__get__(sparse, _SPARSE_NATIVE) != shape):
        raise RuntimeError("exact linear solve returned invalid sparse output")
    result = object.__new__(cls)
    for slot, value in zip(_source._SLOTS[_source.SparseMatrix], (sparse, shape, None, 0)):
        slot.__set__(result, value)
    _charge_nested_if_active()
    unchanged()
    return result


def inverse_if_exact(matrix):
    """Select exact inverses, including supervised polynomial unit matrices.

    Standalone symbolic inverses retain their existing domain contract. Under
    a supervised request, polynomial inputs require a checked polynomial
    inverse; parameter-dependent denominators refuse. Every error after
    exact selection propagates unchanged.
    """
    session = _active_callback_session()
    context = "exact matrix inverse"
    original_matrix = matrix
    ingress = _ingress_snapshot(matrix, context)
    scalar_unchanged, scalar_work = (lambda: None), 0
    if session is not None and ingress is not None and _needs_gaussian(matrix):
        scalar_unchanged, scalar_work = _capture_scalar_ingress(ingress, context)

    def ingress_unchanged():
        if _active_callback_session() is not session:
            raise RuntimeError("exact matrix inverse request changed during evaluation")
        _check_ingress(ingress)
        scalar_unchanged()

    _charge_nested_if_active(1 + scalar_work)
    ingress_unchanged()
    matrix, owner_unchanged = _legacy_rational_view(matrix, 8, context)
    ingress_unchanged()
    if session is not None and original_matrix is not matrix:
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    sparse = any(type(matrix) is cls for cls in _SPARSE_CLASSES)
    base = _source.SparseMatrix if sparse else _source.Matrix
    native_type = _SPARSE_NATIVE if sparse else _NATIVE
    syntax = _SPARSE_METHODS[4] if sparse else _METHODS[9]
    _interfaces(8, context, base)
    slots = _source._SLOTS[base]
    state = tuple(slot.__get__(matrix, base) for slot in slots)
    native, _shape, surface, _generation = state
    if native is None:
        return None
    if type(native) is not native_type:
        raise ValueError("exact matrix inverse requires intact native matrix storage")
    # Literal rational storage keeps the existing larger source bounds. A
    # Gaussian syntax walk is needed only for the newly admitted grammar.
    exact = not _needs_gaussian(matrix) or syntax(native, session=session)
    owner_unchanged()
    ingress_unchanged()
    _source._unchanged(matrix, base, state, surface)
    polynomial = False
    if not exact:
        if session is None:
            return None
        polynomial = _polynomial_rhs(matrix, session, ingress=ingress)
        ingress_unchanged()
        if not polynomial:
            raise NotImplementedError(
                "active matrix inverse requests require closed exact Q(i) or commuting polynomial cells")
    source, shape, source_unchanged = _capture(
        matrix, session, 8, context, allow_sparse=True, polynomial_rhs=polynomial,
        ingress=ingress if matrix is original_matrix else None,
        source_guard=ingress_unchanged)

    def unchanged():
        ingress_unchanged()
        owner_unchanged()
        source_unchanged()

    unchanged()
    inverse = _METHODS[8](source, session=session)
    unchanged()
    if original_matrix is not matrix:
        result = original_matrix._new(inverse)
        unchanged()
        _charge_nested_if_active()
        return result
    if sparse:
        from ._row_reduction import _publish as publish_matrix

        return publish_matrix(inverse, shape, type(matrix), unchanged, context)
    return _publish(inverse, shape, type(matrix), unchanged, context)


def pinv_solve(matrix, rhs, arbitrary_matrix=None):
    """Return the complete checked Q(i) family X + P*W for original A/B.

    X is the unique minimum-norm least-squares solution; P is the Hermitian
    projector onto the complete kernel of A. Both are independently checked
    natively before the common bounded parameter renderer sees them.
    """
    from ._sparse_family import _ParameterMatrix, _render_family

    if not any(type(matrix) is cls for cls in _CLASSES + _SPARSE_CLASSES):
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    if not any(type(rhs) is cls for cls in _CLASSES + _SPARSE_CLASSES):
        raise TypeError("pinv_solve requires a built-in Matrix right-hand side")
    _charge_nested_if_active()
    session = _active_callback_session()
    context = "least-squares family"
    # The entire family lane, including literal rational sources, has the same
    # 32-axis bound. Admit each original before its sparse conversion, then
    # retain both snapshots through solving and publication.
    left, (rows, columns), left_unchanged = _capture(
        matrix, session, 5, context, allow_sparse=True, force_gaussian=True)
    right, (rhs_rows, rhs_columns), right_unchanged = _capture(
        rhs, session, 5, context, allow_sparse=True, force_gaussian=True)
    if rows != rhs_rows:
        raise ValueError("The matrices have incompatible number of rows")

    def unchanged():
        left_unchanged()
        right_unchanged()

    unchanged()
    shape = (columns, rhs_columns)
    supplied = (None if arbitrary_matrix is None else
                _ParameterMatrix(arbitrary_matrix, shape, session=session))
    if supplied is not None:
        _charge_nested_if_active(sum(supplied.sizes.values()) + 1)
    kinds = (type(matrix), type(rhs), type(arbitrary_matrix))
    result_type = (_source.ImmutableSparseMatrix if _source.ImmutableSparseMatrix in kinds else
                   _source.ImmutableDenseMatrix if _source.ImmutableDenseMatrix in kinds else
                   _source.Matrix)
    unchanged()
    minimum, projector = _METHODS[5](left, right, session=session)
    unchanged()
    if (type(minimum) is not _NATIVE or type(projector) is not _NATIVE
            or _METHODS[0].__get__(minimum, _NATIVE) != shape
            or _METHODS[0].__get__(projector, _NATIVE) != (columns, columns)):
        raise RuntimeError("native least-squares family has invalid output shapes")
    _charge_nested_if_active(columns * (columns + rhs_columns) + 1)
    minimum = _METHODS[6](minimum)
    projector = _METHODS[6](projector)
    unchanged()
    return _render_family(minimum, projector, shape, result_type, supplied, unchanged)
