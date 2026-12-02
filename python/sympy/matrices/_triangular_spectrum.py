"""Diagonal invariants of permutation-triangular matrices over QQ[parameters]."""

from ..core import (
    Dummy, Mul, Pow, Rational, Symbol, _active_callback_session, _charge_nested_if_active,
    _surface_binding_key, _symbol_binding, _wrap,
)
from ..polys import _coefficient_queries
from ..solvers import _sparse_linear as symbols
from . import _definiteness as source
from . import _pseudoinverse
from .sparse import _STRUCTURAL_NATIVE_NNZ, _ZERO
from ._structure_graph import permutation_triangular


def _polynomial_key(raw, session):
    """An exact coefficient map, independent of held or expanded presentation."""
    if raw.is_integer or raw.is_rational:
        numerator = raw.exact_numerator()
        return (((), numerator, raw.exact_denominator()),) if numerator else ()
    bindings = raw.free_symbol_bindings
    if not bindings:
        bindings = [_symbol_binding(Symbol("_fsym_triangular_parameter"))]
    keys = [_surface_binding_key(binding) for binding in bindings]
    terms = _coefficient_queries._project(raw, bindings, "QQ", "lex", session)
    return tuple(
        (tuple((key, exponent) for key, exponent in zip(keys, powers) if exponent),
         coefficient.exact_numerator(), coefficient.exact_denominator())
        for powers, coefficient in terms
    )


def _triangular_diagonal(matrix, dense, ingress, session):
    """Bind every source cell before publishing a diagonal invariant."""
    cls = type(matrix)
    if ingress is None:
        raise NotImplementedError("triangular polynomial operation requires an original built-in matrix")
    _, base, state, retained = ingress
    native, (n, _), _, _ = state
    if native is None:
        raise NotImplementedError("triangular matrix requires closed polynomial cells")
    source._interfaces()
    if retained is None:
        raw = source._NATIVE_CELLS[base][1](native)
        total = 0
        for value in raw if dense else raw.values():
            total += source._POLYNOMIAL_NATIVE[1](value)
            if total > 131_072:
                raise ValueError("triangular matrix exceeds the polynomial source bound")
        retained = (tuple(_wrap(value) for value in raw) if dense else
                    {key: _wrap(value) for key, value in raw.items()})
    cells = ({divmod(i, n): v for i, v in enumerate(retained) if v is not _ZERO}
             if dense else retained)
    _charge_nested_if_active(1 + 5*(n + len(cells)))
    edges = [coord for coord, value in cells.items() if value is not _ZERO]
    if not permutation_triangular(n, edges):
        _pseudoinverse._check_ingress(ingress)
        return None

    # Bind every original coordinate and every distinct retained scalar owner.
    # A held zero on the unused side cannot hide a pole or a foreign object.
    _charge_nested_if_active(1 + len(retained))
    unique = {id(v): v for v in cells.values()}
    unique[id(_ZERO)] = _ZERO
    scalars = source._closed(unique.values(), polynomial=True)
    if scalars is None:
        raise NotImplementedError("triangular matrix requires closed commuting polynomial entries")
    source._bind_gaussian(native, base, retained, scalars, polynomial=True)
    symbols._interfaces()
    records = []
    seen = set()
    for value, _, stored, _, _ in scalars:
        if type(value) in (Symbol, Dummy) and id(value) not in seen:
            seen.add(id(value))
            records.extend(symbols._coordinates((value,), 1))
        elif type(value) is Pow:
            _, exponent = source._SCALAR_NATIVE[0](stored[0])
            if not exponent.is_integer or not 1 <= exponent.exact_numerator() <= 64:
                raise NotImplementedError("triangular polynomial powers require exponents from 1 to 64")
        elif type(value) is source._IMAGINARY_TYPE:
            raise NotImplementedError("triangular matrix requires rational polynomial coefficients")

    def unchanged():
        if type(matrix) is not cls:
            raise RuntimeError("triangular matrix class mutated during evaluation")
        if _active_callback_session() is not session:
            raise RuntimeError("triangular matrix request changed during evaluation")
        symbols._check_coordinates(records)
        source._unchanged(matrix, base, state, retained, scalars)

    unchanged()
    return [cells.get((i, i), _ZERO) for i in range(n)], unchanged


def symbolic_triangular_spectrum(matrix, dense):
    """Count polynomial diagonal values, identifying equivalent forms."""
    session = _active_callback_session()
    ingress = _pseudoinverse._ingress_snapshot(matrix, "symbolic triangular spectrum")
    captured = _triangular_diagonal(matrix, dense, ingress, session)
    if captured is None:
        return None
    diagonal, unchanged = captured
    representatives = {}
    multiplicities = {}
    cache = {}
    for value in diagonal:
        owner = id(value)
        if owner not in cache:
            raw = source._SCALAR_SLOTS[0].__get__(value, source.Basic)
            cache[owner] = _polynomial_key(raw, session)
        key = cache[owner]
        if not key:
            root = _ZERO
        elif len(key) == 1 and not key[0][0]:
            root = Rational(key[0][1], key[0][2])
        else:
            root = representatives.setdefault(key, value)
        multiplicities[root] = multiplicities.get(root, 0) + 1
    _charge_nested_if_active(1 + len(diagonal))
    unchanged()
    return multiplicities


def multivariate_triangular_determinant(matrix):
    """Select a bounded multivariate input before the univariate determinant.

    Return the diagonal product in factored form. Keep the established Q[x]
    interpolation lane (including its expanded result) for one generator.
    """
    matrix_class = type(matrix)
    dense = any(matrix_class is cls for cls in _pseudoinverse._CLASSES)
    if not dense and not any(type(matrix) is cls for cls in _pseudoinverse._SPARSE_CLASSES):
        return None
    base = source.Matrix if dense else source.SparseMatrix
    slots = source._SLOTS[base]
    shape = slots[1].__get__(matrix, base)
    if (type(shape) is not tuple or len(shape) != 2
            or any(type(size) is not int or size < 0 for size in shape)):
        raise ValueError("invalid determinant matrix shape")
    rows, cols = shape
    if rows != cols or not 8 < rows <= 256:
        return None
    native = slots[0].__get__(matrix, base)
    if type(native) is not source._NATIVE[base]:
        return None
    session = _active_callback_session()
    ingress = _pseudoinverse._ingress_snapshot(matrix, "polynomial determinant")
    source._interfaces()
    # Read exact typed bindings from the original native graph. Both the
    # expression-size probe and allocation for each binding list are bounded.
    count = rows*cols if dense else _STRUCTURAL_NATIVE_NNZ.__get__(native, type(native))
    _charge_nested_if_active(1 + count)
    _pseudoinverse._check_ingress(ingress)
    if source._NATIVE_METHODS[base][1].__get__(native, type(native)):
        return None
    raw = source._NATIVE_CELLS[base][1](native)
    bindings = set()
    total = 0
    for value in raw if dense else raw.values():
        if value.is_integer or value.is_rational:
            continue
        try:
            size = source._POLYNOMIAL_NATIVE[1](value)
        except NotImplementedError:
            # Unsupported scalar grammar selects the established determinant.
            break
        total += size
        if total > 131_072:
            raise ValueError("triangular determinant exceeds the polynomial source bound")
        _charge_nested_if_active(1 + size)
        bindings.update(_surface_binding_key(binding) for binding in value.free_symbol_bindings)
        if len(bindings) > 1:
            break
    _pseudoinverse._check_ingress(ingress)
    if type(matrix) is not matrix_class or _active_callback_session() is not session:
        raise RuntimeError("determinant source or request changed during selection")
    if len(bindings) <= 1:
        return None
    captured = _triangular_diagonal(matrix, dense, ingress, session)
    if captured is None:
        return None
    diagonal, unchanged = captured
    # Mul retains polynomial factors, avoiding expansion into all monomials.
    # A zero diagonal cannot bypass the original off-diagonal domain checks.
    _charge_nested_if_active(1 + len(diagonal))
    unchanged()
    # Bound the bit growth of a product of rational coefficients and the
    # cost of reading repeated factors before invoking scalar canonicalization.
    bits = 0
    projected = {}
    factors = []
    for factor in diagonal:
        owner = id(factor)
        if owner not in projected:
            raw = source._SCALAR_SLOTS[0].__get__(factor, source.Basic)
            terms = _polynomial_key(raw, session)
            size = sum(p.bit_length() + q.bit_length() for _, p, q in terms)
            if not terms:
                factor = _ZERO
            elif len(terms) == 1 and not terms[0][0]:
                factor = Rational(terms[0][1], terms[0][2])
            projected[owner] = factor, size
        factor, size = projected[owner]
        factors.append(factor)
        bits += size
        if bits > 16_384:
            raise ValueError("triangular determinant exceeds the coefficient height bound")
    _charge_nested_if_active(1 + bits)
    unchanged()
    value = Mul(*factors)
    _charge_nested_if_active()
    unchanged()
    return value
