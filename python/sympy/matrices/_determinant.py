"""Checked complex and polynomial determinants without cofactor expansion."""

from ..core import _active_callback_session, _charge_nested_if_active, _native, _wrap
from . import _pseudoinverse as _exact
from ._row_reduction import _selected


def determinant_if_needed(matrix):
    """Select the bounded exact route from the retained original source."""
    from ._polynomial_invariants import capture
    from ._triangular_spectrum import multivariate_triangular_determinant

    # Preserve the established factored standalone triangular result, whose
    # envelope can exceed the small expanded polynomial coefficient lane.
    standalone = _active_callback_session() is None
    if standalone:
        polynomial = multivariate_triangular_determinant(matrix)
        if polynomial is not None:
            return polynomial
    captured = capture(matrix, 27, "polynomial determinant", polynomial_only=True)
    if captured is not None:
        from ..solvers import _polynomial_linear as polynomial

        native, shape, unchanged, records, ingress = captured
        value = _exact._METHODS[27](native, session=_active_callback_session())
        unchanged()
        if type(value) is not _native.Expr:
            raise RuntimeError("polynomial determinant returned an invalid native scalar")
        polynomial._interfaces()
        size = _exact._source._POLYNOMIAL_NATIVE[1](value)
        _charge_nested_if_active(6*size + 1)
        unchanged()
        owners = {}
        for record in records:
            owners.setdefault(record[4], (record[0], record[1]))
        result = polynomial._lift(value, owners)
        if shape == (1, 1) and ingress[3] is not None:
            retained = ingress[3]
            result = (retained[0] if ingress[1] is _exact._source.Matrix
                      else retained.get((0, 0), result))
        unchanged()
        _charge_nested_if_active()
        unchanged()
        return result
    if not standalone:
        polynomial = multivariate_triangular_determinant(matrix)
        if polynomial is not None:
            return polynomial
    original = matrix
    matrix, owner_unchanged = _exact._legacy_rational_view(matrix, 16, "exact determinant")
    if not _selected(matrix):
        owner_unchanged()
        return None
    if matrix is not original:
        raise NotImplementedError("custom matrix subclasses require a supervised override lane")
    session = _active_callback_session()
    native, shape, source_unchanged = _exact._capture(
        matrix, session, 16, "exact determinant", allow_sparse=True, force_gaussian=True)

    def unchanged():
        owner_unchanged()
        source_unchanged()

    unchanged()
    value = _exact._METHODS[16](native, session=session)
    unchanged()
    if type(value) is not _native.Expr:
        raise RuntimeError("exact determinant returned invalid native output")
    _charge_nested_if_active()
    result = _wrap(value)
    if shape == (1, 1):
        dense = any(type(matrix) is cls for cls in _exact._CLASSES)
        base = _exact._source.Matrix if dense else _exact._source.SparseMatrix
        retained = _exact._source._SLOTS[base][2].__get__(matrix, base)
        if retained is not None:
            # Once the original source has passed the complete native check,
            # retain the profile's singleton held-cell identity. A hidden
            # undefined operand was already rejected and cannot escape here.
            result = retained[0] if dense else retained.get((0, 0), result)
    unchanged()
    _charge_nested_if_active()
    unchanged()
    return result
