"""Original-source admission for checked polynomial matrix invariants."""

from ..core import _active_callback_session, _charge_nested_if_active
from ..polys import _coefficient_queries
from . import _pseudoinverse as exact


def capture(matrix, operation, context, *, polynomial_only=False, argument_guard=None):
    """Select a small polynomial source before any invariant arithmetic.

    Standalone literal-rational matrices and larger structured sources keep
    their established algorithms. A false syntax probe selects the legacy
    standalone lane; admission, mutation, resource and cancellation failures
    after selection are terminal. Sparse sources are admitted before copying
    to the bounded native dense view.
    """
    session = _active_callback_session()
    ingress = exact._ingress_snapshot(matrix, context)
    if ingress is None:
        if session is not None:
            raise NotImplementedError("custom matrix subclasses require a supervised override lane")
        return None
    base, state = ingress[1:3]
    native, shape, _, _ = state
    if shape[0] != shape[1] or max(shape) > 32:
        return None
    exact._interfaces(operation, context, base)
    literal = not exact._needs_gaussian(matrix)
    if literal and (session is None or polynomial_only):
        return None
    scalar_unchanged, scalar_work = exact._capture_scalar_ingress(ingress, context)

    def original_unchanged():
        # Reuse the retained original session descriptors, including terminal
        # cancellation after a reentrant final publication charge.
        _coefficient_queries._current(session)
        exact._check_ingress(ingress)
        scalar_unchanged()
        if argument_guard is not None:
            argument_guard()

    original_unchanged()
    _charge_nested_if_active(1 + scalar_work)
    original_unchanged()
    dense = base is exact._source.Matrix
    if native is None:
        if session is not None:
            raise NotImplementedError("%s requires closed exact polynomial cells" % context)
        return None
    if polynomial_only:
        gaussian = exact._METHODS[9] if dense else exact._SPARSE_METHODS[4]
        numeric = gaussian(native, session=session)
        original_unchanged()
        if numeric:
            return None
    syntax = exact._METHODS[21] if dense else exact._SPARSE_METHODS[5]
    selected = syntax(native, session=session)
    original_unchanged()
    if not selected:
        if session is not None:
            raise NotImplementedError("%s requires closed exact polynomial cells" % context)
        return None
    result, shape, source_unchanged, symbols = exact._capture_with_symbols(
        matrix, session, operation, context, allow_sparse=True, polynomial_rhs=True,
        ingress=ingress, source_guard=original_unchanged)

    def unchanged():
        original_unchanged()
        source_unchanged()

    unchanged()
    return result, shape, unchanged, symbols, ingress
