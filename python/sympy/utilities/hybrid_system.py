"""Hybrid residual systems with native symbolic derivatives and explicit callback rows."""

import math
from dataclasses import dataclass
from itertools import islice

from ..core import Basic, Dummy, Eq, Relational, Symbol, Zero, _native, _surface_binding_key
from .hybrid import (
    _BASIC_VALUE, _HybridCallable, _callback_bindings, _compile_graph, _evaluation_budget,
    _evaluation_session, _native_operator, _output_snapshot, _session_ready, _snapshot_source,
    _steps,
)
from .lambdify import (
    _MAX_OUTPUTS, _argument_layout, _batch_arguments, _call_arguments, _charge,
    _check_evaluation_budget, _functions, _numeric_matrix_snapshot,
)

__all__ = ["compile_hybrid_residual_system"]
_RELATIONAL_SIDES = Relational.__dict__["_relational_sides"]


def _is_sequence(value):
    return type(value) is list or type(value) is tuple


def _arithmetic_equation_side(source, count, depth):
    """Admit native-only arithmetic without guessing any function's class."""
    _charge(count, depth)
    if source.is_number or source.is_symbol:
        return source
    if not (source.is_add or source.is_mul or source.is_pow):
        raise NotImplementedError(
            "native-only equations require retained Python sides for function expressions"
        )
    for child in source.args:
        _arithmetic_equation_side(child, count, depth + 1)
    return source


def _snapshot_equation(value, bindings, functions, count):
    """Lower an exact Eq from captured sides, without surface reconstruction."""
    _charge(count, 0)
    try:
        sides = _RELATIONAL_SIDES.__get__(value, Relational)
    except AttributeError:
        original = _BASIC_VALUE.__get__(value, Basic)
        if type(original) is not _native.Expr:
            raise TypeError("a native-only equation requires an exact native expression")
        # Check the full borrowed tree before .args clones either side. In
        # this fallback even an intrinsic-looking function name is ambiguous:
        # no original class survives to distinguish a custom alias from it.
        _native.CompiledFunction._validate_source(original)
        if original.func_name not in ("Equality", "Eq"):
            raise ValueError("native-only equation payload must be an equality")
        sides = original.args
        if len(sides) != 2:
            raise ValueError("native-only equality must have exactly two sides")
        left = ("closed", None, (), _arithmetic_equation_side(sides[0], count, 1))
        right = ("closed", None, (), _arithmetic_equation_side(sides[1], count, 2))
    else:
        if type(sides) is not tuple or len(sides) != 2:
            raise ValueError("equation source requires an exact captured pair of sides")
        left = _snapshot_source(sides[0], bindings, functions, count, 1,
                                native_admission=_arithmetic_equation_side)
        right = _snapshot_source(sides[1], bindings, functions, count, 2,
                                 native_admission=_arithmetic_equation_side)

    def combine(kind, children):
        if all(child[3] is not None for child in children):
            return ("closed", None, (), _native_operator(kind, None, [child[3] for child in children]))
        return (kind, None, children, None)

    _charge(count, 1)
    negative_one = _snapshot_source(-1, bindings, functions, count, 2)
    # Retain lhs-before-rhs occurrence order and both original domains. The
    # checked snapshots precede every newly constructed native Add/Mul node.
    return combine("add", (left, combine("mul", (negative_one, right))))


def _source_vectors(residuals, jacobian, columns):
    """Snapshot both inputs before inspecting their admitted vector shapes."""
    from ..matrices import ImmutableDenseMatrix, ImmutableSparseMatrix, Matrix, SparseMatrix
    from ..solvers.numerical import _MAX_SYSTEM_RESIDUALS

    cls = type(residuals)
    matrix_types = (Matrix, ImmutableDenseMatrix, SparseMatrix, ImmutableSparseMatrix)
    residual_is_matrix = any(cls is kind for kind in matrix_types)
    captured_residuals = _output_snapshot(residuals)
    if residual_is_matrix:
        if len(captured_residuals) == 1:
            values = list(captured_residuals[0])
        elif captured_residuals and all(len(row) == 1 for row in captured_residuals):
            values = [row[0] for row in captured_residuals]
        else:
            raise ValueError("hybrid residual matrix must be a nonempty row or column vector")
    elif _is_sequence(captured_residuals):
        values = list(captured_residuals)
    else:
        values = [captured_residuals]
    rows = len(values)
    if not 1 <= rows <= _MAX_SYSTEM_RESIDUALS:
        raise ValueError("hybrid residuals must contain 1 through 256 entries")
    if any(_is_sequence(value) for value in values):
        raise TypeError("hybrid residuals must be a scalar or a flat vector")
    if jacobian is None or type(jacobian) is dict:
        supplied = {}
        if jacobian is not None:
            size = len(jacobian)
            if size > rows:
                raise ValueError("hybrid Jacobian overrides exceed the stored output limit")
            items = tuple(islice(dict.items(jacobian), size + 1))
            if len(items) != size or len(jacobian) != size:
                raise ValueError("hybrid Jacobian overrides changed during their snapshot")
            stored = rows
            for index, row in items:
                if type(index) is not int or not 0 <= index < rows:
                    raise ValueError("hybrid Jacobian override must use an in-range integer row")
                sparse = type(row) is dict
                if not sparse and (not _is_sequence(row) or len(row) != columns):
                    raise TypeError("each dense hybrid Jacobian override requires one entry per variable")
                count = len(row)
                stored += count
                if stored > _MAX_OUTPUTS:
                    raise ValueError("hybrid Jacobian overrides exceed the stored output limit")
                if sparse:
                    coordinates = tuple(islice(dict.items(row), count + 1))
                    if len(coordinates) != count or len(row) != count:
                        raise ValueError("hybrid Jacobian row changed during its snapshot")
                    if any(type(c) is not int or not 0 <= c < columns for c, _ in coordinates):
                        raise ValueError("sparse hybrid Jacobian columns must be in-range integers")
                    entries = tuple(sorted(coordinates))
                else:
                    entries = tuple(enumerate(islice(row, count + 1)))
                # Only row containers are mutable inputs here. Reject nested
                # containers before any matrix snapshot or scalar lowering.
                if len(entries) != count or any(
                    _is_sequence(v) or any(type(v) is kind for kind in matrix_types)
                    for _, v in entries
                ):
                    raise TypeError("hybrid Jacobian override entries must be scalar")
                supplied[index] = entries
        automatic = tuple(index for index in range(rows) if index not in supplied)
        entries = (((r, c), value) for r in sorted(supplied)
                   for c, value in supplied[r])
        return values, entries, automatic
    if type(jacobian) is SparseMatrix or type(jacobian) is ImmutableSparseMatrix:
        m, n, entries = _numeric_matrix_snapshot(jacobian, sparse_coordinates=True)
        if (m, n) != (rows, columns):
            raise TypeError("hybrid Jacobian shape must match the residual and variable counts")
        if rows + len(entries) > _MAX_OUTPUTS:
            raise ValueError("hybrid residual/Jacobian exceeds the combined stored output limit")
        return values, entries, ()
    _require_dense_shape(rows, columns)
    captured_jacobian = _output_snapshot(jacobian)
    if not _is_sequence(captured_jacobian) or len(captured_jacobian) != rows:
        raise TypeError("hybrid Jacobian must have one explicit row per residual")
    if any(not _is_sequence(row) or len(row) != columns for row in captured_jacobian):
        raise TypeError("hybrid Jacobian rows must match the flat variable order")
    if any(_is_sequence(value) for row in captured_jacobian for value in row):
        raise TypeError("hybrid Jacobian entries must be scalar expressions")
    return values, (((r, c), entry) for r, row in enumerate(captured_jacobian)
                    for c, entry in enumerate(row)), ()


def _verified_rows(roots, automatic, axes, derivatives):
    """Splice the checked source programs and their checked sparse partials together."""
    sources = []
    for row in automatic:
        source = roots[row][3]
        if source is None:
            raise ValueError(f"hybrid residual row {row} contains callbacks and requires a Jacobian override")
        sources.append(source)
    checked = _native.VerifiedResidualSystem(sources, list(axes))
    pattern = checked.jacobian_pattern
    if len(roots) + len(derivatives) + len(pattern) > _MAX_OUTPUTS:
        raise ValueError("hybrid residual/Jacobian exceeds the combined stored output limit")
    programs = iter(checked._hybrid_programs())
    for row in automatic:
        roots[row] = ("verified_program", next(programs), (), None)
    for (local_row, column), program in zip(pattern, programs, strict=True):
        derivatives[automatic[local_row], column] = ("verified_program", program, (), None)


def _jacobian_evidence(rows):
    if all(row == "user_supplied" for row in rows):
        return "user_supplied"
    if all(row == "verified_symbolic" for row in rows):
        return "verified_symbolic"
    return "mixed"


def _require_dense_shape(rows, columns):
    from ..solvers.numerical import _MAX_JACOBIAN_ENTRIES

    if rows * columns > _MAX_JACOBIAN_ENTRIES or rows * (columns + 1) > _MAX_OUTPUTS:
        raise ValueError("hybrid residual/Jacobian exceeds the dense entry or combined output limit")


def _initial_point(initial, columns):
    from ..solvers.numerical import _finite_real

    if _is_sequence(initial):
        if len(initial) != columns:
            raise TypeError("hybrid solve initial vector must match the number of variables")
        try:
            captured = tuple(initial[index] for index in range(columns))
        except IndexError:
            raise ValueError("hybrid solve initial vector changed during its snapshot") from None
        if len(initial) != columns:
            raise ValueError("hybrid solve initial vector changed during its snapshot")
    elif columns == 1:
        captured = (initial,)
    else:
        raise TypeError("hybrid solve initial values must be an exact list or tuple")
    return [_finite_real(value, "initial value") for value in captured]


def _axis_binding(axis):
    """Read a typed atom without consulting mutable assumptions or overrides."""
    if type(axis) is not Symbol and type(axis) is not Dummy:
        raise TypeError("hybrid parameter keys must be exact Symbol or Dummy objects")
    source = _BASIC_VALUE.__get__(axis, Basic)
    if type(source) is not _native.Expr or not source.is_symbol:
        raise ValueError("hybrid parameter axis must retain its captured native symbol")
    return source.symbol_binding


def _parameter_index(axis, variable_keys):
    key = _surface_binding_key(_axis_binding(axis))
    try:
        return variable_keys.index(key)
    except ValueError:
        raise ValueError("hybrid solve parameter is not a captured typed variable") from None


def _parameter_coordinates(parameters, variable_keys, budget, session):
    """Capture fixed values and the remaining axes before any callback effect."""
    columns = len(variable_keys)
    if parameters is None:
        return tuple(range(columns)), None
    if type(parameters) is not dict:
        raise TypeError("hybrid solve parameters must be an exact built-in dict")
    count = len(parameters)
    if count > columns:
        raise ValueError("hybrid solve has more parameters than compiled variables")
    _system_work(budget, session, columns * (count + 2) + 1)
    try:
        items = tuple(islice(dict.items(parameters), columns + 1))
    except RuntimeError:
        raise ValueError("hybrid solve parameters changed during their snapshot") from None
    if len(items) != count or len(parameters) != count:
        raise ValueError("hybrid solve parameters changed during their snapshot")
    if not items:
        return tuple(range(columns)), None

    from ..solvers.numerical import _finite_real

    fixed = [None] * columns
    for axis, value in items:
        index = _parameter_index(axis, variable_keys)
        if fixed[index] is not None:
            raise ValueError("hybrid solve has duplicate typed parameter identities")
        fixed[index] = _finite_real(value, "parameter value")
    unknowns = tuple(index for index, value in enumerate(fixed) if value is None)
    if not unknowns:
        raise ValueError("hybrid solve requires at least one unbound variable")
    _session_ready(session)
    _check_evaluation_budget(budget)
    return unknowns, tuple(fixed)


def _source_point(point, unknowns, fixed, budget, session):
    if fixed is None:
        return point
    _system_work(budget, session, len(fixed) + len(unknowns) + 1)
    full = list(fixed)
    for index, value in zip(unknowns, point):
        full[index] = value
    return full


def _dense_rows(rows, columns, pattern, entries, budget, session):
    _system_work(budget, session, rows * columns + len(entries) + 1)
    result = [[0.0] * columns for _ in range(rows)]
    for (row, column), value in zip(pattern, entries):
        result[row][column] = value
    _session_ready(session)
    _check_evaluation_budget(budget)
    return result


def _canonical_zero(value, snapshot):
    """Omit only already-admitted, originally exact integer-zero atoms."""
    cls = type(value)
    if cls is int or cls is bool:
        original_zero = value == 0
    elif cls is Zero:
        original_zero = True
    elif cls is _native.Expr and value.is_integer:
        original_zero = value.exact_numerator() == 0
    else:
        return False
    if not original_zero:
        return False
    # Admission lowers built-in ints and bools through py_rational, retaining
    # native Rational(0, 1) rather than Integer(0). Check the original exact
    # atom above, then accept either exact native representation of its zero.
    # Float literals, held arithmetic and custom objects remain excluded by
    # their original type; no custom equality, printer or zero hook runs here.
    closed = snapshot[3]
    return (snapshot[0] == "closed" and type(closed) is _native.Expr
            and (closed.is_integer or closed.is_rational)
            and closed.exact_numerator() == 0)


def _system_work(budget, session, count):
    """Charge bounded shell work to the request's existing owning ledgers."""
    _session_ready(session)
    _check_evaluation_budget(budget)
    session.charge_nested_steps(count)
    _steps(budget, count)


def _product_vector(vector, expected, lane, budget, session):
    if not _is_sequence(vector) or len(vector) != expected:
        raise TypeError(f"hybrid {lane} must be an exact list or tuple of length {expected}")
    _system_work(budget, session, expected + 1)
    try:
        captured = tuple(vector[index] for index in range(expected))
    except IndexError:
        raise ValueError(f"hybrid {lane} changed during its snapshot") from None
    if len(vector) != expected:
        raise ValueError(f"hybrid {lane} changed during its snapshot")
    values = _call_arguments((None,) * expected, captured, native=True)
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"hybrid {lane} values must be finite")
    _session_ready(session)
    _check_evaluation_budget(budget)
    return values


def _reduce_product(rows, columns, pattern, entries, vector, transpose, budget, session):
    size = columns if transpose else rows
    _system_work(budget, session, 2 * size + 1)
    result = [0.0] * size
    corrections = [0.0] * size
    for (row, column), derivative in zip(pattern, entries):
        _system_work(budget, session, 6)
        target, coordinate = (column, row) if transpose else (row, column)
        contribution = derivative * vector[coordinate]
        if not math.isfinite(contribution):
            raise ValueError("hybrid Jacobian product contribution must remain finite")
        previous = result[target]
        total = previous + contribution
        if not math.isfinite(total):
            raise ValueError("hybrid Jacobian product partial sum must remain finite")
        if abs(previous) >= abs(contribution):
            corrections[target] += (previous - total) + contribution
        else:
            corrections[target] += (contribution - total) + previous
        result[target] = total
    _system_work(budget, session, size + 1)
    for index in range(size):
        result[index] += corrections[index]
        if not math.isfinite(result[index]):
            raise ValueError("hybrid Jacobian product corrected sum must remain finite")
    _session_ready(session)
    _check_evaluation_budget(budget)
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _HybridLinearization:
    """One numerical observation with the derivative provenance of each row."""

    point: tuple
    residuals: tuple
    jacobian_pattern: tuple
    jacobian_values: tuple
    jacobian_row_evidence: tuple
    _variable_keys: tuple

    @property
    def evidence(self):
        return "approximate_with_user_callbacks"

    @property
    def jacobian_evidence(self):
        return _jacobian_evidence(self.jacobian_row_evidence)

    def _product(self, vector, transpose, budget, session):
        rows, columns = len(self.residuals), len(self.point)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            lane = "weights" if transpose else "direction"
            values = _product_vector(vector, rows if transpose else columns, lane, budget, active)
            return _reduce_product(rows, columns, self.jacobian_pattern, self.jacobian_values,
                                   values, transpose, budget, active)

    def jacobian_vector_product(self, direction, *, budget=None, session=None):
        """Apply the sampled Jacobian to a new direction."""
        return self._product(direction, False, budget, session)

    def jacobian_transpose_vector_product(self, weights, *, budget=None, session=None):
        """Apply its transpose to a new vector of residual weights."""
        return self._product(weights, True, budget, session)

    def implicit_parameter_tangent(self, direction, *, budget=None, session=None):
        """Solve J_unknown dx = -J_parameter dp from this one observation.

        Supply an exact dict mapping each parameter axis to its finite direction
        component, including zero for a parameter held fixed. The other axes
        are unknowns. Return their tangent in captured variable order. This
        requires a square, numerically full-rank unknown Jacobian. At a root
        the result estimates a directional implicit derivative. Elsewhere it
        is a tangent to the sampled residual level set.
        """
        from ..solvers._newton_qr import BlockQR
        from ..solvers.numerical import _MAX_JACOBIAN_ENTRIES

        rows, columns = len(self.residuals), len(self.point)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            if type(direction) is not dict or not direction:
                raise TypeError("implicit parameter direction requires a nonempty exact dict")
            unknowns, fixed = _parameter_coordinates(direction, self._variable_keys, budget, active)
            if rows != len(unknowns):
                raise ValueError("implicit parameter tangent requires a square unknown Jacobian")
            _system_work(budget, active, 4 * (rows + columns + len(self.jacobian_pattern)))
            solver = BlockQR(rows, unknowns, self.jacobian_pattern, _MAX_JACOBIAN_ENTRIES)
            # Fold the minus sign into the direction. Unknown axes contribute
            # zero on the right, even when their sampled derivatives are nonzero.
            negative_direction = [0.0 if value is None else -value for value in fixed]
            rhs = _reduce_product(rows, columns, self.jacobian_pattern, self.jacobian_values,
                                  negative_direction, False, budget, active)
            _system_work(budget, active, solver.work_units)
            tangent, _ = solver.step(self.jacobian_values, rhs)
            _session_ready(active)
            _check_evaluation_budget(budget)
            return tangent

    def implicit_parameter_adjoint(self, parameters, weights, *, budget=None, session=None):
        """Pull unknown-coordinate weights back to the named parameter axes.

        Supply a nonempty exact list or tuple of distinct captured parameter
        axes, and finite weights for the remaining axes in captured variable
        order. The result is in the supplied parameter order. One transposed
        solve computes lambda from J_unknown.T @ lambda = weights, followed
        by the sparse product -J_parameter.T @ lambda. This reuses the
        sampled callback values and requires a square, full-rank unknown
        Jacobian. At a regular root the result estimates the sensitivity of a
        scalar objective through its unknowns; add any direct dependence of
        the objective on its parameters separately.
        """
        from ..solvers._newton_qr import BlockQR
        from ..solvers.numerical import _MAX_JACOBIAN_ENTRIES

        rows, columns = len(self.residuals), len(self.point)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            if not _is_sequence(parameters) or not parameters:
                raise TypeError("implicit adjoint parameters must be a nonempty exact list or tuple")
            count = len(parameters)
            if columns - count != rows or rows == 0:
                raise ValueError("implicit parameter adjoint requires a square unknown Jacobian")
            _system_work(budget, active, columns * (count + 2) + 1)
            axes = tuple(islice(parameters, count + 1))
            if len(axes) != count or len(parameters) != count:
                raise ValueError("implicit adjoint parameters changed during their snapshot")
            parameter_slots = {}
            for slot, axis in enumerate(axes):
                index = _parameter_index(axis, self._variable_keys)
                if index in parameter_slots:
                    raise ValueError("duplicate implicit adjoint parameter")
                parameter_slots[index] = slot
            unknowns = [i for i in range(columns) if i not in parameter_slots]
            unknown_slots = {i: slot for slot, i in enumerate(unknowns)}
            rhs = _product_vector(weights, rows, "unknown weights", budget, active)
            _system_work(budget, active, 6 * (rows + columns + len(self.jacobian_pattern)))
            transpose, unknown_values = [], []
            parameter_pattern, parameter_values = [], []
            for (row, axis), value in zip(self.jacobian_pattern, self.jacobian_values):
                if axis in parameter_slots:
                    parameter_pattern.append((row, parameter_slots[axis]))
                    parameter_values.append(value)
                else:
                    transpose.append((unknown_slots[axis], row))
                    unknown_values.append(value)

            solver = BlockQR(rows, range(rows), transpose, _MAX_JACOBIAN_ENTRIES)
            _system_work(budget, active, solver.work_units)
            dual, _ = solver.step(unknown_values, rhs)
            return _reduce_product(rows, count, parameter_pattern, parameter_values,
                                   [-v for v in dual], True, budget, active)

    def least_squares_value_gradient(self, *, budget=None, session=None):
        """Return (half squared residual norm, J.T @ residuals) from this observation."""
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            _system_work(budget, active, len(self.residuals) + 1)
            norm = math.hypot(*self.residuals)
            cost = (0.5 * norm) * norm
            if not math.isfinite(cost):
                raise ValueError("hybrid least-squares cost must remain finite")
            gradient = _reduce_product(
                len(self.residuals), len(self.point), self.jacobian_pattern,
                self.jacobian_values, self.residuals, True, budget, active,
            )
            return cost, gradient

    def gauss_newton_product(self, direction, *, budget=None, session=None):
        """Return J.T @ (J @ direction) using the same sampled sparse entries twice."""
        rows, columns = len(self.residuals), len(self.point)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            vector = _product_vector(direction, columns, "direction", budget, active)
            forward = _reduce_product(rows, columns, self.jacobian_pattern, self.jacobian_values,
                                      vector, False, budget, active)
            return _reduce_product(rows, columns, self.jacobian_pattern, self.jacobian_values,
                                   forward, True, budget, active)


class _HybridResidualSystem:
    """One immutable residual/Jacobian graph with recorded row provenance."""

    __slots__ = (
        "_program", "_residual_program", "_rows", "_columns", "_jacobian_pattern", "_variable_keys",
        "_row_evidence",
    )

    def __init__(self, program, residual_program, rows, columns, pattern, variable_keys, row_evidence):
        if hasattr(self, "_program"):
            raise AttributeError("hybrid residual systems are immutable")
        object.__setattr__(self, "_program", program)
        object.__setattr__(self, "_residual_program", residual_program)
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_columns", columns)
        object.__setattr__(self, "_jacobian_pattern", tuple(pattern))
        object.__setattr__(self, "_variable_keys", tuple(variable_keys))
        object.__setattr__(self, "_row_evidence", tuple(row_evidence))

    def __setattr__(self, name, value):
        raise AttributeError("hybrid residual systems are immutable")

    def __delattr__(self, name):
        raise AttributeError("hybrid residual systems are immutable")

    def __reduce_ex__(self, protocol):
        raise TypeError("hybrid residual systems have no portable or pickle transport")

    @property
    def variables(self):
        """Captured argument objects, in flat numerical coordinate order."""
        return self._program.variables

    @property
    def variable_count(self):
        return self._columns

    @property
    def residual_count(self):
        return self._rows

    @property
    def jacobian_pattern(self):
        """Immutable row-major coordinates of captured derivative expressions."""
        return self._jacobian_pattern

    @property
    def callback_slots(self):
        return self._program.callback_slots

    @property
    def operation_count(self):
        return self._program.operation_count

    @property
    def evidence(self):
        return "approximate_with_user_callbacks"

    @property
    def jacobian_evidence(self):
        return _jacobian_evidence(self.jacobian_row_evidence)

    @property
    def jacobian_row_evidence(self):
        """Origin of each complete Jacobian row in the original residual order."""
        return self._row_evidence

    def _dense_jacobian(self, entries, budget, session):
        return _dense_rows(self._rows, self._columns, self._jacobian_pattern, entries, budget, session)

    def _evaluate_dense(self, inputs, budget, session):
        residuals, entries = self._program._evaluate(inputs, budget, session)
        result = (residuals, self._dense_jacobian(entries, budget, session))
        _session_ready(session)
        _check_evaluation_budget(budget)
        return result

    def evaluate(self, *values, budget=None, session=None):
        """Return residual values and dense Jacobian rows in source order."""
        _require_dense_shape(self._rows, self._columns)
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            inputs = _call_arguments(self._program._layout, values, native=True)
            result = self._evaluate_dense(inputs, budget, active)
            _session_ready(active)
            _check_evaluation_budget(budget)
            return result

    __call__ = evaluate

    def evaluate_sparse(self, *values, budget=None, session=None):
        """Return residuals and derivative values aligned with jacobian_pattern.

        Every residual occurrence precedes every stored derivative occurrence.
        Numerical zeros remain stored, including callback returns and held
        expressions. Only originally exact canonical zero atoms are omitted.
        """
        return self._program(*values, budget=budget, session=session)

    def linearize(self, *values, budget=None, session=None):
        """Sample all residual and stored derivative occurrences in one supervised call.

        The immutable result holds numerical tuples in flat variable and stored
        coordinate order. Its products reuse these exact samples even if a Python
        callback would return a different value on its next invocation.
        """
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            inputs = _call_arguments(self._program._layout, values, native=True)
            return self._sample(inputs, budget, active)

    def _sample(self, inputs, budget, active, *, trial=False):
        _system_work(budget, active, self._rows + self._columns + len(self._jacobian_pattern) + 1)
        result = self._program._evaluate(inputs, budget, active, reject_native_domain=trial)
        if result is None:
            return None
        residuals, entries = result
        sample = _HybridLinearization(tuple(inputs), tuple(residuals), self._jacobian_pattern,
                                      tuple(entries), self.jacobian_row_evidence, self._variable_keys)
        _session_ready(active)
        _check_evaluation_budget(budget)
        return sample

    def residuals(self, *values, budget=None, session=None):
        """Evaluate the residual prefix without invoking derivative callbacks."""
        return self._residual_program(*values, budget=budget, session=session)

    def jacobian(self, *values, budget=None, session=None):
        """Check every original residual before returning the asserted Jacobian.

        This evaluates residual callback occurrences too: an asserted derivative
        must not erase the original source's domain checks or observable effects.
        """
        _require_dense_shape(self._rows, self._columns)
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            inputs = _call_arguments(self._program._layout, values, native=True)
            result = self._evaluate_dense(inputs, budget, active)[1]
            _session_ready(active)
            _check_evaluation_budget(budget)
            return result

    def _product(self, vector, values, transpose, budget, session):
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            expected = self._rows if transpose else self._columns
            lane = "weights" if transpose else "direction"
            vector = _product_vector(vector, expected, lane, budget, active)
            inputs = _call_arguments(self._program._layout, values, native=True)
            # Evaluate the complete captured occurrence graph exactly once,
            # even for a zero vector. Reductions cannot skip an earlier domain
            # check or an asserted derivative's observable Python effect.
            entries = self._program._evaluate(inputs, budget, active)[1]
            return _reduce_product(self._rows, self._columns, self._jacobian_pattern, entries,
                                   vector, transpose, budget, active)

    def jacobian_vector_product(self, direction, *values, budget=None, session=None):
        """Return J times a finite flat direction in captured variable order.

        All source and stored derivative callbacks run once, including with a
        zero direction. The approximate result uses the asserted Jacobian;
        it supplies no independently checked derivative evidence.
        """
        return self._product(direction, values, False, budget, session)

    def jacobian_transpose_vector_product(self, weights, *values, budget=None, session=None):
        """Return transposed J times finite weights in residual order.

        Every residual and stored derivative is evaluated before reduction,
        including rows with zero weight. Products and partial sums must remain
        finite. Completed Python effects survive failure; no partial values
        are returned.
        """
        return self._product(weights, values, True, budget, session)

    def evaluate_batch(self, rows, *, budget=None, session=None):
        """Evaluate complete dense residual/Jacobian pairs under one request.

        Every row is admitted before effects start. A later failure publishes
        no partial result list; already completed Python effects remain visible.
        """
        _require_dense_shape(self._rows, self._columns)
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            # The public batch still returns dense rows, so its original
            # dense input/output admission bound must not become sparse.
            outputs = self._rows * (self._columns + 1)
            inputs = _batch_arguments(self._program._layout, rows, self._columns, outputs)
            if any(not math.isfinite(value) for row in inputs for value in row):
                raise ValueError("hybrid numerical inputs must be finite")
            _system_work(budget, active, len(inputs) + 1)
            result = [self._evaluate_dense(point, budget, active) for point in inputs]
            _session_ready(active)
            _check_evaluation_budget(budget)
            return result

    def solve_least_squares(self, initial, *, gtol=1e-10, maxiter=64, max_step_norm=1e6,
                            linear_solver="dense", rank_policy="full", parameters=None,
                            budget=None, session=None):
        """Fit all residuals with equal weights using bounded, pivoted Gauss-Newton QR.

        Returns a NumericLeastSquaresCandidate at a sampled point where the
        infinity norm of J.T @ r is at most gtol. Residuals may be nonzero.
        With rank_policy="full" the Jacobian needs full numerical column rank
        away from stationarity. With rank_policy="minimum_norm", a complete
        orthogonal decomposition computes the shortest Gauss-Newton step in
        the original variable coordinates, including for underdetermined systems.
        This step criterion does not select a minimum-norm nonlinear solution.
        Callback values and Jacobian entries are sampled together once per
        trial under the same session. The returned diagnostics use the accepted
        sample. A callback exception propagates immediately. A native trial
        domain refusal can backtrack before the first callback in that trial.

        Use linear_solver="block_qr" to factor disconnected sparse blocks
        without building a dense Jacobian. The default "dense" uses one QR
        factorization. Both allow up
        to 1024 iterations, and clip the step by its infinity norm. Initial
        coordinates are flat and follow the compiled variable order. Use
        parameters={axis: value} to freeze selected typed axes. The initial
        point, result.point, result.variables and stationarity test then use
        the remaining axes in original order. Every observation still checks
        every original residual and derivative, including parameter callbacks.
        """
        from ._hybrid_least_squares import solve_least_squares

        return solve_least_squares(self, initial, gtol, maxiter, max_step_norm,
                                   linear_solver, budget, session, rank_policy=rank_policy,
                                   parameters=parameters)

    def solve_bounded_least_squares(self, initial, bounds, *, parameters=None, gtol=1e-10,
                                    maxiter=64, max_step_norm=1e6, budget=None, session=None):
        """Fit residuals on a box with a projected-gradient stopping criterion.

        Supply one (lower, upper) pair per unfixed coordinate in original
        order. None denotes an open-ended side and equal bounds fix an axis.
        The initial point and every numerical callback observation are feasible.
        Block QR solves on free coordinates, using minimum-norm directions
        for deficient blocks. Clipped steps use Armijo backtracking and a
        feasible gradient direction when clipping loses descent. Results
        report the actual box, gradient, projected gradient and both norms.
        The reported stationarity is numerical and uses the captured Jacobian.
        """
        from ._hybrid_least_squares import solve_least_squares

        if bounds is None:
            raise TypeError("bounded least squares requires coordinate bounds")
        return solve_least_squares(self, initial, gtol, maxiter, max_step_norm, "block_qr",
                                   budget, session, rank_policy="minimum_norm",
                                   parameters=parameters, bounds=bounds)

    def solve(self, initial, *, parameters=None, tol=1e-12, maxiter=200,
              linear_solver="dense", budget=None, session=None):
        """Return an approximate column Matrix using bounded pivoted-QR Newton.

        With linear_solver="block_qr", partition the sparse pattern on unknown
        coordinates and solve each connected block with pivoted QR. This admits
        systems above the combined dense-output limit. Residuals, parameter
        derivatives, callback order and line search remain global.

        Jacobian rows retain their recorded symbolic or caller provenance.
        Square and overdetermined systems use the same scaling, rank,
        residual/step tolerances and fixed work bounds as ordinary ``nsolve``.
        A zero binary64 residual may terminate before derivative evaluation.
        Initial values are a flat exact list/tuple in ``variables`` order,
        or a scalar for one variable, even if ordinary arguments are nested.

        ``parameters`` optionally fixes selected compiled axes without
        recompiling. It is an exact dict from captured typed Symbol/Dummy
        identities to finite real values. All other axes are unknowns, in
        their original order; ``initial`` and the returned Matrix contain
        only those unknowns. At least one unknown must remain. Parameter
        values and identities are snapshotted before callbacks run. Every
        evaluation keeps the full source, and every Jacobian evaluation
        checks all original columns before selecting unknown columns.
        Changing the caller's mapping or symbol assumptions during a solve
        cannot change the captured parameter values or coordinate binding.

        One callback session and EvaluationBudget span all iterations, native
        fragments, logical dense work and backtracking. An omitted ledger is
        inherited from an enclosing hybrid request. Each evaluation executes
        its callback occurrences afresh; no purity or state consistency is
        assumed. Only a native domain failure before any callback occurrence
        in that trial may backtrack. A failure after an effect, a callback
        exception, cancellation or resource exhaustion propagates immediately.
        Completed effects cannot be rolled back. No root claim is granted.
        """
        from ..core import Float
        from ..matrices import Matrix
        from ..solvers._newton_qr import BlockQR
        from ..solvers.numerical import (
            _MAX_JACOBIAN_ENTRIES, _iterate_system_functions, _newton_options,
        )

        if type(linear_solver) is not str or linear_solver not in ("dense", "block_qr"):
            raise ValueError("hybrid linear_solver must be dense or block_qr")
        if linear_solver == "dense":
            _require_dense_shape(self._rows, self._columns)
        _check_evaluation_budget(budget)
        with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
            tolerance = _newton_options(tol, maxiter)
            unknowns, fixed = _parameter_coordinates(
                parameters, self._variable_keys, budget, active,
            )
            columns = len(unknowns)
            if self._rows < columns:
                raise ValueError("hybrid solve needs at least as many equations as variables")
            values = _initial_point(initial, columns)
            solver = None
            if linear_solver == "block_qr":
                units = self._rows + self._columns + len(self._jacobian_pattern)
                _system_work(budget, active, 4 * units)
                solver = BlockQR(self._rows, unknowns, self._jacobian_pattern, _MAX_JACOBIAN_ENTRIES)

            def source_point(point):
                return _source_point(point, unknowns, fixed, budget, active)

            def residuals(point, *, budget=None):
                return self._residual_program._evaluate(source_point(point), budget, active)

            def jacobian(point, *, budget=None):
                if solver is not None:
                    return self._program._evaluate(source_point(point), budget, active)[1]
                complete = self._evaluate_dense(source_point(point), budget, active)[1]
                if fixed is None:
                    return complete
                # Parameter derivative domains and effects run before columns
                # are projected out of the numerical linear solve.
                _system_work(budget, active, self._rows * columns + 1)
                return [[row[index] for index in unknowns] for row in complete]

            def trial_residuals(point, *, budget=None):
                return self._residual_program._evaluate(
                    source_point(point), budget, active, reject_native_domain=True,
                )

            def charge_work(units):
                _session_ready(active)
                active.charge_nested_steps(units)

            root = _iterate_system_functions(
                values, tolerance, maxiter, rows=self._rows, columns=columns,
                residuals=residuals, jacobian=jacobian, trial_residuals=trial_residuals,
                budget=budget, charge_work=charge_work, linear_solver=solver,
            )
            _session_ready(active)
            _check_evaluation_budget(budget)
            result = Matrix([Float(value) for value in root])
            _session_ready(active)
            _check_evaluation_budget(budget)
            return result


def compile_hybrid_residual_system(residuals, args, *, jacobian=None, callbacks):
    """Compile residuals with native symbolic partials or caller-supplied Jacobian rows.

    ``residuals`` is a scalar, flat list/tuple, or row/column Matrix. An ``Eq``
    uses its originally captured Python sides, preserving custom class identity.
    Native-only equations without those sides admit arithmetic/atoms only;
    function-bearing sides refuse instead of recovering a class by name.
    The same rule applies to native-only subtrees of retained sides: use held
    Add/Mul/Pow forms to preserve function operand classes through arithmetic.
    ``args`` uses the ordinary numerical argument layout, including nested lists/tuples.
    Omit ``jacobian`` to generate and independently check all supported native
    symbolic partials. For mixed systems pass an exact dict mapping zero-based
    residual indices to complete derivative rows in flattened variable order.
    A row may also be an exact dict mapping zero-based column indices to
    derivatives. Omitted columns are caller-declared zeros, and an empty dict
    supplies a zero row. Sparse overrides count only their stored entries
    toward the output limit.
    Every row containing a Python callback needs an override. Other rows use
    the native sparse Jacobian verifier, including its original-domain checks
    and specialized derivative bytecode. Unsupported native derivations raise.
    A matrix or exact list/tuple of rows still supplies the entire Jacobian.
    Compilation never invokes a Python derivative hook or numerical callback.
    ``jacobian_row_evidence`` records ``verified_symbolic`` or ``user_supplied``
    for each row. A system using both reports ``jacobian_evidence == "mixed"``.

    ``callbacks`` follows ``compile_numeric_hybrid``: an exact dict from exact
    custom Function classes to callables returning finite built-in real values.
    Mapping, layout, both sources and occurrence order are captured once.
    Residual occurrences precede Jacobian occurrences, and repeated occurrences
    are never deduplicated. Use held forms to retain custom surface identity.

    The immutable result exposes ``evaluate``, ``residuals``, ``jacobian``,
    ``evaluate_batch`` and ``solve``. ``jacobian_pattern`` is a row-major tuple
    of stored derivative coordinates, and ``evaluate_sparse`` returns residuals
    plus values aligned with that pattern. Only originally exact canonical
    zero atoms are omitted: float zeros, held zero expressions and callback
    occurrences remain. ``jacobian_vector_product(direction, *values)`` and
    ``jacobian_transpose_vector_product(weights, *values)`` evaluate every
    residual and stored derivative once, even with zero direction or weights,
    then reduce without allocating dense Jacobian rows. Direction and weights
    are finite flat exact lists/tuples in variable and residual order.
    Products and partial sums must remain finite. ``linearize(*values)`` samples
    once. Its ``least_squares_value_gradient()`` computes half the squared
    residual norm and the sparse transpose product with the residuals. Its
    ``gauss_newton_product(direction)`` applies the normal matrix to a vector.
    Both reuse this observation, including its exact callback occurrence values.
    The observation's ``implicit_parameter_tangent({axis: direction, ...})``
    estimates how the remaining variables change at constant residual. It
    solves the square projected Jacobian system using the same sample.
    Its ``implicit_parameter_adjoint(parameters, weights)`` computes the
    transposed sensitivity for all listed parameters with one block QR solve.

    ``solve(initial, parameters={axis: value, ...})`` reuses this exact graph
    while fixing selected typed axes. Initial values and the returned Matrix
    follow the remaining variables in their original order. Every Jacobian
    evaluation retains all original columns, including parameter derivative
    callbacks. The existing zero-residual exit can precede derivative
    evaluation; no substitution, recompilation or proof is implied.

    Numerical calls accept ``budget`` and ``session``. Dense reconstruction,
    product reductions, batches and solves retain one owning session and
    cumulative ledger, including nested hybrid requests. Arbitrary Python
    callback work, CPython object allocation and compilation remain outside native accounting;
    callbacks have no forced cancellation guarantee.

    Exact sparse Jacobian matrices are captured in row-major stored-coordinate
    order. Their implicit zeros require no source traversal or graph actions.
    Up to 64 variables and 256 residuals are admitted. Dense evaluation and
    dense solves require at most 4096 combined dense outputs. Block QR solves
    use the stored pattern and admit at most 4096 entries per connected block. Sparse evaluation
    and products admit larger shapes within the 4096 stored output/action and
    65536 native instruction caps. Evaluated values are finite binary64
    approximations. The compiled hybrid system retains per-row provenance.
    """
    from ..solvers.numerical import _MAX_SYSTEM_VARIABLES

    functions = _functions()
    bindings = _callback_bindings(callbacks, functions)
    layout, variables = _argument_layout(args)
    columns = len(variables)
    if not 1 <= columns <= _MAX_SYSTEM_VARIABLES:
        raise ValueError("hybrid systems require 1 through 64 variables")
    axis_bindings = tuple(_axis_binding(variable) for variable in variables)
    variable_keys = tuple(_surface_binding_key(binding) for binding in axis_bindings)
    if len(set(variable_keys)) != columns:
        raise ValueError("hybrid systems have duplicate typed numerical variables")
    residuals, jacobian, automatic = _source_vectors(residuals, jacobian, columns)
    rows = len(residuals)
    count = [0]
    roots = [
        _snapshot_equation(value, bindings, functions, count) if type(value) is Eq
        else _snapshot_source(value, bindings, functions, count)
        for value in residuals
    ]
    derivatives = {}
    for coordinate, value in jacobian:
        node = _snapshot_source(value, bindings, functions, count)
        if not _canonical_zero(value, node):
            derivatives[coordinate] = node
    if automatic:
        _verified_rows(roots, automatic, axis_bindings, derivatives)
    pattern = sorted(derivatives)
    roots.extend(derivatives[coordinate] for coordinate in pattern)
    automatic_set = frozenset(automatic)
    row_evidence = tuple("verified_symbolic" if row in automatic_set else "user_supplied"
                         for row in range(rows))
    residual_shape = (list, tuple(range(rows)))
    shape = (tuple, (residual_shape, (list, tuple(range(rows, len(roots))))))
    actions, outputs, slots, operations = _compile_graph(roots, variables, bindings=axis_bindings)
    program = _HybridCallable(layout, shape, variables, actions, outputs, slots, operations)
    # Emission is postorder with every residual root before every Jacobian
    # root. This view shares the same captured instructions and callbacks;
    # it does not recompile or reread a mutable caller source or mapping.
    prefix = actions[:outputs[rows - 1] + 1]
    callback_count = sum(kind == "callback" for kind, _, _ in prefix)
    residual_operations = sum(payload.operation_count for kind, payload, _ in prefix
                              if kind in ("native_input", "native_slots"))
    residual_program = _HybridCallable(
        layout, residual_shape, variables, prefix, outputs[:rows],
        slots[:callback_count], residual_operations,
    )
    return _HybridResidualSystem(
        program, residual_program, rows, columns, pattern, variable_keys, row_evidence,
    )
