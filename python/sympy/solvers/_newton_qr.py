"""Equilibrated QR steps for dense and structurally disconnected Newton systems."""

import math


def _least_squares_step(jacobian, residuals, *, equilibrate_rows=True):
    """Solve ``J * step = residual`` by equilibrated, pivoted Householder QR.

    Row equilibration prevents independently scaled equations from disappearing;
    column equilibration preserves small but nonzero variable sensitivities.
    Column-pivoted QR avoids forming normal equations and their squared condition
    number. Numerically rank-deficient systems refuse. This is approximate
    linear algebra, with no root, rank, or conditioning certificate implied.
    """
    original_rows = len(jacobian)
    rows, columns = original_rows, len(jacobian[0])
    if not equilibrate_rows:
        # A zero row has no projection onto any column. An arbitrarily large
        # constant residual should not perturb the finite-precision QR step.
        active = [(row, value) for row, value in zip(jacobian, residuals) if any(row)]
        if len(active) < columns:
            raise ValueError("least-squares Jacobian is numerically rank-deficient")
        jacobian, residuals = zip(*active)
        rows = len(active)
    weights = [max(abs(value), *(abs(entry) for entry in row)) or 1.0
               for row, value in zip(jacobian, residuals)]
    if not equilibrate_rows:
        # A common scale preserves the minimizer of an unweighted residual
        # objective. Relative row weights would change an inconsistent fit.
        weights = [max(weights)] * rows
    matrix = [[entry / weight for entry in row]
              for row, weight in zip(jacobian, weights)]
    rhs = [value / weight for value, weight in zip(residuals, weights)]
    scales = [max(abs(row[column]) for row in matrix) for column in range(columns)]
    if any(scale == 0.0 for scale in scales):
        raise ValueError("nsolve Jacobian is numerically rank-deficient away from a root")
    for row in matrix:
        for column in range(columns):
            row[column] /= scales[column]

    permutation = list(range(columns))
    largest_norm = max(math.hypot(*(row[column] for row in matrix))
                       for column in range(columns))
    rank_threshold = 8.0 * math.ulp(1.0) * max(rows, columns) * largest_norm
    for column in range(columns):
        norms = [math.hypot(*(matrix[row][other] for row in range(column, rows)))
                 for other in range(column, columns)]
        pivot = column + max(range(len(norms)), key=norms.__getitem__)
        norm = norms[pivot - column]
        if norm <= rank_threshold:
            raise ValueError("nsolve Jacobian is numerically rank-deficient or ill-conditioned")
        if pivot != column:
            for row in matrix:
                row[column], row[pivot] = row[pivot], row[column]
            permutation[column], permutation[pivot] = permutation[pivot], permutation[column]

        diagonal = -math.copysign(norm, matrix[column][column])
        reflector = [matrix[column][column] - diagonal]
        reflector.extend(matrix[row][column] for row in range(column + 1, rows))
        reflector_norm = math.hypot(*reflector)
        reflector = [value / reflector_norm for value in reflector]
        for other in range(column + 1, columns):
            projection = 2.0 * math.fsum(
                value * matrix[column + offset][other]
                for offset, value in enumerate(reflector)
            )
            for offset, value in enumerate(reflector):
                matrix[column + offset][other] -= projection * value
        projection = 2.0 * math.fsum(
            value * rhs[column + offset] for offset, value in enumerate(reflector)
        )
        for offset, value in enumerate(reflector):
            rhs[column + offset] -= projection * value
        matrix[column][column] = diagonal
        for row in range(column + 1, rows):
            matrix[row][column] = 0.0

    permuted = [0.0] * columns
    for row in range(columns - 1, -1, -1):
        remainder = math.fsum(matrix[row][column] * permuted[column]
                              for column in range(row + 1, columns))
        permuted[row] = (rhs[row] - remainder) / matrix[row][row]
        if not math.isfinite(permuted[row]):
            raise ValueError("nsolve linear solve left the finite real domain")
    step = [0.0] * columns
    for column, original in enumerate(permutation):
        step[original] = permuted[column] / scales[original]
    if any(not math.isfinite(value) for value in step):
        raise ValueError("nsolve Newton step left the finite real domain")
    return step, weights if equilibrate_rows else [1.0] * original_rows


class BlockQR:
    """Partition the frozen Jacobian pattern after projecting out fixed parameters."""

    def __init__(self, rows, unknowns, pattern, max_entries):
        self.columns = len(unknowns)
        positions = {axis: i for i, axis in enumerate(unknowns)}
        row_entries = [[] for _ in range(rows)]
        column_rows = [[] for _ in unknowns]
        for slot, (row, axis) in enumerate(pattern):
            if axis in positions:
                col = positions[axis]
                row_entries[row].append((col, slot))
                column_rows[col].append(row)

        # Each connected component of the row/column incidence graph has an
        # independent orthogonal factorization. Empty columns are singleton blocks.
        self.blocks = []
        seen_columns = set()
        seen_rows = set()
        self.work_units = rows + self.columns + len(pattern)
        for first in range(self.columns):
            if first in seen_columns:
                continue
            columns = [first]
            members = []
            seen_columns.add(first)
            for col in columns:
                for row in column_rows[col]:
                    if row in seen_rows:
                        continue
                    seen_rows.add(row)
                    members.append(row)
                    for neighbor, _ in row_entries[row]:
                        if neighbor not in seen_columns:
                            seen_columns.add(neighbor)
                            columns.append(neighbor)
            columns.sort()
            members.sort()
            m, n = len(members), len(columns)
            if m * n > max_entries:
                raise ValueError("hybrid block QR exceeds the per-block dense entry limit")
            column_index = {col: i for i, col in enumerate(columns)}
            scatter = [(i, column_index[col], slot) for i, row in enumerate(members)
                       for col, slot in row_entries[row]]
            self.blocks.append((members, columns, scatter))
            self.work_units += m * n * (n + 1)

    def step(self, entries, residuals, *, equilibrate_rows=True):
        result = [0.0] * self.columns
        # Constant rows still participate in the global line search and convergence.
        weights = ([abs(value) or 1.0 for value in residuals] if equilibrate_rows
                   else [1.0] * len(residuals))
        for rows, columns, scatter in self.blocks:
            if len(rows) < len(columns):
                raise ValueError("nsolve Jacobian block is structurally rank-deficient")
            matrix = [[0.0] * len(columns) for _ in rows]
            for row, column, slot in scatter:
                matrix[row][column] = entries[slot]
            delta, scales = _least_squares_step(matrix, [residuals[i] for i in rows],
                                                equilibrate_rows=equilibrate_rows)
            for col, value in zip(columns, delta):
                result[col] = value
            if equilibrate_rows:
                for row, value in zip(rows, scales):
                    weights[row] = value
        return result, weights
