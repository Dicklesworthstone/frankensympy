"""Unweighted least-squares fitting of one supervised hybrid residual graph."""

import math

from ..solvers._newton_qr import BlockQR, _least_squares_step
from ..solvers.numerical import _MAX_JACOBIAN_ENTRIES, _MAX_LINEAR_WORK, _MAX_SYSTEM_EVALUATIONS, _qr_options
from .hybrid import _evaluation_budget, _evaluation_session, _session_ready
from .hybrid_system import (
    _HybridLinearization, _dense_rows, _initial_point, _parameter_coordinates,
    _require_dense_shape, _source_point, _system_work,
)
from .lambdify import NumericLeastSquaresCandidate, _check_evaluation_budget


def _armijo_target(gradient, step, budget, session):
    """Return a positive full-step decrease threshold, retaining extreme finite scales."""
    _system_work(budget, session, 3 * len(step) + 1)
    terms = [g * d for g, d in zip(gradient, step)]
    if all(math.isfinite(term) and (term != 0 or g == 0 or d == 0)
           for term, g, d in zip(terms, gradient, step)):
        try:
            descent = math.fsum(terms)
        except OverflowError:
            pass
        else:
            if descent > 0:
                return descent * 0.0001
    # Binary64 operands are exact dyadic rationals with bounded (at most
    # 1075-bit) denominators. A finite objective can have a directional derivative above the largest float.
    # Retain the true slope sign and compare the Armijo fraction without overflow.
    from fractions import Fraction

    _system_work(budget, session, 256 * len(step) + 1)
    descent = sum(Fraction(g) * Fraction(d) for g, d in zip(gradient, step))
    if descent <= 0:
        raise ValueError("hybrid least squares has no descent direction")
    return descent / 10_000


def solve_least_squares(system, initial, gtol, maxiter, max_step_norm, linear_solver, budget, session, *, rank_policy="full", parameters=None):
    rows = system.residual_count
    if type(rank_policy) is not str or rank_policy not in ("full", "minimum_norm"):
        raise ValueError("hybrid least-squares rank_policy must be full or minimum_norm")
    minimum_norm = rank_policy == "minimum_norm"
    if type(linear_solver) is not str or linear_solver not in ("dense", "block_qr"):
        raise ValueError("hybrid least-squares linear_solver must be dense or block_qr")
    with _evaluation_session(session) as active, _evaluation_budget(budget) as budget:
        gtol, maxiter, max_step_norm = _qr_options("hybrid least squares", gtol, maxiter, max_step_norm)
        unknowns, fixed = _parameter_coordinates(parameters, system._variable_keys, budget, active)
        columns = len(unknowns)
        if rows < columns and not minimum_norm:
            raise ValueError("hybrid least squares requires at least as many residuals as variables")
        if linear_solver == "dense":
            _require_dense_shape(rows, columns)
        point = _initial_point(initial, columns)
        variables = tuple(system.variables[i] for i in unknowns)
        pattern = system.jacobian_pattern
        slots = None
        if fixed is not None:
            _system_work(budget, active, 3 * (len(pattern) + columns) + 1)
            local = {axis: i for i, axis in enumerate(unknowns)}
            slots = tuple(i for i, (_, col) in enumerate(pattern) if col in local)
            pattern = tuple((row, local[col]) for row, col in pattern if col in local)
        evaluations = 0
        block_qr = None
        if linear_solver == "block_qr":
            _system_work(budget, active, 4 * (rows + columns + len(system.jacobian_pattern)))
            block_qr = BlockQR(rows, tuple(range(columns)), pattern, _MAX_JACOBIAN_ENTRIES)

        def observe(point, *, trial=False):
            nonlocal evaluations
            if evaluations >= _MAX_SYSTEM_EVALUATIONS:
                raise ValueError("hybrid least squares exhausted its evaluation limit")
            evaluations += 1
            full = _source_point(point, unknowns, fixed, budget, active)
            sample = system._sample(full, budget, active, trial=trial)
            if sample is None:
                return None
            if slots is not None:
                _system_work(budget, active, columns + len(slots) + 1)
                sample = _HybridLinearization(tuple(point), sample.residuals, pattern,
                                              tuple(sample.jacobian_values[i] for i in slots),
                                              sample.jacobian_row_evidence)
            cost, gradient = sample.least_squares_value_gradient(budget=budget, session=active)
            return sample, cost, gradient, max(map(abs, gradient))

        observation = observe(point)
        qr_work = rows * columns * (columns + 1) if block_qr is None else block_qr.work_units
        for iteration in range(maxiter + 1):
            sample, cost, gradient, gradient_norm = observation
            if gradient_norm <= gtol:
                _system_work(budget, active, rows + columns + 1)
                result = NumericLeastSquaresCandidate(
                    sample.point, variables, sample.residuals, cost, gradient_norm,
                    iteration, evaluations, "gradient_tolerance",
                    "hybrid_qr" if block_qr is None else "hybrid_block_qr",
                )
                _session_ready(active)
                _check_evaluation_budget(budget)
                return result
            if iteration == maxiter:
                break
            if (iteration + 1) * qr_work > _MAX_LINEAR_WORK:
                raise ValueError("hybrid least squares exhausted its QR work limit")
            _system_work(budget, active, qr_work)
            if block_qr is None:
                matrix = _dense_rows(rows, columns, pattern, sample.jacobian_values, budget, active)
                step, _ = _least_squares_step(matrix, sample.residuals, equilibrate_rows=False, minimum_norm=minimum_norm)
            else:
                step, _ = block_qr.step(sample.jacobian_values, sample.residuals, equilibrate_rows=False, minimum_norm=minimum_norm)
            norm = max(map(abs, step))
            if norm > max_step_norm:
                step = [value * (max_step_norm / norm) for value in step]
            target = _armijo_target(gradient, step, budget, active)

            fraction = 1.0
            accepted = False
            for backtracks in range(32):
                _system_work(budget, active, 3 * columns + 1)
                trial = [x - fraction * d for x, d in zip(point, step)]
                if trial == point:
                    break
                if all(map(math.isfinite, trial)):
                    candidate = observe(trial, trial=True)
                    if candidate is not None:
                        # Constant residuals cancel exactly even when they dominate
                        # the reported cost. Compare paired squares without subtracting
                        # two rounded totals. Both observations already have finite cost.
                        _system_work(budget, active, 5 * rows + 1)
                        decrease = math.fsum(
                            (a - b) * (0.5 * a + 0.5 * b)
                            for a, b in zip(sample.residuals, candidate[0].residuals)
                        )
                        if ((decrease > 0 and decrease >= target / (1 << backtracks))
                                or (decrease == 0 and candidate[3] < gradient_norm)):
                            point, observation = trial, candidate
                            accepted = True
                            break
                fraction *= 0.5
            if not accepted:
                raise ValueError("hybrid least-squares line search failed before stationarity")
        raise ValueError("hybrid least squares exceeded its iteration limit before stationarity")
