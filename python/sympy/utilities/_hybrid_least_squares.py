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


def _armijo_target(gradient, step, budget, session, *, permit_fallback=False):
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
        if permit_fallback:
            return None
        raise ValueError("hybrid least squares has no descent direction")
    return descent / 10_000


class _BoundedFit(NumericLeastSquaresCandidate):
    """An observed box-stationary point with immutable full and projected gradients."""

    __slots__ = ("bounds", "gradient", "projected_gradient", "projected_gradient_norm")

    def __init__(self, sample, variables, cost, gradient, projected, bounds, iteration, evaluations):
        super().__init__(sample.point, variables, sample.residuals, cost, max(map(abs, gradient)),
                         iteration, evaluations, "projected_gradient_tolerance", "hybrid_bounded_qr")
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "gradient", tuple(gradient))
        object.__setattr__(self, "projected_gradient", tuple(projected))
        object.__setattr__(self, "projected_gradient_norm", max(map(abs, projected)))


def _capture_box(bounds, point, budget, active):
    from ._bounded_least_squares import _endpoint
    from ._certified_numeric import _sequence

    _system_work(budget, active, 5 * len(point) + 1)
    pairs = tuple(_sequence(pair, 2, "bound endpoint pair")
                  for pair in _sequence(bounds, len(point), "bounds"))
    box = tuple((_endpoint(lo, True), _endpoint(hi, False)) for lo, hi in pairs)
    if any(not lo <= x <= hi for x, (lo, hi) in zip(point, box)):
        raise ValueError("hybrid initial point must lie inside ordered coordinate bounds")
    return box


def _blocked(x, g, lo, hi):
    return lo == hi or (x == lo and g > 0) or (x == hi and g < 0)


def _feasible_direction(point, direction, box, limit):
    norm = max(map(abs, direction))
    scale = limit / norm if norm > limit else 1.0
    hits = []
    for x, d, (lo, hi) in zip(point, direction, box):
        if d > 0 and math.isfinite(lo):
            distance, bound = (x - lo) / d, lo
        elif d < 0 and math.isfinite(hi):
            distance, bound = (x - hi) / d, hi
        else:
            distance, bound = math.inf, x
        hits.append((distance, bound))
        scale = min(scale, distance)
    # Stop exactly on the first blocking face. Independent clipping changes
    # the orientation of the QR step and can approach a bound indefinitely.
    endpoint = [bound if distance == scale else max(lo, min(hi, x - d * scale))
                for x, d, (lo, hi), (distance, bound) in zip(point, direction, box, hits)]
    step = [x - y if math.isfinite(y) else d * scale for x, y, d in zip(point, endpoint, direction)]
    return step, endpoint


def solve_least_squares(system, initial, gtol, maxiter, max_step_norm, linear_solver, budget,
                        session, *, rank_policy="full", parameters=None, bounds=None):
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
        box = None if bounds is None else _capture_box(bounds, point, budget, active)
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
        if linear_solver == "block_qr" and box is None:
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
                                              sample.jacobian_row_evidence,
                                              tuple(system._variable_keys[i] for i in unknowns))
            cost, gradient = sample.least_squares_value_gradient(budget=budget, session=active)
            if box is None:
                projected = gradient
            else:
                _system_work(budget, active, columns + 1)
                projected = [0.0 if _blocked(x, g, lo, hi) else g
                             for x, g, (lo, hi) in zip(point, gradient, box)]
            return sample, cost, gradient, max(map(abs, projected)), projected

        observation = observe(point)
        qr_work = rows * columns * (columns + 1) if block_qr is None else block_qr.work_units
        linear_work = 0
        for iteration in range(maxiter + 1):
            sample, cost, gradient, gradient_norm, projected = observation
            if gradient_norm <= gtol:
                _system_work(budget, active, rows + columns + 1)
                if box is None:
                    result = NumericLeastSquaresCandidate(
                        sample.point, variables, sample.residuals, cost, gradient_norm,
                        iteration, evaluations, "gradient_tolerance",
                        "hybrid_qr" if block_qr is None else "hybrid_block_qr",
                    )
                else:
                    result = _BoundedFit(sample, variables, cost, gradient, projected, box,
                                         iteration, evaluations)
                _session_ready(active)
                _check_evaluation_budget(budget)
                return result
            if iteration == maxiter:
                break
            if box is not None:
                free = tuple(i for i, (x, g, (lo, hi)) in enumerate(zip(point, gradient, box))
                             if not _blocked(x, g, lo, hi))
                _system_work(budget, active, 4 * (rows + columns + len(pattern)))
                block_qr = BlockQR(rows, free, pattern, _MAX_JACOBIAN_ENTRIES)
                qr_work = block_qr.work_units
            linear_work += qr_work
            if linear_work > _MAX_LINEAR_WORK:
                raise ValueError("hybrid least squares exhausted its QR work limit")
            _system_work(budget, active, qr_work)
            if block_qr is None:
                matrix = _dense_rows(rows, columns, pattern, sample.jacobian_values, budget, active)
                step, _ = _least_squares_step(matrix, sample.residuals, equilibrate_rows=False, minimum_norm=minimum_norm)
            else:
                step, _ = block_qr.step(sample.jacobian_values, sample.residuals, equilibrate_rows=False, minimum_norm=minimum_norm)
            endpoint = None
            if box is None:
                norm = max(map(abs, step))
                if norm > max_step_norm:
                    step = [value * (max_step_norm / norm) for value in step]
                target = _armijo_target(gradient, step, budget, active)
            else:
                direction = [0.0] * columns
                for i, d in zip(free, step):
                    direction[i] = d
                step, endpoint = _feasible_direction(point, direction, box, max_step_norm)
                target = _armijo_target(gradient, step, budget, active, permit_fallback=True)
                if target is None:
                    step, endpoint = _feasible_direction(point, projected, box, max_step_norm)
                    target = _armijo_target(gradient, step, budget, active)

            fraction = 1.0
            accepted = False
            for backtracks in range(32):
                _system_work(budget, active, 3 * columns + 1)
                trial = [x - fraction * d for x, d in zip(point, step)]
                if box is not None:
                    trial = (endpoint if backtracks == 0 else
                             [max(lo, min(hi, x)) for x, (lo, hi) in zip(trial, box)])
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
                        rounded = decrease == 0
                        improved = candidate[3] < gradient_norm
                        if box is not None:
                            # Several coordinates can tie for the largest projected
                            # gradient. Reaching a blocking face can reduce the other
                            # components while leaving that maximum unchanged.
                            if candidate[3] == gradient_norm:
                                _system_work(budget, active, 4 * columns + 1)
                                scale = gradient_norm  # positive away from stationarity
                                improved = (math.hypot(*(v / scale for v in candidate[4]))
                                            < math.hypot(*(v / scale for v in projected)))
                            if improved:
                                near = all(abs(a-b) <= 1.5e-8 * max(1.0, abs(a), abs(b))
                                           for a, b in zip(point, trial))
                                if near and decrease >= 0:
                                    rounded = True
                                elif near:
                                    noise = math.fsum(math.ulp(max(abs(a), abs(b))) * max(abs(a), abs(b))
                                                      for a, b in zip(sample.residuals, candidate[0].residuals)
                                                      if a != b)
                                    rounded = -decrease <= 4 * noise
                        if ((decrease > 0 and decrease >= target / (1 << backtracks))
                                or (rounded and improved)):
                            point, observation = trial, candidate
                            accepted = True
                            break
                fraction *= 0.5
            if not accepted:
                raise ValueError("hybrid least-squares line search failed before stationarity")
        raise ValueError("hybrid least squares exceeded its iteration limit before stationarity")
