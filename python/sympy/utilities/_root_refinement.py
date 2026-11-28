"""Refine a replayed local-root proof using exact nested Krawczyk boxes."""

from fractions import Fraction

from ..core import _native
from ._certified_numeric import (
    RootBoxReceipt, _charge_exact_work, _rational, certify_root_box,
)
from ._root_certificate import export_receipt, replay_program
from .lambdify import _check_evaluation_budget


def _intervals(bounds, budget):
    return tuple((_rational(lo, budget), _rational(hi, budget)) for lo, hi in bounds)


def _next_domain(domain, enclosure, tolerance, budget):
    proposal = []
    for (left, right), (lo, hi) in zip(domain, enclosure, strict=True):
        _charge_exact_work(budget, left, right, lo, hi, tolerance, operations=14)
        # Round outward to a dyadic grid. This controls denominator growth
        # and gives point enclosures a positive radius for the native verifier.
        scale = min(max(hi - lo, tolerance), (right - left) / 2)
        shift = scale.denominator.bit_length() - scale.numerator.bit_length() + 5
        grid = Fraction(1, 1 << shift) if shift >= 0 else Fraction(1 << -shift)
        lower = max(left, (lo // grid - 1) * grid)
        upper = min(right, (1 - ((-hi) // grid)) * grid)
        proposal.append((lower, upper))
    return tuple(proposal)


def refine_root_certificate(program, proof, max_width, max_steps, budget):
    from ..solvers.numerical import RootSearchError

    _check_evaluation_budget(budget)
    if type(max_steps) is not int or not 0 <= max_steps <= 32:
        raise ValueError("root refinement max_steps must be an integer from 0 through 32")
    if budget is None:
        # Each round uses a midpoint enclosure and an independent box check.
        # Each native call is capped at 256 MiB of cumulative allocation fuel.
        # Budget the initial proof replay as well, with one ledger for all rounds.
        allowance = 512 * 1024 * 1024
        budget = _native.EvaluationBudget(
            max_steps=allowance, max_memory_bytes=allowance * (1 + max_steps),
            max_allocations=allowance,
        )
    tolerance = _rational(max_width, budget)
    if tolerance <= 0:
        raise ValueError("root refinement requires a positive exact max_width")
    if type(proof) is RootBoxReceipt:
        proof = export_receipt(proof, budget=budget)
    current = replay_program(program, proof, budget=budget)
    digits = current.precision_digits
    previous_width = None
    rejected = []
    for step in range(max_steps + 1):
        image = _intervals(current.root_enclosure, budget)
        _charge_exact_work(budget, *(end for pair in image for end in pair),
                           tolerance, operations=2 * len(image))
        width = max(hi - lo for lo, hi in image)
        if width <= tolerance:
            _check_evaluation_budget(budget)
            return current
        if step == max_steps:
            break
        if previous_width is not None and width >= previous_width / 2:
            digits = min(128, 2 * digits)
        previous_width = width
        domain = _next_domain(_intervals(current.domain, budget), image, tolerance, budget)
        try:
            # A checked root in this subset must be the same root: the parent
            # proves uniqueness throughout its domain. The new receipt again
            # checks the complete original source over the entire new box.
            current = certify_root_box(program, domain, None, None, digits, budget=budget)
        except ValueError as exc:
            rejected.append(str(exc))
            if digits == 128:
                break
            # The same parent remains valid after rejection. The unchanged
            # width causes the next trial to increase verification precision.
    _check_evaluation_budget(budget)
    raise RootSearchError(
        "refinement", f"root refinement could not prove the requested width {tolerance}",
        failures=rejected,
    )
