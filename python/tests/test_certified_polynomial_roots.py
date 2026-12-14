"""Public complete polynomial-root disks and independent replay boundaries."""

from fractions import Fraction
import importlib
from itertools import combinations

import pytest
import sympy as s

from sympy.core import _native


def ample_budget(**limits):
    options = dict(max_steps=1 << 45, max_memory_bytes=1 << 40, max_allocations=1 << 30)
    options.update(limits)
    return s.EvaluationBudget(**options)


def remaining(budget):
    return budget.remaining_steps, budget.remaining_memory_bytes, budget.remaining_allocations


def exact(value):
    return Fraction(value.p, value.q)


def disks_as_fractions(receipt):
    return tuple(tuple(exact(value) for value in disk) for disk in receipt.disks)


def assert_complete_disks(receipt, coefficients, tolerance):
    assert type(receipt) is s.PolynomialRootDiskReceipt
    assert tuple(exact(value) for value in receipt.coefficients) == tuple(coefficients)
    assert exact(receipt.absolute_tolerance) == tolerance
    assert receipt.degree == len(coefficients) - 1
    disks = disks_as_fractions(receipt)
    assert len(disks) == receipt.degree
    assert all(0 < radius <= tolerance for _, _, radius in disks)
    for (ar, ai, ra), (br, bi, rb) in combinations(disks, 2):
        assert (ar - br)**2 + (ai - bi)**2 > (ra + rb)**2
    return disks


def public_call(mode, *, budget):
    if mode == "generate":
        return s.certified_polynomial_roots([3, -2], tolerance=Fraction(1, 100), budget=budget)
    return s.verify_polynomial_root_disks(
        [3, -2], [(Fraction(2, 3), 0, Fraction(1, 100))],
        tolerance=Fraction(1, 100), budget=budget,
    )


def native_call(mode, *, budget):
    values = [_native.py_integer(-2), _native.py_integer(3)]
    tolerance = _native.py_rational(1, 100)
    if mode == "generate":
        return _native.certified_polynomial_root_disks_native(values, tolerance, budget=budget)
    return _native.verify_polynomial_root_disks_native(
        values,
        [(_native.py_rational(2, 3), _native.py_integer(0), tolerance)],
        tolerance, budget=budget,
    )


def test_quintic_roots_refine_beyond_binary64_and_replay_independently():
    source = (1, 0, 0, 0, -1, 1)
    tolerance = Fraction(1, 10**35)
    receipt = s.certified_polynomial_roots(source, tolerance=tolerance, budget=ample_budget())
    disks = assert_complete_disks(receipt, source, tolerance)
    assert disks == tuple(sorted(disks))
    assert any(imaginary > radius for _, imaginary, radius in disks)
    assert any(imaginary < -radius for _, imaginary, radius in disks)
    replay = s.verify_polynomial_root_disks(
        receipt.coefficients, receipt.disks,
        tolerance=receipt.absolute_tolerance, budget=ample_budget(),
    )
    assert replay.coefficients == receipt.coefficients
    assert replay.disks == receipt.disks
    assert replay.absolute_tolerance == receipt.absolute_tolerance


def test_septic_returns_all_seven_disjoint_disks_including_the_positive_root():
    source = (1, 0, 0, 0, 0, 0, 0, -2)
    tolerance = Fraction(1, 10**24)
    receipt = s.certified_polynomial_roots(source, tolerance=tolerance, budget=ample_budget())
    disks = assert_complete_disks(receipt, source, tolerance)
    assert any(1 < real - radius < real + radius < 2 and abs(imaginary) < radius
               for real, imaginary, radius in disks)


def test_descending_coefficients_preserve_nonmonic_exact_rationals_and_default_tolerance():
    source = (s.Rational(3, 2), Fraction(-1, 3))
    tolerance = Fraction(1, 10**40)
    receipt = s.certified_polynomial_roots(source, tolerance=tolerance)
    assert_complete_disks(receipt, (Fraction(3, 2), Fraction(-1, 3)), tolerance)
    assert receipt.disks == ((s.Rational(2, 9), 0, s.Rational(1, 10**40)),)
    default = s.certified_polynomial_roots([3, -2])
    assert default.coefficients == (3, -2)
    assert default.absolute_tolerance == s.Rational(1, 10**12)
    assert default.disks[0][:2] == (s.Rational(2, 3), 0)


def test_handcrafted_nonreal_disks_are_verified_without_running_the_generator(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("independent replay must not invoke root generation")

    monkeypatch.setattr(_native, "certified_polynomial_root_disks_native", forbidden)
    source = [1, 0, 1]
    disks = [(0, 1, Fraction(1, 4)), (0, -1, Fraction(1, 4))]
    receipt = s.verify_polynomial_root_disks(source, disks, tolerance=Fraction(1, 4))
    assert_complete_disks(receipt, source, Fraction(1, 4))
    # Replay preserves witness order, without assigning an algebraic root index.
    assert receipt.disks == ((0, 1, s.Rational(1, 4)), (0, -1, s.Rational(1, 4)))


def test_replay_binds_the_actual_source_and_requested_tolerance():
    disks = [(0, -1, Fraction(1, 4)), (0, 1, Fraction(1, 4))]
    receipt = s.verify_polynomial_root_disks([1, 0, 1], disks, tolerance=Fraction(1, 4))
    with pytest.raises(ValueError):
        s.verify_polynomial_root_disks([1, 0, 2], receipt.disks, tolerance=Fraction(1, 4))
    with pytest.raises(ValueError):
        s.verify_polynomial_root_disks([1, 0, 1], receipt.disks, tolerance=Fraction(1, 8))
    # A changed but mathematically valid statement is checked and retained as
    # that exact statement, rather than borrowing the old receipt's identity.
    scaled = s.verify_polynomial_root_disks(
        [Fraction(-7, 3), 0, Fraction(-7, 3)], receipt.disks, tolerance=Fraction(1, 2),
    )
    assert scaled.coefficients == (s.Rational(-7, 3), 0, s.Rational(-7, 3))
    assert scaled.absolute_tolerance == s.Rational(1, 2)
    assert scaled.disks == receipt.disks
    assert receipt.coefficients == (1, 0, 1)
    assert receipt.absolute_tolerance == s.Rational(1, 4)


@pytest.mark.parametrize("disks", [
    [],
    [(0, 1, Fraction(1, 4))],
    [(0, -1, Fraction(1, 4)), (0, 1, Fraction(1, 4)), (0, 3, Fraction(1, 4))],
    [(0, -1), (0, 1, Fraction(1, 4))],
])
def test_missing_extra_and_malformed_disks_cannot_establish_completeness(disks):
    with pytest.raises(TypeError):
        s.verify_polynomial_root_disks([1, 0, 1], disks, tolerance=1)


@pytest.mark.parametrize("disks", [
    [(-1, 0, 1), (1, 0, 1)],
    [(-1, 0, Fraction(5, 4)), (1, 0, Fraction(5, 4))],
    [(-1, 0, Fraction(1, 4)), (-1, 0, Fraction(1, 4))],
    [(-2, 0, Fraction(1, 4)), (2, 0, Fraction(1, 4))],
    [(-1, 0, 0), (1, 0, Fraction(1, 4))],
    [(-1, 0, -1), (1, 0, Fraction(1, 4))],
])
def test_tangent_overlapping_duplicate_wrong_and_nonpositive_disks_refuse(disks):
    with pytest.raises(ValueError):
        s.verify_polynomial_root_disks([1, 0, -1], disks, tolerance=2)


def test_a_root_on_the_disk_boundary_does_not_satisfy_strict_dominance():
    with pytest.raises(ValueError):
        s.verify_polynomial_root_disks([1, 0], [(1, 0, 1)], tolerance=1)


def test_receipt_is_frozen_and_retains_snapshots_without_unchecked_constructors():
    source = [3, -2]
    disks = [[Fraction(2, 3), 0, Fraction(1, 100)]]
    receipt = s.verify_polynomial_root_disks(source, disks, tolerance=Fraction(1, 100))
    source[0] = 99
    disks[0][0] = 99
    assert receipt.coefficients == (3, -2)
    assert receipt.disks == ((s.Rational(2, 3), 0, s.Rational(1, 100)),)
    with pytest.raises(TypeError):
        s.PolynomialRootDiskReceipt(object())
    with pytest.raises(TypeError):
        _native.PolynomialRootDiskReceipt()
    with pytest.raises(AttributeError):
        receipt._receipt = None
    with pytest.raises(AttributeError):
        del receipt._receipt
    with pytest.raises(AttributeError):
        receipt.__init__(receipt._receipt)
    with pytest.raises(AttributeError):
        receipt.coefficients = (99,)
    with pytest.raises(AttributeError):
        receipt._receipt.degree = 99
    detached = receipt._receipt.disks
    detached.clear()
    assert len(receipt.disks) == 1
    assert "PolynomialRootDiskReceipt(degree=1" in repr(receipt)


@pytest.mark.parametrize("source", [[], [1], [0, 1], [0, 0], [1] + [0]*33])
def test_noncanonical_or_out_of_envelope_sources_refuse(source):
    with pytest.raises(ValueError):
        s.certified_polynomial_roots(source)


@pytest.mark.parametrize("value", [True, 1.0, complex(1, 0), s.Float("1.0"), s.Symbol("not_rational")])
def test_coefficients_tolerance_and_disk_entries_require_exact_rationals(value):
    with pytest.raises(TypeError):
        s.certified_polynomial_roots([1, value])
    with pytest.raises(TypeError):
        s.certified_polynomial_roots([1, 0], tolerance=value)
    with pytest.raises(TypeError):
        s.verify_polynomial_root_disks([1, 0], [(value, 0, Fraction(1, 10))])


@pytest.mark.parametrize("options", [
    {"tolerance": 0}, {"tolerance": -1},
    {"max_iterations": 0}, {"max_iterations": -1}, {"max_iterations": 1025},
    {"max_iterations": True}, {"max_iterations": 1.0}, {"max_iterations": 1 << 100},
])
def test_invalid_tolerance_and_iteration_parameters_are_value_errors(options):
    with pytest.raises(ValueError):
        s.certified_polynomial_roots([1, 0], **options)


def test_exact_input_height_limit_precedes_native_root_work():
    with pytest.raises(ValueError, match="4096"):
        s.certified_polynomial_roots([1, 1 << 4096])
    with pytest.raises(ValueError, match="4096"):
        s.verify_polynomial_root_disks([1, 0], [(0, 0, Fraction(1, 1 << 4096))])


def test_public_and_native_ingress_do_not_execute_container_or_number_hooks():
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("hook")
        raise AssertionError("exact input admission must not execute conversion hooks")

    class HookList(list):
        __len__ = __iter__ = __getitem__ = forbidden

    class HookTuple(tuple):
        __len__ = __iter__ = __getitem__ = forbidden

    class HookInt(int):
        __int__ = __index__ = __float__ = forbidden

    class Convertible:
        __int__ = __index__ = __float__ = _sympy_ = forbidden

    native_source = [_native.py_integer(0), _native.py_integer(1)]
    native_tolerance = _native.py_rational(1, 10)
    native_disk = (_native.py_integer(0), _native.py_integer(0), native_tolerance)
    for container in (HookList([1, 0]), HookTuple((1, 0)), Convertible()):
        with pytest.raises(TypeError):
            s.certified_polynomial_roots(container)
        with pytest.raises(TypeError):
            _native.certified_polynomial_root_disks_native(container, native_tolerance)
    for value in (HookInt(1), Convertible()):
        with pytest.raises(TypeError):
            s.certified_polynomial_roots([1, value])
        with pytest.raises(TypeError):
            _native.certified_polynomial_root_disks_native([value, native_source[1]], native_tolerance)
    for outer in (HookList([native_disk]), [HookTuple(native_disk)]):
        with pytest.raises(TypeError):
            _native.verify_polynomial_root_disks_native(native_source, outer, native_tolerance)
    public_disk = (0, 0, Fraction(1, 10))
    for outer in (HookList([public_disk]), [HookTuple(public_disk)]):
        with pytest.raises(TypeError):
            s.verify_polynomial_root_disks([1, 0], outer, tolerance=Fraction(1, 10))
    assert calls == []


def test_native_iteration_limit_requires_an_exact_integer_and_keeps_its_default():
    source = [_native.py_integer(-2), _native.py_integer(3)]
    tolerance = _native.py_rational(1, 100)
    default = _native.certified_polynomial_root_disks_native(source, tolerance)
    explicit_default = _native.certified_polynomial_root_disks_native(source, tolerance, None)
    explicit_limit = _native.certified_polynomial_root_disks_native(source, tolerance, 1)
    for native in (default, explicit_default, explicit_limit):
        receipt = s.PolynomialRootDiskReceipt(native)
        assert receipt.coefficients == (3, -2)
        assert receipt.disks[0][:2] == (s.Rational(2, 3), 0)

    calls = []

    class IndexHook:
        def __index__(self):
            calls.append("index")
            raise AssertionError("iteration limits must not call __index__")

    class IntSubclass(int):
        def __int__(self):
            calls.append("int")
            raise AssertionError("iteration limits must not call __int__")

    for value in (True, 1.0, s.Integer(1), IndexHook(), IntSubclass(1)):
        with pytest.raises(TypeError, match="exact integer"):
            _native.certified_polynomial_root_disks_native(source, tolerance, value)
        with pytest.raises(ValueError, match="exact integer"):
            s.certified_polynomial_roots([3, -2], max_iterations=value)
    for value in (0, -1, 1025, 1 << 100):
        with pytest.raises(ValueError, match="1..=1024"):
            _native.certified_polynomial_root_disks_native(source, tolerance, value)
    assert calls == []


@pytest.mark.parametrize("source", [[1, 0, 0], [1, -2, 1]])
def test_repeated_roots_are_inconclusive_runtime_errors_without_partial_results(source):
    with pytest.raises(RuntimeError, match="simple-root|iteration|collid"):
        s.certified_polynomial_roots(source, tolerance=Fraction(1, 10**20), max_iterations=12)


def test_iteration_failure_does_not_claim_that_an_irreducible_polynomial_has_no_roots():
    with pytest.raises(RuntimeError, match="iteration"):
        s.certified_polynomial_roots([1, 0, 0, 0, -1, 1], tolerance=Fraction(1, 10**35), max_iterations=1)


def test_generation_failed_replay_and_successful_replay_share_one_cumulative_ledger():
    budget = ample_budget()
    before = remaining(budget)
    receipt = public_call("generate", budget=budget)
    after_generation = remaining(budget)
    assert all(after < start for after, start in zip(after_generation, before))
    with pytest.raises(ValueError):
        s.verify_polynomial_root_disks([3, -1], receipt.disks, tolerance=Fraction(1, 100), budget=budget)
    after_failure = remaining(budget)
    assert all(after < start for after, start in zip(after_failure, after_generation))
    replay = public_call("verify", budget=budget)
    assert replay.disks == receipt.disks
    assert all(after < start for after, start in zip(remaining(budget), after_failure))


@pytest.mark.parametrize("mode", ["generate", "verify"])
def test_repeated_requests_cannot_refresh_the_measured_step_allowance(mode):
    measured = ample_budget()
    expected = public_call(mode, budget=measured).disks
    cost = (1 << 45) - measured.remaining_steps
    assert cost > 0
    limited = ample_budget(max_steps=2*cost - 1)
    assert public_call(mode, budget=limited).disks == expected
    with pytest.raises(s.EvaluationBudgetExceeded):
        public_call(mode, budget=limited)
    assert limited.remaining_steps < cost


@pytest.mark.parametrize("mode", ["generate", "verify"])
@pytest.mark.parametrize("limit", ["max_steps", "max_memory_bytes", "max_allocations"])
def test_native_input_copy_obeys_each_zero_allowance_atomically(mode, limit):
    budget = ample_budget(**{limit: 0})
    before = remaining(budget)
    with pytest.raises(s.EvaluationBudgetExceeded):
        native_call(mode, budget=budget)
    assert remaining(budget) == before


@pytest.mark.parametrize("mode", ["generate", "verify"])
def test_native_input_copy_refuses_insufficient_positive_compute_atomically(mode):
    # Capturing the two coefficient slots requires more than one setup step,
    # even before copying either exact integer into native owned storage.
    budget = ample_budget(max_steps=1)
    before = remaining(budget)
    with pytest.raises(s.EvaluationBudgetExceeded):
        native_call(mode, budget=budget)
    assert remaining(budget) == before


@pytest.mark.parametrize("mode", ["generate", "verify"])
def test_precancelled_requests_stop_before_public_source_capture(mode, monkeypatch):
    roots = importlib.import_module("sympy.polys._certified_roots")
    budget = ample_budget()
    budget.cancel()
    before = remaining(budget)

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled requests must not capture polynomial inputs")

    monkeypatch.setattr(roots, "_statement", forbidden)
    with pytest.raises(s.EvaluationCancelled):
        public_call(mode, budget=budget)
    with pytest.raises(s.EvaluationCancelled):
        native_call(mode, budget=budget)
    assert remaining(budget) == before


@pytest.mark.parametrize("mode", ["generate", "verify"])
def test_cancellation_after_receipt_assembly_prevents_publication(mode, monkeypatch):
    roots = importlib.import_module("sympy.polys._certified_roots")
    constructor = roots.PolynomialRootDiskReceipt
    budget = ample_budget()
    accepted = []

    def cancel_after_acceptance(native):
        receipt = constructor(native)
        accepted.append(receipt)
        budget.cancel()
        return receipt

    monkeypatch.setattr(roots, "PolynomialRootDiskReceipt", cancel_after_acceptance)
    with pytest.raises(s.EvaluationCancelled):
        public_call(mode, budget=budget)
    assert len(accepted) == 1
    assert accepted[0].degree == 1
    assert accepted[0].disks[0][:2] == (s.Rational(2, 3), 0)


def test_lookalike_budgets_cannot_run_hooks_at_either_boundary():
    class HostileBudget:
        def _checkpoint(self):
            raise AssertionError("lookalike budgets must not execute")

    for mode in ("generate", "verify"):
        with pytest.raises(TypeError, match="EvaluationBudget"):
            public_call(mode, budget=HostileBudget())
        with pytest.raises(TypeError, match="EvaluationBudget"):
            native_call(mode, budget=HostileBudget())
