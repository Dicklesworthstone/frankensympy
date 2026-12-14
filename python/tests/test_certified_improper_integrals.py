"""Public improper-integral claims, original domains, and cumulative budgets."""

from fractions import Fraction
import importlib
from math import isqrt

import pytest
import sympy as s

from sympy.core import _native, _symbol_binding
from sympy.integrals import certified_improper_integral as module_integral


def _fraction(value):
    return Fraction(value.p, value.q)


def _atan_inverse_bounds(denominator):
    # The even partial sum is a strict lower bound; the next positive term
    # bounds the alternating-series remainder. This is independent of native
    # quadrature, symbolic integration, decimal evaluation, and upstream SymPy.
    terms = 24
    lower = sum(
        (Fraction((-1)**n, (2*n + 1) * denominator**(2*n + 1))
         for n in range(terms)),
        Fraction(0),
    )
    upper = lower + Fraction(1, (2*terms + 1) * denominator**(2*terms + 1))
    return lower, upper


def _pi_bounds():
    a_lower, a_upper = _atan_inverse_bounds(5)
    b_lower, b_upper = _atan_inverse_bounds(239)
    # Machin's identity: pi = 16*atan(1/5) - 4*atan(1/239).
    return 16*a_lower - 4*b_upper, 16*a_upper - 4*b_lower


def _quartic_tail_bounds():
    pi_lower, pi_upper = _pi_bounds()
    scale = 10**30
    root = isqrt(2*scale*scale)
    sqrt_lower, sqrt_upper = Fraction(root, scale), Fraction(root + 1, scale)
    # Integral from zero to infinity of 1/(1+x^4) = pi/(2*sqrt(2)).
    return pi_lower/(2*sqrt_upper), pi_upper/(2*sqrt_lower)


def _assert_encloses(receipt, reference, tolerance):
    lower, upper = map(_fraction, receipt.bounds)
    expected_lower, expected_upper = reference
    assert lower <= expected_lower <= expected_upper <= upper
    assert upper - lower <= tolerance
    assert _fraction(receipt.midpoint) - _fraction(receipt.error_bound) == lower
    assert _fraction(receipt.midpoint) + _fraction(receipt.error_bound) == upper
    assert 0 <= _fraction(receipt.error_bound) <= tolerance/2


def _ample_budget(**limits):
    options = dict(max_steps=1 << 45, max_memory_bytes=1 << 40, max_allocations=1 << 30)
    options.update(limits)
    return s.EvaluationBudget(**options)


def _remaining(budget):
    return budget.remaining_steps, budget.remaining_memory_bytes, budget.remaining_allocations


@pytest.fixture(scope="module")
def exact_tail():
    x = s.Symbol("improper_exact_tail_x")
    source = 1/x**2
    return x, source, s.certified_improper_integral(source, (x, 1, s.oo))


def test_public_exports_and_complete_exact_tail_receipt(exact_tail):
    x, source, receipt = exact_tail
    assert s.certified_improper_integral is module_integral
    assert type(receipt) is s.ImproperIntegralEnclosureReceipt
    assert receipt.integrand == source
    assert receipt.variable.name == x.name
    assert receipt.interval == (1, s.oo)
    assert receipt.bounds == (1, 1)
    assert receipt.midpoint == 1 and receipt.error_bound == 0
    assert receipt.absolute_tolerance == s.Rational(1, 10000)
    assert receipt.precision_digits == 32
    assert receipt.piece_count == receipt.interval_count == 1
    assert "absolutely convergent" in receipt.claim


def test_quartic_tail_matches_independent_exact_pi_and_square_root_bounds():
    x = s.Symbol("improper_quartic_x")
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        1/(1+x**4), (x, 0, s.oo), tolerance=tolerance, precision=16,
    )
    _assert_encloses(receipt, _quartic_tail_bounds(), tolerance)
    assert receipt.piece_count == 1
    assert 1 <= receipt.interval_count <= 512


@pytest.mark.parametrize("reverse", [False, True])
def test_whole_line_cauchy_integral_checks_both_tails_and_orientation(reverse):
    x = s.Symbol("improper_whole_line_x")
    limits = (x, s.oo, -s.oo) if reverse else (x, -s.oo, s.oo)
    tolerance = Fraction(1, 1000)
    receipt = s.certified_improper_integral(
        1/(1+x*x), limits, tolerance=tolerance, precision=16,
    )
    reference = _pi_bounds()
    if reverse:
        reference = -reference[1], -reference[0]
    _assert_encloses(receipt, reference, tolerance)
    assert receipt.interval == limits[1:]
    assert receipt.piece_count == 2
    assert 2 <= receipt.interval_count <= 1024


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_left_and_right_tails_retain_exact_orientation(left, reverse):
    x = s.Symbol("improper_oriented_tail_x")
    source = 1/x**2
    endpoints = (-s.oo, -1) if left else (1, s.oo)
    if reverse:
        endpoints = endpoints[::-1]
    receipt = s.certified_improper_integral(source, (x, *endpoints))
    expected = -1 if reverse else 1
    assert receipt.bounds == (expected, expected)
    assert receipt.interval == endpoints
    assert receipt.piece_count == 1
    assert receipt.error_bound == 0


def test_noninteger_finite_anchor_and_rational_tolerance_are_preserved():
    x = s.Symbol("improper_rational_anchor_x")
    receipt = s.certified_improper_integral(
        1/x**2, (x, Fraction(3, 2), s.oo),
        tolerance=s.Rational(1, 1000), precision=16,
    )
    _assert_encloses(receipt, (Fraction(2, 3), Fraction(2, 3)), Fraction(1, 1000))
    assert receipt.interval == (s.Rational(3, 2), s.oo)


@pytest.mark.parametrize("kind", ["pole", "zero_product", "cancelled", "zero_power"])
def test_original_finite_endpoint_guards_survive_held_simplifications(kind):
    x = s.Symbol("improper_held_guard_" + kind)
    reciprocal = s.Pow(x, -1, evaluate=False)
    decaying = s.Pow(1+x*x, -1, evaluate=False)
    source = {
        "pole": s.Pow(x, -2, evaluate=False),
        "zero_product": s.Mul(0, reciprocal, evaluate=False),
        "cancelled": s.Mul(x, reciprocal, decaying, evaluate=False),
        "zero_power": s.Mul(s.Pow(reciprocal, 0, evaluate=False), decaying, evaluate=False),
    }[kind]
    with pytest.raises(ValueError):
        s.certified_improper_integral(source, (x, 0, s.oo))


def test_interior_poles_and_principal_values_do_not_supply_receipts():
    x = s.Symbol("improper_pole_x")
    with pytest.raises(ValueError):
        s.certified_improper_integral(1/(x-1)**2, (x, 0, s.oo))
    with pytest.raises(ValueError):
        s.certified_improper_integral(1/x, (x, -s.oo, s.oo))


@pytest.mark.parametrize("kind", ["constant", "reciprocal", "shifted_reciprocal"])
def test_divergent_rational_sources_refuse(kind):
    x = s.Symbol("improper_divergent_" + kind)
    source = {"constant": 1, "reciprocal": 1/x, "shifted_reciprocal": 1/(1+x)}[kind]
    with pytest.raises(ValueError):
        s.certified_improper_integral(source, (x, 1, s.oo))


def test_unsupported_nonrational_sources_and_undeclared_parameters_refuse():
    x, y = s.symbols("improper_nonrational_x improper_parameter_y")
    with pytest.raises(ValueError):
        s.certified_improper_integral(s.sin(x)/(1+x*x), (x, 0, s.oo))
    with pytest.raises(ValueError):
        s.certified_improper_integral(1/(1+x*x+y*y), (x, 0, s.oo))
    with pytest.raises(NotImplementedError):
        s.certified_improper_integral(s.Function("opaque_tail")(x), (x, 0, s.oo))


def test_precision_and_interval_caps_do_not_weaken_failed_accuracy():
    x = s.Symbol("improper_accuracy_x")
    with pytest.raises(ValueError):
        s.certified_improper_integral(
            1/(1+x**4), (x, 0, s.oo),
            tolerance=Fraction(1, 10**30), max_intervals=1,
        )
    for precision in (7, 129, True, 32.0):
        with pytest.raises(ValueError, match="precision"):
            s.certified_improper_integral(1/(1+x)**2, (x, 0, s.oo), precision=precision)
    for count in (0, 1025, True, 512.0):
        with pytest.raises(ValueError, match="max_intervals"):
            s.certified_improper_integral(1/(1+x)**2, (x, 0, s.oo), max_intervals=count)


def test_endpoint_and_tolerance_admission_requires_exact_values():
    x = s.Symbol("improper_endpoint_types_x")
    source = 1/(1+x)**2
    for endpoint in (0.0, float("inf"), float("-inf"), s.Float(0), True, "oo", s.zoo, s.nan):
        with pytest.raises(TypeError):
            s.certified_improper_integral(source, (x, endpoint, s.oo))
    for tolerance in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            s.certified_improper_integral(source, (x, 0, s.oo), tolerance=tolerance)
    for tolerance in (0.001, s.Float(0.001), True):
        with pytest.raises(TypeError):
            s.certified_improper_integral(source, (x, 0, s.oo), tolerance=tolerance)
    with pytest.raises(ValueError, match="4096"):
        s.certified_improper_integral(source, (x, 1 << 4097, s.oo))
    with pytest.raises(ValueError, match="4096"):
        s.certified_improper_integral(source, (x, 0, s.oo), tolerance=Fraction(1, 1 << 4097))
    for limits in ((x, 0, 1), (x, s.oo, s.oo), (x, -s.oo, -s.oo)):
        with pytest.raises(ValueError):
            s.certified_improper_integral(source, limits)


def test_inexact_source_literals_and_boolean_sources_refuse():
    x = s.Symbol("improper_inexact_source_x")
    for source in (0.25, s.Float(0.25), s.Mul(s.Float(0.25), 1/(1+x*x), evaluate=False)):
        with pytest.raises(ValueError, match="exact literals"):
            s.certified_improper_integral(source, (x, 0, s.oo))
    with pytest.raises(TypeError):
        s.certified_improper_integral(True, (x, 0, s.oo))


def test_endpoint_lookalikes_and_mutable_infinity_payloads_do_not_run_hooks():
    calls = []

    class Hook:
        @property
        def __class__(self):
            calls.append("class")
            return s.Expr

        def __eq__(self, other):
            calls.append("equality")
            return True

        def __float__(self):
            calls.append("float")
            return float("inf")

        def _sympy_(self):
            calls.append("sympify")
            return s.oo

    x = s.Symbol("improper_endpoint_hooks_x")
    with pytest.raises(TypeError):
        s.certified_improper_integral(1/(1+x)**2, (x, Hook(), s.oo))
    poisoned = s.Expr("oo")
    poisoned._value = Hook()
    with pytest.raises(TypeError, match="native infinity payload"):
        s.certified_improper_integral(1/(1+x)**2, (x, 0, poisoned))
    with pytest.raises(NotImplementedError):
        s.certified_improper_integral(Hook(), (x, 0, s.oo))
    assert calls == []


def test_typed_symbols_and_assumptions_apply_to_the_whole_original_half_line():
    x = s.Symbol("improper_positive_axis", positive=True)
    receipt = s.certified_improper_integral(1/x**2, (x, 1, s.oo))
    assert receipt.bounds == (1, 1)
    assert receipt.variable.identity_hex == _symbol_binding(x).identity_hex
    with pytest.raises(ValueError, match="positive"):
        s.certified_improper_integral(1/(1+x*x), (x, -s.oo, s.oo))
    same_name = s.Symbol("improper_positive_axis")
    with pytest.raises(ValueError):
        s.certified_improper_integral(1/x**2, (same_name, 1, s.oo))
    integer = s.Symbol("improper_integer_axis", integer=True)
    with pytest.raises(NotImplementedError, match="assumptions"):
        s.certified_improper_integral(1/integer**2, (integer, 1, s.oo))


def test_dummy_axes_keep_their_native_identity():
    x = s.Dummy("improper_dummy_axis")
    other = s.Dummy("improper_dummy_axis")
    receipt = s.certified_improper_integral(1/x**2, (x, 1, s.oo))
    assert receipt.variable.name == _symbol_binding(x).name
    assert receipt.bounds == (1, 1)
    with pytest.raises(ValueError):
        s.certified_improper_integral(1/x**2, (other, 1, s.oo))


def test_post_capture_assumption_mutation_cannot_relabel_the_receipt(monkeypatch):
    module = importlib.import_module("sympy.integrals.improper")
    x = s.Symbol("improper_assumption_snapshot_x", positive=True)
    original = dict(x._assumptions)
    binding = _symbol_binding(x)
    capture = module._numeric_source

    def mutate_after_capture(*args, **kwargs):
        source = capture(*args, **kwargs)
        x._assumptions.clear()
        x._assumptions["negative"] = True
        return source

    monkeypatch.setattr(module, "_numeric_source", mutate_after_capture)
    try:
        receipt = s.certified_improper_integral(1/x**2, (x, 1, s.oo))
        assert receipt.variable.identity_hex == binding.identity_hex
        assert receipt.bounds == (1, 1)
    finally:
        x._assumptions.clear()
        x._assumptions.update(original)


def test_inconsistent_assumption_capture_refuses(monkeypatch):
    module = importlib.import_module("sympy.integrals.improper")
    x = s.Symbol("improper_assumption_race_x", positive=True)
    original = dict(x._assumptions)
    capture = module._integral_binding

    def mutate_after_binding(variable):
        binding = capture(variable)
        variable._assumptions.clear()
        variable._assumptions["negative"] = True
        return binding

    monkeypatch.setattr(module, "_integral_binding", mutate_after_binding)
    try:
        with pytest.raises(ValueError, match="captured symbol bindings"):
            s.certified_improper_integral(1/x**2, (x, -s.oo, -1))
    finally:
        x._assumptions.clear()
        x._assumptions.update(original)


def test_receipts_are_immutable_and_cannot_be_forged(exact_tail):
    _, _, receipt = exact_tail
    with pytest.raises(AttributeError):
        receipt.interval = (0, 1)
    with pytest.raises(AttributeError):
        receipt._receipt = object()
    with pytest.raises(AttributeError):
        receipt.__init__(receipt._receipt)
    with pytest.raises(AttributeError):
        del receipt._receipt
    with pytest.raises(AttributeError):
        receipt.variable.name = "relabeled"
    for cls in (s.ImproperIntegralEnclosureReceipt, _native.ImproperIntegralEnclosureReceipt):
        with pytest.raises(TypeError):
            cls({"verified": True})


def test_one_private_budget_is_forwarded_after_python_preparation(monkeypatch):
    parametric = importlib.import_module("sympy.utilities._parametric_root")
    factory = parametric._fallback_budget
    native = _native.certified_improper_integral_native
    created, seen = [], []

    def create():
        budget = factory()
        created.append(budget)
        return budget

    def observe(*args, **kwargs):
        budget = kwargs["budget"]
        seen.append(budget)
        assert budget.remaining_steps < 512 * 1024 * 1024
        return native(*args, **kwargs)

    monkeypatch.setattr(parametric, "_fallback_budget", create)
    monkeypatch.setattr(_native, "certified_improper_integral_native", observe)
    x = s.Symbol("improper_private_budget_x")
    assert s.certified_improper_integral(1/x**2, (x, 1, s.oo)).bounds == (1, 1)
    assert len(created) == 1 and seen == created


def test_repeated_requests_cannot_reset_the_measured_memory_budget():
    x = s.Symbol("improper_repeated_budget_x")
    source = 1/x**2
    probe = _ample_budget()
    expected = s.certified_improper_integral(source, (x, 1, s.oo), budget=probe).bounds
    cost = (1 << 40) - probe.remaining_memory_bytes
    assert cost > 0
    shared = _ample_budget(max_memory_bytes=cost)
    assert s.certified_improper_integral(source, (x, 1, s.oo), budget=shared).bounds == expected
    assert shared.remaining_memory_bytes == 0
    with pytest.raises(s.EvaluationBudgetExceeded):
        s.certified_improper_integral(source, (x, 1, s.oo), budget=shared)
    assert shared.remaining_memory_bytes == 0


@pytest.mark.parametrize("limit", ["max_steps", "max_memory_bytes", "max_allocations"])
def test_each_exhausted_dimension_prevents_receipt_publication(limit):
    x = s.Symbol("improper_exhaustion_x")
    budget = _ample_budget(**{limit: 0})
    with pytest.raises(s.EvaluationBudgetExceeded):
        s.certified_improper_integral(1/(1+x)**2, (x, 0, s.oo), budget=budget)
    assert not issubclass(s.EvaluationBudgetExceeded, ValueError)


def test_cancelled_requests_stop_before_inspecting_sources_or_limits(monkeypatch):
    module = importlib.import_module("sympy.integrals.improper")
    budget = _ample_budget()
    before = _remaining(budget)
    budget.cancel()

    def forbidden(*args, **kwargs):
        raise AssertionError("cancelled requests must not inspect source or limits")

    monkeypatch.setattr(module, "_sequence", forbidden)
    monkeypatch.setattr(module, "_numeric_source", forbidden)
    with pytest.raises(s.EvaluationCancelled):
        s.certified_improper_integral(object(), object(), budget=budget)
    assert _remaining(budget) == before


def test_final_shell_checkpoint_prevents_publication_after_cancellation(monkeypatch):
    module = importlib.import_module("sympy.integrals.improper")
    receipt_type = module.ImproperIntegralEnclosureReceipt
    budget = _ample_budget()
    accepted = []

    def cancel_after_acceptance(native):
        receipt = receipt_type(native)
        accepted.append(receipt)
        budget.cancel()
        return receipt

    monkeypatch.setattr(module, "ImproperIntegralEnclosureReceipt", cancel_after_acceptance)
    x = s.Symbol("improper_publication_cancel_x")
    with pytest.raises(s.EvaluationCancelled):
        s.certified_improper_integral(1/x**2, (x, 1, s.oo), budget=budget)
    assert len(accepted) == 1 and accepted[0].bounds == (1, 1)


def test_invalid_budget_is_not_a_callable_lookalike():
    class HostileBudget:
        def _checkpoint(self):
            raise AssertionError("lookalike budgets must not execute")

    x = s.Symbol("improper_budget_type_x")
    with pytest.raises(TypeError, match="EvaluationBudget"):
        s.certified_improper_integral(1/(1+x)**2, (x, 0, s.oo), budget=HostileBudget())
