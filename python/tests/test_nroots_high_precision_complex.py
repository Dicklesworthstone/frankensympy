"""Complete bounded nonreal nroots with independently rounded components.

The reference values use Decimal arithmetic and elementary root identities.
These tests run the actual native extension; no upstream symbolic engine or
binary64 root finder participates in the candidate execution.
"""

from decimal import Decimal, localcontext

import pytest
import sympy as s
import sympy.core as core
from sympy.core import _ExactDecimalFloat, _native, _native_expr, supervised_callback_session


def components(root):
    real, imaginary = root.as_real_imag()
    return Decimal(str(real)), Decimal(str(imaginary))


def rounded(value, digits):
    with localcontext() as context:
        context.prec = digits
        return +value


@pytest.mark.parametrize("digits", [30, 70, 100])
@pytest.mark.parametrize("method", [False, True])
def test_irrational_nonreal_quadratic_components_are_correctly_rounded(digits, method):
    x = s.Symbol("precise_nonreal_root")
    polynomial = s.Poly(x*x + 2, x)
    result = polynomial.nroots(n=digits) if method else s.nroots(polynomial, n=digits)
    with localcontext() as context:
        context.prec = digits
        magnitude = Decimal(2).sqrt()
    assert [components(root) for root in result] == [
        (Decimal(0), magnitude.copy_negate()), (Decimal(0), magnitude),
    ]
    for root in result:
        real, imaginary = root.as_real_imag()
        assert real is s.S.Zero
        assert type(imaginary) is _ExactDecimalFloat
        assert imaginary.dps == digits


@pytest.mark.parametrize("cleanup", [False, True])
def test_mixed_roots_keep_real_first_order_and_original_multiplicity(cleanup):
    x = s.Symbol("mixed_root_multiplicity")
    result = s.nroots((x-2)**2 * (x*x+1), n=40, cleanup=cleanup)
    assert [components(root) for root in result] == [
        (Decimal(2), Decimal(0)), (Decimal(2), Decimal(0)),
        (Decimal(0), Decimal(-1)), (Decimal(0), Decimal(1)),
    ]
    assert all(type(root) is _ExactDecimalFloat for root in result[:2])
    assert all(root.dps == 40 for root in result[:2])


def test_repeated_nonreal_roots_are_not_lost_by_radical_reduction():
    x = s.Symbol("repeated_nonreal_root")
    result = s.nroots((x*x+2)**2, n=35)
    with localcontext() as context:
        context.prec = 35
        magnitude = Decimal(2).sqrt()
    negative = (Decimal(0), magnitude.copy_negate())
    positive = (Decimal(0), magnitude)
    assert [components(root) for root in result] == [negative, negative, positive, positive]


def test_shifted_scaled_quadratic_preserves_both_nonzero_components():
    x = s.Symbol("shifted_nonreal_root")
    result = s.PurePoly((3*x-2)**2+5, x).nroots(n=50)
    with localcontext() as context:
        context.prec = 80
        real, imaginary = Decimal(2)/3, Decimal(5).sqrt()/3
    expected_real = rounded(real, 50)
    expected_imaginary = rounded(imaginary, 50)
    assert [components(root) for root in result] == [
        (expected_real, expected_imaginary.copy_negate()),
        (expected_real, expected_imaginary),
    ]


def test_irreducible_quartic_enumerates_all_four_complex_roots():
    x = s.Symbol("quartic_nonreal_root")
    result = s.nroots(x**4+1, n=40)
    with localcontext() as context:
        context.prec = 70
        magnitude = rounded(Decimal(2).sqrt()/2, 40)
    negative = magnitude.copy_negate()
    assert [components(root) for root in result] == [
        (negative, negative), (negative, magnitude),
        (magnitude, negative), (magnitude, magnitude),
    ]


def test_cubic_has_complete_real_and_nonreal_conjugate_families():
    x = s.Symbol("cubic_nonreal_root")
    result = s.nroots(x**3-2, n=35)
    with localcontext() as context:
        context.prec = 75
        # Independent real Newton recurrence for cbrt(2), followed by the
        # exact cube-root-of-unity formula for its conjugate roots.
        cube_root = Decimal(1)
        for _ in range(20):
            cube_root = (2*cube_root + Decimal(2)/(cube_root*cube_root))/3
        imaginary = cube_root*Decimal(3).sqrt()/2
        real = -cube_root/2
    assert [components(root) for root in result] == [
        (rounded(cube_root, 35), Decimal(0)),
        (rounded(real, 35), rounded(imaginary, 35).copy_negate()),
        (rounded(real, 35), rounded(imaginary, 35)),
    ]


@pytest.mark.parametrize("cleanup", [False, True])
def test_small_nonzero_imaginary_components_are_not_chopped(cleanup):
    x = s.Symbol("small_nonreal_root")
    result = s.nroots(x*x+s.Rational(1, 10**40), n=40, cleanup=cleanup)
    assert [components(root) for root in result] == [
        (Decimal(0), Decimal("-1e-20")), (Decimal(0), Decimal("1e-20")),
    ]
    assert all(root.as_real_imag()[1].is_zero is False for root in result)


def test_complex_high_precision_lane_never_calls_binary64_root_operations(monkeypatch):
    x = s.Symbol("exact_complex_only")
    def forbidden(*args, **kwargs):
        raise AssertionError("complex high-precision roots selected binary64")
    monkeypatch.setattr(s, "_numeric_poly_roots", forbidden)
    monkeypatch.setattr(s, "_nroots_coefficients", forbidden)
    assert [components(root) for root in s.nroots(x*x+1, n=45)] == [
        (Decimal(0), Decimal(-1)), (Decimal(0), Decimal(1)),
    ]


@pytest.mark.parametrize("change", ["domain", "class", "source"])
def test_complex_result_lifting_cannot_publish_after_source_mutation(monkeypatch, change):
    x = s.Symbol("complex_mutation_source")
    polynomial = s.Poly(x*x+2, x)
    original = dict(polynomial.__dict__)
    formatter = core._format_decimal
    def mutate(*args):
        result = formatter(*args)
        if change == "domain":
            polynomial._domain = "EX"
        elif change == "source":
            polynomial._expr = x*x+3
        else:
            polynomial.__class__ = s.PurePoly
        return result
    monkeypatch.setattr(core, "_format_decimal", mutate)
    try:
        with pytest.raises(RuntimeError, match="mutated|class changed"):
            polynomial.nroots(n=30)
    finally:
        polynomial.__class__ = s.Poly
        polynomial.__dict__.clear()
        polynomial.__dict__.update(original)


def test_replaced_complex_native_entry_is_rejected_without_execution(monkeypatch):
    x = s.Symbol("complex_native_owner")
    def forbidden(*args, **kwargs):
        raise AssertionError("replaced native root implementation ran")
    monkeypatch.setattr(_native, "complex_roots_decimal_native", forbidden)
    with pytest.raises(TypeError, match="original native root interfaces"):
        s.nroots(x*x+1, n=30)


def test_replaced_complex_decimal_assembler_is_rejected_without_execution(monkeypatch):
    x = s.Symbol("complex_assembly_owner")
    def forbidden(*args, **kwargs):
        raise AssertionError("replaced complex output implementation ran")
    monkeypatch.setattr(core, "_assemble_decimal_pair", forbidden)
    with pytest.raises(TypeError, match="original complex decimal assembly"):
        s.nroots(x*x+1, n=30)


@pytest.mark.parametrize("attribute", ["__code__", "__defaults__"])
def test_in_place_complex_assembler_mutation_is_rejected_without_execution(monkeypatch, attribute):
    x = s.Symbol("complex_assembly_implementation")
    assembler = core._assemble_decimal_pair
    def forbidden(pair, digits):
        raise AssertionError("mutated complex output implementation ran")
    replacement = forbidden.__code__ if attribute == "__code__" else (15,)
    monkeypatch.setattr(assembler, attribute, replacement)
    with pytest.raises(TypeError, match="original complex decimal assembly"):
        s.nroots(x*x+1, n=30)


def test_native_composition_charges_the_original_cumulative_request():
    coefficients = [_native_expr(s.Integer(value)) for value in (1, 0, 1)]
    with supervised_callback_session(max_nested_steps=1) as session:
        with pytest.raises(ValueError, match="budget|step|exhaust"):
            _native.complex_roots_decimal_native(coefficients, 30, session)
        with pytest.raises(ValueError, match="budget|step|exhaust"):
            _native.complex_roots_decimal_native(coefficients, 30, session)


@pytest.mark.parametrize("coefficients", [[], [0], [1, 0, 0, 0, 0, 1]])
def test_native_complex_input_bounds_refuse_incomplete_or_unbounded_requests(coefficients):
    source = [_native_expr(s.Integer(value)) for value in coefficients]
    with pytest.raises(ValueError):
        _native.complex_roots_decimal_native(source, 30)


def test_native_complex_precision_failure_is_terminal():
    source = [_native_expr(s.Integer(value)) for value in (1, 0, 1)]
    for digits in (0, 513):
        with pytest.raises(ValueError):
            _native.complex_roots_decimal_native(source, digits)
