"""Pinned structural commutative coefficients, without polynomial expansion.

Shared expectations use isolated SymPy 1.14.0. This change covers nonzero
integer powers and exact compound factors; unit-target, general zeroth-power
and noncommutative left/right behavior are not expanded by this slice.
"""

import unittest
from unittest.mock import patch

import sympy as s


NATIVE = hasattr(s.core, "_native")


class StructuralCoefficientTests(unittest.TestCase):
    def test_coefficient_can_still_contain_the_target(self):
        x = s.Symbol("x")
        for source, expected in ((x*(x + 1), x + 1), (x*s.sin(x), s.sin(x)),
                                 (x*(x**2 + x + 1), x**2 + x + 1)):
            self.assertEqual(source.coeff(x), expected)

    def test_flattened_compound_target(self):
        x, y, z = s.symbols("x y z")
        self.assertEqual((2*x*y + 3*x*y*z).coeff(x*y), 2 + 3*z)
        self.assertEqual((x*y*(x + 1)).coeff(x*y), x + 1)
        self.assertEqual((x*y*z).coeff(y*x), z)
        self.assertEqual((x*y*s.sin(x)).coeff(x*s.sin(x)), y)

    def test_matching_does_not_expand_factor_or_divide(self):
        x, y, z = s.symbols("x y z")
        for source, target, expected in (
            (x + z*(x + x*y), x, 1),
            ((x + 1)**2, x, 0),
            (z*(x + y)**2, x + y, 0),
            (z*(x + y)**2, (x + y)**2, z),
            (x**2*y, x*y, 0),
            (4*x, 2*x, 0),
            (6*x, 2, 0),
        ):
            with self.subTest(source=source, target=target):
                self.assertEqual(source.coeff(target), expected)

    def test_exact_numeric_scales_and_signs(self):
        x, y = s.symbols("x y")
        for source, target, expected in (
            (2*x + 4*y, 2, x),
            (-2*x, 2, -x),
            (-2*x*y, 2*x, -y),
            (-2*x*y, -2*x, y),
            (2*x, -2, 0),
            (x - 2*y, -1, 2*y),
            (s.Rational(2, 3)*x, s.Rational(2, 3), x),
            (s.Rational(2, 3)*x, s.Rational(1, 3), 0),
        ):
            with self.subTest(source=source, target=target):
                self.assertEqual(source.coeff(target), expected)

    def test_integer_and_negative_powers_match_exactly(self):
        x, y = s.symbols("x y")
        source = 3*x**2 + 5*x**3 + 7/x + 11/x**2
        for power, expected in ((1, 0), (2, 3), (3, 5), (-1, 7), (-2, 11)):
            self.assertEqual(source.coeff(x, power), expected)
        self.assertEqual((3*x**3).coeff(x, 2), 0)
        self.assertEqual((2*x**2*y**2).coeff(x*y, 2), 2)
        self.assertEqual((3/(x*y)).coeff(x*y, -1), 3)
        self.assertEqual((4*x).coeff(2, 2), x)

    def test_large_symbolic_powers_remain_compact_queries(self):
        x = s.Symbol("x")
        for power in (1000, 1_000_000):
            source = 3*x**power
            self.assertEqual(source.coeff(x, power), 3)
            self.assertEqual(source.coeff(x, power - 1), 0)

    def test_whole_expression_target_and_zero_target(self):
        x, y = s.symbols("x y")
        source = x + y
        self.assertEqual(source.coeff(source), 1)
        self.assertEqual(source.coeff(source, 2), 0)
        self.assertEqual(source.coeff(0), 0)
        self.assertEqual(s.Integer(0).coeff(0), 0)

    def test_held_duplicate_factors_use_exact_set_matching(self):
        x, y = s.symbols("x y")
        source = s.Mul(x, x, y, evaluate=False)
        self.assertEqual(source.coeff(x), y)
        self.assertEqual(source.coeff(x*y), 1)
        self.assertEqual(s.Add(x, x, 2*x, evaluate=False).coeff(x), 4)
        self.assertEqual(s.Mul(2, 3, x, evaluate=False).coeff(2), 3*x)
        self.assertEqual(s.Mul(2, 3, x, evaluate=False).coeff(6), 0)

    def test_single_held_residual_is_returned_without_evaluation(self):
        x, y = s.symbols("x y")
        reciprocal = s.Pow(y, -1, evaluate=False)
        residuals = (
            s.Mul(y, reciprocal, evaluate=False),
            s.Mul(0, reciprocal, evaluate=False),
            s.Pow(0, -1, evaluate=False),
        )
        for residual in residuals:
            source = s.Mul(x, residual, evaluate=False)
            self.assertIs(source.coeff(x), residual)
        flat = s.Mul(x, y, reciprocal, evaluate=False)
        self.assertEqual(flat.coeff(x), 1)

    def test_typed_same_name_symbols_and_dummies_stay_distinct(self):
        ordinary = s.Symbol("same")
        positive = s.Symbol("same", positive=True)
        first, second = s.Dummy("same"), s.Dummy("same")
        for left, right in ((ordinary, positive), (first, second)):
            source = left*right
            self.assertEqual(source.coeff(left), right)
            self.assertEqual(source.coeff(right), left)
            self.assertEqual((2*source).coeff(left*right), 2)
            self.assertEqual(source.coeff(left**2), 0)

    def test_commutative_right_flag_is_ignored(self):
        x, y, z = s.symbols("x y z")
        source = x*y*(x + z)
        self.assertEqual(source.coeff(x*y, right=True), x + z)
        self.assertEqual(source.coeff(x*y, right=False), x + z)

    def test_existing_simple_zeroth_and_noncommutative_paths(self):
        x, y = s.symbols("x y")
        a = s.Symbol("A", commutative=False)
        self.assertEqual((3 + 2*x + y*x**2).coeff(x, 0), 3)
        self.assertEqual(a.coeff(a), 1)
        self.assertEqual((3*a).coeff(a), 3)
        self.assertEqual((x*a).coeff(x), a)

    def test_retained_legacy_paths_do_not_require_closed_native_inputs(self):
        x, y = s.symbols("x y")
        integral = s.Integral(x, (x, 0, 1))
        self.assertEqual((integral + y).coeff(x, 0), integral + y)
        self.assertEqual((2*integral).coeff(1), 0)

    def test_invalid_power_is_not_silently_sympified(self):
        x = s.Symbol("x")
        for power in (True, False, 1.0, s.Rational(1, 2), x, None):
            with self.subTest(power=power), self.assertRaises(ValueError):
                (2*x).coeff(x, power)


@unittest.skipUnless(NATIVE, "native admission and resource contract")
class StructuralCoefficientAdmissionTests(unittest.TestCase):
    def test_custom_function_hooks_are_not_invoked(self):
        calls = []

        class Custom(s.Function):
            def _eval_simplify(self, **kwargs):
                calls.append("simplify")
                raise AssertionError("custom hook was invoked")

        x = s.Symbol("x")
        source = x*Custom(x)
        with self.assertRaises(NotImplementedError):
            source.coeff(x)
        self.assertEqual(calls, [])

    def test_numeric_target_growth_is_bounded_before_power_construction(self):
        with self.assertRaisesRegex(ValueError, "coefficient bit limit"):
            s.Integer(1).coeff(2, 10_000)

    def test_nested_held_numeric_normalization_is_bounded(self):
        x, y = s.symbols("x y")
        base = s.Pow(2, 16, evaluate=False)
        for _ in range(3):
            base = s.Pow(base, 16, evaluate=False)
        source = s.Mul(x, y, base, evaluate=False)
        with self.assertRaisesRegex(ValueError, "coefficient bit limit"):
            source.coeff(x)

    def test_modified_hash_owner_is_rejected_before_calling_it(self):
        x, y = s.symbols("x y")
        source = x*y
        with patch.object(s.Symbol, "__hash__", side_effect=AssertionError("untrusted hash")):
            with self.assertRaisesRegex(TypeError, "original built-in scalar owners"):
                source.coeff(x)

    def test_terminal_budget_failure_propagates(self):
        x, y = s.symbols("x y")
        source = x*y
        error = RuntimeError("coeff terminal budget failure")
        with patch.object(s.core, "_charge_nested_if_active", side_effect=error):
            with self.assertRaises(RuntimeError) as captured:
                source.coeff(x)
        self.assertIs(captured.exception, error)

    def test_retained_source_mutation_during_matching_is_detected(self):
        x, y, z = s.symbols("x y z")
        source = s.Mul(x, y, evaluate=False)
        original = source.args

        def mutate(_cost):
            source._args = (x, z)

        try:
            with patch.object(s.core, "_charge_nested_if_active", side_effect=mutate):
                with self.assertRaisesRegex(RuntimeError, "source changed"):
                    source.coeff(x)
        finally:
            source._args = original

    def test_source_changes_cannot_escape_through_early_coeff_returns(self):
        x, y, z = s.symbols("x y z")
        source = s.Mul(x, y, evaluate=False)
        original = source.args
        for target in (source, s.Symbol("A", commutative=False), s.Integer(0)):
            def mutate(_cost):
                source._args = (x, z)

            try:
                with self.subTest(target=target), patch.object(
                    s.core, "_charge_nested_if_active", side_effect=mutate
                ):
                    with self.assertRaisesRegex(RuntimeError, "source changed"):
                        source.coeff(target)
            finally:
                source._args = original


if __name__ == "__main__":
    unittest.main()
