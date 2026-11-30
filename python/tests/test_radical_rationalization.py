"""Exact reciprocal-radical behavior and original-source preservation.

Shared public expectations are exercised separately against isolated SymPy
1.14.0. Native-only cases cover bounded source admission, held domain holes,
and implementation ownership; they do not claim upstream held-hole parity.
"""

import unittest
from unittest.mock import patch

import sympy as s


NATIVE = hasattr(s.core, "_native")


class RadicalRationalizationTests(unittest.TestCase):
    def test_inverse_square_root_uses_its_own_radicand(self):
        for radicand in (2, 3, 5, 7, 11, 19):
            with self.subTest(radicand=radicand):
                source = s.Pow(radicand, s.Rational(-1, 2), evaluate=False)
                result = s.radsimp(source)
                self.assertEqual(result, s.sqrt(radicand) / radicand)
                numerator, denominator = s.fraction(result)
                self.assertEqual(denominator, radicand)
                self.assertEqual(numerator, s.sqrt(radicand))

    def test_rational_radicands_keep_exact_scale(self):
        for radicand, expected in (
            (s.Rational(2, 3), s.sqrt(6) / 2),
            (s.Rational(3, 2), s.sqrt(6) / 3),
            (s.Rational(5, 7), s.sqrt(35) / 5),
        ):
            with self.subTest(radicand=radicand):
                source = s.Pow(radicand, s.Rational(-1, 2), evaluate=False)
                self.assertEqual(s.radsimp(source), expected)

    def test_negative_radicand_keeps_the_principal_complex_root(self):
        source = s.Pow(-3, s.Rational(-1, 2), evaluate=False)
        self.assertEqual(s.radsimp(source), -s.I*s.sqrt(3)/3)

    def test_symbolic_reciprocal_retains_rationalized_fraction(self):
        x = s.Symbol("x")
        source = s.Pow(x, s.Rational(-1, 2), evaluate=False)
        result = s.radsimp(source)
        self.assertEqual(s.fraction(result), (s.sqrt(x), x))
        self.assertEqual(result.free_symbols, {x})

    def test_symbolic_false_preserves_parameter_denominators(self):
        x = s.Symbol("x")
        for source in (s.Pow(x, s.Rational(-1, 2), evaluate=False),
                       1/(x + s.sqrt(2)), 1/(s.sqrt(x) + s.sqrt(2))):
            with self.subTest(source=source):
                self.assertEqual(s.radsimp(source, symbolic=False), source)

    def test_symbolic_false_still_rationalizes_numeric_denominators(self):
        x = s.Symbol("x")
        self.assertEqual(s.radsimp(x/s.sqrt(3), symbolic=False), x*s.sqrt(3)/3)
        self.assertEqual(s.radsimp(1/(1 + s.sqrt(2)), symbolic=False), s.sqrt(2) - 1)

    def test_exact_binomial_denominators(self):
        cases = (
            (1/(1 + s.sqrt(2)), s.sqrt(2) - 1),
            (1/(2 + s.sqrt(3)), 2 - s.sqrt(3)),
            (1/(1 + 2*s.sqrt(3)), s.Mul(s.Rational(1, 11), 2*s.sqrt(3) - 1, evaluate=False)),
            (1/(s.sqrt(2) + s.sqrt(3)), s.sqrt(3) - s.sqrt(2)),
            (1/(2*s.sqrt(2) + 3*s.sqrt(3)),
             s.Mul(s.Rational(1, 19), 3*s.sqrt(3) - 2*s.sqrt(2), evaluate=False)),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(s.radsimp(source), expected)

    def test_symbolic_binomial_has_one_retained_denominator(self):
        x = s.Symbol("x")
        result = s.radsimp(1/(x + 3*s.sqrt(2)))
        self.assertEqual(s.fraction(result), (x - 3*s.sqrt(2), x*x - 18))

    def test_max_terms_counts_radical_terms(self):
        source = 1/(s.sqrt(2) + s.sqrt(3))
        self.assertEqual(s.radsimp(source, max_terms=1), source)
        self.assertEqual(s.radsimp(source, max_terms=2), s.sqrt(3) - s.sqrt(2))
        x = s.Symbol("x")
        source = s.Pow(x, s.Rational(-1, 2), evaluate=False)
        for limit in (0, -1):
            self.assertEqual(s.radsimp(source, max_terms=limit), source)
        numeric = s.Pow(3, s.Rational(-1, 2), evaluate=False)
        self.assertEqual(s.radsimp(numeric, max_terms=0), s.sqrt(3)/3)

    def test_positive_radicals_and_unrelated_powers_are_unchanged(self):
        x = s.Symbol("x")
        for source in (x + s.sqrt(3), s.Pow(x, -2, evaluate=False), s.sin(x)):
            self.assertEqual(s.radsimp(source), source)

    def test_typed_same_name_symbols_do_not_collapse(self):
        ordinary = s.Symbol("same")
        positive = s.Symbol("same", positive=True)
        result = s.radsimp(1/(ordinary + s.sqrt(positive)))
        self.assertEqual(result.free_symbols, {ordinary, positive})
        # Equal printed names can choose either common sign for the fraction.
        # This comparator pins the complete typed owners and their distinct
        # substitution semantics, independently of that ordering decision.
        self.assertEqual(result.subs({ordinary: 3, positive: 4}), s.Rational(1, 5))
        self.assertEqual(result.subs({ordinary: 4, positive: 9}), s.Rational(1, 7))

    def test_dummy_identity_survives_rationalization(self):
        first, second = s.Dummy("same"), s.Dummy("same")
        result = s.radsimp(1/(first + s.sqrt(second)))
        self.assertEqual(result.free_symbols, {first, second})
        self.assertEqual(result.subs({first: 3, second: 4}), s.Rational(1, 5))

    def test_independent_exact_binomial_identity(self):
        # Cross multiplication at exact positive radicands independently
        # detects the old constant 1/2 coefficient, sign and scaling errors.
        for offset in (1, 2, 3):
            for coefficient in (1, 2):
                for radicand in (2, 3, 5, 7):
                    denominator = offset + coefficient*s.sqrt(radicand)
                    result = s.radsimp(1/denominator)
                    self.assertEqual(s.expand(result*denominator), 1)


@unittest.skipUnless(NATIVE, "native source and ownership contract")
class RadicalRationalizationAdmissionTests(unittest.TestCase):
    def test_zero_conjugate_norm_keeps_the_original_source(self):
        root = s.Pow(4, s.Rational(1, 2), evaluate=False)
        denominator = s.Add(2, root, evaluate=False)
        source = s.Pow(denominator, -1, evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_polynomial_zero_norm_is_checked_before_division(self):
        x = s.Symbol("x")
        radicand = x*x + 2*x + 1
        denominator = s.Add(x + 1, s.Pow(radicand, s.Rational(1, 2), evaluate=False),
                            evaluate=False)
        source = s.Pow(denominator, -1, evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_original_undefined_reciprocal_is_not_published_as_a_value(self):
        source = s.Pow(0, s.Rational(-1, 2), evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_internal_pole_is_not_erased_by_root_rationalization(self):
        x = s.Symbol("x")
        base = s.Pow(x, -1, evaluate=False)
        source = s.Pow(base, s.Rational(-1, 2), evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_held_zero_product_retains_its_original_pole(self):
        x = s.Symbol("x")
        pole = s.Pow(x, -1, evaluate=False)
        source = s.Mul(0, pole, s.Pow(3, s.Rational(-1, 2), evaluate=False), evaluate=False)
        result = s.radsimp(source)
        self.assertIs(type(result), s.Mul)
        self.assertIn(pole, result.args)
        self.assertIn(s.Integer(0), result.args)

    def test_noncommutative_roots_stay_in_the_original_order(self):
        a = s.Symbol("A", commutative=False)
        source = s.Pow(a, s.Rational(-1, 2), evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_custom_function_is_not_given_builtin_radical_authority(self):
        calls = []

        class Custom(s.Function):
            def _eval_simplify(self, **kwargs):
                calls.append("simplify")
                raise AssertionError("custom hook was invoked")

        x = s.Symbol("x")
        source = s.Pow(Custom(x), s.Rational(-1, 2), evaluate=False)
        self.assertIs(s.radsimp(source), source)
        self.assertEqual(calls, [])

    def test_nested_held_power_work_is_bounded_before_normalization(self):
        base = s.Pow(2, 16, evaluate=False)
        for _ in range(3):
            base = s.Pow(base, 16, evaluate=False)
        source = s.Pow(base, s.Rational(-1, 2), evaluate=False)
        self.assertIs(s.radsimp(source), source)

    def test_terminal_budget_failure_propagates(self):
        source = s.Pow(3, s.Rational(-1, 2), evaluate=False)
        error = RuntimeError("radsimp terminal budget failure")
        with patch.object(s.core, "_charge_nested_if_active", side_effect=error):
            with self.assertRaises(RuntimeError) as captured:
                s.radsimp(source)
        self.assertIs(captured.exception, error)

    def test_modified_scalar_owner_is_rejected_before_its_hook_runs(self):
        x = s.Symbol("x")
        source = s.Pow(x, s.Rational(-1, 2), evaluate=False)
        with patch.object(s.Symbol, "__hash__", side_effect=AssertionError("untrusted hash")):
            with self.assertRaisesRegex(TypeError, "original built-in scalar owners"):
                s.radsimp(source)


if __name__ == "__main__":
    unittest.main()
