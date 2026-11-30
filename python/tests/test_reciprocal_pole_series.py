"""Exact reciprocal-function Laurent expansions through the Python surface."""

import unittest

from sympy import (
    Add, I, Limit, Mul, Pow, Rational, Symbol, cot, coth, csc, csch,
    exp, expand, limit, oo, pi, sec, sech, series, simplify, tan, tanh,
)


class ReciprocalPoleSeriesTests(unittest.TestCase):
    def setUp(self):
        self.x = Symbol("x")

    def assert_zero(self, value):
        self.assertEqual(simplify(expand(value)), 0)

    def test_zero_poles_keep_exact_coefficients_from_both_sides(self):
        x = self.x
        # Pinned independently with isolated SymPy 1.14.0. Multiplication
        # against the factorial sine/sinh series also checks these values.
        for function, linear, cubic, quintic in (
            (cot, Rational(-1, 3), Rational(-1, 45), Rational(-2, 945)),
            (csc, Rational(1, 6), Rational(7, 360), Rational(31, 15120)),
            (coth, Rational(1, 3), Rational(-1, 45), Rational(2, 945)),
            (csch, Rational(-1, 6), Rational(7, 360), Rational(-31, 15120)),
        ):
            expected = 1/x + linear*x + cubic*x**3 + quintic*x**5
            for direction in ("+", "-"):
                with self.subTest(function=function, direction=direction):
                    actual = series(function(x), x, 0, 6, dir=direction)
                    self.assert_zero(actual.removeO() - expected)

    def test_shifted_circular_poles_use_the_original_expansion_center(self):
        x = self.x
        t = x - pi/2
        for function, expected in (
            (tan, -1/t + t/3 + t**3/45),
            (sec, -1/t - t/6 - 7*t**3/360),
        ):
            for direction in ("+", "-"):
                with self.subTest(function=function, direction=direction):
                    self.assert_zero(
                        series(function(x), x, pi/2, 4, dir=direction).removeO() - expected
                    )

    def test_complex_meromorphic_centers_keep_exact_phases(self):
        x = self.x
        for function, point, leading, linear, cubic in (
            (tanh, I*pi/2, 1, Rational(1, 3), Rational(-1, 45)),
            (sech, I*pi/2, -I, I/6, -7*I/360),
            (csch, I*pi, -1, Rational(1, 6), Rational(-7, 360)),
        ):
            with self.subTest(function=function):
                t = x - point
                expected = leading/t + linear*t + cubic*t**3
                self.assert_zero(series(function(x), x, point, 4).removeO() - expected)

    def test_curved_arguments_and_products_retain_pole_precision(self):
        x = self.x
        for source, order, expected in (
            (cot(x+x*x), 4, 1/x - 1 + 2*x/3 - 4*x*x/3 + 44*x**3/45),
            (csc(x*x), 7, 1/x**2 + x**2/6 + 7*x**6/360),
            (csc(x)**2, 4, 1/x**2 + Rational(1, 3) + x*x/15),
            (cot(x)**2, 4, 1/x**2 - Rational(2, 3) + x*x/15),
            (csch(x)**2, 4, 1/x**2 - Rational(1, 3) + x*x/15),
            (coth(x)**2, 4, 1/x**2 + Rational(2, 3) + x*x/15),
            ((cot(x)-1/x+x/3+x**3/45)/x**4, 2, -2*x/945),
        ):
            with self.subTest(source=source):
                self.assert_zero(series(source, x, 0, order).removeO() - expected)

    def test_cancelled_circular_poles_have_exact_finite_limits(self):
        x = self.x
        for source, expected in (
            (x*cot(x), 1),
            (x*csc(x), 1),
            ((cot(x)-1/x)/x, Rational(-1, 3)),
            ((csc(x)-1/x)/x, Rational(1, 6)),
            (csc(x)**2-1/x**2, Rational(1, 3)),
        ):
            for direction in ("+", "-", "+-"):
                with self.subTest(source=source, direction=direction):
                    self.assertEqual(limit(source, x, 0, dir=direction), expected)

    def test_actual_poles_keep_incompatible_one_sided_limits(self):
        x = self.x
        for function, point, right, left in (
            (cot, 0, oo, -oo),
            (csc, 0, oo, -oo),
            (tan, pi/2, -oo, oo),
            (sec, pi/2, -oo, oo),
        ):
            with self.subTest(function=function):
                self.assertEqual(limit(function(x), x, point, dir="+"), right)
                self.assertEqual(limit(function(x), x, point, dir="-"), left)
                self.assertIsInstance(limit(function(x), x, point, dir="+-"), Limit)

    def test_unknown_slope_does_not_silently_exclude_its_zero_value(self):
        x = self.x
        for a in (Symbol("a"), Symbol("a", real=True), Symbol("a", nonnegative=True)):
            with self.subTest(parameter=a), self.assertRaises(ValueError):
                series(cot(a*x), x, 0, 4)
        a = Symbol("a", positive=True)
        actual = series(cot(a*x), x, 0, 4).removeO()
        self.assert_zero(actual - (1/(a*x) - a*x/3 - a**3*x**3/45))
        self.assertEqual(actual.free_symbols, {a, x})

    def test_held_undefined_argument_children_are_not_erased(self):
        x = self.x
        a = Symbol("a", real=True)
        for hidden in (Pow(a, -1, evaluate=False), tan(pi/2, evaluate=False)):
            for function in (cot, csc, coth, csch):
                source = function(
                    Add(x, Mul(0, hidden, evaluate=False), evaluate=False),
                    evaluate=False,
                )
                with self.subTest(function=function, hidden=hidden), self.assertRaises(ValueError):
                    series(source, x, 0, 4)

    def test_essential_singularities_are_not_laurent_poles(self):
        x = self.x
        for function in (tan, cot, sec, csc, tanh, coth, sech, csch):
            with self.subTest(function=function), self.assertRaises(ValueError):
                series(function(1/x), x, 0, 4)
        with self.assertRaises(ValueError):
            series(cot(exp(-1/x)), x, 0, 4)


if __name__ == "__main__":
    unittest.main()
