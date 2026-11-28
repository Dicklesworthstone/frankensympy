"""Puiseux series at finite inverse-function branch points through the shell."""

import unittest

from sympy import (
    Add, I, Limit, Mul, Pow, Rational, Symbol, acos, acosh, asin, asinh,
    cos, exp, expand, limit, pi, series, simplify, sqrt, tan,
)


class InverseEndpointSeriesTests(unittest.TestCase):
    def setUp(self):
        self.x = Symbol("x")

    def assert_zero(self, value):
        self.assertEqual(simplify(expand(value)), 0)

    def test_both_real_sides_keep_the_principal_fractional_coefficients(self):
        x = self.x
        r = sqrt(2)
        cases = (
            (asin, 1, "-", pi/2, -r, -r/12, -3*r/160),
            (asin, 1, "+", pi/2, -I*r, I*r/12, -3*I*r/160),
            (asin, -1, "+", -pi/2, r, r/12, 3*r/160),
            (asin, -1, "-", -pi/2, I*r, -I*r/12, 3*I*r/160),
            (acos, 1, "-", 0, r, r/12, 3*r/160),
            (acos, 1, "+", 0, I*r, -I*r/12, 3*I*r/160),
            (acos, -1, "+", pi, -r, -r/12, -3*r/160),
            (acos, -1, "-", pi, -I*r, I*r/12, -3*I*r/160),
            (acosh, 1, "+", 0, r, -r/12, 3*r/160),
            (acosh, 1, "-", 0, I*r, I*r/12, 3*I*r/160),
        )
        for function, point, direction, constant, first, third, fifth in cases:
            with self.subTest(function=function, point=point, direction=direction):
                t = x - point if direction == "+" else point - x
                expected = (constant + first*sqrt(t)
                            + third*t**Rational(3, 2) + fifth*t**Rational(5, 2))
                actual = series(function(x), x, point, 3, dir=direction)
                self.assert_zero(actual.removeO() - expected)

    def test_tangent_and_shifted_paths_preserve_the_local_absolute_value(self):
        x = self.x
        for direction in ("+", "-"):
            for source, point, cubic in (
                (acos(1 - 2*x*x), 0, Rational(1, 3)),
                (acos(1 - 2*(x-2)**2), 2, Rational(1, 3)),
                (acosh(1 + 2*x*x), 0, Rational(-1, 3)),
            ):
                with self.subTest(source=source, direction=direction):
                    t = x - point if direction == "+" else point - x
                    expected = 2*t + cubic*t**3 + Rational(3, 20)*t**5
                    self.assert_zero(series(source, x, point, 6, dir=direction).removeO() - expected)
            t = x if direction == "+" else -x
            self.assert_zero(series(acos(cos(x)), x, 0, 4, dir=direction).removeO() - t)

    def test_nested_functions_and_curved_displacements_compose(self):
        x = self.x
        for source, order, expected in (
            (acos(1-x)**2, 4, 2*x + x*x/3 + Rational(4, 45)*x**3),
            (acos(1-x-x*x), 3,
             sqrt(2)*sqrt(x) + 7*sqrt(2)*x**Rational(3, 2)/12
             + 3*sqrt(2)*x**Rational(5, 2)/160),
            (exp(acos(1-x)), 2,
             1 + sqrt(2)*sqrt(x) + x + 5*sqrt(2)*x**Rational(3, 2)/12),
        ):
            with self.subTest(source=source):
                self.assert_zero(series(source, x, 0, order).removeO() - expected)

    def test_normalized_limits_include_fractional_corrections(self):
        x = self.x
        for source, direction, expected in (
            (acos(1-x)/sqrt(x), "+", sqrt(2)),
            ((asin(1-x)-pi/2)/sqrt(x), "+", -sqrt(2)),
            (acosh(1+x)/sqrt(x), "+", sqrt(2)),
            (acosh(1+x)/sqrt(-x), "-", I*sqrt(2)),
            ((acos(1-x)-sqrt(2*x))/x**Rational(3, 2), "+", sqrt(2)/12),
            ((acosh(1+x)-sqrt(2*x))/x**Rational(3, 2), "+", -sqrt(2)/12),
            (acos(1-x*x)/x, "+", sqrt(2)),
            (acos(1-x*x)/x, "-", -sqrt(2)),
        ):
            with self.subTest(source=source, direction=direction):
                self.assert_zero(limit(source, x, 0, dir=direction) - expected)
        self.assertIsInstance(limit(acos(1-x*x)/x, x, 0, dir="+-"), Limit)

    def test_full_path_admission_keeps_late_complex_terms_and_other_endpoints(self):
        x = self.x
        self.assert_zero(series(acos(1-x**100), x, 0, 2).removeO())
        for source in (
            acos(1-x+I*x**100), asin(-1+x+I*x**100),
            acosh(1+x+I*x**100), acosh(-1+x), asinh(I+x),
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                series(source, x, 0, 2)

    def test_parameter_signs_are_required_without_excluding_zero_silently(self):
        x = self.x
        for a, value, expected in (
            (Symbol("a", positive=True), 2, 2),
            (Symbol("a", negative=True), -2, 2*I),
        ):
            source = acos(1-a*x)
            actual = series(source, x, 0, 1).removeO()
            self.assert_zero(actual.subs(a, value) - expected*sqrt(x))
        for a in (Symbol("a", real=True), Symbol("a", nonnegative=True)):
            with self.subTest(parameter=a), self.assertRaises(ValueError):
                series(acos(1-a*x), x, 0, 2)
        self.assertEqual(series(acos(1), x, 0, 2), 0)

    def test_held_undefined_source_cannot_vanish_in_the_endpoint_identity(self):
        x = self.x
        a = Symbol("a", real=True)
        for hidden in (Pow(a, -1, evaluate=False), tan(pi/2, evaluate=False)):
            for function in (asin, acos, acosh):
                source = function(Add(1, x, Mul(0, hidden, evaluate=False), evaluate=False),
                                  evaluate=False)
                with self.subTest(function=function, hidden=hidden), self.assertRaises(ValueError):
                    series(source, x, 0, 2)


if __name__ == "__main__":
    unittest.main()
