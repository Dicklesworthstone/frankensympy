"""Principal Lambert W Taylor/Puiseux composition through the public shell.

Fixed coefficients follow Lagrange inversion of w*exp(w)=z. Ordinary cases
are also compared with isolated SymPy 1.14.0; native-only cases state the
bounded source/branch admission contract without treating refusals as values.
"""

import unittest

import sympy as s


NATIVE = hasattr(s.core, "_native")


class LambertSeriesTests(unittest.TestCase):
    def setUp(self):
        self.x = s.Symbol("x")

    def assert_zero(self, value):
        self.assertEqual(s.simplify(s.expand(value)), 0)

    def test_exact_zero_germ_and_explicit_principal_branch(self):
        x = self.x
        expected = (x-x*x+s.Rational(3, 2)*x**3-s.Rational(8, 3)*x**4
                    + s.Rational(125, 24)*x**5-s.Rational(54, 5)*x**6
                    + s.Rational(16807, 720)*x**7-s.Rational(16384, 315)*x**8)
        for source in (s.LambertW(x), s.LambertW(x, 0, evaluate=False)):
            with self.subTest(source=source):
                self.assert_zero(s.series(source, x, 0, 9).removeO()-expected)

    def test_nonlinear_arguments_compose_all_required_terms(self):
        x = self.x
        for source, expected in (
            (s.LambertW(x+x*x),
             x-x**3/2+s.Rational(5, 6)*x**4-s.Rational(23, 24)*x**5),
            (s.LambertW(s.exp(x)-1),
             x-x*x/2+s.Rational(2, 3)*x**3-s.Rational(23, 24)*x**4
             + s.Rational(181, 120)*x**5),
        ):
            with self.subTest(source=source):
                self.assert_zero(s.series(source, x, 0, 6).removeO()-expected)

    def test_shifted_left_and_infinite_coordinates(self):
        x = self.x
        point = s.Rational(3, 2)
        t = x-point
        expected = t-t*t+s.Rational(3, 2)*t**3-s.Rational(8, 3)*t**4
        for direction in ("+", "-"):
            with self.subTest(direction=direction):
                actual = s.series(s.LambertW(t), x, point, 5, dir=direction)
                self.assert_zero(actual.removeO()-expected)
        expected = 1/x-1/x**2+s.Rational(3, 2)/x**3-s.Rational(8, 3)/x**4
        self.assert_zero(s.series(s.LambertW(1/x), x, s.oo, 5).removeO()-expected)

    def test_puiseux_composition_and_complex_slopes(self):
        x = self.x
        r = s.sqrt(x)
        expected = (r-x+s.Rational(3, 2)*x*r-s.Rational(8, 3)*x*x
                    + s.Rational(125, 24)*x*x*r-s.Rational(54, 5)*x**3
                    + s.Rational(16807, 720)*x**3*r)
        self.assert_zero(s.series(s.LambertW(r), x, 0, 4).removeO()-expected)
        for sign in (-1, 1):
            z = sign*s.I*x
            expected = z+x*x-s.Rational(3, 2)*z*x*x-s.Rational(8, 3)*x**4
            self.assert_zero(s.series(s.LambertW(z), x, 0, 5).removeO()-expected)

    def test_products_reciprocals_and_logarithms_keep_absolute_order(self):
        x = self.x
        w = s.LambertW(x)
        for source, order, expected in (
            (s.exp(w), 5, 1+x-x*x/2+s.Rational(2, 3)*x**3-s.Rational(9, 8)*x**4),
            (1/w, 5, 1/x+1-x/2+s.Rational(2, 3)*x*x
             - s.Rational(9, 8)*x**3+s.Rational(32, 15)*x**4),
            (s.log(w), 5, s.log(x)-x+x*x-s.Rational(3, 2)*x**3+s.Rational(8, 3)*x**4),
            ((w-x+x*x)/x**3, 3,
             s.Rational(3, 2)-s.Rational(8, 3)*x+s.Rational(125, 24)*x*x),
            (w*w/x**3, 2, 1/x-2+4*x),
        ):
            with self.subTest(source=source):
                self.assert_zero(s.series(source, x, 0, order).removeO()-expected)

    def test_normalized_limits_use_the_first_nonzero_coefficient(self):
        x = self.x
        w = s.LambertW(x)
        for source, point, direction, expected in (
            (w/x, 0, "+", 1),
            (w/x, 0, "-", 1),
            ((w-x)/x**2, 0, "+", -1),
            ((w-x+x*x)/x**3, 0, "-", s.Rational(3, 2)),
            ((s.LambertW(x+x*x)-x)/x**3, 0, "+", -s.Rational(1, 2)),
            (x*s.LambertW(1/x), s.oo, "+", 1),
        ):
            with self.subTest(source=source, point=point, direction=direction):
                self.assert_zero(s.limit(source, x, point, dir=direction)-expected)

    def test_real_parameters_do_not_acquire_an_unneeded_nonzero_assumption(self):
        x = self.x
        a = s.Symbol("a", real=True)
        actual = s.series(s.LambertW(a*x), x, 0, 5).removeO()
        self.assertEqual(actual.free_symbols, {a, x})
        for value in (-2, 0, 3):
            z = value*x
            expected = z-z*z+s.Rational(3, 2)*z**3-s.Rational(8, 3)*z**4
            self.assert_zero(actual.subs(a, value)-expected)
        actual = s.series(s.LambertW(s.log(2)*x), x, 0, 3).removeO()
        self.assert_zero(actual-(s.log(2)*x-s.log(2)**2*x*x))


@unittest.skipUnless(NATIVE, "native bounded Lambert W source admission contract")
class LambertSeriesAdmissionTests(unittest.TestCase):
    def assert_unevaluated_limit(self, expression, variable):
        # The public shell represents native Undetermined as a Limit and
        # must preserve the same held source instead of returning a value.
        actual = s.limit(expression, variable, 0)
        self.assertIs(type(actual), s.Limit)
        self.assertIs(actual.args[0], expression)
        self.assertIs(actual.args[1], variable)

    def test_nonprincipal_branches_and_hidden_scales_are_refused(self):
        x = s.Symbol("x")
        held_zero = s.Add(0, 0, evaluate=False)
        for source in (
            s.LambertW(x, -1),
            s.LambertW(x, 1),
            s.LambertW(x, s.Symbol("k"), evaluate=False),
            s.LambertW(x, held_zero, evaluate=False),
            s.LambertW(1+x),
            s.LambertW(1/x),
            s.LambertW(x**100*s.exp(1/x)),
            s.LambertW(x+x**100*s.LambertW(x, -1)),
            s.LambertW(x+x**100*s.LambertW(x)),
            s.LambertW(x+x**100*s.log(x)),
            s.LambertW(x*s.atanh(1-x)),
            s.LambertW(x+x**100*x**x),
        ):
            for order in (0, 1, 3):
                with self.subTest(source=source, order=order), self.assertRaises(ValueError):
                    s.series(source, x, 0, order)
        for branch in (-1, 1, s.Symbol("k"), held_zero):
            source = s.LambertW(x, branch, evaluate=False)
            with self.subTest(branch=branch):
                self.assert_unevaluated_limit(source/x, x)

    def test_held_undefined_factors_cannot_be_removed_before_admission(self):
        x = s.Symbol("x")
        a = s.Symbol("a", real=True)
        for hidden in (s.Pow(a, -1, evaluate=False), s.tan(s.pi/2, evaluate=False)):
            argument = s.Add(x, s.Mul(0, hidden, evaluate=False), evaluate=False)
            source = s.LambertW(argument, evaluate=False)
            for order in (0, 1, 4):
                with self.subTest(hidden=hidden, order=order), self.assertRaises(ValueError):
                    s.series(source, x, 0, order)
            with self.subTest(hidden=hidden, operation="normalized limit"):
                self.assert_unevaluated_limit(source/x, x)
            with self.subTest(hidden=hidden, operation="direct limit"):
                self.assert_unevaluated_limit(source, x)
        zero = s.LambertW(s.Mul(0, x, evaluate=False), evaluate=False)
        self.assertEqual(s.series(zero, x, 0, 3), 0)
        nonzero = s.Symbol("a", real=True, nonzero=True)
        admitted = s.LambertW(s.Add(
            x, s.Mul(0, s.Pow(nonzero, -1, evaluate=False), evaluate=False),
            evaluate=False), evaluate=False)
        self.assertEqual(s.simplify(s.series(admitted, x, 0, 3).removeO()-(x-x*x)), 0)

    def test_typed_facts_and_high_valuation_admission_are_preserved(self):
        x = s.Symbol("x")
        unknown = s.Symbol("a")
        same_name_real = s.Symbol("a", real=True)
        self.assertNotEqual(unknown, same_name_real)
        with self.assertRaises(ValueError):
            s.series(s.LambertW(unknown*x), x, 0, 3)
        self.assertEqual(s.series(s.LambertW(x**100), x, 0, 1).removeO(), 0)


if __name__ == "__main__":
    unittest.main()
