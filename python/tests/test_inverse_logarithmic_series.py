"""Principal logarithmic endpoint expansions through the public shell.

Expected coefficients follow principal logarithm identities and the exact
geometric derivative series. Isolated SymPy 1.14.0 comparisons also retain
its late-cut and unevaluated-exponential discrepancies. Native-only cases
keep original-domain and assumptions refusals explicit.
"""

import unittest

import sympy as s


NATIVE = hasattr(s.core, "_native")


class InverseLogarithmicSeriesTests(unittest.TestCase):
    def setUp(self):
        self.x = s.Symbol("x")

    def assert_zero(self, value):
        self.assertEqual(s.simplify(s.expand(value)), 0)

    def test_real_endpoint_sides_keep_principal_logarithms(self):
        x = self.x
        for function, endpoint, direction, phase in (
            (s.atanh, 1, "+", -s.I*s.pi/2),
            (s.atanh, 1, "-", 0),
            (s.atanh, -1, "+", 0),
            (s.atanh, -1, "-", s.I*s.pi/2),
            (s.acoth, 1, "+", 0),
            (s.acoth, 1, "-", -s.I*s.pi/2),
            (s.acoth, -1, "+", s.I*s.pi/2),
            (s.acoth, -1, "-", 0),
        ):
            with self.subTest(function=function, endpoint=endpoint, direction=direction):
                d = 1 if direction == "+" else -1
                t = d*(x-endpoint)
                constant = endpoint*(s.log(2)-s.log(t))/2 + phase
                expected = constant + d*t/4 - endpoint*t*t/16 + d*t**3/48
                actual = s.series(function(x), x, endpoint, 4, dir=direction)
                self.assert_zero(actual.removeO()-expected)

    def test_imaginary_approaches_have_distinct_quarter_turn_phases(self):
        x = self.x
        for function, endpoint, sign, phase in (
            (s.atanh, 1, 1, 1), (s.atanh, 1, -1, -1),
            (s.atanh, -1, 1, 1), (s.atanh, -1, -1, -1),
            (s.acoth, 1, 1, -1), (s.acoth, 1, -1, 1),
            (s.acoth, -1, 1, -1), (s.acoth, -1, -1, 1),
        ):
            with self.subTest(function=function, endpoint=endpoint, sign=sign):
                expected = (endpoint*(s.log(2)-s.log(x))/2 + phase*s.I*s.pi/4
                            + sign*s.I*x/4 + endpoint*x*x/16)
                actual = s.series(function(endpoint+sign*s.I*x), x, 0, 3)
                self.assert_zero(actual.removeO()-expected)

    def test_late_imaginary_terms_still_select_the_cut_side(self):
        x = self.x
        for function, endpoint, slope, sign, phase in (
            (s.atanh, 1, 1, 1, 1), (s.atanh, 1, 1, -1, -1),
            (s.atanh, -1, -1, 1, 1), (s.atanh, -1, -1, -1, -1),
            (s.acoth, 1, -1, 1, -1), (s.acoth, 1, -1, -1, 1),
            (s.acoth, -1, 1, 1, -1), (s.acoth, -1, 1, -1, 1),
        ):
            with self.subTest(function=function, endpoint=endpoint, sign=sign):
                source = function(endpoint+slope*x+sign*s.I*x**9)
                expected = endpoint*(s.log(2)-s.log(x))/2 + phase*s.I*s.pi/2 + slope*x/4
                self.assert_zero(s.series(source, x, 0, 2).removeO()-expected)

    def test_curved_displacements_keep_their_logarithmic_multiplicity(self):
        x = self.x
        for source, order, expected in (
            (s.atanh(1-x*x), 6, s.log(2)/2-s.log(x)-x*x/4-x**4/16),
            (s.atanh(1-x*x-x**3), 5,
             s.log(2)/2-s.log(x)-x/2-s.Rational(5, 12)*x**3+x**4/16),
            (s.acoth(1+x**3), 7,
             s.log(2)/2-3*s.log(x)/2+x**3/4-x**6/16),
        ):
            with self.subTest(source=source):
                self.assert_zero(s.series(source, x, 0, order).removeO()-expected)

    def test_products_and_exponentials_keep_needed_corrections(self):
        x = self.x
        source = (s.atanh(1-x)+s.log(x)/2-s.log(2)/2)/x
        expected = -s.Rational(1, 4)-x/16-x*x/48
        self.assert_zero(s.series(source, x, 0, 3).removeO()-expected)
        source = s.exp(2*s.atanh(1-x))
        self.assert_zero(s.series(source, x, 0, 3).removeO()-(2/x-1))

    def test_normalized_and_divergent_limits_use_logarithmic_leading_terms(self):
        x = self.x
        for source, point, direction, expected in (
            (s.atanh(x), 1, "-", s.oo),
            (s.atanh(x), -1, "+", -s.oo),
            (s.acoth(x), 1, "+", s.oo),
            (s.acoth(x), -1, "-", -s.oo),
            (s.atanh(1-x)+s.log(x)/2, 0, "+", s.log(2)/2),
            (s.acoth(1+x)+s.log(x)/2, 0, "+", s.log(2)/2),
            (s.atanh(1+x)+s.log(x)/2, 0, "+", s.log(2)/2-s.I*s.pi/2),
            (s.acoth(1-x)+s.log(x)/2, 0, "+", s.log(2)/2-s.I*s.pi/2),
            ((s.atanh(1-x)+s.log(x)/2-s.log(2)/2)/x, 0, "+", -s.Rational(1, 4)),
        ):
            with self.subTest(source=source, point=point, direction=direction):
                actual = s.limit(source, x, point, dir=direction)
                if expected in (s.oo, -s.oo):
                    self.assertEqual(actual, expected)
                else:
                    self.assert_zero(actual-expected)

    def test_nonzero_typed_parameter_slopes_are_retained(self):
        x = self.x
        for a, value, expected in (
            (s.Symbol("a", positive=True), 2, -s.log(x)/2-x/2),
            (s.Symbol("a", negative=True), -2, -s.log(x)/2-s.I*s.pi/2+x/2),
        ):
            actual = s.series(s.atanh(1-a*x), x, 0, 2).removeO()
            self.assert_zero(actual.subs(a, value)-expected)
            self.assertEqual(actual.free_symbols, {a, x})


@unittest.skipUnless(NATIVE, "native source admission contract")
class InverseLogarithmicAdmissionTests(unittest.TestCase):
    def test_unknown_slopes_do_not_silently_exclude_zero(self):
        x = s.Symbol("x")
        for a in (s.Symbol("a"), s.Symbol("a", real=True), s.Symbol("a", nonnegative=True)):
            for function in (s.atanh, s.acoth):
                with self.subTest(function=function, parameter=a), self.assertRaises(ValueError):
                    s.series(function(1-a*x), x, 0, 2)

    def test_held_undefined_children_survive_the_logarithmic_identity(self):
        x = s.Symbol("x")
        a = s.Symbol("a", real=True)
        for hidden in (s.Pow(a, -1, evaluate=False), s.tan(s.pi/2, evaluate=False)):
            for function in (s.atanh, s.acoth):
                source = function(s.Add(1, x, s.Mul(0, hidden, evaluate=False), evaluate=False),
                                  evaluate=False)
                with self.subTest(function=function, hidden=hidden), self.assertRaises(ValueError):
                    s.series(source, x, 0, 2)

    def test_identically_singular_held_paths_are_refused(self):
        x = s.Symbol("x")
        for function in (s.atanh, s.acoth):
            for endpoint in (-1, 1):
                source = function(s.Add(endpoint, s.Mul(0, x, evaluate=False), evaluate=False),
                                  evaluate=False)
                with self.subTest(function=function, endpoint=endpoint), self.assertRaises(ValueError):
                    s.series(source, x, 0, 2)


if __name__ == "__main__":
    unittest.main()
