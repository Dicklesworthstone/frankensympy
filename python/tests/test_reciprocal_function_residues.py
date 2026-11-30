"""Exact residues of admitted elementary meromorphic compositions.

Exact expectations use independently derived Laurent coefficients, including
poles beyond first order. SymPy 1.14.0 has known discrepancies for the simple
coth/csch cases, so these are mathematical tests rather than blanket oracle
parity claims. Native admission tests retain original source restrictions.
"""

import unittest
from unittest.mock import patch

import sympy as s


class ReciprocalFunctionResidueTests(unittest.TestCase):
    def setUp(self):
        self.x = s.Symbol("x")

    def test_exact_simple_poles_and_regular_functions(self):
        x = self.x
        cases = (
            (s.cot(x), 1), (s.csc(x), 1), (s.coth(x), 1), (s.csch(x), 1),
            (s.tan(x)/x**2, 1), (s.tanh(x)/x**2, 1),
            (s.sec(x)/x, 1), (s.sech(x)/x, 1),
            (s.tan(x), 0), (s.tanh(x), 0), (s.sec(x), 0), (s.sech(x), 0),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(s.residue(source, x, 0), expected)

    def test_exact_higher_order_poles(self):
        x = self.x
        cases = (
            (s.cot(x)**3, -1), (s.cot(x)**5, 1),
            (s.coth(x)**3, 1), (s.coth(x)**5, 1),
            (s.csc(x)**3, s.Rational(1, 2)),
            (s.csc(x)**7, s.Rational(5, 16)),
            (s.csch(x)**3, s.Rational(-1, 2)),
            (s.csch(x)**7, s.Rational(-5, 16)),
            (s.cot(x)/x**2, s.Rational(-1, 3)),
            (s.csc(x)/x**2, s.Rational(1, 6)),
            (s.coth(x)/x**2, s.Rational(1, 3)),
            (s.csch(x)/x**2, s.Rational(-1, 6)),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(s.residue(source, x, 0), expected)

    def test_exact_scaled_composed_and_shifted_arguments(self):
        x = self.x
        cases = (
            (s.cot(3*x), s.Rational(1, 3)),
            (s.csc(-2*x), s.Rational(-1, 2)),
            (s.coth(2*x), s.Rational(1, 2)),
            (s.csch(-3*x), s.Rational(-1, 3)),
            (s.cot(x + x*x), 1),
            (s.csc(x*x + x**3), -1),
            (s.coth(x*x + x**3), -1),
            (s.csch(s.sin(x)), 1),
            (s.cot(s.tan(x)), 1),
            (s.exp(s.tan(x))/x**3, s.Rational(1, 2)),
            (s.exp(1/s.cot(x))/x**3, s.Rational(1, 2)),
            (s.tan(x + s.pi/2), -1),
            (s.sec(x + s.pi/2), -1),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(s.residue(source, x, 0), expected)

    def test_held_shifted_poles_are_detected_at_zero_requested_order(self):
        x = self.x
        for order, expected in ((1, -1), (3, 1)):
            for slope in (1, 2):
                argument = order*s.pi/2 + slope*x
                with self.subTest(order=order, slope=slope):
                    self.assertEqual(s.residue(s.sec(argument, evaluate=False), x, 0),
                                     s.Rational(expected, slope))

    def test_exact_rational_and_complex_centers(self):
        x = self.x
        for point in (s.Rational(2, 3), s.I, s.Rational(-1, 2) + s.I/3):
            local = x - point
            for function in (s.cot, s.csc, s.coth, s.csch):
                with self.subTest(point=point, function=function):
                    self.assertEqual(s.residue(function(2*local), x, point), s.Rational(1, 2))

    def test_exact_typed_coordinate_and_parameter_owners(self):
        for variable in (s.Dummy("x"), s.Symbol("x", positive=True)):
            parameter = s.Symbol("x", real=True)
            result = s.residue(parameter*s.cot(variable), variable, 0)
            self.assertEqual(result, parameter)
            self.assertEqual(result.free_symbols, {parameter})

    def test_exact_complex_slopes_preserve_gaussian_leading_coefficients(self):
        x, point = self.x, s.I
        for slope, expected in ((s.I, -s.I), (1 + s.I, (1 - s.I)/2)):
            for function in (s.cot, s.csc, s.coth, s.csch):
                source = function(slope*(x-point), evaluate=False)
                with self.subTest(slope=slope, function=function):
                    self.assertEqual(s.residue(source, x, point), expected)

    def test_exact_removable_poles_keep_zero_residues(self):
        x = self.x
        for source in (s.cot(x) - 1/x, s.csc(x) - 1/x,
                       s.coth(x) - 1/x, s.csch(x) - 1/x,
                       x*s.cot(x), s.sin(x)*s.csc(x)):
            with self.subTest(source=source):
                self.assertEqual(s.residue(source, x, 0), 0)

    def test_native_nonholomorphic_arguments_remain_refused(self):
        x = self.x
        sources = [function(1/x) for function in
                   (s.tan, s.cot, s.sec, s.csc, s.tanh, s.coth, s.sech, s.csch)]
        sources += [s.exp(s.cot(x)), s.sin(s.csch(x)), s.tan(s.cot(x)),
                    s.Mul(0, s.cot(1/x), evaluate=False)]
        for source in sources:
            with self.subTest(source=source):
                with self.assertRaises(NotImplementedError):
                    s.residue(source, x, 0)

    def test_native_branch_producing_arguments_never_enter_the_series_lane(self):
        from sympy.core import _native

        x = self.x
        sources = (s.cot(s.log(x)), s.csc(s.sqrt(x)), s.coth(s.Abs(x)))
        with patch.object(_native, "series_expansion_native",
                          side_effect=AssertionError("nonmeromorphic source reached series")) as expand:
            for source in sources:
                with self.subTest(source=source):
                    with self.assertRaises(NotImplementedError):
                        s.residue(source, x, 0)
            self.assertEqual(expand.call_count, 0)

    def test_native_original_zero_denominators_are_not_cancelled(self):
        x = self.x
        for argument in (s.Integer(0), s.Add(x, -x, evaluate=False)):
            undefined = s.cot(argument, evaluate=False)
            for source in (undefined, s.Mul(0, undefined, evaluate=False),
                           s.Pow(undefined, 0, evaluate=False)):
                with self.subTest(source=source):
                    with self.assertRaises(ValueError):
                        s.residue(source, x, 0)

    def test_native_unknown_leading_coefficients_remain_unknown(self):
        x, a = self.x, s.Symbol("a")
        for function in (s.cot, s.csc, s.coth, s.csch):
            with self.subTest(function=function):
                with self.assertRaisesRegex(NotImplementedError, "leading coefficient nonzero"):
                    s.residue(function(a*x), x, 0)

    def test_native_custom_function_names_cannot_acquire_builtin_authority(self):
        observed = []

        class cot(s.Function):
            @classmethod
            def eval(cls, argument):
                observed.append(argument)

        source = cot(self.x, evaluate=False)
        with self.assertRaises(NotImplementedError):
            s.residue(source, self.x, 0)
        self.assertEqual(observed, [])

    def test_native_terminal_errors_propagate_without_retry(self):
        from sympy.core import _native

        for failure in (ValueError("native series cancelled"), RuntimeError("native series unavailable")):
            with patch.object(_native, "series_expansion_native", side_effect=failure) as expand:
                with self.assertRaises(type(failure)) as error:
                    s.residue(s.cot(self.x), self.x, 0)
                self.assertIs(error.exception, failure)
                self.assertEqual(expand.call_count, 1)


if __name__ == "__main__":
    unittest.main()
