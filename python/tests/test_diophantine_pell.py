"""Exact unit-norm Pell fundamentals and complete integer families.

Shared cases use pinned SymPy 1.14.0 values/presentations. Native admission
cases distinguish a proved empty family from an unsupported or stopped query.
"""

import importlib
import importlib.util
import unittest
from unittest.mock import patch

import sympy as s


NATIVE = hasattr(s.core, "_native")
if NATIVE:
    from sympy.solvers.diophantine import diop_DN
else:
    from sympy.solvers.diophantine.diophantine import diop_DN


class PellDiophantineTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = s.symbols("x y", integer=True)
        self.t = s.Symbol("t", integer=True)

    def evaluate(self, family, parameter, value):
        points = set()
        for solution in family:
            point = tuple(s.simplify(s.expand(coordinate.subs(parameter, value))) for coordinate in solution)
            self.assertTrue(all(coordinate.is_Integer for coordinate in point), point)
            points.add(tuple(int(coordinate) for coordinate in point))
        return points

    def test_integer_class_flag_and_exact_conjugate_norms(self):
        self.assertTrue(s.Integer(-1).is_Integer)
        self.assertFalse(self.t.is_Integer)
        self.assertFalse(s.Rational(1, 2).is_Integer)
        root = s.sqrt(3)
        a, b = 2 + root, 2 - root
        # a*b = 1, so even negative powers have integral trace.
        for n, trace in ((-4, 194), (-2, 14), (0, 2), (3, 52)):
            result = s.simplify(a**n + b**n)
            self.assertTrue(result.is_Integer)
            self.assertEqual(result, trace)
        self.assertFalse(s.simplify(a**-2).is_Integer)

    def test_translated_pell_orbits_cover_the_integer_points_around_the_center(self):
        x, y, t = self.x, self.y, self.t
        for norm in (-1, 1):
            source = (x-3)**2 - 2*(y+2)**2 - norm
            points = s.diophantine(-5*source, param=t, syms=(y, x))
            found = set()
            for index in range(-4, 5):
                for second, first in self.evaluate(points, t, index):
                    self.assertEqual((first-3)**2 - 2*(second+2)**2, norm)
                    if max(abs(first-3), abs(second+2)) <= 18:
                        found.add((first, second))
            expected = {(3+u, -2+v) for u in range(-18, 19) for v in range(-18, 19)
                        if u*u - 2*v*v == norm}
            self.assertEqual(found, expected)

    def test_translated_square_parameter_finite_and_impossible_negative_norm(self):
        x, y = self.x, self.y
        offset = 10**40+1
        self.assertEqual(s.diophantine((x-offset)**2 - 9*(y+2)**2-1),
                         {(offset-1, -2), (offset+1, -2)})
        self.assertEqual(s.diophantine((y+2)**2 - 3*(x-offset)**2+1), set())

    def test_oblique_pell_families_preserve_the_original_integer_lattice(self):
        x, y, t = self.x, self.y, self.t
        # The second basis has neither original pure-square coefficient a unit.
        for u, v, norm in ((x + 3*y - 2, y + 1, -1),
                           (3*x + 5*y - 1, x + 2*y + 2, 1)):
            source = -3*(u**2 - 2*v**2 - norm)
            family = s.diophantine(source, param=t)
            self.assertEqual(s.diophantine(source, param=t, syms=(y, x)),
                             {(b, a) for a, b in family})
            # Work in the source's axes, so an index-two image or a mistaken
            # inverse can neither lose a lattice coset nor pass by construction.
            coefficients = s.Poly(source, x, y).terms()
            def residual(a, b):
                return sum(int(c)*a**i*b**j for (i, j), c in coefficients)
            bounded = set()
            for k in range(-4, 5):
                for a, b in self.evaluate(family, t, k):
                    self.assertEqual(residual(a, b), 0)
                    if max(abs(a), abs(b)) <= 12:
                        bounded.add((a, b))
            self.assertEqual(bounded, {(a, b) for a in range(-12, 13)
                                       for b in range(-12, 13) if residual(a, b) == 0})

    def test_known_fundamental_units_are_exact_python_integers(self):
        for d, norm, expected in (
            (2, 1, (3, 2)), (2, -1, (1, 1)), (3, 1, (2, 1)),
            (5, 1, (9, 4)), (5, -1, (2, 1)), (6, 1, (5, 2)),
            (7, 1, (8, 3)), (12, 1, (7, 2)), (13, -1, (18, 5)),
            (61, 1, (1766319049, 226153980)), (61, -1, (29718, 3805)),
        ):
            with self.subTest(d=d, norm=norm):
                actual = diop_DN(d, norm)
                self.assertEqual(actual, [expected])
                self.assertTrue(all(type(value) is int for value in actual[0]))

    def test_negative_norm_absence_and_square_radicands(self):
        for d in (3, 6, 7, 11, 12, 15):
            self.assertEqual(diop_DN(d, -1), [])
        for d in (1, 4, 9, 100):
            self.assertEqual(diop_DN(d, 1), [(1, 0)])
            self.assertEqual(diop_DN(d, -1), [(0, 1)] if d == 1 else [])

    def test_positive_norm_matches_the_pinned_conjugate_power_presentation(self):
        x, y, t = self.x, self.y, self.t
        root = s.sqrt(2)
        a, b = (3+2*root)**t, (3-2*root)**t
        first = (3*a/2 + 3*b/2 + root*a - root*b,
                 -a-b-3*root*a/4+3*root*b/4)
        second = (-3*a/2-3*b/2-root*a+root*b,
                  a+b+3*root*a/4-3*root*b/4)
        self.assertEqual(s.diophantine(x*x-2*y*y-1), {first, second})

    def test_negative_norm_matches_the_pinned_conjugate_power_presentation(self):
        x, y, t = self.x, self.y, self.t
        root = s.sqrt(2)
        a, b = (3+2*root)**t, (3-2*root)**t
        first = (a/2+b/2+root*a/2-root*b/2,
                 a/2+b/2+root*a/4-root*b/4)
        second = (-a/2-b/2-root*a/2+root*b/2,
                  -a/2-b/2-root*a/4+root*b/4)
        self.assertEqual(s.diophantine(x*x-2*y*y+1), {first, second})

    def test_seed_values_and_proved_empty_families(self):
        x, y, t = self.x, self.y, self.t
        for d, norm, expected in (
            (2, 1, {(3, -2), (-3, 2)}), (2, -1, {(1, 1), (-1, -1)}),
            (3, 1, {(2, -1), (-2, 1)}), (3, -1, set()),
            (5, -1, {(2, 1), (-2, -1)}), (12, 1, {(7, -2), (-7, 2)}),
            (13, -1, {(18, 5), (-18, -5)}),
        ):
            with self.subTest(d=d, norm=norm):
                family = s.diophantine(x*x-d*y*y-norm)
                self.assertEqual(self.evaluate(family, t, 0), expected)

    def test_integer_instantiations_satisfy_original_equations(self):
        x, y, t = self.x, self.y, self.t
        for d, norm in ((2, 1), (2, -1), (3, 1), (5, -1), (12, 1)):
            family = s.diophantine(x*x-d*y*y-norm)
            for index in (-2, -1, 0, 1, 2):
                for a, b in self.evaluate(family, t, index):
                    self.assertEqual(a*a-d*b*b, norm)

    def test_small_integer_points_are_covered_including_zero_coordinate(self):
        x, y, t = self.x, self.y, self.t
        for d, norm in ((2, 1), (2, -1), (3, 1), (5, -1)):
            family = s.diophantine(x*x-d*y*y-norm)
            generated = set().union(*(self.evaluate(family, t, index) for index in range(-4, 5)))
            brute = {(a, b) for a in range(-50, 51) for b in range(-20, 21)
                     if a*a-d*b*b == norm}
            self.assertTrue(brute.issubset(generated), brute-generated)
        self.assertIn((1, 0), self.evaluate(s.diophantine(x*x-2*y*y-1), t, -1))

    def test_content_sign_and_requested_coordinate_order(self):
        x, y = self.x, self.y
        original = s.diophantine(x*x-2*y*y-1)
        for scalar in (3, -7):
            self.assertEqual(s.diophantine(scalar*(x*x-2*y*y-1)), original)
        self.assertEqual(s.diophantine(x*x-2*y*y-1, syms=(y, x)),
                         {(b, a) for a, b in original})
        root = s.sqrt(2)
        a, b = (3+2*root)**self.t, (3-2*root)**self.t
        second_axis = {(root*a/4-root*b/4, root*(root*a+root*b)/4),
                       (-root*a/4+root*b/4, root*(-root*a-root*b)/4)}
        self.assertEqual(s.diophantine(y*y-2*x*x-1, syms=(x, y)),
                         second_axis)

    def test_second_canonical_axis_keeps_all_residue_classes(self):
        x, y, t = self.x, self.y, self.t
        family = s.diophantine(y*y-3*x*x-1)
        seeds = {(0, 1), (1, 2), (4, 7), (15, 26), (56, 97), (209, 362)}
        self.assertEqual(len(family), 12)
        self.assertEqual(self.evaluate(family, t, 0), seeds | {(-a, -b) for a, b in seeds})
        self.assertEqual(s.diophantine(y*y-3*x*x-1, syms=(y, x)),
                         {(b, a) for a, b in family})
        negative = s.diophantine(y*y-2*x*x+1)
        self.assertEqual(self.evaluate(negative, t, 0), {(-1, 1), (1, -1)})

    def test_custom_integer_parameter_is_preserved(self):
        x, y, t = self.x, self.y, self.t
        k = s.Symbol("k", integer=True)
        expected = {tuple(value.subs(t, k) for value in pair)
                    for pair in s.diophantine(x*x-2*y*y-1)}
        actual = s.diophantine(x*x-2*y*y-1, param=k)
        self.assertEqual(actual, expected)
        self.assertEqual(set().union(*(v.free_symbols for pair in actual for v in pair)), {k})

    def test_square_unit_norm_equations_have_complete_finite_answers(self):
        x, y = self.x, self.y
        for d in (1, 4, 9):
            self.assertEqual(s.diophantine(x*x-d*y*y-1), {(-1, 0), (1, 0)})
            self.assertEqual(s.diophantine(x*x-d*y*y+1), {(0, -1), (0, 1)} if d == 1 else set())


@unittest.skipUnless(NATIVE, "native Pell admission and source contract")
class PellAdmissionTests(unittest.TestCase):
    def test_oblique_search_limit_cannot_prove_a_conic_empty(self):
        x, y = s.symbols("x y", integer=True)
        source = (x+y)**2 - 3*(33*x+34*y)**2 - 1
        # The trivial Pell unit (1,0) maps to (34,-33). Every unit vector
        # has both coordinates outside the bounded discovery window.
        self.assertEqual(source.subs({x: 34, y: -33}), 0)
        with self.assertRaises(NotImplementedError):
            s.diophantine(source)

    def test_oblique_pell_admission_requires_a_full_lattice_and_original_domains(self):
        x, y = s.symbols("x y", integer=True)
        # Mixed odd coefficient, nonintegral center, or unsupported norm.
        for eq in (x*x+x*y-y*y-1, (x+2*y)**2+x-2*y*y-1,
                   (x+2*y)**2-3*y*y-2):
            with self.assertRaises(NotImplementedError):
                s.diophantine(eq)
        u = x + 3*y
        self.assertEqual(s.diophantine(u**2-3*y*y+1), set())
        pole = s.Pow(y, -1, evaluate=False)
        guarded = s.Eq(pole, s.Add(pole, u**2-2*y*y-1, evaluate=False), evaluate=False)
        with self.assertRaises(NotImplementedError):
            s.diophantine(guarded)

    def test_translation_does_not_drop_odd_numerators_or_original_poles(self):
        x, y = s.symbols("x y", integer=True)
        with self.assertRaises(NotImplementedError):
            s.diophantine(x*x+x-2*y*y-1)
        with self.assertRaises(NotImplementedError):
            s.diophantine((x-1)**2-2*(y+3)**2-2)
        pole = s.Pow(y+3, -1, evaluate=False)
        residual = (x-1)**2 - 2*(y+3)**2 - 1
        guarded = s.Eq(pole, s.Add(pole, residual, evaluate=False), evaluate=False)
        with self.assertRaises(NotImplementedError):
            s.diophantine(guarded)

    def test_translated_pell_parameter_cannot_capture_an_input_axis(self):
        t, y = s.symbols("t y", integer=True)
        family = s.diophantine((t-2)**2 - 2*(y+1)**2 - 1)
        parameters = set().union(*(v.free_symbols for pair in family for v in pair))
        self.assertEqual(len(parameters), 1)
        self.assertTrue(parameters.isdisjoint({t, y}))
        with self.assertRaises(NotImplementedError):
            s.diophantine((t-2)**2 - 2*(y+1)**2 - 1, param=t)

    def test_unsupported_norm_is_not_an_empty_result(self):
        x, y = s.symbols("x y", integer=True)
        with self.assertRaises(NotImplementedError):
            s.diophantine(x*x-2*y*y-2)
        for d, norm in ((2, 2), (2, 0), (0, 1), (-2, 1)):
            with self.subTest(d=d, norm=norm), self.assertRaises(NotImplementedError):
                diop_DN(d, norm)

    def test_literal_admission_rejects_hooks_floats_and_huge_values(self):
        calls = []

        class Custom:
            def _sympy_(self):
                calls.append("sympify")
                return s.Integer(2)

        for d in (True, 2.0, s.Rational(5, 2), Custom(), 1 << 5000):
            with self.subTest(kind=type(d)), self.assertRaises(ValueError):
                diop_DN(d, 1)
        self.assertEqual(calls, [])

    def test_default_parameter_does_not_capture_an_original_coordinate(self):
        t, y = s.symbols("t y", integer=True)
        family = s.diophantine(t*t-2*y*y-1, syms=(t, y))
        parameters = set().union(*(v.free_symbols for pair in family for v in pair))
        self.assertEqual(len(parameters), 1)
        self.assertNotIn(t, parameters)
        self.assertTrue(next(iter(parameters)).is_integer)

    def test_parameters_must_range_over_all_integers(self):
        x, y = s.symbols("x y", integer=True)
        for parameter in (s.Symbol("k"), s.Symbol("k", integer=True, positive=True),
                          s.Symbol("k", integer=True, odd=True),
                          s.Symbol("k", integer=True, prime=False),
                          s.Symbol("k", integer=True, composite=False), x, s.Integer(2)):
            with self.subTest(parameter=parameter), self.assertRaises(NotImplementedError):
                s.diophantine(x*x-2*y*y-1, param=parameter)

    def test_original_family_poles_require_resolved_parameter_conditions(self):
        x, y = s.symbols("x y", integer=True)
        reciprocal = s.Pow(y, -1, evaluate=False)
        source = s.Eq(reciprocal, s.Add(reciprocal, x*x-2*y*y-1, evaluate=False), evaluate=False)
        with self.assertRaises(NotImplementedError):
            s.diophantine(source)

    def test_native_interface_replacement_is_rejected_before_invocation(self):
        importlib.import_module("sympy.solvers._pell")
        with patch.object(s.core._native, "pell_fundamentals_native", side_effect=AssertionError("hook")):
            with self.assertRaisesRegex(NotImplementedError, "Pell solver interface changed"):
                diop_DN(2, 1)

    def test_native_interface_is_captured_before_lazy_helper_loading(self):
        # Execute a fresh helper namespace without disturbing an already
        # imported module. A lazy import must not bless a replaced native
        # function as the authority for fundamental-unit completeness.
        spec = importlib.util.find_spec("sympy.solvers._pell")
        fresh = importlib.util.module_from_spec(spec)
        with patch.object(s.core._native, "pell_fundamentals_native", side_effect=AssertionError("hook")) as hook:
            spec.loader.exec_module(fresh)
            with self.assertRaisesRegex(NotImplementedError, "Pell solver interface changed"):
                fresh.fundamental_solutions(2, 1)
            hook.assert_not_called()

    def test_terminal_enclosing_budget_failure_is_preserved(self):
        checker = importlib.import_module("sympy.solvers._checksol")
        error = RuntimeError("Pell terminal request failure")
        with patch.object(checker, "_charge_nested_if_active", side_effect=error):
            with self.assertRaises(RuntimeError) as captured:
                diop_DN(2, 1)
        self.assertIs(captured.exception, error)


if __name__ == "__main__":
    unittest.main()
