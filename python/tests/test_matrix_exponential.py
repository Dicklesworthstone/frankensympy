"""Checked dense/sparse matrix exponentials preserve source and result contracts."""

import unittest
from unittest.mock import patch

import sympy as sp
from sympy.core import _native, _native_expr
from sympy.matrices._exponential import _checked_exponential


CLASSES = (sp.Matrix, sp.ImmutableMatrix, sp.SparseMatrix, sp.ImmutableSparseMatrix)


class MatrixExponentialTests(unittest.TestCase):
    def assert_expression_equal(self, actual, expected):
        self.assertEqual(sp.simplify(sp.expand(actual - expected)), 0)

    def test_nilpotent_fill_and_result_class_for_all_builtin_matrices(self):
        expected = sp.Matrix([[1, 1, sp.Rational(1, 2)], [0, 1, 1], [0, 0, 1]])
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                source = cls([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
                result = source.exp()
                self.assertIs(type(result), cls)
                self.assertEqual(result, expected)
                self.assertEqual(source[0, 2], 0)
                if cls is sp.SparseMatrix or cls is sp.ImmutableSparseMatrix:
                    self.assertEqual(result.nnz, 6)
                if cls is sp.ImmutableMatrix or cls is sp.ImmutableSparseMatrix:
                    with self.assertRaises(TypeError):
                        result[0, 0] = 5

    def test_checked_dense_lane_does_not_depend_on_jordan_vectors(self):
        source = sp.Matrix([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        with patch.object(sp.Matrix, "jordan_form", side_effect=AssertionError("Jordan called")):
            result = source.exp()
        self.assertEqual(result[0, 2], sp.Rational(1, 2))

    def test_empty_scalar_and_zero_matrices_keep_exact_identity(self):
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                empty = cls(0, 0, [])
                result = empty.exp()
                self.assertIs(type(result), cls)
                self.assertEqual(result.shape, (0, 0))
                self.assertIsNot(result, empty)
                self.assertEqual(cls([[0]]).exp()[0, 0], 1)
                self.assertEqual(cls([[1]]).exp()[0, 0], sp.E)
                self.assertEqual(cls([[0, 0], [0, 0]]).exp(), sp.eye(2))

    def test_sparse_source_never_uses_public_dense_or_cell_materialization(self):
        source = sp.SparseMatrix(3, 3, {(0, 1): 1, (1, 2): 1})
        with patch.object(sp.SparseMatrix, "to_dense", side_effect=AssertionError("dense source")), \
                patch.object(sp.SparseMatrix, "todok", side_effect=AssertionError("surface copy")):
            result = source.exp()
            self.assertEqual(result[0, 2], sp.Rational(1, 2))
            self.assertEqual(result.nnz, 6)
        self.assertEqual(source.nnz, 2)

    def test_native_only_dense_and_sparse_inputs_keep_native_provenance(self):
        entries = [_native.py_integer(value) for value in [0, 1, 0, 0]]
        dense = sp.Matrix(_native.Matrix(2, 2, entries))
        sparse = sp.SparseMatrix(_native.SparseMatrix(2, 2, {(0, 1): _native.py_integer(1)}))
        self.assertIsNone(dense._surface)
        self.assertIsNone(sparse._surface)
        self.assertEqual(dense.exp(), sp.Matrix([[1, 1], [0, 1]]))
        self.assertEqual(sparse.exp(), sp.Matrix([[1, 1], [0, 1]]))

    def test_existing_symbolic_and_large_dense_paths_remain_available(self):
        x = sp.Symbol("x")
        source = sp.Matrix([[x, 0], [0, 2*x]])
        self.assertIsNone(_checked_exponential(source, sparse=False))
        self.assertEqual(source.exp(), sp.diag(sp.exp(x), sp.exp(2*x)))
        large = sp.eye(9)
        self.assertIsNone(_checked_exponential(large, sparse=False))
        self.assertEqual(large.exp(), sp.eye(9) * sp.E)

    def test_oscillatory_similarity_has_correct_full_coordinate_map(self):
        source = sp.Matrix([[-6, 2, 3], [-9, 3, 4], [-8, 2, 5]])
        result = source.exp() * sp.Matrix([2, 2, 3])
        expected = [
            sp.cos(1) - sp.sin(1) + sp.exp(2),
            sp.cos(1) - 2*sp.sin(1) + sp.exp(2),
            sp.cos(1) - sp.sin(1) + 2*sp.exp(2),
        ]
        for actual, wanted in zip(result, expected):
            self.assert_expression_equal(actual, wanted)

    def test_hyperbolic_frequency_and_shifted_jordan_normalization(self):
        result = sp.SparseMatrix([[0, 1, 0], [2, 0, 0], [0, 0, 1]]).exp()
        self.assert_expression_equal(result[0, 0], sp.cosh(sp.sqrt(2)))
        self.assert_expression_equal(result[0, 1], sp.sinh(sp.sqrt(2))/sp.sqrt(2))
        self.assert_expression_equal(result[1, 0], sp.sqrt(2)*sp.sinh(sp.sqrt(2)))
        shifted = sp.Matrix([[1, 1, 0], [0, 1, 1], [0, 0, 1]]).exp()
        self.assert_expression_equal(shifted[0, 2], sp.E/2)

    def test_nilpotent_inverse_exponential_identity(self):
        source = sp.SparseMatrix([[0, 2, 0], [0, 0, 3], [0, 0, 0]])
        self.assertEqual(source.exp() * (-source).exp(), sp.eye(3))

    def test_sparse_unsupported_spectrum_is_explicit(self):
        source = sp.SparseMatrix([[0, 1, 0], [0, 0, 1], [2, 0, 0]])
        with self.assertRaises(NotImplementedError):
            source.exp()
        dense = sp.Matrix(source)
        with patch.object(sp.Matrix, "jordan_form", side_effect=AssertionError("retried")):
            with self.assertRaises(NotImplementedError):
                dense.exp()

    def test_resource_failure_is_terminal_before_any_legacy_jordan_retry(self):
        source = sp.Matrix([[sp.Integer(1 << 1024), 0], [0, 0]])
        with patch.object(sp.Matrix, "jordan_form", side_effect=AssertionError("retried")):
            with self.assertRaisesRegex(ValueError, "1024"):
                source.exp()

    def test_sparse_literals_are_admitted_without_erasing_held_domains(self):
        x = sp.Symbol("x")
        held = sp.Mul(0, sp.log(x), evaluate=False)
        for entry in [x, sp.Float(0), held]:
            with self.subTest(entry_type=type(entry).__name__):
                source = sp.SparseMatrix(1, 1, {(0, 0): entry})
                with self.assertRaises(NotImplementedError):
                    source.exp()
        native = _native.Matrix(1, 1, [_native_expr(x)])
        with self.assertRaises(NotImplementedError):
            native.exp()

    def test_huge_sparse_shape_and_rectangles_refuse_before_conversion(self):
        huge = sp.SparseMatrix.zeros(1_000_000, 1_000_000)
        with patch.object(sp.SparseMatrix, "to_dense", side_effect=AssertionError("dense source")), \
                patch.object(sp.SparseMatrix, "todok", side_effect=AssertionError("surface copy")):
            with self.assertRaisesRegex(ValueError, "eight"):
                huge.exp()
        for cls in CLASSES:
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(ValueError):
                    cls(0, 3, []).exp()

    def test_result_snapshots_do_not_follow_source_mutation(self):
        for cls in (sp.Matrix, sp.SparseMatrix):
            with self.subTest(cls=cls.__name__):
                source = cls([[0, 1], [0, 0]])
                frozen = source.as_immutable()
                result = source.exp()
                source[0, 1] = 7
                self.assertEqual(result, sp.Matrix([[1, 1], [0, 1]]))
                self.assertEqual(frozen.exp(), result)
                self.assertEqual(source.exp(), sp.Matrix([[1, 7], [0, 1]]))

    def test_metaclass_equality_cannot_impersonate_a_builtin_matrix_or_atom(self):
        effects = []

        class HostileMeta(type):
            def __eq__(cls, other):
                effects.append("class equality")
                return True

            __hash__ = type.__hash__

        class ForeignMatrix(sp.SparseMatrix, metaclass=HostileMeta):
            pass

        class ForeignCell(metaclass=HostileMeta):
            pass

        foreign = ForeignMatrix(1, 1, {(0, 0): 1})
        effects.clear()
        with self.assertRaises(NotImplementedError):
            foreign.exp()
        self.assertEqual(effects, [])

        source = sp.SparseMatrix(1, 1, {})
        source._surface = {(0, 0): ForeignCell()}
        with self.assertRaises(NotImplementedError):
            source.exp()
        self.assertEqual(effects, [])

    def test_replaced_storage_descriptor_is_refused_without_invoking_it(self):
        source = sp.Matrix([[0, 1], [0, 0]])
        effects = []

        def replaced(instance):
            effects.append("storage getter")
            raise AssertionError("uncontrolled getter")

        with patch.object(sp.Matrix, "_native_storage", property(replaced)):
            with self.assertRaises(NotImplementedError):
                source.exp()
        self.assertEqual(effects, [])


class GaussianMatrixExponentialTests(unittest.TestCase):
    assert_expression_equal = MatrixExponentialTests.assert_expression_equal

    def test_complex_nilpotent_values_and_classes_with_independent_rational_arithmetic(self):
        from fractions import Fraction

        def exact_parts(value):
            if value == sp.I:
                return Fraction(0), Fraction(1)
            if isinstance(value, sp.Rational):
                return Fraction(int(value.p), int(value.q)), Fraction(0)
            if isinstance(value, sp.Add):
                parts = [exact_parts(child) for child in value.args]
                return (sum(real for real, _ in parts),
                        sum(imaginary for _, imaginary in parts))
            if isinstance(value, sp.Mul):
                real, imaginary = Fraction(1), Fraction(0)
                for child in value.args:
                    a, b = exact_parts(child)
                    real, imaginary = real*a-imaginary*b, real*b+imaginary*a
                return real, imaginary
            self.fail("nilpotent exponential returned a non-Gaussian scalar")

        # A^2=0 in the first case, although its real and imaginary parts do
        # not commute. A^3=0 in the second: exp(A)=I+A+A^2/2 exactly.
        fixtures = (
            ([[sp.I, 1], [1, -sp.I]],
             [[(1, 1), (1, 0)], [(1, 0), (1, -1)]]),
            ([[0, 1+sp.I, 0], [0, 0, 2-sp.I], [0, 0, 0]],
             [[(1, 0), (1, 1), (Fraction(3, 2), Fraction(1, 2))],
              [(0, 0), (1, 0), (2, -1)], [(0, 0), (0, 0), (1, 0)]]),
        )
        for cls in CLASSES:
            for entries, expected in fixtures:
                with self.subTest(cls=cls.__name__, dimension=len(entries)):
                    source = cls(entries)
                    result = source.exp()
                    self.assertIs(type(result), cls)
                    self.assertIsNot(result, source)
                    for row, values in enumerate(expected):
                        for column, parts in enumerate(values):
                            self.assertEqual(exact_parts(result[row, column]), parts)

    def test_complex_jordan_matrix_values_and_builtin_result_classes(self):
        z = sp.E*(sp.cos(1) + sp.I*sp.sin(1))
        expected = [[z, sp.E*((2*sp.cos(1)+sp.sin(1))
                            + sp.I*(2*sp.sin(1)-sp.cos(1)))], [0, z]]
        for cls in CLASSES:
            result = cls([[1+sp.I, 2-sp.I], [0, 1+sp.I]]).exp()
            self.assertIs(type(result), cls)
            for i in range(2):
                for j in range(2):
                    self.assert_expression_equal(result[i, j], expected[i][j])

    def test_noncommuting_real_imaginary_parts_reconstruct_original_exponential(self):
        for cls in CLASSES:
            result = cls([[sp.I, 1], [1, -sp.I]]).exp()
            expected = [[1+sp.I, 1], [1, 1-sp.I]]
            for i in range(2):
                for j in range(2):
                    self.assert_expression_equal(result[i, j], expected[i][j])

    def test_complex_sparse_fill_does_not_use_public_source_materialization(self):
        source = sp.SparseMatrix(3, 3, {(0, 1): 1+sp.I, (1, 2): 2-sp.I})
        with patch.object(sp.SparseMatrix, "to_dense", side_effect=AssertionError("dense source")), \
                patch.object(sp.SparseMatrix, "todok", side_effect=AssertionError("surface copy")):
            result = source.exp()
            self.assertEqual(result.nnz, 6)
            self.assert_expression_equal(result[0, 2], (3+sp.I)/2)
        self.assertEqual(source.nnz, 2)
        identity = result * (-source).exp()
        for i in range(3):
            for j in range(3):
                self.assert_expression_equal(identity[i, j], int(i == j))

    def test_held_complex_reciprocal_preserves_original_source(self):
        reciprocal = sp.Pow(sp.Add(1, sp.I, evaluate=False), -1, evaluate=False)
        expected = sp.exp(sp.Rational(1, 2))*(sp.cos(sp.Rational(1, 2))
                                            - sp.I*sp.sin(sp.Rational(1, 2)))
        for cls in CLASSES:
            source = cls([[reciprocal]])
            self.assert_expression_equal(source.exp()[0, 0], expected)
            self.assertIs(source[0, 0], reciprocal)

    def test_native_only_complex_sources_keep_source_provenance(self):
        dense = sp.Matrix(_native.Matrix(1, 1, [_native_expr(sp.I)]))
        sparse = sp.SparseMatrix(_native.SparseMatrix(1, 1, {(0, 0): _native_expr(sp.I)}))
        for source in (dense, sparse):
            self.assertIsNone(source._surface)
            self.assert_expression_equal(source.exp()[0, 0], sp.cos(1)+sp.I*sp.sin(1))
            self.assertIsNone(source._surface)

    def test_complex_dimension_limit_is_terminal_before_legacy_fallback(self):
        for cls in (sp.Matrix, sp.SparseMatrix):
            source = cls([[sp.I if i == j == 0 else 0 for j in range(5)] for i in range(5)])
            with patch.object(sp.Matrix, "jordan_form", side_effect=AssertionError("retried")):
                with self.assertRaisesRegex(ValueError, "four"):
                    source.exp()

    def test_original_poles_under_zero_and_zeroth_power_are_not_erased(self):
        pole = sp.Pow(0, -1, evaluate=False)
        for value in (pole, sp.Mul(0, pole, evaluate=False), sp.Pow(pole, 0, evaluate=False)):
            for cls in (sp.Matrix, sp.SparseMatrix):
                source = cls([[value]])
                with patch.object(sp.Matrix, "jordan_form", side_effect=AssertionError("retried")):
                    with self.assertRaises(ZeroDivisionError):
                        source.exp()

    def test_forged_retained_atom_does_not_replace_native_source(self):
        for cls in (sp.Matrix, sp.SparseMatrix):
            child = sp.Integer(17)
            source = cls([[sp.Add(child, sp.I, evaluate=False)]])
            original = child._value
            try:
                child._value = _native_expr(sp.Integer(19))
                with self.assertRaises(RuntimeError):
                    source.exp()
            finally:
                child._value = original

    def test_mutation_after_full_child_binding_prevents_publication(self):
        from sympy.matrices import _definiteness

        original_bind = _definiteness._bind_gaussian
        for cls in (sp.Matrix, sp.SparseMatrix):
            child = sp.Integer(17)
            source = cls([[sp.Add(child, sp.I, evaluate=False)]])
            original_value = child._value

            def mutate_after_binding(*args, **kwargs):
                original_bind(*args, **kwargs)
                child._value = _native_expr(sp.Integer(19))

            try:
                with patch.object(_definiteness, "_bind_gaussian", mutate_after_binding):
                    with self.assertRaises(RuntimeError):
                        source.exp()
            finally:
                child._value = original_value

    def test_replaced_native_exp_is_refused_without_invocation(self):
        effects = []

        def replaced(*args, **kwargs):
            effects.append(True)
            raise AssertionError("replacement native exponential invoked")

        for cls, native_cls in ((sp.Matrix, _native.Matrix), (sp.SparseMatrix, _native.SparseMatrix)):
            source = cls([[sp.I]])
            with patch.object(native_cls, "exp", replaced):
                with self.assertRaises(NotImplementedError):
                    source.exp()
        self.assertEqual(effects, [])

    def test_repeated_exponentials_share_one_native_request_allowance(self):
        from sympy.core import SupervisedCallbackSession

        for cls in (sp.Matrix, sp.SparseMatrix):
            native = cls([[sp.I]])._native_storage
            measured = SupervisedCallbackSession(max_nested_steps=200_000_000)
            native.exp(session=measured)
            cost = measured.consumed_nested_steps
            self.assertGreater(cost, 0)
            session = SupervisedCallbackSession(max_nested_steps=2*cost-1)
            native.exp(session=session)
            self.assertEqual(session.consumed_nested_steps, cost)
            with self.assertRaisesRegex(ValueError, "budget exhausted"):
                native.exp(session=session)
            spent = session.consumed_nested_steps
            self.assertTrue(session.cancelled)
            with self.assertRaises(RuntimeError):
                native.exp(session=session)
            self.assertEqual(session.consumed_nested_steps, spent)

    def test_terminal_request_stops_before_complex_source_binding(self):
        from sympy.core import SupervisedCallbackSession, supervised_callback_session
        from sympy.matrices import _definiteness

        for cls in (sp.Matrix, sp.SparseMatrix):
            source = cls([[sp.I]])
            for cancelled in (False, True):
                session = SupervisedCallbackSession(max_nested_steps=200_000_000 if cancelled else 0)
                if cancelled:
                    session.cancel()
                with patch.object(_definiteness, "_bind_gaussian", side_effect=AssertionError("source copied")):
                    with supervised_callback_session(session):
                        with self.assertRaises(RuntimeError if cancelled else ValueError):
                            source.exp()

    def test_final_request_ownership_callback_cannot_change_original_classes(self):
        import threading
        from sympy.core import supervised_callback_session

        get_ident = threading.get_ident
        for cls in (sp.Matrix, sp.SparseMatrix):
            class ChangedMatrix(cls):
                __slots__ = ()

            class ChangedInteger(sp.Integer):
                __slots__ = ()

            for change_scalar in (False, True):
                child = sp.Integer(17)
                source = cls([[sp.Add(child, sp.I, evaluate=False)]])
                calls = [0]

                def count_calls():
                    calls[0] += 1
                    return get_ident()

                with supervised_callback_session(max_nested_steps=200_000_000):
                    with patch.object(threading, "get_ident", count_calls):
                        source.exp()
                last = calls[0]
                self.assertGreater(last, 0)
                calls[0] = 0
                changed = []

                def mutate_on_final_call():
                    calls[0] += 1
                    if calls[0] == last:
                        target = child if change_scalar else source
                        target.__class__ = ChangedInteger if change_scalar else ChangedMatrix
                        changed.append(True)
                    return get_ident()

                try:
                    with supervised_callback_session(max_nested_steps=200_000_000):
                        with patch.object(threading, "get_ident", mutate_on_final_call):
                            with self.assertRaises(RuntimeError):
                                source.exp()
                    self.assertEqual(changed, [True])
                finally:
                    child.__class__ = sp.Integer
                    source.__class__ = cls


if __name__ == "__main__":
    unittest.main()
