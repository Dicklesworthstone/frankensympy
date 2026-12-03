"""Sparse/dense products keep the pinned classes without coefficient expansion."""

import importlib
import operator

import pytest
import sympy as s

from sympy.core import _native, _native_expr


def forbid_dense(*args, **kwargs):
    pytest.fail("mixed matrix operation expanded its sparse operand")


@pytest.mark.parametrize("operation", [operator.mul, operator.matmul])
@pytest.mark.parametrize("sparse_cls", [s.SparseMatrix, s.ImmutableSparseMatrix])
@pytest.mark.parametrize("dense_cls", [s.Matrix, s.ImmutableMatrix])
@pytest.mark.parametrize("sparse_first", [True, False])
def test_rectangular_products_match_pinned_result_classes(
    operation, sparse_cls, dense_cls, sparse_first, monkeypatch,
):
    left_cls, right_cls = ((sparse_cls, dense_cls) if sparse_first
                           else (dense_cls, sparse_cls))
    left = left_cls([[1, 0, 2], [0, -3, 0]])
    right = right_cls([[4, 0], [0, 5], [6, 7]])
    cls = (s.ImmutableSparseMatrix if sparse_cls is s.ImmutableSparseMatrix else
           s.ImmutableMatrix if dense_cls is s.ImmutableMatrix else s.Matrix)
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = operation(left, right)
    assert type(result) is cls
    assert result == cls([[16, 14], [0, -15]])
    assert left.mutation_generation == right.mutation_generation == 0
    assert result.mutation_generation == 0


@pytest.mark.parametrize("sparse_cls", [s.SparseMatrix, s.ImmutableSparseMatrix])
def test_large_coefficients_times_thin_dense_operands_never_scan_sparse_area(sparse_cls, monkeypatch):
    size = 600
    coefficient = sparse_cls(size, size, {(0, size-1): 3, (size-1, 0): -2})
    column = s.Matrix(size, 1, [5] + [0]*(size-2) + [7])
    row = s.Matrix(1, size, [11] + [0]*(size-2) + [13])
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    monkeypatch.setattr(s.SparseMatrix, "__getitem__", forbid_dense)
    product = coefficient*column
    reverse = row*coefficient
    expected_cls = s.Matrix if sparse_cls is s.SparseMatrix else s.ImmutableSparseMatrix
    assert type(product) is type(reverse) is expected_cls
    assert product.shape == (size, 1) and reverse.shape == (1, size)
    # Access the owned native result, since sparse scalar scanning is forbidden.
    assert product._native_storage[0, 0] == _native.py_integer(21)
    assert product._native_storage[size-1, 0] == _native.py_integer(-10)
    assert reverse._native_storage[0, 0] == _native.py_integer(-26)
    assert reverse._native_storage[0, size-1] == _native.py_integer(33)


@pytest.mark.parametrize("sparse_first", [True, False])
@pytest.mark.parametrize("shape", [(0, 0, 3), (2, 0, 3), (0, 4, 2), (3, 2, 0)])
def test_zero_and_empty_products_keep_shape_without_dense_conversion(sparse_first, shape, monkeypatch):
    rows, inner, cols = shape
    left_cls, right_cls = ((s.SparseMatrix, s.Matrix) if sparse_first
                           else (s.Matrix, s.SparseMatrix))
    left, right = left_cls.zeros(rows, inner), right_cls.zeros(inner, cols)
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = left*right
    assert type(result) is s.Matrix and result.shape == (rows, cols)
    assert result == s.Matrix.zeros(rows, cols)


@pytest.mark.parametrize("sparse_first", [True, False])
def test_retained_same_named_functions_and_typed_symbols_keep_owners(sparse_first, monkeypatch):
    x = s.Symbol("mixed_identity_x", positive=True)
    first_cls = type("MixedIdentity", (s.Function,), {})
    second_cls = type("MixedIdentity", (s.Function,), {})
    first, second = first_cls(x, evaluate=False), second_cls(x, evaluate=False)
    if sparse_first:
        left = s.SparseMatrix([[first, second], [x, 0]])
        right = s.Matrix.eye(2)
    else:
        left = s.Matrix([[first, second], [x, 0]])
        right = s.SparseMatrix.eye(2)
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = left*right
    assert result[0, 0] is first and result[0, 1] is second
    assert result[1, 0] is x
    assert result.free_symbols == {x}


@pytest.mark.parametrize("sparse_first", [True, False])
def test_native_only_function_names_never_invent_python_owners(sparse_first, monkeypatch):
    collision = type("MixedNativeCollision", (s.Function,), {})
    raw = _native.py_function("MixedNativeCollision", _native_expr(s.Symbol("mixed_raw_x")))
    sparse = s.SparseMatrix(_native.SparseMatrix(1, 1, {(0, 0): raw}))
    dense = s.Matrix(_native.Matrix(1, 1, [_native.py_integer(1)]))
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = sparse*dense if sparse_first else dense*sparse
    assert result._surface is None
    assert result._native_storage[0, 0] == raw
    assert collision.__name__ == "MixedNativeCollision"


@pytest.mark.parametrize("sparse_first", [True, False])
def test_mixed_equality_is_symmetric_and_does_not_expand_storage(sparse_first, monkeypatch):
    sparse = s.SparseMatrix([[0, 2, 0], [3, 0, 4]])
    same = s.Matrix([[0, 2, 0], [3, 0, 4]])
    different = s.Matrix([[0, 2, 1], [3, 0, 4]])
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    left, right = (sparse, same) if sparse_first else (same, sparse)
    assert left == right
    assert sparse != different and different != sparse
    assert sparse != s.Matrix.zeros(3, 2)


@pytest.mark.parametrize("target", ["sparse", "dense", "retained"])
def test_scalar_callbacks_cannot_publish_after_source_mutation(target):
    sparse = dense = None

    class MutatingProduct(s.Function):
        def __mul__(self, other):
            if target == "sparse":
                sparse[0, 0] = 9
            elif target == "dense":
                dense[0, 0] = 9
            else:
                sparse._surface[0, 0] = s.Integer(9)
            return s.Integer(3)

    sparse = s.SparseMatrix([[MutatingProduct(s.Symbol("mixed_mutation_x"))]])
    dense = s.Matrix([[2]])
    with pytest.raises(RuntimeError, match="mutated"):
        sparse*dense


def test_resource_preflights_precede_scalar_callbacks(monkeypatch):
    effects = []

    class WatchedProduct(s.Function):
        def __mul__(self, other):
            effects.append(other)
            return s.Integer(1)

    value = WatchedProduct(s.Symbol("mixed_bound_x"))
    sparse = s.SparseMatrix([[value, value]])
    dense = s.Matrix([[1, 2], [3, 4]])
    module = importlib.import_module("sympy.matrices.sparse")
    monkeypatch.setattr(module, "_MAX_SPARSE_PRODUCTS", 3)
    with pytest.raises(ValueError, match="term-product limit"):
        sparse*dense
    assert effects == []


def test_dense_output_area_is_bounded_before_scalar_work():
    class WatchedProduct(s.Function):
        def __mul__(self, other):
            pytest.fail("oversized output reached scalar arithmetic")

    value = WatchedProduct(s.Symbol("mixed_area_x"))
    sparse = s.SparseMatrix(513, 1, {(0, 0): value})
    dense = s.Matrix.ones(1, 512)
    with pytest.raises(ValueError, match="exceeding the limit"):
        sparse*dense


def test_retained_rational_cells_cannot_borrow_a_stale_native_mirror():
    sparse = s.SparseMatrix([[1]])
    dense = s.Matrix([[2]])
    sparse._surface[0, 0] = s.Integer(9)
    with pytest.raises(RuntimeError, match="retained cells differ"):
        sparse*dense


@pytest.mark.parametrize("changed", ["native", "storage", "constructor"])
def test_changed_owners_refuse_before_dispatch(changed, monkeypatch):
    left, right = s.SparseMatrix([[2]]), s.Matrix([[3]])
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(1)
        raise AssertionError("changed owner was dispatched")

    if changed == "native":
        monkeypatch.setattr(_native.SparseMatrix, "__matmul__", forbidden)
    elif changed == "storage":
        monkeypatch.setattr(s.SparseMatrix, "_surface", property(forbidden))
    else:
        monkeypatch.setattr(s.Matrix, "__init__", forbidden)
    with pytest.raises(NotImplementedError, match="original"):
        left*right
    assert calls == []


@pytest.mark.parametrize("sparse_first", [True, False])
@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("value", [s.oo, -s.oo, s.nan])
def test_implicit_zero_nonfinite_products_refuse_instead_of_returning_zero(
    sparse_first, raw, value,
):
    sparse = s.SparseMatrix.zeros(1, 1)
    dense = (s.Matrix(_native.Matrix(1, 1, [_native_expr(value)])) if raw else
             s.Matrix([[value]]))
    with pytest.raises(ValueError, match="implicit-zero"):
        sparse*dense if sparse_first else dense*sparse


@pytest.mark.parametrize("sparse_first", [True, False])
def test_skipped_implicit_zeros_cannot_discard_scalar_operator_callbacks(sparse_first):
    calls = []

    class EffectfulProduct(s.Function):
        def __mul__(self, other):
            calls.append("multiply")
            return s.Integer(7)

        def __rmul__(self, other):
            calls.append("reflected multiply")
            return s.Integer(7)

    dense = s.Matrix([[EffectfulProduct(s.Symbol("mixed_zero_effect_x"))]])
    sparse = s.SparseMatrix.zeros(1, 1)
    with pytest.raises(NotImplementedError, match="implicit-zero"):
        sparse*dense if sparse_first else dense*sparse
    assert calls == []


@pytest.mark.parametrize("sparse_first", [True, False])
@pytest.mark.parametrize("nonfinite_sparse", [True, False])
@pytest.mark.parametrize("infinity", [s.oo, -s.oo])
def test_native_snapshots_admit_infinity_with_an_unrelated_zero(
    sparse_first, nonfinite_sparse, infinity,
):
    # Scaling by one creates native snapshots via ordinary public operations.
    # The sole infinite input at inner index 0 only meets a stored one. A
    # dense-to-sparse conversion may discard a zero at index 1 independently.
    sparse_values, dense_values = ([infinity, 2], [1, 0]) if nonfinite_sparse else (
        [1, 0], [infinity, 2],
    )
    if sparse_first:
        sparse = s.SparseMatrix(s.Matrix([sparse_values]) * 1)
        dense = s.Matrix([[v] for v in dense_values]) * 1
        lhs, rhs = sparse, dense
    else:
        sparse = s.SparseMatrix(s.Matrix([[v] for v in sparse_values]) * 1)
        dense = s.Matrix([dense_values]) * 1
        lhs, rhs = dense, sparse
    assert lhs._surface is None and rhs._surface is None
    result = lhs @ rhs
    assert result.shape == (1, 1)
    assert result[0, 0] == infinity


@pytest.mark.parametrize("nonfinite_sparse", [True, False])
def test_native_snapshots_still_reject_each_actual_infinite_zero_product(nonfinite_sparse):
    if nonfinite_sparse:
        sparse = s.SparseMatrix(s.Matrix([[s.oo, 2]]) * 1)
        dense = s.Matrix([[1, 0], [2, 3]]) * 1
    else:
        sparse = s.SparseMatrix(s.Matrix([[1, 0], [0, 3]]) * 1)
        dense = s.Matrix([[s.oo], [2]]) * 1
    with pytest.raises(ValueError, match="implicit-zero"):
        sparse @ dense


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("sparse_cls", [s.SparseMatrix, s.ImmutableSparseMatrix])
@pytest.mark.parametrize("dense_cls", [s.Matrix, s.ImmutableMatrix])
@pytest.mark.parametrize("sparse_first", [True, False])
def test_mixed_sums_preserve_operand_order_and_result_class(
    operation, sparse_cls, dense_cls, sparse_first, monkeypatch,
):
    sparse = sparse_cls([[0, 2], [-3, 0]])
    dense = dense_cls([[5, 7], [11, 13]])
    left, right = (sparse, dense) if sparse_first else (dense, sparse)
    cls = (s.ImmutableSparseMatrix if sparse_cls is s.ImmutableSparseMatrix else
           s.ImmutableMatrix if dense_cls is s.ImmutableMatrix else s.Matrix)
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    monkeypatch.setattr(s.SparseMatrix, "__getitem__", forbid_dense)
    result = operation(left, right)
    expected = ([[5, 9], [8, 13]] if operation is operator.add else
                [[-5, -5], [-14, -13]] if sparse_first else
                [[5, 5], [14, 13]])
    assert type(result) is cls
    assert result == cls(expected)
    assert left.mutation_generation == right.mutation_generation == 0
    assert result.mutation_generation == 0


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("sparse_first", [True, False])
@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (2, 0)])
def test_empty_mixed_sums_keep_shape(operation, sparse_first, shape, monkeypatch):
    sparse, dense = s.SparseMatrix.zeros(*shape), s.Matrix.zeros(*shape)
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = operation(sparse, dense) if sparse_first else operation(dense, sparse)
    assert type(result) is s.Matrix and result.shape == shape


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("sparse_first", [True, False])
def test_mixed_sums_preserve_precise_decimal_values(operation, sparse_first, monkeypatch):
    precise = s.Float("1.00000000000000000001", 30)
    # Subtraction in either order must retain the difference that disappears
    # in the native IEEE preview. Addition exercises the same exact payload.
    sparse, dense = s.SparseMatrix([[precise]]), s.Matrix([[s.Integer(1)]])
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    left, right = (sparse, dense) if sparse_first else (dense, sparse)
    result = operation(left, right)
    expected = operation(precise, s.Integer(1)) if sparse_first else operation(s.Integer(1), precise)
    assert result[0, 0] == expected
    if operation is operator.sub:
        assert result[0, 0] != 0


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("sparse_first", [True, False])
def test_mixed_sums_evaluate_retained_scalars_against_implicit_zero(
    operation, sparse_first, monkeypatch,
):
    effects = []

    class ObserveZero(s.Function):
        def __add__(self, other):
            effects.append(("add", other))
            return s.Integer(17)

        def __sub__(self, other):
            effects.append(("sub", other))
            return s.Integer(19)

    value = ObserveZero(s.Symbol("mixed_sum_zero"))
    sparse = s.SparseMatrix([[value]]) if sparse_first else s.SparseMatrix.zeros(1, 1)
    dense = s.Matrix.zeros(1, 1) if sparse_first else s.Matrix([[value]])
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = operation(sparse, dense) if sparse_first else operation(dense, sparse)
    assert result[0, 0] == (17 if operation is operator.add else 19)
    assert effects == [("add" if operation is operator.add else "sub", s.S.Zero)]


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("sparse_first", [True, False])
@pytest.mark.parametrize("target", ["sparse", "dense", "retained"])
def test_mixed_sum_callbacks_cannot_publish_changed_sources(operation, sparse_first, target):
    sparse = dense = None

    class MutatingSum(s.Function):
        def change(self, other):
            if target == "sparse":
                sparse[0, 0] = 9
            elif target == "dense":
                dense[0, 0] = 9
            else:
                sparse._surface[0, 0] = s.Integer(9)
            return s.Integer(3)

        __add__ = change
        __sub__ = change

    value = MutatingSum(s.Symbol("mixed_sum_mutation"))
    sparse = s.SparseMatrix([[value if sparse_first else 2]])
    dense = s.Matrix([[2 if sparse_first else value]])
    with pytest.raises(RuntimeError, match="mutated"):
        operation(sparse, dense) if sparse_first else operation(dense, sparse)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_mixed_sum_shape_refusal_precedes_scalar_effects(operation):
    effects = []

    class Watch(s.Function):
        def __add__(self, other):
            effects.append(other)
            return s.Integer(1)

        __sub__ = __add__

    value = Watch(s.Symbol("mixed_sum_shape"))
    left = s.SparseMatrix([[value, value]])
    right = s.Matrix([[1], [2]])
    with pytest.raises(ValueError, match="Shape mismatch"):
        operation(left, right)
    assert effects == []


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
def test_native_only_mixed_sums_keep_unknown_function_names_native(operation, monkeypatch):
    raw = _native.py_function("MixedSumNativeOnly", _native_expr(s.Symbol("mixed_sum_raw_x")))
    sparse = s.SparseMatrix(_native.SparseMatrix(1, 1, {(0, 0): raw}))
    dense = s.Matrix(_native.Matrix(1, 1, [_native.py_integer(1)]))
    monkeypatch.setattr(s.SparseMatrix, "to_dense", forbid_dense)
    result = operation(dense, sparse)
    assert result._surface is None
    assert result._native_storage[0, 0] == operation(_native.py_integer(1), raw)


@pytest.mark.parametrize("operation", [operator.add, operator.sub])
@pytest.mark.parametrize("custom_side", ["sparse", "dense", "both"])
def test_existing_sparse_first_subclass_sum_dispatch_is_preserved(
    operation, custom_side, monkeypatch,
):
    class CustomSparse(s.SparseMatrix):
        pass

    class CustomDense(s.Matrix):
        pass

    sparse_cls = CustomSparse if custom_side in ("sparse", "both") else s.SparseMatrix
    dense_cls = CustomDense if custom_side in ("dense", "both") else s.Matrix
    left, right = sparse_cls([[3]]), dense_cls([[2]])
    module = importlib.import_module("sympy.matrices._mixed_products")

    def forbidden(*args, **kwargs):
        pytest.fail("custom matrix classes entered the built-in mixed sum boundary")

    monkeypatch.setattr(module, "combine", forbidden)
    result = operation(left, right)
    assert result == s.Matrix([[5 if operation is operator.add else 1]])
