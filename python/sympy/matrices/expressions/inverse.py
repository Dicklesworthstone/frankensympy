"""Formal square-matrix inverses and bounded exact entry expansion.

An unevaluated inverse does not assert that its operand is invertible.
Explicit evaluation retains the operand's singularity checks; symbolic entry
expansion uses a division-free determinant and introduces only the final
determinant denominator. No numerical pivot or nonzero assumption is used.
"""

from ...core import Add, Integer, Mul, S
from ..exceptions import NonInvertibleMatrixError, NonSquareMatrixError
from .matpow import MatPow
from . import _support as support

_MAX_INVERSE_DIMENSION = 8


def _inverse_error(error):
    """Normalize the explicit inverse's established singularity outcomes."""
    if isinstance(error, NonInvertibleMatrixError):
        raise error
    if str(error) in ("Matrix is singular", "Matrix det == 0; not invertible."):
        raise NonInvertibleMatrixError("Matrix det == 0; not invertible.") from error
    raise error


def _explicit_inverse(matrix, request):
    request.charge()
    if object.__getattribute__(matrix, "_native_storage") is None:
        # Indexed symbolic entries deliberately have no scalar native handle.
        # Keep their original owners in the same bounded cofactor lane used
        # when materializing a MatrixSymbol inverse.
        return _materialize_inverse(matrix, request, 0)
    try:
        result = matrix.inv().as_immutable()
    except ValueError as error:
        _inverse_error(error)
    return request.finish(result)


def _determinant(entries, request):
    """Leibniz determinant with shared subset sums and no divisions.

    State ``mask`` assigns the first ``popcount(mask)`` rows to its columns.
    Inserting a new column contributes one sign flip for each earlier column
    to its right. This costs O(n * 2**n) bounded transitions, avoids factorial
    permutation storage, and works without selecting a symbolic pivot.
    """
    size = len(entries)
    states = {0: S.One}
    for row in range(size):
        following = {}
        for mask, partial in states.items():
            for column in range(size):
                bit = 1 << column
                if mask & bit:
                    continue
                request.charge()
                term = Mul(partial, entries[row][column])
                if (mask >> (column + 1)).bit_count() & 1:
                    term = -term
                target = mask | bit
                following[target] = Add(following.get(target, S.Zero), term)
        states = following
    return states[(1 << size) - 1]


def _materialize_inverse(base, request, depth):
    from ..dense import ImmutableDenseMatrix
    from ..sparse import ImmutableSparseMatrix, SparseMatrix

    request.charge()
    cached = request.inverse_cache.get(id(base))
    if cached is not None:
        return cached[1]
    if (type(base) in support.explicit_classes()
            and object.__getattribute__(base, "_native_storage") is not None):
        result = _explicit_inverse(base, request)
    else:
        size = support.integer(support.shape(base)[0])
        if size is None:
            raise ValueError("Matrix with symbolic shape cannot be represented explicitly.")
        if size > _MAX_INVERSE_DIMENSION:
            raise ValueError("symbolic matrix inverse expansion exceeds the dimension limit")
        request.charge(size * size + 1)
        entries = [[support.scalar(support.entry(base, Integer(i), Integer(j), request, depth + 1))
                    for j in range(size)] for i in range(size)]
        determinant = _determinant(entries, request)
        # Distinct subset paths can cancel after distribution, for example
        # when nonadjacent rows coincide. Reserve the full permutation bound
        # before exact polynomial normalization; a factored nonzero-looking
        # expression must not hide a provably zero denominator.
        terms = 1
        for factor in range(2, size + 1):
            terms *= factor
        request.charge(terms * max(1, size))
        determinant = determinant.expand()
        request.charge()
        if determinant == S.Zero or determinant.is_zero is True:
            raise NonInvertibleMatrixError("Matrix det == 0; not invertible.")
        values = []
        for i in range(size):
            for j in range(size):
                # The inverse is the transposed cofactor matrix divided by
                # the determinant; each entry here is a commuting scalar.
                minor = [row[:i] + row[i + 1:]
                         for index, row in enumerate(entries) if index != j]
                cofactor = _determinant(minor, request)
                values.append((-cofactor if (i + j) & 1 else cofactor) / determinant)
        result_class = (ImmutableSparseMatrix
                        if type(base) in (SparseMatrix, ImmutableSparseMatrix)
                        else ImmutableDenseMatrix)
        result = result_class(size, size, values)
    request.charge()
    # Retain the base as well as its inverse so an operation-local object ID
    # cannot be recycled into a different temporary matrix during expansion.
    request.inverse_cache[id(base)] = (base, result)
    return result


def inverse_entry(value, row, col, request, depth):
    from .matexpr import MatrixElement

    i, j = support.integer(row), support.integer(col)
    size = support.integer(value.rows)
    if size is None or i is None or j is None:
        return MatrixElement(value, row, col)
    return _materialize_inverse(value.arg, request, depth)[i, j]


class Inverse(MatPow):
    """Retain a square matrix's formal inverse until explicitly evaluated."""

    __slots__ = ()
    is_Inverse = True

    def __new__(cls, mat, exp=-1):
        # The optional exponent is the reconstruction slot of MatPow in the
        # pinned Python profile. Inverse always stores exactly -1.
        request = support.Request(mat)
        mat = support.matrix(mat)
        rows, cols = support.shape(mat)
        if rows != cols and support.integer(rows) is not None and support.integer(cols) is not None:
            raise NonSquareMatrixError("Inverse of non-square matrix")
        support.same_dimension(rows, cols)
        return request.finish(support.make(cls, (mat, S.NegativeOne)))

    @property
    def arg(self):
        return self.args[0]

    def doit(self, **hints):
        from .matexpr import MatrixExpr
        from .matmul import MatMul
        from .special import Identity, ZeroMatrix

        request = support.Request(self)
        arg = self.arg
        if hints.get("deep", True) and isinstance(arg, MatrixExpr):
            arg = arg.doit(**hints)
        request.charge()
        if type(arg) is Identity:
            return request.finish(arg)
        if type(arg) is ZeroMatrix:
            raise NonInvertibleMatrixError("Matrix det == 0; not invertible.")
        if type(arg) in support.explicit_classes():
            return _explicit_inverse(arg, request)
        if type(arg) is Inverse:
            return request.finish(arg.arg)
        if type(arg) is MatPow:
            return request.finish(MatPow(arg.base, -arg.exp, evaluate=True))
        if type(arg) is MatMul:
            coefficient, factors = arg.as_coeff_matrices()
            # A square product of rectangular factors cannot be inverted
            # factor by factor. Retain the original product in that case.
            if all(support.shape(factor)[0] == support.shape(factor)[1] for factor in factors):
                result = MatMul(S.One / coefficient,
                    *(Inverse(factor).doit(**hints) for factor in reversed(factors)),
                    evaluate=True)
                return request.finish(result)
        return request.finish(self if arg is self.arg else Inverse(arg))


__all__ = ["Inverse"]
