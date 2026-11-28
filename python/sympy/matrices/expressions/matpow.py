"""Integer matrix powers, evaluated only on explicit request."""

from ...core import Pow, S
from .matexpr import MatrixExpr
from . import _support as support


class MatPow(MatrixExpr, Pow):
    __slots__ = ()

    def __new__(cls, base, exp, evaluate=False):
        request = support.Request(base, exp)
        base, exp = support.matrix(base), support.scalar(exp)
        support.same_dimension(*support.shape(base))
        number = support.integer(exp)
        if number is None:
            raise NotImplementedError("this matrix expression slice supports integer powers")
        request.charge()
        if evaluate:
            from .inverse import Inverse, _explicit_inverse, _inverse_error
            from .special import Identity, ZeroMatrix

            if number == 0:
                identity_base = base
                while type(identity_base) in (MatPow, Inverse):
                    request.charge()
                    identity_base = identity_base.base
                if type(identity_base) in support.explicit_classes():
                    return request.finish((identity_base ** 0).as_immutable())
                return request.finish(Identity(support.shape(base)[0]))
            if number == 1:
                return request.finish(base)
            if type(base) is ZeroMatrix and number < 0:
                return request.finish(Inverse(base).doit(deep=False))
            if type(base) in (Identity, ZeroMatrix):
                return request.finish(base)
            if type(base) in support.explicit_classes():
                if number < 0 and object.__getattribute__(base, "_native_storage") is None:
                    inverse = _explicit_inverse(base, request)
                    from ..dense import ImmutableDenseMatrix
                    from ..sparse import ImmutableSparseMatrix

                    if type(inverse) is ImmutableSparseMatrix:
                        # Sparse integer powers require closed native cells.
                        # The admitted symbolic inverse is small and bounded,
                        # so use the existing dense surface multiplication
                        # lane and restore its original sparse result family.
                        size = inverse.rows
                        request.charge(size * size)
                        dense = ImmutableDenseMatrix(size, size,
                            [inverse[i, j] for i in range(size) for j in range(size)])
                        return request.finish(ImmutableSparseMatrix(dense ** -exp))
                    return request.finish((inverse ** -exp).as_immutable())
                try:
                    result = (base ** exp).as_immutable()
                except ValueError as error:
                    if number < 0:
                        _inverse_error(error)
                    raise
                return request.finish(result)
            if type(base) in (MatPow, Inverse):
                return request.finish(MatPow(base.base, base.exp * exp, evaluate=True))
            if number == -1:
                return request.finish(Inverse(base).doit(deep=False))
        return request.finish(support.make(cls, (base, exp)))

    @property
    def base(self):
        return self.args[0]

    @property
    def exp(self):
        return self.args[1]

    @property
    def shape(self):
        return support.shape(self.base)

    def doit(self, **hints):
        request = support.Request(self)
        base = (self.base.doit(**hints) if isinstance(self.base, MatrixExpr)
                and hints.get("deep", True) else self.base)
        return request.finish(MatPow(base, self.exp, evaluate=True))

    def __str__(self):
        from .matexpr import MatrixSymbol
        from .special import Identity, ZeroMatrix
        from .transpose import Transpose

        text = str(self.base)
        if type(self.base) not in (MatrixSymbol, Identity, ZeroMatrix, Transpose):
            text = f"({text})"
        exponent = str(self.exp)
        if support.integer(self.exp) < 0:
            exponent = f"({exponent})"
        return f"{text}**{exponent}"
