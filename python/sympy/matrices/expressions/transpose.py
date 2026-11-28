"""Formal transpose and explicit transpose evaluation."""

from .matexpr import MatrixExpr
from . import _support as support


class Transpose(MatrixExpr):
    __slots__ = ()

    def __new__(cls, arg):
        request = support.Request(arg)
        arg = support.matrix(arg)
        return request.finish(support.make(cls, (arg,)))

    @property
    def arg(self):
        return self.args[0]

    @property
    def shape(self):
        rows, cols = support.shape(self.arg)
        return cols, rows

    def doit(self, **hints):
        from .matadd import MatAdd
        from .matmul import MatMul
        from .matpow import MatPow
        from .inverse import Inverse
        from .special import Identity, ZeroMatrix

        request = support.Request(self)
        arg = self.arg
        if hints.get("deep", True) and isinstance(arg, MatrixExpr) and type(arg) is not Transpose:
            arg = arg.doit(**hints)
        request.charge()
        if type(arg) is Transpose:
            return request.finish(arg.arg)
        if type(arg) is Identity:
            return request.finish(arg)
        if type(arg) is ZeroMatrix:
            return request.finish(ZeroMatrix(arg.cols, arg.rows))
        if type(arg) is MatAdd:
            return request.finish(MatAdd(*(Transpose(a).doit(**hints) for a in arg.args), evaluate=True))
        if type(arg) is MatMul:
            coefficient, factors = arg.as_coeff_matrices()
            return request.finish(MatMul(coefficient,
                *(Transpose(a).doit(**hints) for a in reversed(factors)), evaluate=True))
        if type(arg) in (MatPow, Inverse):
            return request.finish(MatPow(Transpose(arg.base).doit(**hints), arg.exp, evaluate=True))
        if type(arg) in support.explicit_classes():
            return request.finish(arg.transpose().as_immutable())
        return request.finish(self if arg is self.arg else Transpose(arg))

    def __str__(self):
        from .matexpr import MatrixSymbol
        from .special import Identity, ZeroMatrix

        text = str(self.arg)
        if type(self.arg) not in (MatrixSymbol, Identity, ZeroMatrix):
            text = f"({text})"
        return text + ".T"
