"""Dimensioned identity and zero matrices."""

from .matexpr import MatrixExpr
from . import _support as support


class Identity(MatrixExpr):
    __slots__ = ()
    is_Identity = True

    def __new__(cls, n):
        request = support.Request(n)
        n = support.dimension(n)
        return request.finish(support.make(cls, (n,)))

    @property
    def shape(self):
        return self.args[0], self.args[0]

    def __str__(self):
        return "I"


class ZeroMatrix(MatrixExpr):
    __slots__ = ()
    is_ZeroMatrix = True

    def __new__(cls, n, m):
        request = support.Request(n, m)
        n, m = support.dimension(n), support.dimension(m)
        return request.finish(support.make(cls, (n, m)))

    @property
    def shape(self):
        return self.args

    def __str__(self):
        return "0"
