"""Nonnegative integer matrix powers, evaluated only on explicit request."""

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
        if number is None or number < 0:
            raise NotImplementedError("this matrix expression slice supports nonnegative integer powers")
        request.charge()
        if evaluate:
            from .special import Identity, ZeroMatrix

            if number == 0:
                return request.finish(Identity(support.shape(base)[0]))
            if number == 1:
                return request.finish(base)
            if type(base) in (Identity, ZeroMatrix):
                return request.finish(base)
            if type(base) in support.explicit_classes():
                return request.finish((base ** exp).as_immutable())
            if type(base) is MatPow:
                return request.finish(MatPow(base.base, base.exp * exp, evaluate=True))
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

        text = str(self.base)
        if type(self.base) not in (MatrixSymbol, Identity, ZeroMatrix):
            text = f"({text})"
        return f"{text}**{self.exp}"
