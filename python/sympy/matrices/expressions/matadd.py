"""Matrix addition with shape validation and exact coefficient collection."""

from ...core import Add, S
from .matexpr import MatrixExpr
from . import _support as support


class MatAdd(MatrixExpr, Add):
    __slots__ = ()

    def __new__(cls, *args, evaluate=False, check=None):
        if not args:
            raise TypeError("matrix addition requires at least one matrix")
        if len(args) > support._MAX_NODES:
            raise ValueError("matrix addition exceeds the argument limit")
        request = support.Request(*args)
        if any(not support.is_matrix(arg) for arg in args):
            raise TypeError("Mix of Matrix and Scalar symbols")
        args = tuple(support.matrix(arg) for arg in args)
        expected = support.shape(args[0])
        for arg in args[1:]:
            for left, right in zip(expected, support.shape(arg)):
                support.same_dimension(left, right)
        request.charge(len(args))
        if not evaluate:
            return request.finish(support.make(cls, args))
        from .matmul import MatMul
        from .special import ZeroMatrix

        pending, flat = list(args), []
        index = 0
        while index < len(pending):
            arg = pending[index]
            index += 1
            request.charge()
            if type(arg) is MatAdd:
                if len(pending) + len(arg.args) > support._MAX_NODES:
                    raise ValueError("matrix addition exceeds the argument limit")
                pending.extend(arg.args)
            elif type(arg) is not ZeroMatrix:
                flat.append(arg)
        explicit = None
        terms = []
        for arg in flat:
            if type(arg) in support.explicit_classes():
                explicit = arg if explicit is None else explicit + arg
                request.charge()
            else:
                terms.append(arg)
        if explicit is not None:
            terms.append(explicit)
        collected = {}
        for term in terms:
            request.charge()
            if type(term) is MatMul:
                coefficient, factors = term.as_coeff_matrices()
                base = factors[0] if len(factors) == 1 else support.make(MatMul, factors)
            else:
                coefficient, base = S.One, term
            key = support.matrix_key(base)
            if key in collected:
                previous, representative = collected[key]
                collected[key] = (Add(previous, coefficient), representative)
            else:
                collected[key] = coefficient, base
        result = []
        for coefficient, base in collected.values():
            if coefficient == S.Zero:
                continue
            result.append(base if coefficient == S.One else MatMul(coefficient, base, evaluate=True))
        if not result:
            return request.finish(ZeroMatrix(*expected))
        if len(result) == 1:
            return request.finish(result[0])
        result.sort(key=support.order_key)
        return request.finish(support.make(cls, result))

    @property
    def shape(self):
        return support.shape(self.args[0])

    def doit(self, **hints):
        request = support.Request(self)
        children = tuple(arg.doit(**hints) if isinstance(arg, MatrixExpr)
                         and hints.get("deep", True) else arg for arg in self.args)
        return request.finish(MatAdd(*children, evaluate=True))

    def _ordered_terms(self):
        from .matmul import MatMul

        def key(term):
            if type(term) is MatMul:
                _, factors = term.as_coeff_matrices()
                return tuple(support.order_key(arg) for arg in factors)
            return (support.order_key(term),)
        return sorted(self.args, key=key)

    def __str__(self):
        result = ""
        for term in self._ordered_terms():
            text = str(term)
            if not result:
                result = text
            elif text.startswith("-"):
                result += " - " + text[1:]
            else:
                result += " + " + text
        return result

    def _srepr(self):
        from ...printing import srepr
        return f"MatAdd({', '.join(srepr(arg) for arg in self._ordered_terms())})"
