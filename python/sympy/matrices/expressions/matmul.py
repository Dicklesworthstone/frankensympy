"""Ordered matrix products with commuting scalar coefficients."""

from ...core import Mul, S
from .matexpr import MatrixExpr
from . import _support as support


class MatMul(MatrixExpr, Mul):
    __slots__ = ()

    def __new__(cls, *args, evaluate=False, check=None):
        if not args or len(args) > support._MAX_NODES:
            raise ValueError("matrix product requires a bounded nonempty argument list")
        request = support.Request(*args)
        args = tuple(support.matrix(arg) if support.is_matrix(arg) else support.scalar(arg)
                     for arg in args)
        matrices = tuple(arg for arg in args if support.is_matrix(arg))
        if not matrices:
            raise TypeError("matrix multiplication requires a matrix operand")
        for left, right in zip(matrices, matrices[1:]):
            support.same_dimension(support.shape(left)[1], support.shape(right)[0])
        result_shape = support.shape(matrices[0])[0], support.shape(matrices[-1])[1]
        request.charge(len(args))
        if not evaluate:
            return request.finish(support.make(cls, args))

        from .matpow import MatPow
        from .inverse import Inverse
        from .special import Identity, ZeroMatrix

        # Flatten without sorting or commuting any matrix factor.
        flat = []
        stack = list(reversed(args))
        while stack:
            request.charge()
            arg = stack.pop()
            if type(arg) is MatMul:
                if len(stack) + len(flat) + len(arg.args) > support._MAX_NODES:
                    raise ValueError("matrix multiplication exceeds the argument limit")
                stack.extend(reversed(arg.args))
            else:
                flat.append(arg)
        scalars = [arg for arg in flat if not support.is_matrix(arg)]
        matrices = [arg for arg in flat if support.is_matrix(arg)]
        coefficient = Mul(*scalars)
        if coefficient == S.Zero or any(type(arg) is ZeroMatrix for arg in matrices):
            return request.finish(ZeroMatrix(*result_shape))
        matrices = [arg for arg in matrices if type(arg) is not Identity]
        if not matrices:
            matrices = [Identity(result_shape[0])]
        combined = []
        cancelled_identity = None
        for arg in matrices:
            request.charge()
            if combined and type(combined[-1]) in support.explicit_classes() and type(arg) in support.explicit_classes():
                combined[-1] = (combined[-1] * arg).as_immutable()
                request.charge()
                continue
            base, power = ((arg.base, support.integer(arg.exp))
                           if type(arg) in (MatPow, Inverse) else (arg, 1))
            if combined:
                previous = combined[-1]
                previous_base, previous_power = ((previous.base, support.integer(previous.exp))
                    if type(previous) in (MatPow, Inverse) else (previous, 1))
                if support.matrix_key(previous_base) == support.matrix_key(base):
                    combined.pop()
                    if previous_power + power:
                        combined.append(MatPow(previous_base, previous_power + power, evaluate=True))
                    elif not combined and cancelled_identity is None:
                        # Complete cancellation retains the first vanished
                        # leading prefix's identity family. This formal zero
                        # power does not evaluate the cancelled inverse.
                        cancelled_identity = ((previous_base ** 0).as_immutable()
                            if type(previous_base) in support.explicit_classes()
                            else Identity(result_shape[0]))
                    continue
            combined.append(arg)
        if not combined:
            combined = [cancelled_identity if cancelled_identity is not None else Identity(result_shape[0])]
        if len(combined) == 1 and coefficient == S.One:
            return request.finish(combined[0])
        if len(combined) == 1 and type(combined[0]) in support.explicit_classes():
            return request.finish((coefficient * combined[0]).as_immutable())
        result = tuple(combined) if coefficient == S.One else (coefficient, *combined)
        return request.finish(support.make(cls, result))

    @property
    def shape(self):
        matrices = [arg for arg in self.args if support.is_matrix(arg)]
        return support.shape(matrices[0])[0], support.shape(matrices[-1])[1]

    def as_coeff_matrices(self):
        scalars = [arg for arg in self.args if not support.is_matrix(arg)]
        matrices = tuple(arg for arg in self.args if support.is_matrix(arg))
        return Mul(*scalars), matrices

    def doit(self, **hints):
        request = support.Request(self)
        args = tuple(arg.doit(**hints) if isinstance(arg, MatrixExpr)
                     and hints.get("deep", True) else arg for arg in self.args)
        return request.finish(MatMul(*args, evaluate=True))

    def __str__(self):
        from .matadd import MatAdd
        from ...core import Add

        parts = []
        for arg in self.args:
            text = str(arg)
            if isinstance(arg, (MatAdd, Add)):
                text = f"({text})"
            parts.append(text)
        if len(parts) > 1 and self.args[0] == -S.One:
            return "-" + "*".join(parts[1:])
        return "*".join(parts)

    def _srepr(self):
        from ...printing import srepr

        scalars = sorted((arg for arg in self.args if not support.is_matrix(arg)),
                         key=support.order_key)
        matrices = [arg for arg in self.args if support.is_matrix(arg)]
        return f"MatMul({', '.join(srepr(arg) for arg in (*scalars, *matrices))})"
