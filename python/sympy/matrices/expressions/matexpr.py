"""Shape-aware symbolic matrices and scalar indexed matrix elements."""

from ...core import Expr, Integer, S
from ...core._symbol_name import Str
from . import _support as support


class MatrixExpr(Expr):
    """A retained symbolic matrix; scalar native lowering is unsupported."""

    __slots__ = ()
    is_Matrix = True
    is_scalar = False
    is_commutative = False
    is_number = False
    is_zero = False
    is_MatrixExpr = True

    def __init__(self, *args, **kwargs):
        pass

    def __setattr__(self, name, value):
        raise AttributeError("symbolic matrix arguments are immutable")

    def __delattr__(self, name):
        raise AttributeError("symbolic matrix arguments are immutable")

    @property
    def args(self):
        return support.arguments(self)

    @property
    def func(self):
        return type(self)

    @property
    def rows(self):
        return self.shape[0]

    @property
    def cols(self):
        return self.shape[1]

    @property
    def is_square(self):
        if self.rows == self.cols:
            return True
        if support.integer(self.rows) is not None and support.integer(self.cols) is not None:
            return False
        return None

    @property
    def free_symbols(self):
        result = set()
        for arg in self.args:
            result.update(arg.free_symbols)
        return result

    def __eq__(self, other):
        return type(self) is type(other) and self.args == other.args

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((type(self), self.args))

    def sort_key(self, order=None):
        return support.order_key(self)

    def __add__(self, other):
        from .matadd import MatAdd
        return MatAdd(self, other, evaluate=True)

    def __radd__(self, other):
        from .matadd import MatAdd
        return MatAdd(other, self, evaluate=True)

    def __sub__(self, other):
        from .matadd import MatAdd
        return MatAdd(self, -support.matrix(other), evaluate=True)

    def __rsub__(self, other):
        from .matadd import MatAdd
        return MatAdd(other, -self, evaluate=True)

    def __neg__(self):
        from .matmul import MatMul
        return MatMul(-1, self, evaluate=True)

    def __mul__(self, other):
        from .matmul import MatMul
        return MatMul(self, other, evaluate=True)

    def __rmul__(self, other):
        from .matmul import MatMul
        return MatMul(other, self, evaluate=True)

    def __matmul__(self, other):
        return self * support.matrix(other)

    def __rmatmul__(self, other):
        return support.matrix(other) * self

    def __truediv__(self, other):
        return self * (S.One / support.scalar(other))

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            raise TypeError("modular matrix expression powers are unsupported")
        from .matpow import MatPow
        return MatPow(self, exponent).doit()

    def inverse(self):
        from .inverse import Inverse
        return Inverse(self).doit(deep=False)

    def inv(self):
        return self.inverse()

    @property
    def I(self):
        return self.inverse()

    def transpose(self):
        from .transpose import Transpose
        return Transpose(self).doit()

    @property
    def T(self):
        return self.transpose()

    def __getitem__(self, key):
        request = support.Request(self)
        if isinstance(key, slice) or type(key) is tuple and any(isinstance(k, slice) for k in key):
            raise NotImplementedError("symbolic matrix slices are not implemented")
        if type(key) is not tuple:
            index = support.integer(key)
            cols = support.integer(self.cols)
            rows = support.integer(self.rows)
            if index is None or cols is None or rows is None:
                raise IndexError("single indexing requires concrete matrix dimensions")
            if not 0 <= index < rows * cols:
                raise IndexError("Invalid index")
            key = divmod(index, cols)
        if len(key) != 2:
            raise IndexError("Invalid index")
        row, col = _indices(self, *key)
        return request.finish(support.entry(self, row, col, request))

    def as_explicit(self):
        from ..dense import ImmutableDenseMatrix

        request = support.Request(self)
        rows, cols = support.integer(self.rows), support.integer(self.cols)
        if rows is None or cols is None:
            raise ValueError("Matrix with symbolic shape cannot be represented explicitly.")
        if (rows > support._MAX_ENTRIES or cols > support._MAX_ENTRIES
                or rows * cols > support._MAX_ENTRIES):
            raise ValueError("symbolic matrix expansion exceeds the entry limit")
        request.charge(rows * cols + 1)
        values = [support.entry(self, Integer(i), Integer(j), request)
                  for i in range(rows) for j in range(cols)]
        # The pinned public materializer builds a row list, whose empty
        # outer list has shape (0, 0), even for a zero-by-n source.
        result = ImmutableDenseMatrix([]) if rows == 0 else ImmutableDenseMatrix(rows, cols, values)
        return request.finish(result)

    def as_mutable(self):
        return self.as_explicit().as_mutable()

    def subs(self, *args, **kwargs):
        return support.substitution(self, args, kwargs)

    def xreplace(self, rule):
        return support.substitution(self, (rule,), {}, exact=True)

    def doit(self, **hints):
        return self

    def __repr__(self):
        return str(self)

    def _srepr(self):
        from ...printing import srepr
        return f"{type(self).__name__}({', '.join(srepr(a) for a in self.args)})"

    def __reduce_ex__(self, protocol):
        return type(self), self.args

    def __copy__(self):
        return type(self)(*self.args)

    def __deepcopy__(self, memo):
        return type(self)(*self.args)


class MatrixSymbol(MatrixExpr):
    """A named matrix with exact or retained symbolic row/column dimensions."""

    __slots__ = ()
    is_MatrixSymbol = True
    is_Symbol = True

    def __new__(cls, name, n, m):
        support.require_owners()
        if type(name) is str:
            name = Str(name)
        if type(name) is not Str:
            raise TypeError("name should be a string")
        if len(name.name) > support._MAX_NODES:
            raise ValueError("matrix name exceeds the metadata limit")
        request = support.Request(name, n, m)
        n, m = support.dimension(n), support.dimension(m)
        return request.finish(support.make(cls, (name, n, m)))

    @property
    def name(self):
        return self.args[0].name

    @property
    def shape(self):
        return self.args[1:]

    @property
    def free_symbols(self):
        # Dimensions describe the matrix atom, but are not scalar free
        # variables of that atom in the pinned public profile.
        return {self}

    def __str__(self):
        return self.name


def _indices(parent, row, col):
    indices = []
    for value, size in zip((row, col), support.shape(parent)):
        value = support.scalar(value)
        number, bound = support.integer(value), support.integer(size)
        if number is not None and bound is not None and not -bound <= number < bound:
            raise IndexError("Invalid index")
        if value.is_real is False:
            raise TypeError(f"Invalid comparison of non-real {value}")
        if bound is not None and isinstance(value, support.core.Rational):
            numerator, denominator = value.p, value.q
            if not -bound * denominator <= numerator < bound * denominator:
                raise IndexError("Invalid index")
        indices.append(value)
    return tuple(indices)


class MatrixElement(Expr):
    """A scalar entry retaining its matrix parent and exact index expressions."""

    __slots__ = ()
    is_commutative = True
    is_scalar = True
    is_Matrix = False
    is_number = False
    is_integer = None
    is_real = None
    is_complex = None
    is_zero = None
    is_positive = None
    is_negative = None
    is_finite = None

    def __new__(cls, parent, n, m):
        request = support.Request(parent, n, m)
        parent = support.matrix(parent)
        n, m = _indices(parent, n, m)
        if type(parent) in support.explicit_classes():
            i, j = support.integer(n), support.integer(m)
            if i is not None and j is not None:
                return request.finish(parent[i, j])
        return request.finish(support.make(cls, (parent, n, m)))

    def __init__(self, parent, n, m):
        pass

    __setattr__ = MatrixExpr.__setattr__
    __delattr__ = MatrixExpr.__delattr__
    args = MatrixExpr.args
    func = MatrixExpr.func
    __eq__ = MatrixExpr.__eq__
    __ne__ = MatrixExpr.__ne__
    __hash__ = MatrixExpr.__hash__
    sort_key = MatrixExpr.sort_key
    free_symbols = MatrixExpr.free_symbols
    _srepr = MatrixExpr._srepr
    __reduce_ex__ = MatrixExpr.__reduce_ex__
    __copy__ = MatrixExpr.__copy__
    __deepcopy__ = MatrixExpr.__deepcopy__
    subs = MatrixExpr.subs
    xreplace = MatrixExpr.xreplace

    @property
    def parent(self):
        return self.args[0]

    @property
    def i(self):
        return self.args[1]

    @property
    def j(self):
        return self.args[2]

    def __str__(self):
        from .matadd import MatAdd
        from .matmul import MatMul
        from .matpow import MatPow
        parent = str(self.parent)
        if isinstance(self.parent, (MatAdd, MatMul, MatPow)):
            parent = f"({parent})"
        return f"{parent}[{self.i}, {self.j}]"

    __repr__ = __str__

    def doit(self, **hints):
        request = support.Request(self)
        parent = self.parent.doit(**hints) if hasattr(self.parent, "doit") else self.parent
        return request.finish(support.entry(parent, self.i, self.j, request))
