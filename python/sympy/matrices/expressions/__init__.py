"""Bounded symbolic matrix composition and explicit evaluation.

The implemented slice covers MatrixSymbol, shape-checked sums and ordered
products, integer powers, formal inverses, transpose and scalar indexed entries.
Unknown dimension equality, slicing and general matrix functions remain
explicitly unsupported; no scalar native matrix representation is fabricated.
"""

from .matexpr import MatrixExpr, MatrixSymbol, MatrixElement
from .matadd import MatAdd
from .matmul import MatMul
from .matpow import MatPow
from .inverse import Inverse
from .special import Identity, ZeroMatrix
from .transpose import Transpose
from . import _support

_support.install((MatrixExpr, MatrixSymbol, MatrixElement, MatAdd, MatMul,
                  MatPow, Inverse, Identity, ZeroMatrix, Transpose))

from ...core._opaque_arithmetic import _register_matrix_element

_register_matrix_element(MatrixElement, _support.element_key, _support.order_key)

__all__ = [
    "MatrixExpr", "MatrixSymbol", "MatAdd", "MatMul", "MatPow",
    "Identity", "ZeroMatrix", "Transpose", "Inverse",
]
