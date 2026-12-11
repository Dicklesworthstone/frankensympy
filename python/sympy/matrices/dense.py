"""Dense matrix implementations for FrankenSymPy compatibility (WS05, WS10)."""

from __future__ import annotations

from ..core import Basic, Expr, Rational, _lift_native_result, _native, _native_expr, _wrap
from ..core import Add as _Add, Function as _Function, Mul as _Mul, Pow as _Pow

_NativeMatrix = _native.Matrix

# Match the native matrix storage bounds, including zero-area shapes.  The
# shell checks them before calling constructors or allocating retained cells.
_MAX_MATRIX_ENTRIES = 262_144
_MAX_MATRIX_MULTIPLICATION_OPS = 10_000_000

# Exact classes can still have their descriptors replaced after construction.
# Capture these before inspecting supplied least-squares parameter children.
_LS_MRO = type.__dict__["__mro__"]
_LS_DICT = type.__dict__["__dict__"]
_LS_BASE_ACCESSORS = (
    ("__getattribute__", object.__getattribute__),
    ("__getattr__", None),
    *((name, Basic.__dict__[name])
      for name in ("_value", "_surface_args", "_struct_args")),
)
_LS_ARGUMENT_SLOTS = tuple(
    (cls, cls.__dict__["_args"]) for cls in (_Add, _Mul, _Pow, _Function)
)


def _least_squares_stored_children(value):
    """Read retained children only after rejecting changed scalar accessors."""
    from ..core._opaque_arithmetic import stored_args

    mro = _LS_MRO.__get__(type(value))

    def binding(name):
        for parent in mro:
            namespace = _LS_DICT.__get__(parent)
            if name in namespace:
                return namespace[name]
        return None

    argument_slot = next(
        (slot for owner, slot in _LS_ARGUMENT_SLOTS
         if any(parent is owner for parent in mro)), None,
    )
    required = _LS_BASE_ACCESSORS + (("_args", argument_slot),)
    if any(binding(name) is not original for name, original in required):
        raise NotImplementedError(
            "modified symbolic accessors require a supervised override lane"
        )
    return stored_args(value)


def _matrix_dimensions(rows, cols):
    rows, cols = int(rows), int(cols)
    if rows < 0 or cols < 0:
        raise OverflowError("can't convert negative int to unsigned")
    size = rows * cols
    if size > _MAX_MATRIX_ENTRIES:
        raise ValueError(f"Matrix has {size} entries, exceeding the limit of {_MAX_MATRIX_ENTRIES}")
    if rows > _MAX_MATRIX_ENTRIES or cols > _MAX_MATRIX_ENTRIES:
        raise ValueError(
            f"Matrix shape {rows}x{cols} has a dimension exceeding the limit of {_MAX_MATRIX_ENTRIES}"
        )
    return rows, cols


class _CallableBool(int):
    """Boolean-compatible integer that is also callable as a predicate."""

    def __new__(cls, val):
        return super().__new__(cls, 1 if val else 0)

    def __call__(self, *args, **kwargs):
        return bool(self)


class _AlgebraicEigenspaceUnsupported(NotImplementedError):
    """Keep an accepted spectrum distinct from an unimplemented eigenspace."""

    def __init__(self, spectrum):
        super().__init__(
            "indexed algebraic eigenvectors require exact algebraic nullspace support"
        )
        self.spectrum = tuple(spectrum.items())


class MatrixBase:
    """Base class for all matrix objects."""

    def lower_triangular_solve(self, rhs):
        """Solve a nonsingular lower triangular system over exact rational, complex rational, or polynomial entries.

        Forward substitution supports multiple RHS columns and returns this
        coefficient matrix's class. Literal rational operands use sparse working
        rows. Gaussian-rational and polynomial operands support up to 32 axes.
        Polynomial coefficients require nonzero constant diagonal pivots.
        """
        from .sparse import _triangular_solve

        return _triangular_solve(self, rhs, lower=True)

    def upper_triangular_solve(self, rhs):
        """Solve a nonsingular upper triangular system over exact rational, complex rational, or polynomial entries.

        Back substitution supports multiple RHS columns and returns this
        coefficient matrix's class. Literal rational operands use sparse working
        rows. Gaussian-rational and polynomial operands support up to 32 axes.
        Polynomial coefficients require nonzero constant diagonal pivots.
        """
        from .sparse import _triangular_solve

        return _triangular_solve(self, rhs, lower=False)

    def rank_decomposition(self, iszerofunc=None, simplify=False):
        """Factor an exact rational or Gaussian-rational matrix as C*F.

        C consists of the original pivot columns, in order. F contains the
        nonzero rows of the checked reduced row echelon form. Both factors
        have full rank, including the zero-rank case. Rational sparse inputs
        keep sparse working storage until the compact right factor is formed.
        """
        from ._row_reduction import rank_decomposition

        return rank_decomposition(self, iszerofunc=iszerofunc, simplify=simplify)

    def inv_mod(self, m):
        """Return the checked inverse modulo an integer m >= 2.

        Composite moduli are supported through integer Smith decomposition,
        including matrices whose entries are all nonunits. The result is a
        mutable dense Matrix with canonical residues. Literal integer sources
        through 64 rows/columns and 4096-bit entries/moduli are supported.
        """
        from ._inv_mod import inverse_mod
        return inverse_mod(self, m)

    def smith_normal_decomposition(self):
        """Native checked integer ``(D, U, V)`` with ``D == U*self*V``.

        Literal integer sources through 64 rows/columns are supported. This
        extension preserves the built-in matrix class and refuses unsupported
        domains or exhausted work without publishing a partial decomposition.
        """
        from .normalforms import smith_normal_decomposition
        return smith_normal_decomposition(self)

    def solve_integer(self, rhs):
        """Return the complete integer family ``(P, K)`` for ``self*X=rhs``.

        Every integer solution is ``P + K*T`` for arbitrary integer T.
        Checked integer inconsistency returns None. This native extension
        admits literal integer matrices and preserves self's built-in class;
        RHS storage and mutability may differ. Unsupported inputs and
        exhausted work raise without publishing a partial family.
        """
        from ._integer_solve import solve_integer
        return solve_integer(self, rhs)

    def solve_mod(self, rhs, m):
        """Return all modular solutions as ``(P, K, periods)``, or None.

        Every solution of ``self*X == rhs (mod m)`` is ``P + K*T (mod m)``,
        with independent ``0 <= T[i,j] < periods[i]`` for every RHS column.
        Composite moduli and rectangular/singular matrices are supported.
        This checked native extension preserves self's built-in class.
        """
        from ._modular_solve import solve_mod
        return solve_mod(self, rhs, m)

    def hermite_normal_decomposition(self):
        """Checked integer ``(H, V, V_inverse)`` with ``self*V == [0 | H]``.

        H is the canonical basis of the original integer column lattice.
        The transformation and its integer inverse preserve all source
        directions, including for rectangular and rank-deficient matrices.
        This native extension preserves the built-in matrix class.
        """
        from .normalforms import hermite_normal_decomposition
        return hermite_normal_decomposition(self)

    @property
    def is_positive_definite(self):
        from ._definiteness import classify
        return classify(self)[0]

    @property
    def is_positive_semidefinite(self):
        from ._definiteness import classify
        return classify(self)[1]

    @property
    def is_negative_definite(self):
        from ._definiteness import classify
        return classify(self)[2]

    @property
    def is_negative_semidefinite(self):
        from ._definiteness import classify
        return classify(self)[3]

    @property
    def is_indefinite(self):
        from ._definiteness import classify
        return classify(self)[4]


def _surface_entry(elem):
    if isinstance(elem, Basic):
        return elem
    if isinstance(elem, _native.Expr):
        return _wrap(elem)
    from ..core import sympify
    return sympify(elem)


def _cells_have_decimal(cells):
    """Inspect original cell owners, including children of held expressions."""
    from ..core._decimal_arithmetic import contains_decimal

    return any(contains_decimal((cell,)) for cell in cells)


class Matrix(MatrixBase):
    """Shell-owned matrix with a native snapshot when every cell can lower."""

    __slots__ = ("_native_storage", "_matrix_shape", "_surface", "_mutation_generation")

    def __init__(self, *args):
        self._mutation_generation = 0
        self._surface = None
        if len(args) == 1:
            arg = args[0]
            if isinstance(arg, _NativeMatrix):
                self._native = arg
                return
            if isinstance(arg, Matrix):
                self._native_storage = arg._native_storage
                self._matrix_shape = arg._matrix_shape
                self._surface = arg._surface
                return
            if hasattr(arg, "to_dense") and not isinstance(arg, type):
                dense = arg.to_dense()
                self._native_storage = dense._native_storage
                self._matrix_shape = dense._matrix_shape
                self._surface = dense._surface
                return
            if isinstance(arg, (list, tuple)):
                if len(arg) == 0:
                    self._install_surface(0, 0, ())
                    return
                if isinstance(arg[0], (list, tuple)):
                    rows, cols = _matrix_dimensions(len(arg), len(arg[0]))
                    surface = []
                    for row in arg:
                        if len(row) != cols:
                            raise ValueError("Row length mismatch in matrix constructor")
                        for elem in row:
                            surface.append(_surface_entry(elem))
                    self._install_surface(rows, cols, surface)
                    return
                else:
                    # 1D sequence -> column vector
                    rows, cols = _matrix_dimensions(len(arg), 1)
                    surface = [_surface_entry(elem) for elem in arg]
                    self._install_surface(rows, cols, surface)
                    return
            raise TypeError(f"Cannot construct Matrix from {type(arg)}")
        elif len(args) == 2:
            rows, cols = _matrix_dimensions(*args)
            self._native = _NativeMatrix.zeros(rows, cols)
            return
        elif len(args) == 3:
            rows, cols, entries = args
            rows, cols = _matrix_dimensions(rows, cols)
            if callable(entries):
                surface = []
                for r in range(rows):
                    for c in range(cols):
                        surface.append(_surface_entry(entries(r, c)))
                self._install_surface(rows, cols, surface)
                return
            elif isinstance(entries, (list, tuple)):
                if len(entries) != rows * cols:
                    raise ValueError(
                        f"Matrix shape {rows}x{cols} requires {rows * cols} entries, "
                        f"but storage contains {len(entries)}"
                    )
                surface = [_surface_entry(elem) for elem in entries]
                self._install_surface(rows, cols, surface)
                return
            else:
                raise TypeError("Third argument to Matrix must be a sequence or callable")
        else:
            raise TypeError(f"Matrix constructor takes 1, 2, or 3 arguments, got {len(args)}")

    @property
    def _native(self):
        """Admit closed cells to legacy native algorithms, never a lossy mirror."""
        native = self._native_storage
        if native is None:
            raise NotImplementedError(
                "matrix contains opaque Python expressions; this operation requires closed native cells"
            )
        return native

    @_native.setter
    def _native(self, value):
        if type(value) is not _NativeMatrix:
            raise TypeError("matrix native storage must be an exact native Matrix")
        self._native_storage = value
        self._matrix_shape = value.shape
        self._surface = None

    def _install_surface(self, rows, cols, entries, *, mutate=False, expected_generation=None):
        """Prepare a complete immutable cell snapshot before publishing state."""
        from ..core._opaque_arithmetic import contains_opaque

        rows, cols = _matrix_dimensions(rows, cols)
        if len(entries) != rows * cols:
            raise ValueError(
                f"Matrix shape {rows}x{cols} requires {rows * cols} entries, "
                f"but storage contains {len(entries)}"
            )
        surface = tuple(entries)
        native = None
        opaque = False
        for entry in surface:
            opaque = contains_opaque(entry) or opaque
        if not opaque:
            native = _NativeMatrix(rows, cols, [_native_expr(entry) for entry in surface])
        if expected_generation is not None and self._mutation_generation != expected_generation:
            raise RuntimeError("Matrix mutated during callback traversal")
        # Neither failed lowering nor failed construction may partially mutate
        # the original matrix or invalidate an already captured immutable copy.
        self._native_storage = native
        self._matrix_shape = (rows, cols)
        self._surface = surface
        if mutate:
            self._mutation_generation += 1

    @property
    def mutation_generation(self) -> int:
        return self._mutation_generation

    def _new(self, *args, **kwargs):
        """Construct a new matrix of the same class (preserving mutability/immutability)."""
        return self.__class__(*args, **kwargs)

    def _finish_traversal(self, rows, cols, entries, generation):
        result = self._new(rows, cols, entries)
        # Result coercion can itself invoke a caller's _sympy_ converter.  Its
        # effects must not escape the same source-generation check as f(entry).
        if self._mutation_generation != generation:
            raise RuntimeError("Matrix mutated during callback traversal")
        return result

    def __reduce__(self) -> tuple:
        # Oracle-pinned: upstream Matrices pickle structurally. The native
        # handle is not serializable - reduce to (shape, nested entry lists)
        # and reconstruct through the list-of-lists constructor path.
        rows, cols = self.shape
        entries = [self[r, c] for r in range(rows) for c in range(cols)]
        return (self.__class__, (rows, cols, entries))

    @property
    def shape(self):
        return self._matrix_shape

    @property
    def rows(self):
        return self._matrix_shape[0]

    @property
    def cols(self):
        return self._matrix_shape[1]

    @property
    def is_square(self):
        return self.rows == self.cols

    @property
    def is_zero_matrix(self):
        return _CallableBool(all(self[r, c] == 0 for r in range(self.rows) for c in range(self.cols)))

    @property
    def is_identity(self):
        if not self.is_square:
            return _CallableBool(False)
        for r in range(self.rows):
            for c in range(self.cols):
                expected = 1 if r == c else 0
                if self[r, c] != expected:
                    return _CallableBool(False)
        return _CallableBool(True)

    def is_nilpotent(self):
        if not self.is_square:
            return False
        if self.rows == 0:
            return True
        curr = self
        for _ in range(self.rows):
            if curr.is_zero_matrix:
                return True
            curr = curr @ self
        return bool(curr.is_zero_matrix)

    @property
    def is_symmetric(self):
        if self._native_storage is None:
            return _CallableBool(self.is_square and all(
                self[r, c] == self[c, r] for r in range(self.rows) for c in range(r)
            ))
        return _CallableBool(self._native.is_symmetric)

    @property
    def is_anti_symmetric(self):
        if self._native_storage is None:
            return _CallableBool(self.is_square and all(
                self[r, c] == -self[c, r] for r in range(self.rows) for c in range(r + 1)
            ))
        return _CallableBool(self._native.is_skew_symmetric)

    @property
    def is_skew_symmetric(self):
        return self.is_anti_symmetric

    @property
    def is_diagonal(self):
        if self._native_storage is None:
            return _CallableBool(all(
                self[r, c] == 0 for r in range(self.rows) for c in range(self.cols) if r != c
            ))
        return _CallableBool(self._native.is_diagonal)

    @property
    def is_upper(self):
        return bool(self.is_upper_triangular)

    @property
    def is_lower(self):
        return bool(self.is_lower_triangular)

    @property
    def is_upper_triangular(self):
        if self._native_storage is None:
            return _CallableBool(all(
                self[r, c] == 0 for r in range(self.rows) for c in range(min(r, self.cols))
            ))
        return _CallableBool(self._native.is_upper_triangular)

    @property
    def is_lower_triangular(self):
        if self._native_storage is None:
            return _CallableBool(all(
                self[r, c] == 0 for r in range(self.rows) for c in range(r + 1, self.cols)
            ))
        return _CallableBool(self._native.is_lower_triangular)

    @property
    def T(self):
        return self.transpose()

    def transpose(self):
        if self._surface is not None:
            rows, cols = self.rows, self.cols
            return self._new(cols, rows, [self[r, c] for c in range(cols) for r in range(rows)])
        return self._new(self._native.transpose())

    @property
    def H(self):
        """Return the Hermitian transpose (conjugate transpose)."""
        return self.T.conjugate()

    def adjoint(self):
        """Return the Hermitian adjoint (conjugate transpose)."""
        return self.H

    @property
    def C(self):
        """Return the element-wise complex conjugate (SymPy property alias)."""
        return self.conjugate()

    def conjugate(self):
        """Return the element-wise complex conjugate of this matrix."""
        flat = []
        for r in range(self.rows):
            for c in range(self.cols):
                val = self[r, c]
                flat.append(val.conjugate() if hasattr(val, "conjugate") else val)
        return self._new(self.rows, self.cols, flat)

    def is_hermitian(self):
        """Return True if matrix is Hermitian (equal to its conjugate transpose)."""
        if not self.is_square:
            return False
        return self == self.H

    def is_anti_hermitian(self):
        """Return True if matrix is anti-Hermitian (equal to negative conjugate transpose)."""
        if not self.is_square:
            return False
        return self == -self.H

    def trace(self):
        if self._native_storage is None:
            if not self.is_square:
                raise ValueError(f"Matrix must be square: shape is {self.rows}x{self.cols}")
            from ..core import Add
            return Add(*(self[i, i] for i in range(self.rows)))
        return _wrap(self._native.trace())

    def det(self, method=None):
        from ._determinant import determinant_if_needed

        exact = determinant_if_needed(self)
        if exact is not None:
            return exact
        return _wrap(self._native.det())

    def inv(self, method=None, **kwargs):
        from ._pseudoinverse import inverse_if_exact

        exact = inverse_if_exact(self)
        if exact is not None:
            return exact
        try:
            return self._new(self._native.inv())
        except ValueError as exc:
            if "symbolic" not in str(exc):
                raise
        # Symbolic entries: adjugate / det, refusing only a provably
        # singular matrix (upstream raises for det == 0 the same way).
        from ..simplify import simplify as _simplify

        if not self.is_square:
            raise ValueError("Matrix must be square to invert") from None
        d = self.det()
        if d == 0 or _simplify(d) == 0:
            raise ValueError("Matrix det == 0; not invertible.") from None
        adj = self.adjugate()
        return self._new(self.rows, self.cols, lambda i, j: adj[i, j] / d)

    def inverse(self, method=None, **kwargs):
        return self.inv(method=method, **kwargs)

    def adjugate(self):
        return self._new(self._native.adjugate())

    def cofactor(self, r, c):
        return _wrap(self._native.cofactor(int(r), int(c)))

    def cofactor_matrix(self):
        """Return the matrix of cofactors."""
        return self._new(self.rows, self.cols, lambda i, j: self.cofactor(i, j))

    def minor_submatrix(self, i, j):
        """Return the submatrix obtained by deleting row `i` and column `j`."""
        if self._surface is not None:
            i, j = int(i), int(j)
            if not (0 <= i < self.rows and 0 <= j < self.cols):
                raise IndexError("Matrix index out of bounds")
            return self._new(
                self.rows - 1, self.cols - 1,
                [self[r, c] for r in range(self.rows) if r != i
                 for c in range(self.cols) if c != j],
            )
        return self._new(self._native.minor_submatrix(int(i), int(j)))

    def minorMatrix(self, i, j):
        """Alias for minor_submatrix."""
        return self.minor_submatrix(i, j)

    def minor(self, i, j, **kwargs):
        """Return the minor (determinant of the minor submatrix)."""
        return self.minor_submatrix(i, j).det()

    def frobenius_norm_squared(self):
        return _wrap(self._native.frobenius_norm_squared())

    def rank(self, iszerofunc=None):
        from ._row_reduction import reduction_if_needed

        checked = reduction_if_needed(self, "rank", iszerofunc=iszerofunc)
        if checked is not None:
            return checked
        return self._native.rank()

    def rref(self, iszerofunc=None, simplify=False, pivots=True, normalize_last=True):
        from ._row_reduction import reduction_if_needed

        checked = reduction_if_needed(
            self, "rref", iszerofunc=iszerofunc, simplify=simplify)
        if checked is not None:
            if type(pivots) is not bool or type(normalize_last) is not bool:
                raise TypeError("pivots and normalize_last must be bool values")
            return checked if pivots else checked[0]
        m, pivs = self._native.rref()
        res_m = self._new(m)
        if pivots:
            return res_m, tuple(pivs)
        return res_m

    def nullspace(self):
        from ._row_reduction import reduction_if_needed

        checked = reduction_if_needed(self, "nullspace")
        if checked is not None:
            return checked
        bases = self._native.nullspace()
        return [self._new(b) for b in bases]

    def columnspace(self):
        """Return a list of column vectors spanning the column space of this matrix."""
        _, pivots = self.rref()
        return [self.col(p) for p in pivots]

    colspace = columnspace

    def rowspace(self):
        """Return a list of row vectors spanning the row space of this matrix."""
        reduced, pivots = self.rref()
        return [reduced.row(i) for i in range(len(pivots))]

    def col(self, j):
        cols = self.cols
        rows = self.rows
        j = int(j)
        if j < 0:
            j += cols
        if j < 0 or j >= cols:
            raise IndexError(f"Column index {j} out of range (cols={cols})")
        return self._new([[self[r, j]] for r in range(rows)])

    def row(self, i):
        rows = self.rows
        cols = self.cols
        i = int(i)
        if i < 0:
            i += rows
        if i < 0 or i >= rows:
            raise IndexError(f"Row index {i} out of range (rows={rows})")
        return self._new([[self[i, c] for c in range(cols)]])

    def col_join(self, other):
        if not isinstance(other, MatrixBase):
            raise TypeError(f"Cannot col_join Matrix with {type(other)}")
        if self.cols != other.cols:
            raise ValueError(f"Shape mismatch for col_join: {self.cols} vs {other.cols} columns")
        r1, c = self.rows, self.cols
        r2 = other.rows
        data = []
        for r in range(r1):
            for col in range(c):
                data.append(self[r, col])
        for r in range(r2):
            for col in range(c):
                data.append(other[r, col])
        return self._new(r1 + r2, c, data)

    def row_join(self, other):
        if not isinstance(other, MatrixBase):
            raise TypeError(f"Cannot row_join Matrix with {type(other)}")
        if self.rows != other.rows:
            raise ValueError(f"Shape mismatch for row_join: {self.rows} vs {other.rows} rows")
        r = self.rows
        c1 = self.cols
        c2 = other.cols
        data = []
        for row in range(r):
            for col in range(c1):
                data.append(self[row, col])
            for col in range(c2):
                data.append(other[row, col])
        return self._new(r, c1 + c2, data)

    def extract(self, rowsList, colsList):
        """Return a submatrix formed by the given rows and cols indices."""
        r_list = [r if r >= 0 else r + self.rows for r in rowsList]
        c_list = [c if c >= 0 else c + self.cols for c in colsList]
        for r in r_list:
            if not (0 <= r < self.rows):
                raise IndexError(f"Row index {r} out of bounds")
        for c in c_list:
            if not (0 <= c < self.cols):
                raise IndexError(f"Column index {c} out of bounds")
        flat = [self[r, c] for r in r_list for c in c_list]
        return self._new(len(r_list), len(c_list), flat)

    def col_insert(self, pos, other):
        """Insert a matrix at column pos."""
        if not isinstance(other, Matrix):
            other = Matrix(other)
        if other.rows != self.rows:
            raise ValueError(
                f"Cannot insert column of length {other.rows} into matrix of {self.rows} rows"
            )
        cols = self.cols
        if pos < 0:
            pos += cols
        pos = max(0, min(pos, cols))
        flat = []
        for r in range(self.rows):
            for c in range(pos):
                flat.append(self[r, c])
            for c in range(other.cols):
                flat.append(other[r, c])
            for c in range(pos, cols):
                flat.append(self[r, c])
        return self._new(self.rows, cols + other.cols, flat)

    def row_insert(self, pos, other):
        """Insert a matrix at row pos."""
        if not isinstance(other, Matrix):
            other = Matrix(other)
        if other.cols != self.cols:
            raise ValueError(
                f"Cannot insert row of width {other.cols} into matrix of {self.cols} columns"
            )
        rows = self.rows
        if pos < 0:
            pos += rows
        pos = max(0, min(pos, rows))
        flat = []
        for r in range(pos):
            for c in range(self.cols):
                flat.append(self[r, c])
        for r in range(other.rows):
            for c in range(self.cols):
                flat.append(other[r, c])
        for r in range(pos, rows):
            for c in range(self.cols):
                flat.append(self[r, c])
        return self._new(rows + other.rows, self.cols, flat)

    def col_del(self, j):
        """Delete column j in-place."""
        start_gen = self._mutation_generation
        cols = self.cols
        if j < 0:
            j += cols
        if not (0 <= j < cols):
            raise IndexError("Column index out of range")
        rows = self.rows
        surface = []
        for r in range(rows):
            for c in range(cols):
                if c != j:
                    s_elem = _surface_entry(self[r, c])
                    surface.append(s_elem)
        self._install_surface(rows, cols - 1, surface, mutate=True, expected_generation=start_gen)

    def row_del(self, i):
        """Delete row i in-place."""
        start_gen = self._mutation_generation
        rows = self.rows
        if i < 0:
            i += rows
        if not (0 <= i < rows):
            raise IndexError("Row index out of range")
        cols = self.cols
        surface = []
        for r in range(rows):
            if r != i:
                for c in range(cols):
                    s_elem = _surface_entry(self[r, c])
                    surface.append(s_elem)
        self._install_surface(rows - 1, cols, surface, mutate=True, expected_generation=start_gen)

    def row_swap(self, i, j):
        """Swap row i and row j in-place."""
        start_gen = self._mutation_generation
        rows = self.rows
        cols = self.cols
        i = int(i) if int(i) >= 0 else int(i) + rows
        j = int(j) if int(j) >= 0 else int(j) + rows
        if not (0 <= i < rows and 0 <= j < rows):
            raise IndexError(f"Row indices ({i}, {j}) out of range (rows={rows})")
        if i == j:
            return
        flat = [_surface_entry(self[r, c]) for r in range(rows) for c in range(cols)]
        for c in range(cols):
            flat[i * cols + c], flat[j * cols + c] = flat[j * cols + c], flat[i * cols + c]
        self._install_surface(rows, cols, flat, mutate=True, expected_generation=start_gen)

    def col_swap(self, i, j):
        """Swap column i and column j in-place."""
        start_gen = self._mutation_generation
        rows = self.rows
        cols = self.cols
        i = int(i) if int(i) >= 0 else int(i) + cols
        j = int(j) if int(j) >= 0 else int(j) + cols
        if not (0 <= i < cols and 0 <= j < cols):
            raise IndexError(f"Column indices ({i}, {j}) out of range (cols={cols})")
        if i == j:
            return
        flat = [_surface_entry(self[r, c]) for r in range(rows) for c in range(cols)]
        for r in range(rows):
            flat[r * cols + i], flat[r * cols + j] = flat[r * cols + j], flat[r * cols + i]
        self._install_surface(rows, cols, flat, mutate=True, expected_generation=start_gen)

    def row_op(self, i, f):
        """In-place apply function f(val, col_index) to each element of row i."""
        rows = self.rows
        cols = self.cols
        i = int(i) if int(i) >= 0 else int(i) + rows
        if not (0 <= i < rows):
            raise IndexError(f"Row index {i} out of range (rows={rows})")
        start_gen = self._mutation_generation
        flat = [_surface_entry(self[r, c]) for r in range(rows) for c in range(cols)]
        for c in range(cols):
            res = f(flat[i * cols + c], c)
            if self._mutation_generation != start_gen:
                raise RuntimeError("Matrix mutated during callback traversal")
            flat[i * cols + c] = _surface_entry(res)
        self._install_surface(rows, cols, flat, mutate=True, expected_generation=start_gen)

    def col_op(self, j, f):
        """In-place apply function f(val, row_index) to each element of col j."""
        rows = self.rows
        cols = self.cols
        j = int(j) if int(j) >= 0 else int(j) + cols
        if not (0 <= j < cols):
            raise IndexError(f"Column index {j} out of range (cols={cols})")
        start_gen = self._mutation_generation
        flat = [_surface_entry(self[r, c]) for r in range(rows) for c in range(cols)]
        for r in range(rows):
            res = f(flat[r * cols + j], r)
            if self._mutation_generation != start_gen:
                raise RuntimeError("Matrix mutated during callback traversal")
            flat[r * cols + j] = _surface_entry(res)
        self._install_surface(rows, cols, flat, mutate=True, expected_generation=start_gen)

    def norm(self, ord=None):
        """Return a Frobenius norm, or a vector Euclidean/matrix spectral 2-norm.

        Matrix order 2 is the largest singular value. Unsupported exact
        spectra retain the singular-value lane's explicit refusal; a
        Frobenius norm is never substituted for a spectral norm.
        """
        from ..core import sqrt
        if ord in ("fro", None) or (ord == 2 and (self.rows == 1 or self.cols == 1)):
            return sqrt(self.frobenius_norm_squared())
        if ord == 2:
            from ..core import Integer, oo
            from ..functions.elementary.miscellaneous import Max

            if self.rows == 0 or self.cols == 0:
                # The pinned public matrix contract takes Max over one
                # singular value per column, including zero-area shapes.
                return Integer(0) if self.cols else -oo
            # Spectral algorithms currently require closed native cells.
            # Reject opaque Python entries before constructing a Gram matrix,
            # rather than losing custom class identities through conjugation.
            _ = self._native
            # singular_values() may order numerical approximations for
            # display. Max retains an unevaluated maximum for an undecided
            # scalar comparison; list order alone is not sufficient.
            return Max(*self.singular_values())
        raise NotImplementedError(f"Matrix norm with ord={ord} is not implemented")

    @classmethod
    def hstack(cls, *args):
        """Join blocks horizontally, preserving the first matrix's class."""
        from sympy.matrices.sparse import _stack_structure

        return _stack_structure(cls, args, horizontal=True)

    @classmethod
    def vstack(cls, *args):
        """Join blocks vertically, preserving the first matrix's class."""
        from sympy.matrices.sparse import _stack_structure

        return _stack_structure(cls, args, horizontal=False)

    def eigenvalues(self):
        """Return a complete exact spectrum, retaining algebraic multiplicities.

        The native radical lane keeps its established forms. An unsupported
        root degree uses factor-local algebraic indices after independent
        checks of the characteristic polynomial and its factor multiplicities.
        """
        if self.rows > 32 and (type(self) is Matrix or type(self) is ImmutableMatrix):
            from ._charpoly import eigenvalue_multiplicities
            multiplicities = eigenvalue_multiplicities(self, dense=True)
            return [root for root, count in multiplicities.items() for _ in range(count)]
        native = self._native
        try:
            return [_lift_native_result(e) for e in native.eigenvalues()]
        except ValueError as error:
            # Resource, domain and verification failures are terminal. In
            # particular, this is not a retry after an exhausted work budget.
            if not str(error).startswith(
                "Exact eigenvalues unsupported for characteristic polynomial degree "
            ):
                raise
            algebraic = self._complete_algebraic_spectrum(native)
            if algebraic is None:
                raise
            return algebraic

    def _complete_algebraic_spectrum(self, native):
        """Compose checked rational characteristic coefficients and exact root indices."""
        from ..core import Dummy, Half, Integer, NegativeOne, One, Zero
        from ..polys.polytools import Poly
        from ._charpoly import _indexed_spectrum

        if type(self) not in (Matrix, ImmutableMatrix) or not native.is_exact_rational:
            return None
        # A surface expression may conceal a pole, Float or user hook even if
        # simplification would erase it. Admit literal rational entries only.
        atoms = (Integer, Rational, Zero, One, NegativeOne, Half)
        if self._surface is not None and any(type(entry) not in atoms for entry in self._surface):
            return None

        dimension = native.rows
        coefficients = [_wrap(c) for c in native.checked_char_poly()]
        if len(coefficients) != dimension + 1 or coefficients[0] != Integer(1):
            raise ValueError("checked characteristic polynomial has the wrong degree or leading coefficient")
        parameter = Dummy("_fsym_eigenvalue")
        polynomial = Integer(0)
        for coefficient in coefficients:
            polynomial = polynomial * parameter + coefficient

        return _indexed_spectrum(Poly(polynomial, parameter), dimension)

    def eigenvals(self):
        """Return a dict mapping eigenvalue -> multiplicity.

        Roots of the characteristic polynomial from the exact radical
        roots() engine (canonical forms, upstream order); falls back to the
        native eigenvalue lane when some roots are not expressible."""
        if self.rows > 32:
            from ._charpoly import eigenvalue_multiplicities
            return eigenvalue_multiplicities(self, dense=True)
        try:
            from ..core import Dummy
            from ..polys.polytools import Poly, roots

            polynomial = self.charpoly(Dummy("_fsym_lambda"))
            # charpoly chooses a collision-free public generator. Its name
            # can differ from the requested scratch variable, so the returned
            # generator must govern coefficient extraction and root solving.
            rts = roots(Poly(polynomial.as_expr(), polynomial.gen))
            if sum(rts.values()) == self.rows:
                return dict(rts)
        except Exception:
            pass
        symbolic = self._symbolic_eigenvals()
        if symbolic is not None:
            return symbolic
        evals = self.eigenvalues()
        res = {}
        for ev in evals:
            res[ev] = res.get(ev, 0) + 1
        return res

    def _symbolic_eigenvals(self):
        """Eigenvalues of a matrix with symbolic entries: exact roots of the
        characteristic polynomial in a fresh variable, with multiplicities
        from vanishing derivatives. None when the roots are incomplete."""
        from ..core import Dummy, diff, expand
        from ..simplify import simplify as _simplify
        from .. import solve as _solve

        if not self.free_symbols:
            return None
        polynomial = self.charpoly(Dummy("lambda"))
        lam = polynomial.gen
        cp = expand(polynomial.as_expr())
        try:
            rts = _solve(cp, lam)
        except Exception:
            return None
        out = {}
        for r in rts:
            r = _simplify(r)
            mult = 1
            while mult < self.rows and _simplify(diff(cp, lam, mult).subs(lam, r)) == 0:
                mult += 1
            out[r] = mult
        if sum(out.values()) != self.rows:
            return None
        return out

    def eigenvects(self):
        """Return eigenvalues, multiplicities, and eigenvectors: [(eval, mult, [evec, ...]), ...]."""
        eval_dict = self.eigenvals()
        from ..polys.rootoftools import CRootOf

        if any(type(value) is CRootOf for value in eval_dict):
            # Generic structural simplification cannot decide a defining
            # polynomial identity at CRootOf. It must not publish empty or
            # incorrect eigenspaces by treating such a pivot as nonzero.
            raise _AlgebraicEigenspaceUnsupported(eval_dict)
        n = self.rows
        I = eye(n)
        res = []
        for ev, mult in eval_dict.items():
            M = self - ev * I
            try:
                basis = M.nullspace()
            except Exception:
                basis = M._nullspace_exact()
            res.append((ev, mult, basis))
        return res

    def _nullspace_exact(self):
        """Nullspace by fraction-free-free RREF with exact zero tests
        (expand + simplify), for entries the native lane refuses (radicals).
        Free variables are set to 1 as upstream does."""
        from ..core import expand
        from ..simplify import simplify

        rows, cols = self.shape
        a = [[self[i, j] for j in range(cols)] for i in range(rows)]

        def is_zero(e):
            e = expand(e)
            if e == 0:
                return True
            if not e.free_symbols:
                # Constant algebraic entries: rationalize denominators
                # first (radicals like 6/(sqrt(33)/2 - 3/2) hide zeros).
                from ..simplify import radsimp

                r = expand(radsimp(e))
                if r == 0:
                    return True
                return simplify(r) == 0
            return simplify(e) == 0

        pivots = []
        r = 0
        for c in range(cols):
            pivot = None
            for i in range(r, rows):
                if not is_zero(a[i][c]):
                    pivot = i
                    break
            if pivot is None:
                continue
            a[r], a[pivot] = a[pivot], a[r]
            pv = a[r][c]
            a[r] = [simplify(expand(v / pv)) for v in a[r]]
            for i in range(rows):
                if i != r and not is_zero(a[i][c]):
                    factor = a[i][c]
                    a[i] = [simplify(expand(a[i][j] - factor * a[r][j])) for j in range(cols)]
            pivots.append(c)
            r += 1
            if r == rows:
                break
        free = [c for c in range(cols) if c not in pivots]
        basis = []
        for fv in free:
            vec = [0] * cols
            vec[fv] = 1
            for i, pc in enumerate(pivots):
                from ..simplify import radsimp

                vec[pc] = expand(radsimp(simplify(expand(-a[i][fv]))))
            basis.append(self._new([[v] for v in vec]))
        return basis

    def diagonalize(self):
        """Diagonalize matrix M = P * D * P^-1 returning (P, D)."""
        if not self.is_square:
            raise ValueError("Only square matrices can be diagonalized")
        vects = self.eigenvects()
        all_evecs = []
        eval_list = []
        for ev, mult, basis in vects:
            for v in basis:
                all_evecs.append(v)
                eval_list.append(ev)
        if len(all_evecs) < self.rows:
            raise ValueError("Matrix is not diagonalizable (insufficient eigenvectors)")
        # Upstream clears rational denominators of each eigenvector column.
        from math import lcm as _lcm

        cleared = []
        for v in all_evecs:
            entries = [v[i, 0] for i in range(v.rows)]
            if all(isinstance(e, Rational) for e in entries):
                den = 1
                for e in entries:
                    den = _lcm(den, int(e.q))
                if den != 1:
                    v = v * den
            cleared.append(v)
        all_evecs = cleared
        P = Matrix.hstack(*all_evecs)
        D = diag(*eval_list)
        return P, D

    def _kernel(self):
        try:
            return self.nullspace()
        except Exception:
            return self._nullspace_exact()

    def jordan_form(self, calc_transform=True):
        """Jordan normal form: ``(P, J)`` with ``self == P*J*P**-1`` (or
        ``J`` alone when ``calc_transform=False``). Block sizes come from
        the kernel dimensions of ``(A - l*I)**k``; each block's chain is
        ``N**(s-1)*v, ..., N*v, v`` for a top vector ``v`` outside the
        smaller kernels and the chains already taken."""
        from ..core import expand
        from ._jordan import RationalJordanSource

        source = RationalJordanSource.select(self)

        if not self.is_square:
            raise ValueError("Only square matrices have a Jordan form")
        n = self.rows
        I_n = eye(n)

        def clean(M):
            return M.applyfunc(lambda e: expand(e))

        def extends_span(vectors, vector):
            if not vectors:
                return True
            # The smaller kernel and previously selected chains overlap.
            # Requiring all these columns to be independent rejects valid
            # repeated blocks. One new column raises rank precisely when
            # it leaves the nullity unchanged.
            before = len(Matrix.hstack(*vectors)._kernel())
            after = len(Matrix.hstack(*vectors, vector)._kernel())
            return after == before

        from ..polys.rootoftools import CRootOf

        spectrum = self.eigenvals()
        if source is not None:
            checked = source.decompose(spectrum, calc_transform)
            if checked is not None:
                return checked
        if any(type(value) is CRootOf for value in spectrum):
            raise _AlgebraicEigenspaceUnsupported(spectrum)
        blocks = []
        chains = []
        for ev, mult in spectrum.items():
            N = clean(self - ev * I_n)
            powers = [I_n]
            kernels = [[]]
            while len(kernels[-1]) < mult:
                powers.append(clean(powers[-1] * N))
                kernels.append(powers[-1]._kernel())
                if len(kernels) > n + 1:
                    raise NotImplementedError("Jordan chain computation did not stabilize")
            dims = [len(k) for k in kernels]
            top = len(dims) - 1
            # Blocks of size >= k: dims[k] - dims[k-1].
            at_least = [0] + [dims[k] - dims[k - 1] for k in range(1, top + 1)]
            taken = []
            for size in range(top, 0, -1):
                count = at_least[size] - (at_least[size + 1] if size + 1 <= top else 0)
                for _ in range(count):
                    for v in kernels[size]:
                        base = list(kernels[size - 1]) + taken
                        if extends_span(base, v):
                            chain = [v]
                            for _k in range(size - 1):
                                chain.insert(0, clean(N * chain[0]))
                            chains.extend(chain)
                            # Every vector of the chain spans the levels below.
                            for level, w in enumerate(chain):
                                taken.append(w)
                            blocks.append((ev, size))
                            break
                    else:
                        raise NotImplementedError("Jordan chain vector not found")
        J = zeros(n, n)
        pos = 0
        for ev, size in blocks:
            for i in range(size):
                J[pos + i, pos + i] = ev
                if i + 1 < size:
                    J[pos + i, pos + i + 1] = 1
            pos += size
        if pos != n or len(chains) != n:
            raise NotImplementedError("Jordan chains do not form a complete basis")
        if not calc_transform:
            return J
        return Matrix.hstack(*chains), J

    def is_diagonalizable(self, reals_only=False):
        """Return True if matrix is diagonalizable (and has real eigenvalues if reals_only=True)."""
        if not self.is_square:
            return False
        if self.rows <= 1:
            if self.rows == 1 and reals_only:
                from ..core import I
                val = self[0, 0]
                if (hasattr(val, "has") and val.has(I)) or getattr(val, "is_real", None) is False:
                    return False
            return True
        from ..core import I
        # Diagonal check
        is_diag = True
        for r in range(self.rows):
            for c in range(self.cols):
                if r != c and self[r, c] != 0:
                    is_diag = False
                    break
            if not is_diag:
                break
        if is_diag:
            if reals_only:
                for i in range(self.rows):
                    val = self[i, i]
                    if (hasattr(val, "has") and val.has(I)) or getattr(val, "is_real", None) is False:
                        return False
            return True

        # Spectral theorem: all Hermitian matrices are diagonalizable over C and have real eigenvalues
        if self.is_hermitian():
            return True

        try:
            vects = self.eigenvects()
            all_evecs = []
            for ev, mult, basis in vects:
                if reals_only:
                    if (hasattr(ev, "has") and ev.has(I)) or getattr(ev, "is_real", None) is False:
                        return False
                all_evecs.extend(basis)
            return len(all_evecs) == self.rows
        except _AlgebraicEigenspaceUnsupported as error:
            # A complete spectrum with n distinct eigenvalues establishes
            # diagonalizability without constructing an eigenvector. Repeated
            # algebraic roots still require a checked eigenspace computation.
            if (len(error.spectrum) == self.rows
                    and all(multiplicity == 1 for _, multiplicity in error.spectrum)):
                if reals_only and any(
                    getattr(value, "is_real", None) is not True
                    for value, _ in error.spectrum
                ):
                    raise
                return True
            raise
        except Exception:
            return False

    def exp(self):
        """Return the matrix exponential exp(M).

        Exact Q(i) matrices use an independently checked fundamental matrix:
        real inputs through dimension eight, complex inputs through dimension
        four. The rational realification must have linear/quadratic spectral
        factors; unsupported spectra refuse explicitly. Other supported
        symbolic inputs retain the established Jordan and nilpotent routes.
        """
        from ._exponential import _checked_exponential

        checked = _checked_exponential(self, sparse=False)
        if checked is not None:
            return checked
        if not self.is_square:
            raise ValueError("Matrix exponential only defined for square matrices")
        n = self.rows
        if n == 0:
            return self
        if n == 1:
            from ..functions import exp as spexp
            return self._new(1, 1, [spexp(self[0, 0])])
        from ..functions import exp as spexp

        # Diagonal matrix fast path
        is_diag = True
        for r in range(n):
            for c in range(n):
                if r != c and self[r, c] != 0:
                    is_diag = False
                    break
            if not is_diag:
                break
        if is_diag:
            return diag(*[spexp(self[i, i]) for i in range(n)])

        # Upstream: exp(P*J*P**-1) = P*exp(J)*P**-1 with exp of a Jordan
        # block e**l * N**j/j!; a real matrix keeps the real part of each
        # entry (exp(I)/2 + exp(-I)/2 -> cos(1)).
        try:
            from math import factorial as _fact
            from ..core import expand as _expand
            from ..functions import re as _re

            P, J = self.jordan_form()
            eJ = zeros(n, n)
            i = 0
            while i < n:
                lam = J[i, i]
                size = 1
                while i + size < n and J[i + size - 1, i + size] == 1:
                    size += 1
                el = spexp(lam)
                for r in range(size):
                    for c in range(r, size):
                        eJ[i + r, i + c] = el * Rational(1, _fact(c - r))
                i += size
            ret = (P * eJ * P.inv()).applyfunc(_expand)
            if all(getattr(v, "is_real", None) is True for v in self):
                ret = ret.applyfunc(lambda e: _expand(_re(e)))
            return ret
        except Exception:
            pass

        # Nilpotent or shifted nilpotent expansion: (M - lambda*I)^k = 0
        I_n = eye(n)
        # Check if nilpotent directly
        power = self
        powers = [I_n]
        is_nilpotent = False
        from math import factorial
        for k in range(1, n + 1):
            if power == zeros(n, n):
                is_nilpotent = True
                break
            powers.append(power)
            power = power * self
        if is_nilpotent:
            res = zeros(n, n)
            for k, p_mat in enumerate(powers):
                res = res + p_mat * Rational(1, factorial(k))
            return res

        # Check shifted nilpotent: (M - lambda * I)^k = 0
        try:
            lam = self.trace() / n
            N = self - lam * I_n
            power = N
            powers = [I_n]
            is_shifted_nilpotent = False
            for k in range(1, n + 1):
                if power == zeros(n, n):
                    is_shifted_nilpotent = True
                    break
                powers.append(power)
                power = power * N
            if is_shifted_nilpotent:
                res = zeros(n, n)
                for k, p_mat in enumerate(powers):
                    res = res + p_mat * Rational(1, factorial(k))
                return spexp(lam) * res
        except Exception:
            pass

        raise NotImplementedError("Matrix exponential could not be computed in closed form")

    def singular_values(self):
        """Return the singular values in descending order, including column zeros."""
        if self.cols > _MAX_MATRIX_ENTRIES:
            raise ValueError(
                "singular-value count exceeds the supported matrix entry limit"
            )
        if self.rows == 0 or self.cols == 0:
            return [Rational(0)] * self.cols
        from fractions import Fraction
        from ..core import _exact_ratio
        from ..functions import sqrt

        # Use the smaller Gram matrix, then restore the column nullity.
        if self.rows >= self.cols:
            gram = self.H * self
        else:
            gram = self * self.H

        if gram.rows == 1:
            val = gram[0, 0]
            s = sqrt(val) if val >= 0 else sqrt(-val)
            return [s] + [Rational(0)] * (self.cols - 1)

        is_diag = True
        for r in range(gram.rows):
            for c in range(gram.cols):
                if r != c and gram[r, c] != 0:
                    is_diag = False
                    break
            if not is_diag:
                break
        if is_diag:
            evals = [gram[i, i] for i in range(gram.rows)]
        else:
            evals = gram.eigenvalues()
            from ..polys.rootoftools import CRootOf

            if any(type(value) is CRootOf for value in evals):
                # The complete algebraic fallback returns all real eigenvalues
                # in exact increasing order. Keep that checked order before
                # sqrt: sqrt(CRootOf) need not support numerical comparison.
                values = [sqrt(value) for value in reversed(evals)]
                return values + [Rational(0)] * (self.cols - len(values))

        ratios = [_exact_ratio(value) for value in evals]
        if all(ratio is not None for ratio in ratios):
            # Sort the exact squared values: distinct rationals may round to
            # the same float, and their square roots need not be rational.
            ordered = sorted(
                zip(evals, ratios),
                key=lambda item: Fraction(*item[1]),
                reverse=True,
            )
            values = [sqrt(value) for value, _ in ordered]
        else:
            values = [sqrt(value) for value in evals]
            try:
                values.sort(key=lambda value: float(value.evalf()), reverse=True)
            except Exception:
                pass
        return values + [Rational(0)] * (self.cols - len(values))

    def condition_number(self):
        """Return the condition number sigma_max / sigma_min."""
        if self.rows == 0 or self.cols == 0:
            return Rational(0)
        s = self.singular_values()
        if not s:
            return Rational(0)
        s_max = s[0]
        s_min = s[-1]
        if s_min == 0:
            from ..core import nan, zoo
            return nan if s_max == 0 else zoo
        return s_max / s_min

    def cholesky(self, hermitian=True):
        """Return the lower triangular Cholesky factor L such that L * L.H == self (if hermitian)
        or L * L.T == self (if not hermitian).

        Closed Q(i) inputs through dimension 32 use independently checked
        positive-root normalization and retain the complete original source.
        """
        from ._hermitian import decomposition_if_needed

        checked = decomposition_if_needed(self, cholesky=True, hermitian=hermitian)
        if checked is not None:
            return checked
        from ..functions import sqrt
        if not self.is_square:
            raise ValueError("Matrix must be square.")
        if hermitian and not self.is_hermitian():
            raise ValueError("Matrix must be Hermitian.")
        if not hermitian and not self.is_symmetric():
            raise ValueError("Matrix must be symmetric.")
        n = self.rows
        if n == 0:
            return self
        L = zeros(n, n)
        if hermitian:
            for i in range(n):
                for j in range(i):
                    s = sum(L[i, k] * (L[j, k].conjugate() if hasattr(L[j, k], "conjugate") else L[j, k]) for k in range(j))
                    L[i, j] = (self[i, j] - s) / L[j, j]
                s_diag = sum(L[i, k] * (L[i, k].conjugate() if hasattr(L[i, k], "conjugate") else L[i, k]) for k in range(i))
                rem = self[i, i] - s_diag
                if getattr(rem, "is_positive", None) is False:
                    raise ValueError("Matrix must be positive-definite.")
                try:
                    if rem <= 0:
                        raise ValueError("Matrix must be positive-definite.")
                except TypeError:
                    pass
                L[i, i] = sqrt(rem)
        else:
            for i in range(n):
                for j in range(i):
                    s = sum(L[i, k] * L[j, k] for k in range(j))
                    L[i, j] = (self[i, j] - s) / L[j, j]
                s_diag = sum(L[i, k]**2 for k in range(i))
                rem = self[i, i] - s_diag
                L[i, i] = sqrt(rem)
        return self._new(L)

    def charpoly(self, x=None):
        """Return ``det(x*I - self)`` with a coefficient-independent generator.

        The requested name is prefixed with underscores when it occurs in a
        source symbol. Consult the returned PurePoly.gen: the output variable
        may differ from the supplied Symbol or Dummy, as in SymPy 1.14.
        """
        from ..core import Symbol
        from ._charpoly import (
            characteristic_polynomial, generator_name, polynomial_characteristic_polynomial,
        )

        checked = polynomial_characteristic_polynomial(self, x)
        if checked is not None:
            return checked

        if self.rows > 32:
            return characteristic_polynomial(self, x, dense=True)
        name = generator_name(x)
        coeffs = self._native.char_poly()
        source_names = {symbol.name for symbol in self.free_symbols}
        while name in source_names:
            name = "_" + name
        x = Symbol(name)
        n = len(coeffs) - 1
        terms = []
        for i, c in enumerate(coeffs):
            power = n - i
            c_expr = _wrap(c)
            if power == 0:
                terms.append(c_expr)
            elif power == 1:
                terms.append(c_expr * x)
            else:
                terms.append(c_expr * (x ** power))
        from ..core import Add
        from ..polys.polytools import PurePoly

        return PurePoly(Add(*terms), x)

    def minimal_polynomial(self, x=None):
        """Return the complete monic minimal polynomial over QQ as a PurePoly.

        This FrankenSymPy extension supports built-in dense and immutable
        matrices with literal exact rational entries and dimension at most 16.
        The native checker verifies annihilation and independence of all lower
        matrix powers, retaining Jordan multiplicities without eigenvalue
        approximations. Empty matrices have minimal polynomial 1.

        ``x`` must be an exact Symbol or Dummy; the default is a fresh Dummy.
        Admission, resource and verification errors are terminal. The source
        matrix and output symbol must remain unchanged through publication.
        """
        from types import MemberDescriptorType
        from ..core import (
            Dummy, Half, Integer, NegativeOne, One, Symbol, Zero,
            _lift_native_result, _surface_binding_key,
        )
        from ..polys.polytools import GroebnerBasis, PurePoly, _IdealQuotientSnapshot

        if type(self) is not Matrix and type(self) is not ImmutableDenseMatrix:
            raise NotImplementedError("matrix minimal polynomial requires a built-in dense matrix")
        names = ("_native_storage", "_matrix_shape", "_surface", "_mutation_generation")
        namespace = type.__dict__["__dict__"].__get__(Matrix)
        slots = tuple(namespace.get(name) for name in names)
        if any(type(slot) is not MemberDescriptorType
               or slot.__objclass__ is not Matrix or slot.__name__ != name
               for name, slot in zip(names, slots)):
            raise NotImplementedError("matrix minimal polynomial requires original storage descriptors")
        original = tuple(slot.__get__(self, Matrix) for slot in slots)
        native, shape, surface, generation = original
        if (type(shape) is not tuple or len(shape) != 2
                or any(type(size) is not int or size < 0 for size in shape)
                or type(generation) is not int or generation < 0):
            raise ValueError("matrix minimal polynomial has an invalid source snapshot")
        rows, columns = shape
        if rows != columns:
            raise ValueError("matrix minimal polynomial requires a square matrix")
        if rows > 16:
            raise ValueError("matrix minimal polynomial supports dimension at most 16")
        if type(native) is not _NativeMatrix:
            raise NotImplementedError("matrix minimal polynomial requires exact rational native storage")
        if native.shape != shape:
            raise ValueError("matrix minimal polynomial native and retained shapes differ")

        absent = object()
        atom_names = ("_value", "_struct_args", "_surface_args")
        atom_namespace = type.__dict__["__dict__"].__get__(Basic)
        atom_slots = tuple(atom_namespace.get(name) for name in atom_names)
        if any(type(slot) is not MemberDescriptorType
               or slot.__objclass__ is not Basic or slot.__name__ != name
               for name, slot in zip(atom_names, atom_slots)):
            raise NotImplementedError("matrix minimal polynomial requires original scalar storage")

        def stored(entry):
            values = []
            for slot in atom_slots:
                try:
                    values.append(slot.__get__(entry, Basic))
                except AttributeError:
                    values.append(absent)
            return tuple(values)

        cells = []
        if surface is not None:
            if type(surface) is not tuple or len(surface) != rows * columns:
                raise ValueError("matrix minimal polynomial has an invalid retained-cell snapshot")
            atoms = (Integer, Rational, Zero, One, NegativeOne, Half)
            for entry in surface:
                if not any(type(entry) is atom for atom in atoms):
                    raise NotImplementedError("matrix minimal polynomial requires literal exact rational entries")
                values = stored(entry)
                raw = values[0]
                if type(raw) is not _native.Expr or not (raw.is_integer or raw.is_rational):
                    raise ValueError("matrix minimal polynomial has a nonrational retained atom")
                if any(value is not absent and value is not None
                       and (type(value) is not tuple or len(value) != 0)
                       for value in values[1:]):
                    raise ValueError("matrix minimal polynomial requires literal retained atoms")
                # Borrowed inspection bounds coefficients before any native
                # cell is exported or its arbitrary-precision value copied.
                _native.ideal_source_preflight_native(raw)
                cells.append((entry, values))

        if x is None:
            x = Dummy("x")
        if type(x) is not Symbol and type(x) is not Dummy:
            raise TypeError("matrix minimal polynomial generator must be an exact Symbol or Dummy")
        parameter = _IdealQuotientSnapshot(GroebnerBasis([], (x,), "QQ", "lex"))
        (parameter_data,) = parameter.inputs()
        raw_x = atom_slots[0].__get__(x, Basic)
        if type(raw_x) is not _native.Expr or not raw_x.is_symbol:
            raise ValueError("matrix minimal polynomial has an invalid output symbol")
        if (_surface_binding_key(raw_x.symbol_binding)
                != _surface_binding_key(parameter_data[3][0])):
            raise ValueError("matrix minimal polynomial output symbol has inconsistent typed assumptions")

        def unchanged():
            current_namespace = type.__dict__["__dict__"].__get__(Matrix)
            current_atoms = type.__dict__["__dict__"].__get__(Basic)
            if (any(current_namespace.get(name) is not slot for name, slot in zip(names, slots))
                    or any(current_atoms.get(name) is not slot
                           for name, slot in zip(atom_names, atom_slots))):
                raise RuntimeError("matrix minimal polynomial source storage changed during evaluation")
            current = tuple(slot.__get__(self, Matrix) for slot in slots)
            if any(value is not previous for value, previous in zip(current, original)):
                raise RuntimeError("Matrix mutated during minimal polynomial evaluation")
            for entry, previous in cells:
                if any(value is not old for value, old in zip(stored(entry), previous)):
                    raise RuntimeError("matrix minimal polynomial cell mutated during evaluation")
            parameter.unchanged()

        unchanged()
        coefficients = native.minimal_polynomial()
        unchanged()
        # Native admission has now bounded every immutable matrix entry.
        # Compare the retained values with that exact source before lifting;
        # neither stale cells nor a replaced native mirror may be published.
        for index, (_, values) in enumerate(cells):
            if native[index] != values[0]:
                raise ValueError("matrix minimal polynomial retained and native entries differ")
        if (type(coefficients) is not list or not 1 <= len(coefficients) <= rows + 1
                or any(type(value) is not _native.Expr
                       or not (value.is_integer or value.is_rational) for value in coefficients)
                or coefficients[-1] != _native.py_integer(1)):
            raise ValueError("matrix minimal polynomial has an invalid checked coefficient list")
        # Work only with admitted native scalars while constructing the
        # bounded polynomial; do not dispatch arithmetic to public cells.
        expression = _native.py_integer(0)
        for degree, coefficient in enumerate(coefficients):
            expression = expression + coefficient * (raw_x ** _native.py_integer(degree))
        lifted = _lift_native_result(expression, x)
        result = PurePoly(lifted, x, domain="QQ")
        unchanged()
        return result

    minpoly = minimal_polynomial

    def kron(self, other):
        if not isinstance(other, Matrix):
            raise TypeError(f"Cannot compute Kronecker product with {type(other)}")
        if self._native_storage is None or other._native_storage is None:
            rows, cols = _matrix_dimensions(self.rows * other.rows, self.cols * other.cols)
            return self._new(rows, cols, [
                self[r, c] * other[i, j]
                for r in range(self.rows) for i in range(other.rows)
                for c in range(self.cols) for j in range(other.cols)
            ])
        return Matrix(self._native.kron(other._native))

    def kronecker_product(self, other):
        return self.kron(other)

    def hadamard(self, other):
        if not isinstance(other, Matrix):
            raise TypeError(f"Cannot compute Hadamard product with {type(other)}")
        if self._native_storage is None or other._native_storage is None:
            self._require_same_shape(other)
            return self._new(self.rows, self.cols, [self[i] * other[i] for i in range(len(self))])
        return Matrix(self._native.hadamard(other._native))

    def LUdecomposition(self, iszerofunc=None, simpfunc=None, rankcheck=False):
        """Return ``(L, U, row_swaps)`` with exact ``P*A = L*U``.

        Rectangular and singular matrices over Q(i) use independently checked
        factors through 32 rows and columns. The returned list contains the
        row swaps, in application order. ``rankcheck=True`` requires full
        rank. Custom pivot callbacks need a supervised override lane.
        """
        from ._lu import lu_decomposition

        return lu_decomposition(self, iszerofunc=iszerofunc,
                                simpfunc=simpfunc, rankcheck=rankcheck)

    def lu(self):
        """Return checked ``(P, L, U)`` factors, including rectangular inputs."""
        from ._lu import lu_decomposition

        return lu_decomposition(self, permutation_matrix=True)

    def QRdecomposition(self):
        """Return an exact thin QR decomposition over rationals or Q(i).

        The columns of Q are Hermitian-orthonormal. Dependent columns are
        omitted from Q and retained through R, so rectangular and deficient
        inputs return shapes (rows, rank) and (rank, cols). Complex inputs and
        active requests share a checked, cumulative-budget lane bounded to
        32 axes and 4096-bit input components.
        """
        from ..core import Integer, _active_callback_session, _exact_ratio, sqrt
        from ._pseudoinverse import _needs_gaussian

        if _active_callback_session() is not None or _needs_gaussian(self):
            from ._qr import gaussian_qr
            return gaussian_qr(self)

        native = self._native
        rows, cols = native.shape
        entries = native.flat()
        if any(not (entry.is_integer or entry.is_rational) for entry in entries):
            raise ValueError("QRdecomposition requires exact rational entries only")
        if all(_wrap(entry) == 0 for entry in entries):
            return self._new(rows, 0, []), self._new(0, cols, [])

        reduced, pivots = native.rref()
        rank = len(pivots)
        columns = _NativeMatrix(
            rows, rank, [entries[row * cols + col] for row in range(rows) for col in pivots]
        )
        factor = _NativeMatrix(
            rank, cols, [reduced[row, col] for row in range(rank) for col in range(cols)]
        )
        if columns @ factor != native:
            raise ValueError("QR rank factorization failed to reconstruct the input")

        # Native QR deliberately keeps rational, unnormalized orthogonal
        # columns and a unit upper-triangular R. Preserve that native contract.
        orthogonal, upper = columns.qr()
        upper = upper @ factor
        q_entries = [_wrap(entry) for entry in orthogonal.flat()]
        r_entries = [_wrap(entry) for entry in upper.flat()]
        scales = []
        inverse_scales = []
        for col in range(rank):
            norm_squared = sum(q_entries[row * rank + col] ** 2 for row in range(rows))
            ratio = _exact_ratio(norm_squared)
            if ratio is None or ratio[0] <= 0 or ratio[1] <= 0:
                raise ValueError("QR column norm must be an exact positive rational")
            numerator, denominator = ratio
            # sqrt(p/q) = sqrt(p*q)/q, with a positive principal square root.
            # Its reciprocal sqrt(p*q)/p keeps exact radicals rationalized.
            radical = sqrt(Integer(numerator * denominator))
            scales.append(radical / Integer(denominator))
            inverse_scales.append(radical / Integer(numerator))

        q = self._new(
            rows, rank,
            [q_entries[row * rank + col] * inverse_scales[col]
             for row in range(rows) for col in range(rank)],
        )
        r = self._new(
            rank, cols,
            [scales[row] * r_entries[row * cols + col]
             for row in range(rank) for col in range(cols)],
        )
        return q, r

    def qr(self):
        return self.QRdecomposition()

    def LDLdecomposition(self, hermitian=True):
        """Return exact L,D with A=L*D*L.H and strictly positive pivots.

        The checked Hermitian Q(i) lane supports dimension 32. The explicit
        hermitian=False option retains the rational transpose decomposition.
        """
        from ._hermitian import decomposition_if_needed

        checked = decomposition_if_needed(self, hermitian=hermitian)
        if checked is not None:
            return checked
        l, d = self._native.ldl(positive=hermitian)
        return self._new(l), self._new(d)

    def ldl(self, hermitian=True):
        return self.LDLdecomposition(hermitian=hermitian)

    def LDLsolve(self, b):
        """Solve a full-column-rank exact system, minimizing tall residuals.

        Square systems return the unique exact solution. Tall systems use
        the checked Hermitian normal equations, including complex RHS data.
        Results retain this coefficient class; deficient rank is refused.
        """
        from ._factor_solve import solve

        return solve(self, b)

    def cholesky_solve(self, rhs):
        """Return the unique exact Hermitian least-squares solution.

        The coefficient matrix may be square or tall and need not itself
        be Hermitian or positive definite. Closed Q(i) data and active
        requests use the source-bound checker through 32 axes.
        """
        from ._factor_solve import solve

        return solve(self, rhs)

    def solve(self, b):
        """Solve ``self * X = b`` when its exact solution is unique.

        Rectangular systems use checked affine solves, including consistent
        overdetermined systems and multiple right-hand sides. The rectangular
        rational lane supports at most 128 axes. Closed Gaussian-rational
        systems use a checked left inverse and original residual, with at
        most 32 rows, unknowns, and right-hand sides.
        Square polynomial coefficient matrices require a nonzero constant
        determinant within those bounds; a symbolic pivot is never assumed nonzero.
        """
        return self._solve_unique(b, lu=False)

    def _solve_unique(self, b, *, lu):
        from ._pseudoinverse import solve_exact

        return solve_exact(self, b, lu=lu)

    def LUsolve(self, b):
        """Solve exact Q(i) or polynomial systems with nonzero constant determinant."""
        return self._solve_unique(b, lu=True)

    def gauss_jordan_solve(self, B, freevar=False):
        """Return the complete checked exact-rational or Q(i) affine family.

        Dense and sparse inputs share one sparse elimination across all right-
        hand sides. The solution and parameter matrices keep this class; only
        the final dense representations are subject to the dense storage bound.
        Complex systems use independently checked bounded dense reduction
        through 32 rows, unknowns and right-hand sides.
        Constant Q(i) coefficients also accept bounded polynomial right-hand
        sides, with fresh free parameters and identities valid for every source
        parameter value. Nonconstant consistency conditions require explicit
        specialization and are refused rather than reported as no solution.
        """
        from .sparse import _checked_gauss_jordan_solve

        return _checked_gauss_jordan_solve(self, B, freevar)

    def solve_least_squares(self, b, method="CH"):
        """Return an exact least-squares solution.

        The default checks the unique full-column-rank Hermitian solution
        for rational or bounded Gaussian-rational inputs. ``method='PINV'``
        returns the complete Q(i) family through ``pinv_solve``,
        including singular, wide, and inconsistent systems.
        """
        if method == "PINV":
            return self.pinv_solve(b)
        if method != "CH":
            raise NotImplementedError("solve_least_squares currently supports CH and PINV methods")
        from .sparse import SparseMatrix, ImmutableSparseMatrix
        if type(b) not in (Matrix, ImmutableMatrix, SparseMatrix, ImmutableSparseMatrix):
            raise TypeError(f"solve_least_squares requires Matrix right-hand side, got {type(b)}")
        from ._pseudoinverse import solve_least_squares
        return solve_least_squares(self, b)

    def tolist(self):
        return [[self[r, c] for c in range(self.cols)] for r in range(self.rows)]

    @property
    def free_symbols(self):
        """Return the set of free symbols present in any matrix entry."""
        syms = set()
        for r in range(self.rows):
            for c in range(self.cols):
                val = self[r, c]
                if hasattr(val, "free_symbols"):
                    syms.update(val.free_symbols)
        return syms

    def subs(self, *args, **kwargs):
        """Substitute symbols in all matrix entries."""
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                val = self[r, c]
                if hasattr(val, "subs"):
                    res = val.subs(*args, **kwargs)
                else:
                    res = val
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    def simplify(self):
        """Simplify all matrix entries."""
        from ..core import simplify
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                res = simplify(self[r, c])
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    def diff(self, *args):
        """Differentiate all matrix entries."""
        from ..core import diff
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                res = diff(self[r, c], *args)
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    def integrate(self, *args):
        """Integrate all matrix entries."""
        from ..integrals import integrate
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                res = integrate(self[r, c], *args)
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    def applyfunc(self, f):
        """Apply a function elementwise to every matrix entry."""
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                res = f(self[r, c])
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    def evalf(self, n=15, **options):
        """Evaluate all matrix entries numerically."""
        from ..core import N
        rows = self.rows
        cols = self.cols
        start_gen = self._mutation_generation
        flat = []
        for r in range(rows):
            for c in range(cols):
                res = N(self[r, c], n, **options)
                if self._mutation_generation != start_gen:
                    raise RuntimeError("Matrix mutated during callback traversal")
                flat.append(res)
        return self._finish_traversal(rows, cols, flat, start_gen)

    n = evalf

    def jacobian(self, X):
        """Differentiate a vector against a frozen, bounded coordinate vector."""
        from ..core import diff
        from .sparse import (
            SparseMatrix, _ZERO, _admit_native_cell, _capture_sources,
            _check_sources, _checked_entry,
        )

        if self.rows != 1 and self.cols != 1:
            raise TypeError("self must be a row or a column matrix")
        sources = _capture_sources(self)
        rows = self.rows * self.cols
        if isinstance(X, (Matrix, SparseMatrix)):
            sources += _capture_sources(X)
            xrows, xcols = X.shape
            if xrows != 1 and xcols != 1:
                raise TypeError("X must be a row or a column matrix")
            cols = xrows * xcols
            # Admit the complete output before collecting coordinates or
            # invoking their converters or any derivative hooks.
            _matrix_dimensions(rows, cols)
            if isinstance(X, SparseMatrix):
                entries = X._operation_entries()
                raw_variables = tuple(entries.get(divmod(i, xcols), _ZERO)
                                      for i in range(cols))
            elif X._surface is not None:
                raw_variables = X._surface
            else:
                raw_variables = tuple(X._native_storage[i] for i in range(cols))
        elif isinstance(X, (list, tuple)):
            if not X:
                raise TypeError("X must be a row or a column matrix")
            if isinstance(X[0], (list, tuple)):
                xrows, xcols = len(X), len(X[0])
                if xrows != 1 and xcols != 1:
                    raise TypeError("X must be a row or a column matrix")
                cols = xrows * xcols
                _matrix_dimensions(rows, cols)
                if any(not isinstance(row, (list, tuple)) or len(row) != xcols
                       for row in X):
                    raise ValueError("Row length mismatch in Jacobian variables")
                raw_variables = tuple(value for row in X for value in row)
            else:
                cols = len(X)
                _matrix_dimensions(rows, cols)
                raw_variables = tuple(X)
        else:
            raise TypeError("X must be a row or a column matrix")

        variables = tuple(_checked_entry(value, sources) for value in raw_variables)
        if self._surface is not None:
            funcs = self._surface
        else:
            native_values = tuple(self._native_storage[i] for i in range(rows))
            for value in native_values:
                _admit_native_cell(value)
            funcs = tuple(_checked_entry(value, sources) for value in native_values)
        _check_sources(sources)
        flat = []
        for f in funcs:
            for variable in variables:
                flat.append(_checked_entry(diff(f, variable), sources))
        result = self._new(rows, cols, flat)
        # Result construction can invoke subclass or conversion callbacks.
        # Neither input may change before a Jacobian leaves this operation.
        _check_sources(sources)
        return result

    def to_sparse(self):
        """Convert to a SparseMatrix."""
        from .sparse import SparseMatrix
        return SparseMatrix(self)

    def __len__(self):
        return self.rows * self.cols

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Matrix index must be a 2-tuple (row, col)")
            r, c = key
            if isinstance(r, slice) or isinstance(c, slice):
                row_indices = list(range(*r.indices(self.rows))) if isinstance(r, slice) else [int(r) if int(r) >= 0 else int(r) + self.rows]
                col_indices = list(range(*c.indices(self.cols))) if isinstance(c, slice) else [int(c) if int(c) >= 0 else int(c) + self.cols]
                return self.extract(row_indices, col_indices)
            ri, ci = int(r), int(c)
            if self._surface is not None:
                if ri < 0:
                    ri += self.rows
                if ci < 0:
                    ci += self.cols
                if not (0 <= ri < self.rows and 0 <= ci < self.cols):
                    raise IndexError("Matrix index out of bounds")
                return self._surface[ri * self.cols + ci]
            return _wrap(self._native[(ri, ci)])
        if isinstance(key, slice):
            indices = list(range(*key.indices(len(self))))
            return [self[i] for i in indices]
        if isinstance(key, int):
            if self._surface is not None:
                idx = key if key >= 0 else key + len(self)
                if not (0 <= idx < len(self)):
                    raise IndexError("Matrix index out of bounds")
                return self._surface[idx]
            return _wrap(self._native[key])
        raise TypeError("Matrix index must be an integer, slice, or (row, col) pair")

    def __setitem__(self, key, value):
        start_gen = self._mutation_generation
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Matrix index must be a 2-tuple (row, col)")
            r, c = key
            if isinstance(r, slice) or isinstance(c, slice):
                row_indices = list(range(*r.indices(self.rows))) if isinstance(r, slice) else [int(r) if int(r) >= 0 else int(r) + self.rows]
                col_indices = list(range(*c.indices(self.cols))) if isinstance(c, slice) else [int(c) if int(c) >= 0 else int(c) + self.cols]
                if any(not 0 <= ri < self.rows for ri in row_indices) or any(
                    not 0 <= ci < self.cols for ci in col_indices
                ):
                    raise IndexError("Matrix index out of bounds")
                target_len = len(row_indices) * len(col_indices)
                if isinstance(value, MatrixBase):
                    vals = [value[i, j] for i in range(value.rows) for j in range(value.cols)]
                elif isinstance(value, (list, tuple)):
                    if len(value) > 0 and isinstance(value[0], (list, tuple)):
                        vals = [elem for row in value for elem in row]
                    else:
                        vals = list(value)
                else:
                    vals = [value] * target_len
                if len(vals) != target_len:
                    raise ValueError(f"Shape mismatch: cannot assign {len(vals)} values to {len(row_indices)}x{len(col_indices)} submatrix")
                flat = [_surface_entry(self[i, j]) for i in range(self.rows) for j in range(self.cols)]
                idx = 0
                for ri in row_indices:
                    for ci in col_indices:
                        flat[ri * self.cols + ci] = _surface_entry(vals[idx])
                        idx += 1
                self._install_surface(
                    self.rows, self.cols, flat, mutate=True, expected_generation=start_gen,
                )
                return
            r = int(r)
            c = int(c)
        elif isinstance(key, slice):
            indices = list(range(*key.indices(len(self))))
            if not isinstance(value, (list, tuple)):
                value = [value] * len(indices)
            if len(indices) != len(value):
                raise ValueError(f"Shape mismatch: cannot assign {len(value)} values to slice of length {len(indices)}")
            flat = [_surface_entry(self[i]) for i in range(len(self))]
            for idx, val in zip(indices, value):
                flat[idx] = _surface_entry(val)
            self._install_surface(
                self.rows, self.cols, flat, mutate=True, expected_generation=start_gen,
            )
            return
        elif isinstance(key, int):
            index = key if key >= 0 else key + len(self)
            if not 0 <= index < len(self):
                raise IndexError("Matrix index out of bounds")
            r, c = divmod(index, self.cols)
        else:
            raise TypeError("Matrix index must be an integer, slice, or (row, col) pair")
        r, c = int(r), int(c)
        if r < 0:
            r += self.rows
        if c < 0:
            c += self.cols
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise IndexError("Matrix index out of bounds")
        surface = []
        for i in range(self.rows):
            for j in range(self.cols):
                if (i, j) == (r, c):
                    s_elem = _surface_entry(value)
                else:
                    s_elem = _surface_entry(self[i, j])
                surface.append(s_elem)
        self._install_surface(
            self.rows, self.cols, surface, mutate=True, expected_generation=start_gen,
        )

    def _require_same_shape(self, other):
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.rows}x{self.cols} vs {other.rows}x{other.cols}")

    def _has_decimal_cells(self):
        return self._surface is not None and _cells_have_decimal(self._surface)

    def _surface_algebra(self, other):
        return (self._native_storage is None or other._native_storage is None
                or self._has_decimal_cells() or other._has_decimal_cells())

    def _combine(self, other, op):
        if not self._surface_algebra(other):
            return self._new(op(self._native, other._native))
        from .sparse import _capture_sources, _check_sources

        self._require_same_shape(other)
        sources = _capture_sources(self, other)
        entries = []
        for i in range(len(self)):
            entries.append(op(self[i], other[i]))
            _check_sources(sources)
        result = self._new(self.rows, self.cols, entries)
        _check_sources(sources)
        return result

    def __add__(self, other):
        from .expressions import MatrixExpr, MatAdd

        if isinstance(other, MatrixExpr):
            return MatAdd(self, other, evaluate=True)
        from operator import add
        from .sparse import SparseMatrix, ImmutableSparseMatrix

        if ((type(self) is Matrix or type(self) is ImmutableDenseMatrix)
                and (type(other) is SparseMatrix or type(other) is ImmutableSparseMatrix)):
            from ._mixed_products import combine

            return combine(self, other)
        if not isinstance(other, Matrix):
            raise TypeError(f"Cannot add Matrix and {type(other)}")
        return self._combine(other, add)

    def __sub__(self, other):
        from .expressions import MatrixExpr, MatAdd

        if isinstance(other, MatrixExpr):
            return MatAdd(self, -other, evaluate=True)
        from operator import sub
        from .sparse import SparseMatrix, ImmutableSparseMatrix

        if ((type(self) is Matrix or type(self) is ImmutableDenseMatrix)
                and (type(other) is SparseMatrix or type(other) is ImmutableSparseMatrix)):
            from ._mixed_products import combine

            return combine(self, other, subtract=True)
        if not isinstance(other, Matrix):
            raise TypeError(f"Cannot subtract {type(other)} from Matrix")
        return self._combine(other, sub)

    def __neg__(self):
        return self * -1

    def __matmul__(self, other):
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(self, other, evaluate=True)
        from .sparse import SparseMatrix

        if isinstance(other, SparseMatrix):
            from ._mixed_products import matmul

            return matmul(self, other)
        if not isinstance(other, Matrix):
            raise TypeError(f"Cannot matmul Matrix and {type(other)}")
        if self._surface_algebra(other):
            if self.cols != other.rows:
                raise ValueError(f"Shape mismatch: {self.rows}x{self.cols} vs {other.rows}x{other.cols}")
            rows, cols = _matrix_dimensions(self.rows, other.cols)
            if rows * cols * self.cols > _MAX_MATRIX_MULTIPLICATION_OPS:
                raise ValueError("matrix multiplication exceeds the operation limit of 10000000")
            from ..core import Add
            from .sparse import _capture_sources, _check_sources

            sources = _capture_sources(self, other)
            entries = []
            for r in range(rows):
                for c in range(cols):
                    terms = []
                    for k in range(self.cols):
                        terms.append(self[r, k] * other[k, c])
                        _check_sources(sources)
                    entries.append(Add(*terms))
                    _check_sources(sources)
            result = self._new(rows, cols, entries)
            _check_sources(sources)
            return result
        return self._new(self._native @ other._native)

    def _decimal_scale(self, scalar):
        return _cells_have_decimal((scalar,)) or self._has_decimal_cells()

    def _scale(self, other, *, left=False):
        from ..core._opaque_arithmetic import contains_opaque

        generation = self._mutation_generation
        scalar = _surface_entry(other)
        if self._native_storage is None or contains_opaque(scalar) or self._decimal_scale(scalar):
            entries = ([scalar * self[i] for i in range(len(self))] if left else
                       [self[i] * scalar for i in range(len(self))])
            return self._finish_traversal(self.rows, self.cols, entries, generation)
        return self._new(self._native * _native_expr(scalar))

    def __mul__(self, other):
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(self, other, evaluate=True)
        from .sparse import SparseMatrix

        if isinstance(other, (Matrix, SparseMatrix)):
            return self.__matmul__(other)
        if isinstance(other, (Expr, Basic, int, float)):
            return self._scale(other)
        raise TypeError(f"Cannot multiply Matrix and {type(other)}")

    def __rmul__(self, other):
        from .expressions import MatrixExpr, MatMul

        if isinstance(other, MatrixExpr):
            return MatMul(other, self, evaluate=True)
        if isinstance(other, (Expr, Basic, int, float)):
            return self._scale(other, left=True)
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, (Expr, Basic, int, float)):
            generation = self._mutation_generation
            scalar = _surface_entry(other)
            if self._decimal_scale(scalar):
                # Rounding a decimal reciprocal before multiplying would
                # round twice, e.g. at 3 digits 2/3 != 2 * 0.333.
                entries = [self[i] / scalar for i in range(len(self))]
                return self._finish_traversal(self.rows, self.cols, entries, generation)
        if isinstance(other, int):
            return self * Rational(1, other)
        if isinstance(other, (Expr, Basic, float)):
            return self * (other ** -1)
        raise TypeError(f"Cannot divide Matrix by {type(other)}")

    def __pow__(self, n):
        """Integer powers, with checked bounded exact Q(i) arithmetic."""
        from ._power import power

        return power(self, n)

    def copy(self):
        """Return a copy of the matrix."""
        flat = [self[i, j] for i in range(self.rows) for j in range(self.cols)]
        return self._new(self.rows, self.cols, flat)

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, memo):
        copied = self.copy()
        memo[id(self)] = copied
        return copied

    def as_immutable(self):
        """Return an immutable copy of the matrix."""
        return ImmutableDenseMatrix(self)

    def as_mutable(self):
        """Return a mutable copy of the matrix."""
        return Matrix(self)

    def pinv(self):
        """Compute the checked exact Moore-Penrose pseudoinverse over Q(i).

        Complex rational entries support at most 32 rows and columns, and
        retain conjugation, original domains and cumulative request budgets.
        Literal rational inputs retain the existing larger native bounds.
        """
        from ._pseudoinverse import pseudoinverse
        return pseudoinverse(self)

    def pinv_solve(self, B, arbitrary_matrix=None):
        """Return the complete least-squares family for exact Q(i) A and B.

        The native checker accepts a minimum-norm particular X and the
        Hermitian projector P onto ker(A). This method returns X + P*W,
        where W is the supplied ``arbitrary_matrix`` or a fresh matrix of
        Dummy parameters. Supplying a zero W selects the unique minimum-norm
        solution. Exact consistent systems are included.

        A and B admit at most 32 rows, unknowns, and right-hand sides, with
        4096-bit real and imaginary rational components. Supplied parameter
        matrices retain their public scalar owners within a bounded built-in
        expression lane. Original A, B and W are rechecked before publication,
        and an active request's budget covers checking and output construction.
        """
        from ._pseudoinverse import pinv_solve
        return pinv_solve(self, B, arbitrary_matrix)

    def dot(self, other):
        """Compute the inner (dot) product with another matrix/vector."""
        if not isinstance(other, MatrixBase):
            try:
                other = Matrix(other)
            except Exception:
                raise TypeError(f"Cannot compute dot product with {type(other)}")
        if len(self) != len(other):
            raise ValueError(f"Matrices must have same number of elements for dot product ({len(self)} vs {len(other)})")
        return sum(self[i] * other[i] for i in range(len(self)))

    def cross(self, other):
        """Compute the cross product with another 3-element vector."""
        if not isinstance(other, MatrixBase):
            try:
                other = Matrix(other)
            except Exception:
                raise TypeError(f"Cannot compute cross product with {type(other)}")
        if len(self) != 3 or len(other) != 3:
            raise ValueError("Cross product is only defined for 3-element vectors")
        a1, a2, a3 = self[0], self[1], self[2]
        b1, b2, b3 = other[0], other[1], other[2]
        return Matrix([a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1])

    def reshape(self, rows, cols):
        """Return a new matrix with specified dimensions containing the same elements."""
        rows = int(rows)
        cols = int(cols)
        if rows * cols != len(self):
            raise ValueError(f"Total elements {len(self)} cannot be reshaped to ({rows}, {cols})")
        flat = [self[i] for i in range(len(self))]
        return self._new(rows, cols, flat)

    def vec(self):
        """Vectorize the matrix by stacking columns into a column vector."""
        flat = []
        for c in range(self.cols):
            for r in range(self.rows):
                flat.append(self[r, c])
        return self._new(len(flat), 1, flat)

    def vech(self):
        """Vectorize the lower triangular half of the matrix."""
        flat = []
        for c in range(self.cols):
            for r in range(c, self.rows):
                flat.append(self[r, c])
        return self._new(len(flat), 1, flat)

    @staticmethod
    def eye(n):
        return eye(n)

    @staticmethod
    def zeros(r, c=None):
        return zeros(r, c)

    @staticmethod
    def ones(r, c=None):
        return ones(r, c)

    @staticmethod
    def diag(*entries):
        return diag(*entries)

    def __repr__(self):
        # Upstream repr: one row per line, columns right-aligned.
        rows, cols = self.shape
        if rows == 0 or cols == 0:
            return f"Matrix({rows}, {cols}, [])"
        data = self.tolist()
        if rows == 1:
            return "Matrix([[" + ", ".join(str(e) for e in data[0]) + "]])"
        strs = [[str(e) for e in row] for row in data]
        widths = [max(len(strs[i][j]) for i in range(rows)) for j in range(cols)]
        lines = [
            "[" + ", ".join(strs[i][j].rjust(widths[j]) for j in range(cols)) + "]"
            for i in range(rows)
        ]
        return "Matrix([\n" + ",\n".join(lines) + "])"

    def __str__(self):
        # Oracle parity: str(Matrix(...)) is the single-line form (finding 6,
        # printer-parity bead qxr); the native multi-line pretty is not str.
        return f"Matrix({self.tolist()})"

    def _repr_latex_(self):
        if self._native_storage is None:
            from ..printing import latex
            return latex(self)
        return self._native._repr_latex_()

    def __eq__(self, other):
        if isinstance(other, Matrix):
            if self.shape != other.shape:
                return False
            if self._surface is not None or other._surface is not None:
                return all(self[i] == other[i] for i in range(len(self)))
            return self._native.flat() == other._native.flat()
        if isinstance(other, MatrixBase):
            from .sparse import SparseMatrix

            if isinstance(other, SparseMatrix):
                from ._mixed_products import equal

                return equal(self, other)
            if hasattr(other, "to_dense"):
                return self == other.to_dense()
        return False


DenseMatrix = Matrix
MutableDenseMatrix = Matrix


class ImmutableDenseMatrix(Matrix):
    """Hashable immutable dense matrix (SymPy 1.14 semantics, finding 13).

    Upstream immutable matrices are hashable content-addressed values; the
    mutable base stays unhashable exactly as in modern SymPy.
    """

    def __hash__(self):
        # Dense and sparse immutable matrices compare by their cells.  A
        # shared coordinate hash keeps that contract without forcing a huge
        # sparse snapshot to materialize every implicit zero.
        if self._native_storage is not None:
            zero = _native.py_integer(0)
            entries = tuple(
                (index // self.cols, index % self.cols, entry)
                for index, entry in enumerate(self._native.flat()) if entry != zero
            )
        else:
            from .sparse import _is_exact_zero

            entries = tuple(
                (index // self.cols, index % self.cols, entry)
                for index, entry in enumerate(self._surface) if not _is_exact_zero(entry)
            )
        return hash((self.shape, entries))

    def __setitem__(self, key, value):
        raise TypeError("Cannot set an item on an immutable matrix")

    def col_del(self, j):
        raise TypeError("Cannot delete from an immutable matrix")

    def row_del(self, i):
        raise TypeError("Cannot delete from an immutable matrix")

    def row_swap(self, i, j):
        raise TypeError("Cannot modify an immutable matrix")

    def col_swap(self, i, j):
        raise TypeError("Cannot modify an immutable matrix")

    def row_op(self, i, f):
        raise TypeError("Cannot modify an immutable matrix")

    def col_op(self, j, f):
        raise TypeError("Cannot modify an immutable matrix")

    def copy(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def as_immutable(self):
        return self

    def as_mutable(self):
        return Matrix(self)


ImmutableMatrix = ImmutableDenseMatrix


def eye(n):
    return Matrix(_NativeMatrix.eye(int(n)))


def zeros(r, c=None):
    if c is None:
        c = r
    return Matrix(_NativeMatrix.zeros(int(r), int(c)))


def diag(*entries):
    has_matrix = any(isinstance(e, MatrixBase) for e in entries)
    if not has_matrix:
        flat = []
        for elem in entries:
            if isinstance(elem, (list, tuple)):
                for sub in elem:
                    flat.append(_surface_entry(sub))
            else:
                flat.append(_surface_entry(elem))
        from ..core._opaque_arithmetic import contains_opaque
        if any(contains_opaque(entry) for entry in flat):
            size = len(flat)
            return Matrix(size, size, lambda i, j: flat[i] if i == j else 0)
        return Matrix(_NativeMatrix.diag([_native_expr(entry) for entry in flat]))

    blocks = []
    for elem in entries:
        if isinstance(elem, MatrixBase):
            blocks.append(elem)
        elif isinstance(elem, (list, tuple)):
            for sub in elem:
                if isinstance(sub, MatrixBase):
                    blocks.append(sub)
                else:
                    blocks.append(Matrix([[sub]]))
        else:
            blocks.append(Matrix([[elem]]))

    total_rows = sum(b.rows for b in blocks)
    total_cols = sum(b.cols for b in blocks)
    res = zeros(total_rows, total_cols)
    cur_r = 0
    cur_c = 0
    for b in blocks:
        for r in range(b.rows):
            for c in range(b.cols):
                res[cur_r + r, cur_c + c] = b[r, c]
        cur_r += b.rows
        cur_c += b.cols
    return res


def hadamard_product(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("hadamard_product requires Matrix arguments")
    return a.hadamard(b)


matrix_multiply_elementwise = hadamard_product


def kronecker_product(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("kronecker_product requires Matrix arguments")
    return a.kron(b)


def ones(r, c=None):
    if c is None:
        c = r
    r = int(r)
    c = int(c)
    return Matrix(r, c, [1] * (r * c))


def hstack(*args):
    return Matrix.hstack(*args)


def vstack(*args):
    return Matrix.vstack(*args)


def jacobian(exprs, vars):
    """Compute the Jacobian matrix of expressions with respect to variables."""
    if not isinstance(exprs, MatrixBase):
        exprs = Matrix(exprs)
    return exprs.jacobian(vars)


# Hold the original implementation so a replaced diff descriptor takes the
# supervised Python path, even when the replacement is on Expr itself.
_HESSIAN_EXPR_DIFF = Expr.diff


def hessian(f, varlist, constraints=()):
    """Return the symbolic Hessian, optionally bordered by constraint gradients.

    Variables may be a sequence or a row or column matrix. With m constraints
    and n variables, the result is a mutable (m+n)-square dense matrix. Its
    leading m-square block is zero, the top-right block contains the constraint
    gradients, and the bottom-right block differentiates f in coordinate order.
    """
    from inspect import getattr_static
    from itertools import islice
    from ..core import _active_callback_session, _expr_node_count, supervised_callback_session
    from .exceptions import ShapeError
    from .sparse import (
        SparseMatrix, _ZERO, _capture_sources, _check_sources, _checked_entry,
        _structural_sequence,
    )

    matrix_inputs = tuple(v for v in (varlist, constraints)
                          if isinstance(v, (Matrix, SparseMatrix)))
    sources = _capture_sources(*matrix_inputs)
    if isinstance(varlist, (Matrix, SparseMatrix)):
        if 1 not in varlist.shape:
            raise ShapeError("varlist must be a column or row vector")
    elif not _structural_sequence(varlist):
        raise ValueError("Improper variable list in hessian function")

    def size(v):
        return v.rows * v.cols if isinstance(v, (Matrix, SparseMatrix)) else len(v)

    n = size(varlist)
    if n == 0:
        raise ShapeError("len(varlist) must not be zero")
    m = size(constraints)
    side = m + n
    _matrix_dimensions(side, side)
    _check_sources(sources)

    def cells(v, count):
        if isinstance(v, SparseMatrix):
            stored = v._operation_entries()
            return tuple(stored.get(divmod(i, v.cols), _ZERO) for i in range(count))
        if isinstance(v, Matrix):
            if v._surface is not None:
                return tuple(v._surface)
            return tuple(_checked_entry(v._native_storage[i], sources) for i in range(count))
        # Bound even a sequence with an inconsistent __len__ or __iter__.
        values = tuple(islice(v, count + 1))
        if len(values) != count:
            raise ValueError("sequence changed size during Hessian construction")
        return values

    variables, equations = cells(varlist, n), cells(constraints, m)
    _check_sources(sources)
    flat = [_ZERO] * (side * side)
    with supervised_callback_session(_active_callback_session()) as session:
        def uses_builtin_diff(expr):
            return (getattr_static(expr, "diff", None) is _HESSIAN_EXPR_DIFF
                    and getattr_static(type(expr), "__getattribute__") is object.__getattribute__)

        def require_diff(expr):
            # The profile inspects the objective before invoking any constraint
            # derivatives. Attribute lookup and truth testing can both be effects.
            if not uses_builtin_diff(expr):
                available = session.invoke_fresh(
                    "hessian_diff_check", "scalar", _expr_node_count(expr),
                    lambda: bool(expr.diff), (),
                )
                _check_sources(sources)
                if not available:
                    raise ValueError("Hessian input is not differentiable")

        def partial(expr, variable):
            # Ordinary scalar differentiation already supervises its inner hooks.
            # An explicit Python diff method is a fresh occurrence.
            if uses_builtin_diff(expr):
                value = _HESSIAN_EXPR_DIFF(expr, variable)
            else:
                value = session.invoke_fresh(
                    "hessian_diff", "scalar", _expr_node_count((expr, variable)),
                    lambda: expr.diff(variable), (), _expr_node_count,
                )
            _check_sources(sources)
            return value

        def set_symmetric(row, col, value):
            entry = _checked_entry(value, sources)
            flat[row * side + col] = entry
            flat[col * side + row] = entry

        require_diff(f)
        for k, equation in enumerate(equations):
            require_diff(equation)
            for i, variable in enumerate(variables):
                set_symmetric(k, m + i, partial(equation, variable))
        for i, variable in enumerate(variables):
            for j in range(i, n):
                first = partial(f, variable)
                set_symmetric(m + i, m + j, partial(first, variables[j]))
        result = Matrix(side, side, flat)
        _check_sources(sources)
        return result


def wronskian(functions, var):
    """Compute the Wronskian determinant of functions with respect to var."""
    from ..core import diff
    n = len(functions)
    if n == 0:
        return 1
    rows = []
    curr = list(functions)
    rows.append(curr)
    for _ in range(1, n):
        curr = [diff(f, var) for f in curr]
        rows.append(curr)
    return Matrix(rows).det()


def casoratian(seqs, n):
    """Compute the Casoratian determinant of sequences with respect to index n."""
    k = len(seqs)
    if k == 0:
        return 1
    rows = []
    for i in range(k):
        rows.append([s.subs(n, n + i) if hasattr(s, "subs") else s for s in seqs])
    return Matrix(rows).det()


def GramSchmidt(vlist, orthonormal=False):
    """Return Hermitian-orthogonal vectors in the supplied order.

    Proven zero or dependent vectors raise ValueError. Matrices are flattened
    column by column; the first input selects row or column output orientation,
    and every result is a mutable dense Matrix. As in the formal symbolic
    interface, undecided symbolic norms remain expressions, not rank proofs.
    Known undefined original entries are rejected before simplification.

    If orthonormal is true, divide each final vector by its positive Hermitian
    norm. Orthogonalization itself keeps unnormalized vectors, avoiding radical
    denominators in subsequent projections.
    """
    from ..core import _charge_nested_if_active, simplify, sqrt
    from ..solvers._checksol import _Work, _check_with_work
    from .exceptions import ShapeError

    columns = []
    length = None
    row_output = False
    source_work = _Work()
    for vector in vlist:
        _charge_nested_if_active()
        if not isinstance(vector, MatrixBase):
            vector = Matrix(vector)
        if length is None:
            length = len(vector)
            row_output = vector.rows == 1
        elif len(vector) != length:
            raise ShapeError("GramSchmidt vectors must have the same number of entries")
        _charge_nested_if_active(length + 1)
        entries = [vector[row, column]
                   for column in range(vector.cols) for row in range(vector.rows)]
        # Inspect the original retained cells, including children of held
        # zero products, before arithmetic can erase an undefined source.
        for entry in entries:
            domain = _check_with_work(entry, {}, None, source_work, domain_only=True)
            if source_work.exhausted:
                raise ValueError("GramSchmidt source exceeds its domain-check envelope")
            if domain is False:
                raise ValueError("GramSchmidt requires finite, defined vector entries")
        columns.append(Matrix(length, 1, entries))

    def inner(left, right):
        _charge_nested_if_active(len(left) + 1)
        return simplify(sum(left[i].conjugate() * right[i] for i in range(len(left))))

    orthogonal = []
    for vector in columns:
        residual = vector
        for basis, norm_squared in orthogonal:
            numerator = inner(basis, residual)
            if numerator.is_zero is not True:
                residual = (residual - basis * (numerator / norm_squared)).applyfunc(simplify)
        residual = residual.applyfunc(simplify)
        # An unknown coordinate is not evidence of dependence. Symbolic
        # projections retain their denominator conditions in the expression.
        if all(residual[i].is_zero is True for i in range(len(residual))):
            raise ValueError("GramSchmidt: vector set not linearly independent")
        norm_squared = inner(residual, residual)
        if norm_squared.is_zero is True:
            raise ValueError("GramSchmidt: vector set not linearly independent")
        orthogonal.append((residual, norm_squared))

    out = []
    for vector, norm_squared in orthogonal:
        _charge_nested_if_active(len(vector) + 1)
        if orthonormal:
            vector = (vector / sqrt(norm_squared)).applyfunc(simplify)
        out.append(vector.T if row_output else vector)
    _charge_nested_if_active()
    return out


def pinv(m):
    """Compute the Moore-Penrose pseudoinverse."""
    if not isinstance(m, MatrixBase):
        raise TypeError("pinv requires Matrix argument")
    return m.pinv()


def jordan_cell(eigenval, n):
    """Create an n x n Jordan cell with eigenval on diagonal and 1 on superdiagonal."""
    n = int(n)
    if n < 0:
        raise ValueError("Jordan cell size must be non-negative")
    res = zeros(n, n)
    for i in range(n):
        res[i, i] = eigenval
        if i + 1 < n:
            res[i, i + 1] = 1
    return res


jordan_block = jordan_cell


def det(m, method=None):
    """Compute determinant of a square matrix."""
    if hasattr(m, "det"):
        return m.det(method=method)
    raise TypeError(f"det expected Matrix argument, got {type(m)}")


def trace(m):
    """Compute trace of a square matrix."""
    if hasattr(m, "trace"):
        return m.trace()
    raise TypeError(f"trace expected Matrix argument, got {type(m)}")


def rank(m):
    """Compute rank of a matrix."""
    if hasattr(m, "rank"):
        return m.rank()
    raise TypeError(f"rank expected Matrix argument, got {type(m)}")


def shape(m):
    """Return (rows, cols) shape of a matrix."""
    if hasattr(m, "shape"):
        return m.shape
    raise TypeError(f"shape expected Matrix argument, got {type(m)}")


def randMatrix(
    r,
    c=None,
    min=0,
    max=99,
    seed=None,
    symmetric=False,
    percent=100,
):
    """Create a random matrix of dimensions r x c with integer elements."""
    import random
    if c is None:
        c = r
    rng = random.Random(seed) if seed is not None else random
    if symmetric:
        if r != c:
            raise ValueError("Symmetric matrices must be square")
        mat = [[0] * c for _ in range(r)]
        for i in range(r):
            for j in range(i, c):
                if percent == 100 or rng.randint(1, 100) <= percent:
                    val = rng.randint(min, max)
                else:
                    val = 0
                mat[i][j] = val
                mat[j][i] = val
        return Matrix(mat)
    else:
        mat = []
        for _ in range(r):
            row = []
            for _ in range(c):
                if percent == 100 or rng.randint(1, 100) <= percent:
                    row.append(rng.randint(min, max))
                else:
                    row.append(0)
            mat.append(row)
        return Matrix(mat)


def cholesky(A, hermitian=True):
    """Return the Cholesky decomposition of matrix A."""
    if not isinstance(A, MatrixBase):
        A = Matrix(A)
    return A.cholesky(hermitian=hermitian)
