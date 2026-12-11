"""Characteristic polynomial dispatch for bounded exact structured matrices."""

from ..core import (
    Add, Dummy, Mul, Rational, Symbol, _active_callback_session, _charge_nested_if_active, _native, _native_expr,
    _symbol_binding, _wrap,
)
from ..polys.polytools import PurePoly
from . import sparse
from ._structure_graph import components as _components
from .exceptions import NonSquareMatrixError

_MAX_DIMENSION = 256
_MAX_BLOCK_INPUT_BITS = 16_384


def generator_name(x):
    if x is None:
        return "lambda"
    if type(x) is str:
        return x
    if type(x) in (Symbol, Dummy):
        return str(x)
    raise TypeError("characteristic polynomial generator must be a string, Symbol or Dummy")


def polynomial_characteristic_polynomial(matrix, x):
    """Return checked bounded Q(i)[parameters] coefficients with a fresh axis.

    A name hint never captures a source coordinate, including parameters that
    disappear from the final coefficients. Original matrix, scalar and hint
    owners survive every reentrant charge and the final PurePoly publication.
    Larger structured and standalone literal-rational routes remain separate.
    """
    from . import _pseudoinverse as exact
    from ._polynomial_invariants import capture
    from ..solvers import _polynomial_linear as polynomial

    ingress = exact._ingress_snapshot(matrix, "polynomial characteristic polynomial")
    if ingress is None:
        if _active_callback_session() is not None:
            raise NotImplementedError("custom matrix subclasses require a supervised override lane")
        return None
    rows, columns = ingress[2][1]
    if rows != columns or rows > 32:
        return None
    if _active_callback_session() is None and not exact._needs_gaussian(matrix):
        return None

    polynomial._interfaces()
    if x is None or type(x) is str:
        name = "lambda" if x is None else x
        hint = ()
    elif type(x) in (Symbol, Dummy):
        # These bounded direct-slot reads do not enter a callback session.
        hint = polynomial._coordinate_records((x,), 1)
        name = (hint[0][4][0] if hint[0][5] is None else "_" + hint[0][5][0])
    else:
        raise TypeError("characteristic polynomial generator must be a string, Symbol or Dummy")
    if len(name) > 1024 or len(name.encode("utf-8")) > 1024:
        raise ValueError("characteristic polynomial generator name exceeds its limit")

    def hint_unchanged():
        polynomial._interfaces()
        polynomial._check_records(hint)

    captured = capture(matrix, 28, "polynomial characteristic polynomial",
                       argument_guard=hint_unchanged)
    if captured is None:
        return None
    native, shape, source_unchanged, records, _ = captured

    def unchanged():
        source_unchanged()
        hint_unchanged()

    coefficients = exact._METHODS[28](native, session=_active_callback_session())
    unchanged()
    if (type(coefficients) is not list or len(coefficients) != shape[0] + 1
            or any(type(value) is not _native.Expr for value in coefficients)):
        raise RuntimeError("polynomial characteristic polynomial returned invalid coefficients")
    names = {record[4][0] if record[5] is None else record[5][0] for record in records}
    while name in names:
        name = "_" + name
    # Bound every native coefficient before recursively lifting its children.
    sizes = tuple(exact._source._POLYNOMIAL_NATIVE[1](value) for value in coefficients)
    _charge_nested_if_active(6*sum(sizes) + len(coefficients) + 4*len(name) + 1)
    unchanged()
    generator = Symbol(name)
    generator_record = polynomial._coordinate_records((generator,), 1)
    owners = {}
    for record in records:
        owners.setdefault(record[4], (record[0], record[1]))
    terms = []
    for index, value in enumerate(coefficients):
        coefficient = polynomial._lift(value, owners)
        unchanged()
        degree = shape[0] - index
        terms.append(coefficient if degree == 0 else coefficient * generator**degree)
    result = PurePoly(Add(*terms), generator)
    _charge_nested_if_active()
    unchanged()
    polynomial._check_records(generator_record)
    return result


def _shifted_determinant(n, entries, gen):
    # The determinant checker specializes xI-A at degree + 1 distinct points
    # and checks every rational result against the original source by sparse LU.
    _charge_nested_if_active(1 + n * (n + len(entries)))
    shifted = {ij: -value for ij, value in entries.items()}
    var = _native_expr(gen)
    for i in range(n):
        shifted[i, i] = var + shifted[i, i] if (i, i) in shifted else var
    polynomial = sparse._NativeSparseMatrix(n, n, shifted).univariate_polynomial_det()
    if polynomial is None:
        raise RuntimeError("rational characteristic polynomial was not admitted")
    return _wrap(polynomial)


def _expression(coefficients, gen):
    """Lift descending rational coefficients once, directly into a single sum."""
    n = len(coefficients) - 1
    zero = sparse._REDUCTION_NATIVE_ZERO
    return Add(*(_wrap(c) * gen**(n-i) for i, c in enumerate(coefficients) if c != zero))


def _compress_low_rank(n, entries):
    """Factor a large rational block A = L R and form R L on its row space.

    Sylvester's determinant identity then gives charpoly(A) as
    x**(n-r) * charpoly(R L), including the algebraic multiplicity of zero.
    The input has already passed the rational source, height and axis checks.
    """
    from fractions import Fraction

    rows = [{} for _ in range(n)]
    for (i, j), entry in entries.items():
        rows[i][j] = Fraction(entry.exact_numerator(), entry.exact_denominator())
    basis = []
    pivots = []
    left = []
    # Four independent rows keep exact intermediate minor sizes bounded.
    # A fifth independent row terminates before it can grow the basis.
    for source in rows:
        _charge_nested_if_active(1 + len(source) + sum(len(b) for b in basis))
        residual = source.copy()
        weights = {}
        for k, (pivot, row) in enumerate(zip(pivots, basis)):
            weight = residual.get(pivot)
            if weight is None:
                continue
            weights[k] = weight
            for j, coefficient in row.items():
                value = residual.get(j, 0) - weight*coefficient
                if value:
                    residual[j] = value
                else:
                    residual.pop(j, None)
        if residual:
            if len(basis) == 4:
                raise NotImplementedError(
                    "irreducible characteristic-polynomial blocks above degree 64 require rank at most 4")
            pivot = min(residual)
            weight = residual[pivot]
            weights[len(basis)] = weight
            pivots.append(pivot)
            basis.append({j: value/weight for j, value in residual.items()})
        left.append(weights)

    # Reconstruct all original rows, including their structural zeros, before
    # using the smaller matrix. This check uses no pivot or elimination steps.
    for source, weights in zip(rows, left):
        restored = {}
        for k, weight in weights.items():
            _charge_nested_if_active(1 + 2*len(basis[k]))
            for j, coefficient in basis[k].items():
                restored[j] = restored.get(j, 0) + weight*coefficient
        if {j: v for j, v in restored.items() if v} != source:
            raise RuntimeError("invalid rational matrix rank factorization")

    reduced = {}
    for i, row in enumerate(basis):
        _charge_nested_if_active(1 + 2*len(basis)*len(row))
        for j in range(len(basis)):
            value = sum(c * left[k][j] for k, c in row.items() if j in left[k])
            if value:
                reduced[i, j] = _native.py_rational(value.numerator, value.denominator)
    return len(basis), reduced


def _block_factor(n, entries, gen):
    if n == 1:
        diagonal = entries.get((0, 0))
        return gen if diagonal is None else _wrap(_native_expr(gen) - diagonal)
    if n <= 64 and (n > 32 or all(abs(row - col) <= 1 for row, col in entries)):
        return _shifted_determinant(n, entries, gen)
    if n > 64:
        rank, reduced = _compress_low_rank(n, entries)
        factor = _block_factor(rank, reduced, gen) if rank else 1
        return gen**(n-rank) * factor
    _charge_nested_if_active(1 + n**4)
    block = sparse._NativeSparseMatrix(n, n, entries).to_dense()
    return _expression(block.checked_char_poly(), gen)


def _checked_blocks(n, entries):
    _charge_nested_if_active(1 + 5*(n + len(entries)))
    blocks = _components(n, entries)
    # A candidate partition need not be maximally fine. A permutation of
    # every source index and zero below its block diagonal suffice for
    # det(xI-A) to equal the product of the diagonal block determinants.
    labels = {}
    for number, block in enumerate(blocks):
        if not block:
            raise RuntimeError("empty characteristic-polynomial block")
        for local, original in enumerate(block):
            if not 0 <= original < n or original in labels:
                raise RuntimeError("invalid characteristic-polynomial block permutation")
            labels[original] = (number, local)
    if len(labels) != n:
        raise RuntimeError("incomplete characteristic-polynomial block permutation")
    diagonal = [{} for _ in blocks]
    height = 0
    for (row, col), entry in entries.items():
        source, i = labels[row]
        target, j = labels[col]
        if source > target:
            raise RuntimeError("source entry below characteristic-polynomial block diagonal")
        if source == target:
            # Bound the original rational before exporting its integers. The
            # sum of their heights bounds denominator clearing in the product.
            entry.polynomial_source_size()
            height += entry.exact_numerator().bit_length() + entry.exact_denominator().bit_length()
            if height > _MAX_BLOCK_INPUT_BITS:
                raise ValueError("characteristic-polynomial diagonal blocks exceed coefficient height limit")
            diagonal[source][i, j] = entry
    return [(len(block), cells) for block, cells in zip(blocks, diagonal)], height


def _structured_polynomial(n, entries, gen):
    if not n:
        return PurePoly(1, gen)
    blocks, height = _checked_blocks(n, entries)
    factors = [_block_factor(size, cells, gen) for size, cells in blocks]
    if len(factors) == 1:
        return PurePoly(factors[0], gen)
    # Native univariate multiplication collects the exact product over QQ.
    # All factors are monic and their degrees sum to the original dimension.
    _charge_nested_if_active(1 + n*n*(1 + height//64))
    coefficients = _native.poly_coeffs_native(_native_expr(Mul(*factors)), _symbol_binding(gen))
    if len(coefficients) != n+1 or coefficients[0] != _native_expr(1):
        raise RuntimeError("invalid degree or leading coefficient in characteristic-polynomial product")
    return PurePoly(_expression(coefficients, gen), gen)


def _capture(matrix, dense):
    rows, cols = matrix.shape
    if rows != cols:
        raise NonSquareMatrixError("Characteristic polynomial requires a square matrix")
    if rows > _MAX_DIMENSION:
        raise ValueError(f"structured characteristic polynomial supports dimensions up to {_MAX_DIMENSION}")
    snapshot = sparse._structural_sources(matrix)
    _charge_nested_if_active(1 + rows)
    rational = sparse._rational_source_snapshot(
        matrix, dense=dense, context="characteristic polynomial")
    entries = None
    if rational is not None:
        native, retained = rational
        if dense:
            native = sparse._SOLVE_DENSE_MEMBERS["to_sparse"](native)
        entries = sparse._REDUCTION_NATIVE_MEMBERS["todok"](native)

    def unchanged():
        sparse._check_structural_sources(snapshot)
        if rational is not None:
            sparse._check_rational_source(retained)

    unchanged()
    return rows, entries, unchanged


def characteristic_polynomial(matrix, x, *, dense):
    """Return det(xI-A) from an exact rational source or bounded symbolic block."""
    rows, entries, unchanged = _capture(matrix, dense)
    name = generator_name(x)
    if entries is None:
        if dense or rows > 32:
            raise NotImplementedError(
                "large characteristic polynomial requires literal rational coefficients")
        # Preserve source coefficient identity and generator-name collision rules.
        result = matrix.to_dense().charpoly(x)
    else:
        result = _structured_polynomial(rows, entries, Symbol(name))
    _charge_nested_if_active()
    unchanged()
    return result


def _bounded_rational_factors(poly, size, entries):
    """Extract rational eigenvalues when the scaled matrix has a small row norm."""
    from math import lcm

    # D*A is integral, so every rational eigenvalue is k/D. The maximum
    # absolute row sum of D*A bounds |k| even for nonsymmetric matrices.
    denominator = 1
    for v in entries.values():
        denominator = lcm(denominator, v.exact_denominator())
        if denominator > 4096:
            return [], poly
    row_sums = [0] * size
    for (row, _), v in entries.items():
        row_sums[row] += abs(v.exact_numerator()) * (denominator // v.exact_denominator())
        if row_sums[row] > 512:
            return [], poly
    radius = max(row_sums)
    coefficients = _native.poly_coeffs_native(_native_expr(poly.as_expr()), _symbol_binding(poly.gen))
    zero = sparse._REDUCTION_NATIVE_ZERO
    roots = []
    for k in range(-radius, radius + 1):
        root = Rational(k, denominator)
        point = _native_expr(root)
        while len(coefficients) > 1:
            _charge_nested_if_active(1 + 4*len(coefficients))
            # Synthetic division over QQ computes the candidate quotient.
            quotient = [coefficients[0]]
            for coefficient in coefficients[1:-1]:
                quotient.append(coefficient + quotient[-1]*point)
            if coefficients[-1] + point*quotient[-1] != zero:
                break
            # Multiplication in the opposite direction checks every original
            # coefficient before counting this copy and deflating the source.
            if (coefficients[0] != quotient[0] or coefficients[-1] != -point*quotient[-1]
                    or any(coefficients[i] != quotient[i] - point*quotient[i-1]
                           for i in range(1, len(quotient)))):
                raise RuntimeError("invalid rational eigenvalue factor")
            roots.append(root)
            coefficients = quotient
        if len(coefficients) == 1:
            return roots, None
    if roots:
        return roots, PurePoly(_expression(coefficients, poly.gen), poly.gen)
    return [], poly


def _indexed_spectrum(poly, degree):
    from ..polys.rootoftools import _factor_root_multiplicities

    spectrum = []
    seen = set()
    for root, multiplicity in _factor_root_multiplicities(poly, real_radicals=True):
        if (type(multiplicity) is not int or not 1 <= multiplicity <= degree - len(spectrum)
                or root in seen):
            raise ValueError("checked spectrum has invalid root multiplicities")
        seen.add(root)
        spectrum.extend([root] * multiplicity)
    if len(spectrum) != degree:
        raise ValueError("checked spectrum does not cover the characteristic polynomial degree")
    return spectrum


def _block_eigenvalues(size, entries):
    if size > 64:
        rank, reduced = _compress_low_rank(size, entries)
        roots = _block_eigenvalues(rank, reduced) if rank else []
        return [Rational(0)]*(size-rank) + roots
    if size == 1:
        return [_wrap(entries.get((0, 0), sparse._REDUCTION_NATIVE_ZERO))]
    if size <= 32:
        # The existing dense radical and indexed-real-root lanes handle a
        # single diagonal block. Cross-block couplings have already been checked.
        _charge_nested_if_active(1 + size**4)
        native = sparse._NativeSparseMatrix(size, size, entries).to_dense()
        return sparse.Matrix(native).eigenvalues()

    gen = Symbol("lambda")
    poly = PurePoly(_block_factor(size, entries, gen), gen)
    rational, poly = _bounded_rational_factors(poly, size, entries)
    if poly is None:
        return rational
    # Keep complete explicit radical forms when available.
    radical = poly.roots()
    remaining = size - len(rational)
    if any(type(m) is not int or not 1 <= m <= remaining for m in radical.values()):
        raise RuntimeError("invalid radical eigenvalue multiplicity")
    if sum(radical.values()) == remaining:
        return rational + [root for root, m in radical.items() for _ in range(m)]
    return rational + _indexed_spectrum(poly, remaining)


def eigenvalue_multiplicities(matrix, *, dense):
    """Compose complete diagonal-block spectra with algebraic multiplicities."""
    rows, entries, unchanged = _capture(matrix, dense)
    if entries is None:
        from ._triangular_spectrum import symbolic_triangular_spectrum

        if rows <= 32 and not dense:
            # Keep the existing small symbolic solver, including nontriangular
            # matrices and its established simplification of parametric roots.
            result = matrix.to_dense().eigenvals()
        else:
            result = symbolic_triangular_spectrum(matrix, dense)
            if result is None:
                raise NotImplementedError(
                    "large symbolic eigenvalues require upper or lower triangular structure")
    else:
        blocks, _ = _checked_blocks(rows, entries)
        result = {}
        for size, cells in blocks:
            roots = _block_eigenvalues(size, cells)
            if len(roots) != size:
                raise ValueError("unable to establish the complete exact spectrum of a diagonal block")
            for root in roots:
                result[root] = result.get(root, 0) + 1
            _charge_nested_if_active(1 + size)
    _charge_nested_if_active()
    unchanged()
    return result
