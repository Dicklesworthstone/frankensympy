"""Exact algebraic points of polynomial graphs and totally real finite systems."""

from itertools import product
from math import gcd, lcm
from types import SimpleNamespace

from ..core import Integer, Symbol, _native, _native_expr, _surface_binding_key, _wrap
from ..polys.polytools import Poly
from ..polys.rootoftools import CRootOf, _factor_data, _make_root, _native_coefficients, real_roots


def _coordinate_polynomial(request, axis, pivot):
    binding = request.bindings[axis]
    if len(pivot.free_symbol_bindings) == 1:
        # This univariate member of the verified basis already annihilates
        # the coordinate at every point. Extraneous combinations are checked
        # against the other triangular equations and every original source.
        polynomial = pivot
    else:
        others = request.bindings[:axis] + request.bindings[axis+1:]
        projection = _native.ideal_eliminate_native(request.raw, request.bindings, others)
        if len(projection) != 1:
            raise ValueError("finite coordinate projection lacks a unique eliminant")
        polynomial = projection[0]
    coefficients = _native.real_root_coefficients_native(polynomial, binding)
    # The compatibility result uses x as the canonical bound generator in
    # indexed roots, independently of the system's user-supplied symbols.
    return Poly.from_list([_wrap(c) for c in reversed(coefficients)], gens=Symbol("x"))


def _root_scaling(polynomial):
    """Return the exact positive integer change x = scale*u used by SymPy."""
    coefficients = _native_coefficients(polynomial)
    denominator = lcm(*(c.exact_denominator() for c in coefficients))
    integers = [c.exact_numerator() * (denominator // c.exact_denominator())
                for c in coefficients]
    content = gcd(*integers)
    integers = [n // content for n in integers]
    degree = len(integers) - 1
    lower = [(degree-i, abs(c)) for i, c in enumerate(integers[:-1]) if c]
    if not lower or abs(integers[-1]) >= lower[0][1]:
        return 1, polynomial
    if len(lower) == 1:
        # For a binomial the pinned root representation extracts a scale only
        # when the entire trailing coefficient is a perfect power.
        exponent, coefficient = lower[0]
        low, high = 1, 1 << ((coefficient.bit_length() + exponent - 1) // exponent)
        while low < high:
            middle = (low + high + 1) // 2
            if middle**exponent <= coefficient:
                low = middle
            else:
                high = middle - 1
        scale = low if low**exponent == coefficient else 1
    else:
        common = gcd(*(c for _, c in lower))
        if common.bit_length() > 64:
            raise ValueError("algebraic root coefficient scaling exceeds the integer-factor bound")
        scale = 1
        if common > 1:
            for prime in _native.factorize(common):
                powers = []
                for exponent, coefficient in lower:
                    valuation = 0
                    while coefficient % prime == 0:
                        coefficient //= prime
                        valuation += 1
                    powers.append(valuation // exponent)
                scale *= prime**min(powers)
    if scale == 1:
        return 1, polynomial
    transformed = []
    for i, coefficient in enumerate(integers):
        value, remainder = divmod(coefficient, scale**(degree-i))
        if remainder:
            raise ValueError("algebraic root scaling failed its exact coefficient identity")
        transformed.append(Integer(value))
    return scale, Poly.from_list(transformed[::-1], gens=polynomial.gen)


class _NonrealProjection(NotImplementedError):
    """The checked ordered real roots cover only part of a finite projection."""


def _coordinate_roots(request, axis, pivot):
    p = _coordinate_polynomial(request, axis, pivot)
    roots = real_roots(p, multiple=False, radicals=False)
    if sum(multiplicity for _, multiplicity in roots) != p.degree():
        raise _NonrealProjection("this triangular fiber requires totally real coordinate projections")
    scale, normalized = _root_scaling(p)
    visible = roots if scale == 1 else real_roots(normalized, multiple=False, radicals=False)
    if [m for _, m in roots] != [m for _, m in visible]:
        raise ValueError("positive root scaling changed ordered real-root multiplicities")
    result = []
    for (root, _), (scaled, _) in zip(roots, visible):
        output = scaled if scale == 1 else scale * scaled
        if type(root) is CRootOf:
            values = _native_coefficients(root.poly)
            key = (tuple((c.exact_numerator(), c.exact_denominator()) for c in values),
                   root.index)
            result.append((output, values, key))
        else:
            result.append((output, None, None))
    return result


def _graph_points(request, pivots, blocks, *, preserve_real=True, budget=None):
    """Lift a finite Cartesian set of parameters through its polynomial graph."""
    from ..polys import _coefficient_queries as queries

    if budget is None:
        budget = [256, 8192]  # Remaining points and formula evaluation work.
    if any(len(block) != 1 for block in blocks):
        return None
    parameters = [i for i, pivot in enumerate(pivots)
                  if len(pivot.free_symbol_bindings) == 1]
    dependent = [i for i in range(len(pivots)) if i not in parameters]
    formulas = {}
    cost = 0
    for axis in dependent:
        rows = queries._project(pivots[axis], request.bindings, "QQ", "lex", None)
        head, coefficient = rows[0]
        if head[axis] != 1 or sum(head) != 1:
            return None
        if not coefficient.is_integer or coefficient.exact_numerator() != 1:
            raise ValueError("checked triangular graph pivot is not monic")
        # A reduced Lex basis expresses each degree-one axis directly in
        # the independent parameters. Verify the actual tails before lifting.
        formula = []
        for powers, coefficient in rows[1:]:
            if any(powers[i] for i in dependent):
                return None
            terms = tuple((i, powers[i]) for i in parameters if powers[i])
            formula.append((-_wrap(coefficient), terms))
            cost += 1 + sum(powers)
        formulas[axis] = formula

    projections = []
    size = 1
    nonreal = False
    for axis in parameters:
        polynomial = _coordinate_polynomial(request, axis, pivots[axis])
        scale, normalized = _root_scaling(polynomial)
        factors, real = _factor_data(normalized)
        count = sum(factor.degree() for factor, _ in factors)
        nonreal |= len(real) < count
        size *= count
        if size > budget[0]:
            raise ValueError("triangular graph exceeds its 256-point branch limit")
        projections.append((scale, normalized.gen, factors))
    if preserve_real and dependent and not nonreal:
        # The totally real lane presents each coordinate as its own indexed
        # root. Keep that representation for these existing results.
        return None
    if size * cost > budget[1]:
        raise ValueError("algebraic triangular graph exceeds its evaluation budget")

    for source in request.raw:
        _, remainder = _native.groebner_reduce_native(
            pivots, request.bindings, "lex", source, False)
        if not remainder.is_integer or remainder.exact_numerator() != 0:
            raise ValueError("triangular graph basis does not imply an original equation")

    fibers = []
    for scale, gen, factors in projections:
        roots = []
        for factor, _ in factors:
            # Coprime factors and their local indices enumerate distinct points.
            # Multiplicity in the projection does not duplicate a point.
            for index in range(factor.degree()):
                root = _make_root(CRootOf, factor, gen, index, False, False)
                roots.append(root if scale == 1 else scale * root)
        fibers.append(roots)

    # Each parameter choice has exactly one point above it. Evaluating every
    # dependent coordinate from the SAME choices preserves complex embeddings.
    result = []
    for roots in product(*fibers):
        point = [None] * len(pivots)
        for axis, root in zip(parameters, roots):
            point[axis] = root
        for axis, formula in formulas.items():
            value = Integer(0)
            for coefficient, terms in formula:
                term = coefficient
                for i, exponent in terms:
                    term *= point[i]**exponent
                value += term
            point[axis] = value
        result.append(tuple(point))
    budget[0] -= size
    budget[1] -= size * cost
    return result


def algebraic_points(request, pivots, blocks):
    """Intersect exact coordinate projections without choosing numerical pairs."""
    graph = _graph_points(request, pivots, blocks)
    if graph is not None:
        return graph
    try:
        return _real_points(request, pivots, blocks)
    except _NonrealProjection:
        # The root count established a mathematical domain boundary before
        # residual enumeration. Operational/budget failures are never retried.
        return _factor_fiber_points(request, pivots)


def _factor_fiber_points(request, pivots):
    """Partition a finite ideal by the coprime factors of one coordinate pivot."""
    from ._triangulated import _triangular_blocks

    selected = None
    for axis in reversed(range(len(pivots))):
        pivot = pivots[axis]
        if len(pivot.free_symbol_bindings) != 1:
            continue
        polynomial = _coordinate_polynomial(request, axis, pivot)
        factors, _ = _factor_data(polynomial)
        if len(factors) > 1 and (selected is None or len(factors) < len(selected[1])):
            selected = axis, factors
            if len(factors) == 2:
                break
    if selected is None:
        raise NotImplementedError("unresolved coupled fiber requires totally real coordinate projections")
    axis, factors = selected
    if len(factors) > 32 or len(request.raw) >= 64:
        raise ValueError("triangular fiber decomposition exceeds its factor or equation limit")

    # Every original point satisfies the pivot. Its coordinate is therefore
    # a root of exactly one of the distinct, verified coprime factors. Adding
    # each factor specializes the entire original ideal, including fibers
    # where an original leading coefficient vanishes.
    result = []
    budget = [256, 8192]
    for factor, _ in factors:
        equation = Integer(0)
        for coefficient in reversed(_native_coefficients(factor)):
            equation = equation * request.gens[axis] + _wrap(coefficient)
        component = SimpleNamespace(
            raw=[*request.raw, _native_expr(equation)],
            bindings=request.bindings,
            gens=request.gens,
        )
        request.unchanged()
        basis = _native.groebner_basis_native(component.raw, component.bindings, "lex")
        triangular = _triangular_blocks(basis, component.bindings)
        if triangular is None:
            continue
        component_pivots, blocks = triangular
        points = _graph_points(component, component_pivots, blocks, preserve_real=False, budget=budget)
        if points is None:
            raise NotImplementedError("unresolved coupled fiber requires totally real coordinate projections")
        result.extend(points)
    request.unchanged()
    return result


def _real_points(request, pivots, blocks):
    coordinates = [_coordinate_roots(request, i, pivot) for i, pivot in enumerate(pivots)]
    variables = [_native_expr(axis) for axis in request.gens]
    keys = [_surface_binding_key(binding) for binding in request.bindings]
    evaluations = 0

    def vanishes(equation, point):
        nonlocal evaluations
        evaluations += 1
        if evaluations > 8192:
            raise ValueError("algebraic triangular system exceeds its evaluation budget")
        start = len(variables) - len(point)
        rationals = [None] * start + [
            _native_expr(root) if values is None else None for root, values, _ in point]
        # This original-source, typed substitution has its own coefficient
        # identity check. It normalizes constant/zero inputs and removes all
        # rational coordinates before constructing an algebraic extension.
        source, _ = _native.polynomial_evaluate_native(
            equation, request.bindings, rationals, "QQ", True)
        active = {_surface_binding_key(b) for b in source.free_symbol_bindings}
        if not active:
            return source.exact_numerator() == 0
        bindings, polynomials, indices = [], [], []
        representatives = {}
        for axis, (_, values, key) in enumerate(point, start):
            if keys[axis] not in active:
                continue
            if key in representatives:
                # Identical defining polynomial and root index denote the
                # same embedding even when two coordinates use different axes.
                source = source.subs(variables[axis], representatives[key])
            else:
                representatives[key] = variables[axis]
                bindings.append(request.bindings[axis])
                polynomials.append(values)
                indices.append(key[1])
        if len(bindings) == 1:
            value = _native.evaluate_real_algebraic_native(
                source, bindings[0], polynomials[0], indices[0], 1)
        else:
            value = _native.evaluate_real_algebraic_expression_native(
                source, bindings, polynomials, indices, 1)
        if value is None:
            raise ValueError("algebraic triangular residual could not be decided")
        lower, upper = value.lower.exact_numerator(), value.upper.exact_numerator()
        if lower == 0 == upper:
            return True
        if lower > 0 or upper < 0:
            return False
        raise ValueError("algebraic triangular residual has indeterminate sign")

    suffixes = [()]
    for axis in reversed(range(len(variables))):
        next_suffixes = []
        for suffix in suffixes:
            for coordinate in coordinates[axis]:
                point = (coordinate, *suffix)
                if all(vanishes(equation, point) for equation in blocks[axis]):
                    if len(next_suffixes) == 256:
                        raise ValueError("algebraic triangular system exceeds its 256-point branch limit")
                    next_suffixes.append(point)
        suffixes = next_suffixes
    result = []
    for point in suffixes:
        if not all(vanishes(equation, point) for equation in request.raw):
            raise ValueError("an algebraic triangular solution fails an original equation")
        result.append(tuple(root for root, _, _ in point))
    return result
