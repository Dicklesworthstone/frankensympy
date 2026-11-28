"""Checked polynomial and rational system solvers (WS19)."""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple
from ..core import (
    Add,
    Dummy,
    Eq,
    Half,
    Integer,
    Mul,
    NegativeOne,
    One,
    Pow,
    Rational,
    Symbol,
    Zero,
    _lift_native_result,
    _native,
    _native_expr,
    _require_symbol,
    _symbol_binding,
)
from ..sets import EmptySet, FiniteSet, Set


def _polynomial_source(item, *, source_denominators=None):
    """Preserve the original exact surface until native system admission.

    In particular a held zero product or Eq must not erase an unsupported
    function, approximate atom, or undefined power before it is checked.
    """
    if type(item) is int:
        item = Integer(item)
    pending = [(item, 0)]
    visited = 0
    while pending:
        node, depth = pending.pop()
        visited += 1
        if visited > 4096 or depth > 64:
            raise ValueError("polynomial-system source exceeds its bounded envelope")
        kind = type(node)
        if kind in (Integer, Rational, Zero, One, NegativeOne, Half, Symbol, Dummy):
            continue
        if kind not in (Add, Mul, Pow, Eq):
            raise ValueError("polynomial systems require exact rational polynomial expressions")
        if kind is Eq and node is not item:
            raise ValueError("nested equations are not polynomial expressions")
        children = node.args
        if len(children) > 4096 - visited - len(pending):
            raise ValueError("polynomial-system source exceeds its bounded envelope")
        if (source_denominators is not None and kind is Pow and len(children) == 2
                and type(children[1]) in (Integer, Zero, One, NegativeOne)
                and children[1].p < 0):
            # A routing hint only: native admission still checks every original
            # source, including powers hidden behind an earlier nonlinear term.
            source_denominators[0] = True
        pending.extend((child, depth + 1) for child in children)
    if type(item) is Eq:
        item = Add(item.lhs, Mul(-1, item.rhs, evaluate=False), evaluate=False)
    return item


def _polynomial_system_inputs(seq, gens, *, source_denominators=None):
    """Bound source collection and preserve the caller's typed generator order."""
    if len(gens) == 1 and isinstance(gens[0], (list, tuple)):
        var_list = list(gens[0])
    elif gens:
        var_list = list(gens)
    else:
        var_list = []

    wrapped_eqs = []
    for item in seq:
        if len(wrapped_eqs) == 64:
            raise ValueError("polynomial systems support at most 64 equations")
        wrapped_eqs.append(_polynomial_source(
            item, source_denominators=source_denominators,
        ))

    if not var_list:
        all_syms = set()
        for eq in wrapped_eqs:
            all_syms.update(eq.free_symbols)

        def symbol_order(symbol):
            binding = _symbol_binding(symbol)
            return symbol.name, binding.name, binding.identity_hex

        var_list = sorted(all_syms, key=symbol_order)

    syms = [_require_symbol(v) for v in var_list]
    if len(syms) > 8 or len(set(syms)) != len(syms):
        raise ValueError("polynomial systems require at most eight distinct generators")
    return wrapped_eqs, syms


def _checked_polynomial_solutions(wrapped_eqs, syms, *, allow_families,
                                  source_candidates=False):
    """Lift one native outcome without restarting a failed algorithm's budget."""
    if not syms:
        # Validate constant sources through the same bounded native path.
        # Structural inequality with zero cannot decide a held identity, and
        # an undefined held constant must not masquerade as inconsistency.
        syms = [Dummy("_fsym_constant_system")]
        allow_families = False
    try:
        expressions = [_native_expr(eq) for eq in wrapped_eqs]
        bindings = [_symbol_binding(v) for v in syms]
        if source_candidates:
            result = _native.solve_source_system_candidates_native(expressions, bindings)
        else:
            result = _native.polynomial_system_solutions_native(
                expressions, bindings, allow_families,
            )
    except ValueError as e:
        msg = str(e)
        if "No solution" in msg:
            return []
        if "Infinite solutions" in msg:
            raise NotImplementedError(
                "this positive-dimensional system has no supported complete parameterization"
            ) from None
        raise
    if result.kind in ("finite", "family"):
        return [
            tuple(_lift_native_result(val, *wrapped_eqs, *syms) for val in sol)
            for sol in result.solutions
        ]
    if result.kind == "rational_family":
        parts = [(result.numerators, result.denominators, result.nonzero_conditions)]
    elif result.kind == "rational_families":
        count = len(result.family_numerators)
        if not 1 <= count <= 32 or len(result.family_denominators) != count or len(result.family_nonzero_conditions) != count:
            raise ValueError("rational component count does not match the checked union")
        parts = zip(result.family_numerators, result.family_denominators, result.family_nonzero_conditions)
    else:
        parts = None
    if parts is not None:
        return [_lift_rational_component(part, wrapped_eqs, syms) for part in parts]
    if result.kind not in ("real_shape", "real_rur", "algebraic_shape", "algebraic_rur"):
        raise ValueError("unrecognized native polynomial-system outcome")

    from ..polys.polytools import Poly
    from ..polys.rootoftools import real_roots

    def coefficients(values):
        return [_lift_native_result(value) for value in values]

    def horner(values, parameter):
        value = Integer(0)
        for coefficient in reversed(values):
            value = value * parameter + coefficient
        return value

    # The native coefficient identities prove both solution directions over
    # the complex numbers, including inverse shear and localization. They do
    # not turn the accompanying real-root receipt into complex isolation.
    # Lift every coordinate at the SAME eliminant root so coupled embeddings
    # cannot be replaced by an unrelated Cartesian product of coordinates.
    original_shape = result.kind in ("real_shape", "algebraic_shape")
    parameter = syms[-1] if original_shape else Dummy("_fsym_rur_parameter")
    eliminant = Poly(horner(coefficients(result.eliminant), parameter), parameter)
    if result.kind in ("algebraic_shape", "algebraic_rur"):
        roots = _complete_algebraic_indices(eliminant, result.multiplicities)
    else:
        real = real_roots(eliminant, multiple=False, radicals=False)
        if [int(multiplicity) for _, multiplicity in real] != list(result.multiplicities):
            raise ValueError("algebraic root lifting disagrees with the checked complete root set")
        roots = [root for root, _ in real]
    coordinates = [coefficients(values) for values in result.coordinates]
    if len(coordinates) != len(syms):
        raise ValueError("algebraic coordinate count does not match the checked system")
    return [tuple(horner(values, root) for values in coordinates) for root in roots]


def _complete_algebraic_indices(eliminant, real_multiplicities):
    """Enumerate all distinct factor roots without numerical root selection.

    The native factor-association checker verifies the original monic product,
    multiplicities, square-freeness and pairwise coprimality before returning
    its ordered real-root associations. Each degree-d factor then contributes
    exactly its d local indices, including all nonreal conjugates. Repeated
    factors never duplicate a solution tuple. Complex entries follow stable
    factor/local-index order; this does not certify their numerical ordering
    or their complex evaluation.
    """
    from ..polys.rootoftools import CRootOf, _factor_data, _make_root, _native_coefficients

    factors, real = _factor_data(eliminant)
    if [multiplicity for _, _, multiplicity in real] != list(real_multiplicities):
        raise ValueError("algebraic lifting changed the independently checked real-root multiplicities")
    degree = len(_native_coefficients(eliminant)) - 1
    degrees = [len(_native_coefficients(factor)) - 1 for factor, _ in factors]
    if not 1 <= degree <= 64 or not degrees or any(d < 1 for d in degrees):
        raise ValueError("algebraic system eliminant exceeds its bounded degree")
    if sum(d * int(multiplicity) for d, (_, multiplicity) in zip(degrees, factors)) != degree:
        raise ValueError("algebraic factors do not cover the full eliminant degree")
    real_counts = [0] * len(factors)
    roots = []
    for factor, local, _ in real:
        if not 0 <= factor < len(factors) or local != real_counts[factor] or local >= degrees[factor]:
            raise ValueError("algebraic lifting has an invalid real factor index")
        roots.append(_make_root(CRootOf, factors[factor][0], eliminant.gen, local, False, True))
        real_counts[factor] += 1
    for (factor, _), count, factor_degree in zip(factors, real_counts, degrees):
        for local in range(count, factor_degree):
            roots.append(_make_root(CRootOf, factor, eliminant.gen, local, False, False))
    if len(roots) != sum(degrees):
        raise ValueError("algebraic root indices do not cover every distinct solution")
    return roots


def _lift_rational_component(parts, wrapped_eqs, syms):
    """Preserve each checked component's parameter domain independently."""
    raw_numerators, raw_denominators, raw_conditions = parts
    numerators = [_lift_native_result(value, *wrapped_eqs, *syms) for value in raw_numerators]
    denominators = [_lift_native_result(value, *wrapped_eqs, *syms) for value in raw_denominators]
    conditions = [_lift_native_result(value, *wrapped_eqs, *syms) for value in raw_conditions]
    if len(numerators) != len(syms) or len(denominators) != len(syms):
        raise ValueError("rational coordinate count does not match the checked system")
    used_conditions = set()
    values = []
    for numerator, denominator in zip(numerators, denominators):
        if denominator == Integer(1):
            values.append(numerator)
            continue
        if denominator.free_symbols:
            if denominator not in conditions:
                raise ValueError("rational coordinate lost its checked nonzero condition")
            used_conditions.add(denominator)
        else:
            # Exact nonzero constant denominators have no parameter
            # exclusion and can use the ordinary canonical constructor.
            values.append(numerator / denominator)
            continue
        # Normal evaluation may cancel a denominator. Keep it explicitly
        # in the tuple, whose parameter domain excludes its zeros.
        inverse = Pow(denominator, -1, evaluate=False)
        values.append(inverse if numerator == Integer(1) else Mul(numerator, inverse, evaluate=False))
    if used_conditions != set(conditions):
        raise ValueError("positive-dimensional rational family has parameter exclusions not represented in tuple coordinates")
    return tuple(values)


def solve_poly_system(
    seq: Iterable[Any], *gens: Any
) -> Optional[List[Tuple[Any, ...]]]:
    """Return complete finite solutions of exact rational polynomial systems.

    Tuples follow the supplied generator order; ``None`` denotes an established
    empty set. Explicit root formulas are preferred. Bounded higher-degree
    systems use every exact indexed algebraic root of a checked original-coordinate
    or separating-linear-form representation, including nonreal conjugates.
    Unsupported, positive-dimensional and undecidable systems raise rather than
    returning an empty or partial answer.
    """
    wrapped_eqs, syms = _polynomial_system_inputs(seq, gens)
    return _checked_polynomial_solutions(wrapped_eqs, syms, allow_families=False) or None


def solve_triangulated(polys, *gens, **args):
    """Solve a zero-dimensional rational system in its requested ground field.

    A checked lexicographic Groebner basis supplies degree-preserving pivots
    for each fiber. All rational roots of each pivot are tried, and each
    surviving tuple is verified against the original equations. Coordinates
    follow the requested generator order. With extension=True, exact indexed
    roots cover separated coordinate bases over the complex numbers and coupled
    systems whose coordinate eliminants have only real roots. A coupled nonreal
    projection or inconclusive exact residual refuses the full set.
    """
    from ._triangulated import solve_triangular

    return solve_triangular(polys, gens, args)


def _solve_source_system(seq, *gens, allow_families=False):
    """Generate solve candidates without erasing original source admission.

    Rational original sources keep the finite numerator-candidate lane owned
    by solve's original-domain filter and check=False policy. Underdetermined
    polynomial collections can additionally request complete checked graph
    families in the supported public parameterization. No failed dispatch
    restarts another solver, and solve_poly_system keeps its finite contract.
    """
    source_denominators = [False]
    wrapped_eqs, syms = _polynomial_system_inputs(
        seq, gens, source_denominators=source_denominators,
    )
    # Classify only after the complete original collection has been admitted.
    # In particular, a reciprocal hidden inside an Eq, zero product or zeroth
    # power cannot enter the polynomial-family lane and lose its source guard.
    if (allow_families and not source_denominators[0]
            and 0 < len(wrapped_eqs) < len(syms)):
        from ._solve_families import solve_polynomial_families

        return solve_polynomial_families(wrapped_eqs, syms, seq)
    return _checked_polynomial_solutions(
        wrapped_eqs, syms, allow_families=False,
        source_candidates=source_denominators[0],
    ) or None


def nonlinsolve(system: Iterable[Any], *symbols: Any) -> Set:
    """Solve exact polynomial and supported rational systems as tuple sets.

    Affine, polynomial and recognized rational graph systems include complete
    families parameterized by the supplied free symbols. Complete finite
    algebraic subsystems are crossed with the original coordinates absent from
    their equations, retaining every real and complex conjugate. Rational coordinates
    retain their denominator exclusions; their completeness check rules out
    omitted exceptional fibers. Checked factor splits also return complete
    unions of polynomial and rational families, preserving each component's
    parameter exclusions independently. Finite systems use explicit roots
    or checked algebraic univariate representations containing every complex
    eliminant root. Rational source
    equations retain every original denominator exclusion through checked
    localization and complete projection back to the original coordinates.
    Their families use only original free symbols, with every required
    parameter exclusion represented by a held coordinate denominator.
    A family whose remaining conditions cannot be represented by tuple
    coordinates, or a union with any unsupported component, raises explicitly.
    """
    wrapped_eqs, syms = _polynomial_system_inputs(system, symbols)
    sols = _checked_polynomial_solutions(wrapped_eqs, syms, allow_families=True)
    if not sols:
        return EmptySet()
    from ..core import Tuple as SymTuple

    return FiniteSet(*(SymTuple(*solution) for solution in sols))


__all__ = [
    "nonlinsolve",
    "solve_poly_system",
    "solve_triangulated",
]
