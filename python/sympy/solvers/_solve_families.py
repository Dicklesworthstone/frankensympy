"""Bounded public presentation of independently checked polynomial families.

The native component solver owns membership and completeness. This module
retains the original sources and only admits its charts when their parameter
choice matches the bounded public solve profile. In particular, it never
substitutes a different polynomial chart for a requested radical family, or
drops a component to imitate an incomplete generic chart.
"""

from types import BuiltinFunctionType, MemberDescriptorType

from ..core import (
    Add, Basic, Eq, Mul, Relational, _active_callback_session,
    _charge_nested_if_active, _expr_node_count, _keep_coeff, _lift_native_result,
    _native, _native_expr, _surface_binding_key,
)
from ..polys import _coefficient_queries as queries
from ..polys import _finitefield as retained
from ..utilities.iterables import default_sort_key

_MAX_WORK = 262_144
_MAX_ROWS = 32
_VALUE = Basic.__dict__["_value"]
_SIDES = Relational.__dict__["_relational_sides"]
_FACTOR = _native.poly_factor_multivariate_native


def _require_factor_interface():
    current = vars(_native).get("poly_factor_multivariate_native")
    if (current is not _FACTOR or type(current) is not BuiltinFunctionType
            or current.__self__ is not _native
            or current.__name__ != "poly_factor_multivariate_native"):
        raise TypeError("solve families require the original native factor interface")


def _factor_proposal(value, bindings):
    """Keep native proposal generation separate from coefficient admission."""
    _require_factor_interface()
    result = _FACTOR(value, bindings)
    _require_factor_interface()
    return result


class _SolveFamilyRows(list):
    """Complete candidate rows, with source ownership retained until formatting."""

    def __init__(self, request, originals):
        super().__init__()
        if type(originals) not in (list, tuple) or len(originals) > 64:
            raise TypeError("solve families require a bounded built-in source collection")
        self.request = request
        self.originals = originals
        self.items = tuple(originals)
        self.equalities = []
        self.remaining = _MAX_WORK
        self.factor_used = False
        if (type(_SIDES) is not MemberDescriptorType
                or _SIDES.__objclass__ is not Relational
                or _SIDES.__name__ != "_relational_sides"):
            raise TypeError("solve families require original equation storage")
        original_bodies = []
        for source in self.items:
            if type(source) is Eq:
                sides = _SIDES.__get__(source, Relational)
                if type(sides) is not tuple or len(sides) != 2:
                    raise ValueError("solve family equation lost its original sides")
                self.equalities.append((source, sides, _VALUE.__get__(source, Basic)))
                original_bodies.extend(sides)
            else:
                original_bodies.append(source)
        # Equality conversion must not detach mutable original sides or their
        # held descendants from the source guard.
        self.original_state = retained._Retained(original_bodies, request.gens)
        self.original_state.snapshot.inputs()
        for source, equation in zip(self.items, request.raw):
            if type(source) is Eq:
                lhs, rhs = _SIDES.__get__(source, Relational)
                expected = Add(lhs, Mul(-1, rhs, evaluate=False), evaluate=False)
                if _native_expr(expected) != equation:
                    raise ValueError("solve family equation conversion changed its original source")
        snapshots = (request.snapshot, self.original_state.snapshot)
        self.guard_cost = (
            sum(len(snapshot.slots) for snapshot in snapshots)
            + len(self.items) + 3 * len(self.equalities)
            + sum(len(previous) + 1 for snapshot in snapshots
                  for _, previous in snapshot.dictionaries) + 1
        )

    def charge(self, amount=1):
        if amount < 0 or amount > self.remaining:
            raise ValueError("solve family presentation exceeds its cumulative work limit")
        self.remaining -= amount
        _charge_nested_if_active(max(1, amount))

    def unchanged(self):
        self.charge(self.guard_cost)
        queries._interfaces(native=False)
        if self.factor_used:
            _require_factor_interface()
        if len(self.originals) != len(self.items) or any(
                current is not previous for current, previous in zip(self.originals, self.items)):
            raise RuntimeError("solve family source collection changed during evaluation")
        if (Basic.__dict__.get("_value") is not _VALUE
                or Relational.__dict__.get("_relational_sides") is not _SIDES):
            raise RuntimeError("solve family equation storage changed during evaluation")
        for source, sides, native in self.equalities:
            if (_SIDES.__get__(source, Relational) is not sides
                    or _VALUE.__get__(source, Basic) is not native):
                raise RuntimeError("solve family original equation changed during evaluation")
        self.original_state.unchanged()
        self.request.unchanged()

    def finish(self, rows, variables, *, as_dict, as_set, ordered_symbols):
        """Omit free-coordinate assignments and sort mappings before tuple lift."""
        self.unchanged()
        if not rows:
            return (variables, set()) if as_set and not as_dict else []
        self.charge(len(rows) * (len(variables) + 1))
        positions = sorted(range(len(variables)), key=lambda index: default_sort_key(variables[index]))
        mappings = []
        for row in rows:
            if len(row) != len(variables):
                raise ValueError("solve family output changed its coordinate count")
            mappings.append({
                variables[index]: row[index] for index in positions
                if row[index] is not variables[index]
            })
        mappings = [mapping for mapping in mappings if mapping]
        if as_set and not as_dict:
            keys = variables if ordered_symbols else sorted(
                {key for mapping in mappings for key in mapping}, key=default_sort_key,
            )
            result = (keys, {tuple(mapping.get(key, key) for key in keys) for mapping in mappings})
        else:
            mappings.sort(key=default_sort_key)
            result = mappings if as_dict or not ordered_symbols else [
                tuple(mapping.get(variable, variable) for variable in variables)
                for mapping in mappings
            ]
        self.unchanged()
        return result


def _components(supports, width, work):
    """Connected original equation supports, in typed coordinate positions."""
    # Existing groups are pairwise disjoint. Joining a later group cannot
    # create a new intersection with an earlier disjoint group.
    groups = []
    for support in supports:
        work.charge(width + 1)
        if not support:
            continue
        joined, count = set(support), 1
        remaining = []
        for axes, equations in groups:
            if joined & axes:
                joined.update(axes)
                count += equations
            else:
                remaining.append((axes, equations))
        remaining.append((joined, count))
        groups = remaining
    return groups


def _admit_parameter_choices(rows, supports, keys, canonical_order, work):
    """Refuse a chart requiring a different visible elimination parameter.

    Dependent coordinates may use only later canonical parameters. A coupled
    union must retain the same solved coordinates in every branch; independent
    one-equation components can also return their coordinate-axis branches.
    These are presentation restrictions, not mathematical acceptance tests.
    """
    rank = {index: position for position, index in enumerate(canonical_order)}
    positions = {key: index for index, key in enumerate(keys)}
    assigned = []
    has_parameters = False
    for row in rows:
        if len(row) != len(keys):
            raise ValueError("checked solve family has an invalid coordinate count")
        chosen = set()
        for index, value in enumerate(row):
            work.charge(_expr_node_count(value, 4096) + 1)
            dependencies = set()
            for binding in _native_expr(value).free_symbol_bindings:
                key = _surface_binding_key(binding)
                if key not in positions:
                    raise ValueError("checked solve family introduced a foreign parameter")
                dependencies.add(positions[key])
            if value is work.request.gens[index]:
                has_parameters = True
                continue
            chosen.add(index)
            if any(rank[parameter] <= rank[index] for parameter in dependencies):
                raise NotImplementedError(
                    "solve does not yet support this family's canonical parameterization"
                )
        assigned.append(chosen)
    if not has_parameters:
        return
    for axes, equation_count in _components(supports, len(keys), work):
        if equation_count > 1:
            choices = {frozenset(chosen & axes) for chosen in assigned}
            if len(choices) != 1:
                raise NotImplementedError(
                    "solve does not yet support this coupled union's parameterization"
                )


def _factored_coordinates(rows, canonical_order, work):
    """Keep the profile's factored polynomial values with a checked identity.

    This is presentation of already complete native coordinates. The existing
    bounded factor generator proposes a product; a separate original-source
    coefficient projection checks every term before that product is lifted.
    A factorization failure is terminal and never retries another algorithm.
    Rational coordinates keep their existing held denominator domains.
    """
    request = work.request
    bindings = [request.bindings[index] for index in canonical_order]
    session = _active_callback_session()
    cache = {}

    def project(value):
        terms = queries._project(value, request.bindings, "QQ", "lex", session)
        if len(terms) > 256:
            raise NotImplementedError("factored solve coordinates exceed their 256-term bound")
        degree = 0
        for powers, coefficient in terms:
            height = max(abs(coefficient.exact_numerator()).bit_length(),
                         coefficient.exact_denominator().bit_length())
            degree = max(degree, sum(powers))
            work.charge(sum(powers) + height + len(powers) + 1)
            if degree > 64 or height > 1024:
                raise NotImplementedError("factored solve coordinates exceed their degree or coefficient bound")
        return terms, degree

    def coordinate(value):
        raw = _native_expr(value)
        if type(value) is not Add or not raw.free_symbol_bindings:
            return value
        if raw in cache:
            work.charge()
            return cache[raw]
        original, degree = project(raw)
        work.unchanged()
        work.factor_used = True
        proposal = _factor_proposal(raw, bindings)
        work.unchanged()
        if type(proposal) is not tuple or len(proposal) != 2:
            raise ValueError("invalid polynomial-coordinate factor proposal")
        scale, factors = proposal
        if (type(scale) is not _native.Expr or type(factors) is not list):
            raise ValueError("invalid polynomial-coordinate factor proposal")
        if (not (scale.is_integer or scale.is_rational) or not 1 <= len(factors) <= 64
                or max(abs(scale.exact_numerator()).bit_length(),
                       scale.exact_denominator().bit_length()) > 1024):
            raise ValueError("invalid polynomial-coordinate factor proposal")
        pieces = []
        total_degree = 0
        for pair in factors:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("invalid polynomial-coordinate factor proposal")
            factor, multiplicity = pair
            if (type(factor) is not _native.Expr or type(multiplicity) is not int
                    or not 1 <= multiplicity <= 64):
                raise ValueError("invalid polynomial-coordinate factor multiplicity")
            _, factor_degree = project(factor)
            total_degree += factor_degree * multiplicity
            if factor_degree == 0 or total_degree > degree:
                raise ValueError("polynomial-coordinate factors changed the original degree")
            lifted = _lift_native_result(factor, *request.context)
            work.charge(_expr_node_count(lifted, 4096) + multiplicity)
            pieces.append(lifted if multiplicity == 1 else lifted**multiplicity)
        result = _keep_coeff(_lift_native_result(scale), Mul(*pieces))
        reconstructed, _ = project(_native_expr(result))
        if reconstructed != original:
            raise ValueError("polynomial-coordinate factor product changed an original coefficient")
        work.unchanged()
        cache[raw] = result
        return result

    return [tuple(coordinate(value) for value in row) for row in rows]


def solve_polynomial_families(equations, variables, originals):
    """Use one checked native dispatch, then restore the requested coordinates."""
    from .polysys import _checked_polynomial_solutions

    if _active_callback_session() is not None:
        # These existing generator interfaces own intrinsic bounds but do not
        # debit a caller's callback ledger. Never escape it with fresh work.
        raise NotImplementedError("solve polynomial families require standalone checked evaluation")
    queries._interfaces(native=False)
    request = retained._Request(equations, variables)
    queries._check_dummies(request)
    work = _SolveFamilyRows(request, originals)
    work.unchanged()
    keys = [_surface_binding_key(binding) for binding in request.bindings]
    positions = {key: index for index, key in enumerate(keys)}
    sort_keys = [default_sort_key(variable) for variable in request.gens]
    if len(set(sort_keys)) != len(sort_keys):
        raise NotImplementedError(
            "solve families require an unambiguous canonical order of typed coordinates"
        )
    order = sorted(range(len(variables)), key=sort_keys.__getitem__)
    supports = []
    for source in request.raw:
        work.charge(len(variables) + 1)
        support = set()
        for binding in source.free_symbol_bindings:
            key = _surface_binding_key(binding)
            if key not in positions:
                raise ValueError("solve family source contains an undeclared coordinate")
            support.add(positions[key])
        supports.append(support)
    work.unchanged()
    canonical = [request.gens[index] for index in order]
    rows = _checked_polynomial_solutions(equations, canonical, allow_families=True)
    work.unchanged()
    if len(rows) > _MAX_ROWS:
        raise ValueError("solve family presentation exceeds its 32-component limit")
    work.charge(len(rows) * (len(variables) + 1))
    if any(len(row) != len(variables) for row in rows):
        raise ValueError("checked solve family has an invalid coordinate count")
    inverse = [order.index(index) for index in range(len(order))]
    restored = [tuple(row[index] for index in inverse) for row in rows]
    _admit_parameter_choices(restored, supports, keys, order, work)
    work.extend(_factored_coordinates(restored, order, work))
    work.unchanged()
    return work
