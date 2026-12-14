"""Complete bounded real solving for rational Abs, Min and Max expressions.

Each absolute value contributes the disjoint cases ``argument >= 0`` and
``argument < 0``. Every case is sent, together with the original equation
or inequality, to the independently checked rational constraint engine.
An extremum selects its first winning operand, using strict comparisons with
earlier operands and non-strict comparisons with later operands. Every original
operand contributes a domain obligation, including nested losing operands.
Nested functions use the same case assignment throughout a branch.
Held arithmetic preserves poles under cancellation, zero factors and powers.
"""

from itertools import product

from ..core import (
    Abs, Add, Basic, Dummy, Eq, Expr, Function, Ge, Gt, Half, Integer, Le, Lt,
    Mul, Ne, NegativeOne, One, Pow, Symbol, Zero, _charge_nested_if_active,
    _native, _native_expr,
    _require_closed_function_class, _surface_binding_key, _symbol_binding, _wrap,
)
from ..sets import ConditionSet, EmptySet, FiniteSet, Reals, Set, Union
from ..functions.elementary.miscellaneous import Max, Min
from ._piecewise_real import _ABSENT, _Capture, _checked_domain, _restrict
from ._real_domain import _ATOMS, _Domain, _SET_TYPES, _is_exact, _slot
from .inequalities import _constraint_owners_unchanged, _lift_constraint_chart


_MAX_CASE_FUNCTIONS = 4
_MAX_CASES = 16
_MAX_REBUILT_NODES = 65_536
_RELATIONS = ((Eq, "=="), (Ne, "!="), (Lt, "<"), (Le, "<="),
              (Gt, ">"), (Ge, ">="))


class _AbsoluteCapture(_Capture):
    """Bind the retained Python tree to immutable, typed native operands."""

    def __init__(self):
        super().__init__()
        self.case_nodes = []
        self.case_sources = []
        self.case_count = 1

    def touch(self, depth):
        super().touch(depth)
        _charge_nested_if_active(1)

    def unchanged(self):
        _constraint_owners_unchanged()
        _require_closed_function_class(Abs)
        for tag, _ in self.case_nodes:
            if tag in ("Min", "Max"):
                _require_closed_function_class(Min if tag == "Min" else Max)
        super().unchanged()

    def symbol(self, value):
        super().symbol(value)
        native = _native_expr(value)
        if (not native.is_symbol or _surface_binding_key(native.symbol_binding)
                != _surface_binding_key(_symbol_binding(value))):
            raise ValueError("absolute-value source has inconsistent typed symbol assumptions")

    def read(self, source, depth=0):
        self.touch(depth)
        kind = type(source)
        if kind is int:
            source, kind = Integer(source), Integer
        native = _native_expr(source)
        if kind is _native.Expr:
            return self.read_native(native, depth)
        if kind is Symbol or kind is Dummy:
            self.symbol(source)
            return ("atom", native)
        if _is_exact(source, _ATOMS):
            self.basic(source)
            valid = (native.is_integer if kind in (Integer, Zero, One, NegativeOne)
                     else native.is_integer or native.is_rational)
            if not valid:
                raise ValueError("absolute-value scalar owner does not match its native value")
            fixed = {Zero: (0, 1), One: (1, 1), NegativeOne: (-1, 1), Half: (1, 2)}.get(kind)
            if fixed is not None and (native.exact_numerator(), native.exact_denominator()) != fixed:
                raise ValueError("absolute-value constant owner does not match its native value")
            return ("atom", native)
        if kind is Expr:
            self.basic(source)
            return self.read_native(native, depth)

        arithmetic = next((tag for cls, tag in ((Add, "Add"), (Mul, "Mul"),
                                                (Pow, "Pow")) if kind is cls), None)
        function = next((tag for cls, tag in ((Abs, "Abs"), (Min, "Min"),
                                              (Max, "Max")) if kind is cls), None)
        if arithmetic is not None or function is not None:
            retained = self.basic(source)
            owner = Function if function is not None else kind
            original = self.retain(source, owner, "_args")
            if original is not _ABSENT:
                retained.append(original)
            groups = []
            for children in retained:
                if children is _ABSENT or children is None:
                    continue
                if type(children) is not tuple or len(children) > 256:
                    raise ValueError("absolute-value source requires bounded retained argument tuples")
                if not any(children is previous for previous in groups):
                    groups.append(children)
            expected = native.args
            correct_owner = (native.func_name in ("Abs", "abs") if kind is Abs
                             else native.func_name == (function or arithmetic))
            if not correct_owner:
                raise ValueError("absolute-value source owner does not match its native operator")
            parsed = None
            for children in groups:
                # Check every spelling, including shadowed surface tuples,
                # before using any candidate or sign chart.
                current = tuple(_native_expr(child) for child in children)
                if (len(current) != len(expected)
                        or any(left != right for left, right in zip(current, expected))):
                    raise ValueError("absolute-value source does not match its retained arguments")
                values = tuple(self.read(child, depth + 1) for child in children)
                if parsed is None:
                    parsed = values
            if parsed is None:
                parsed = tuple(self.read_native(child, depth + 1) for child in expected)
            return self.node(native, parsed)

        # Closed nonrational sources remain conditional. Foreign functions
        # and scalar subclasses have already been refused by closed lowering.
        mro = type.__dict__["__mro__"].__get__(kind)
        if any(base is Basic for base in mro):
            self.basic(source)
            if any(base is Function for base in mro):
                children = self.retain(source, Function, "_args")
                if children is not _ABSENT:
                    if type(children) is not tuple or len(children) > 256:
                        raise ValueError("absolute-value source has malformed function arguments")
                    for child in children:
                        self.read(child, depth + 1)
        self.supported = False
        return self.read_native(native, depth)

    def read_native(self, native, depth):
        self.touch(depth)
        if native.is_symbol:
            self.symbol(_wrap(native))
            return ("atom", native)
        if native.is_integer or native.is_rational:
            return ("atom", native)
        children = native.args
        if len(children) > 256:
            raise ValueError("absolute-value source exceeds its arity bound")
        parsed = tuple(self.read_native(child, depth + 1) for child in children)
        return self.node(native, parsed)

    def node(self, native, children):
        tag = native.func_name
        absolute = tag in ("Abs", "abs") and len(children) == 1
        if absolute or tag in ("Min", "Max") and children:
            for index, previous in enumerate(self.case_sources):
                if native == previous:
                    return ("case", index)
            if len(self.case_nodes) == _MAX_CASE_FUNCTIONS:
                raise ValueError("exact real solving supports at most four distinct absolute values or extrema")
            count = 2 if absolute else len(children)
            if self.case_count * count > _MAX_CASES:
                raise ValueError("exact real solving supports at most sixteen complete cases")
            self.case_count *= count
            index = len(self.case_nodes)
            self.case_sources.append(native)
            self.case_nodes.append(("abs" if absolute else tag, children))
            return ("case", index)
        if tag in ("Add", "Mul"):
            return (tag, children)
        if tag == "Pow" and len(children) == 2 and native.args[1].is_integer:
            return (tag, children)
        self.supported = False
        return ("unsupported", native)


def _charge_branch(work, count=1):
    work[0] += count
    if work[0] > _MAX_REBUILT_NODES:
        raise ValueError("absolute-value/extrema solving exceeds its total branch-work envelope")
    _charge_nested_if_active(count)


def _rebuild(tree, choices, cases, work):
    _charge_branch(work)
    tag, value = tree
    if tag == "atom":
        return value
    if tag == "case":
        function, operands = cases[value]
        if function != "abs":
            return _rebuild(operands[choices[value]], choices, cases, work)
        argument = _rebuild(operands[0], choices, cases, work)
        if choices[value] > 0:
            return argument
        return _native.Mul(_native.py_integer(-1), argument, evaluate=False).as_expr()
    children = tuple(_rebuild(child, choices, cases, work) for child in value)
    if tag == "Add":
        return _native.Add(*children, evaluate=False).as_expr()
    if tag == "Mul":
        return _native.Mul(*children, evaluate=False).as_expr()
    if tag == "Pow":
        return _native.Pow(*children, evaluate=False).as_expr()
    raise ValueError("unsupported source reached an absolute-value branch")


def _verify_replacement(tree, candidate, choices, cases, work):
    """Check one substitution structurally without calling its constructor.

    This discharges only the branch identity: under the listed exact sign
    guards the rational candidate equals the original expression. Root
    completeness and the sign guards themselves belong to the native checker.
    """
    _charge_branch(work)
    if type(candidate) is not _native.Expr:
        raise ValueError("absolute-value branch is not an immutable native expression")
    tag, value = tree
    if tag == "atom":
        if candidate != value:
            raise ValueError("absolute-value branch disagrees with its original source")
        return
    children = candidate.args
    if tag == "case":
        function, operands = cases[value]
        if function != "abs":
            _verify_replacement(operands[choices[value]], candidate, choices, cases, work)
            return
        if choices[value] < 0:
            if (not candidate.is_mul or len(children) != 2 or not children[0].is_integer
                    or children[0].exact_numerator() != -1):
                raise ValueError("absolute-value branch lost its negative sign")
            candidate = children[1]
        _verify_replacement(operands[0], candidate, choices, cases, work)
        return
    if candidate.func_name != tag or len(children) != len(value):
        raise ValueError("absolute-value branch changed an original operator")
    for original, child in zip(value, children):
        _verify_replacement(original, child, choices, cases, work)


def _difference(left, right, work):
    _charge_branch(work, 3)
    return _native.Add(
        left, _native.Mul(_native.py_integer(-1), right, evaluate=False).as_expr(),
        evaluate=False,
    ).as_expr()


def _case_guards(cases, choices, work):
    guards, operations = [], []
    for index, (tag, operands) in enumerate(cases):
        values = tuple(_rebuild(tree, choices, cases, work) for tree in operands)
        winner = choices[index]
        if tag == "abs":
            guards.append(values[0])
            operations.append(">=" if winner > 0 else "<")
        elif len(values) == 1:
            # A held unary extremum can disappear under an outer winner or
            # arithmetic identity. Keep its original operand's full domain.
            _charge_branch(work, 2)
            guards.append(_native.Mul(_native.py_integer(0), values[0], evaluate=False).as_expr())
            operations.append(">=")
        else:
            for other, value in enumerate(values):
                if other == winner:
                    continue
                guards.append(_difference(values[winner], value, work))
                operations.append(("<" if other < winner else "<=") if tag == "Min"
                                  else (">" if other < winner else ">="))
    return guards, operations


def _verify_difference(left, right, candidate, choices, cases, work):
    """Check the exact ordered subtraction without using its constructor."""
    _charge_branch(work, 3)
    if type(candidate) is not _native.Expr or not candidate.is_add:
        raise ValueError("case constraint lost its original ordered difference")
    children = candidate.args
    if len(children) != 2 or not children[1].is_mul:
        raise ValueError("case constraint lost its original ordered difference")
    negative = children[1].args
    if (len(negative) != 2 or not negative[0].is_integer
            or negative[0].exact_numerator() != -1):
        raise ValueError("case constraint lost its original ordered difference")
    _verify_replacement(left, children[0], choices, cases, work)
    _verify_replacement(right, negative[1], choices, cases, work)


def _verify_guards(cases, choices, guards, operations, work):
    """Prove the complete first-winner partition, including losing domains.

    The native rational checker establishes only the supplied constraints.
    This independent pass binds every comparator and ordered operand to the
    original function; it does not call the guard or replacement generator.
    """
    if (type(guards) is not tuple or type(operations) is not tuple
            or any(type(operation) is not str for operation in operations)):
        raise ValueError("absolute-value/extrema guards require exact immutable operands and comparators")
    expected = sum(1 if tag == "abs" or len(operands) == 1 else len(operands) - 1
                   for tag, operands in cases)
    if len(guards) != expected or len(operations) != expected:
        raise ValueError("absolute-value/extrema guard coverage is incomplete")
    position = 0
    for index, (tag, operands) in enumerate(cases):
        winner = choices[index]
        if tag == "abs":
            expected_operation = ">=" if winner == 1 else "<"
            if operations[position] != expected_operation:
                raise ValueError("absolute-value guard changed its original comparator")
            _verify_replacement(operands[0], guards[position], choices, cases, work)
            position += 1
            continue
        if len(operands) == 1:
            _charge_branch(work, 2)
            candidate = guards[position]
            if type(candidate) is not _native.Expr or not candidate.is_mul:
                raise ValueError("unary extremum lost its operand domain guard")
            children = candidate.args
            if (operations[position] != ">=" or len(children) != 2
                    or not children[0].is_integer or children[0].exact_numerator() != 0):
                raise ValueError("unary extremum lost its operand domain guard")
            _verify_replacement(operands[0], children[1], choices, cases, work)
            position += 1
            continue
        for other, operand in enumerate(operands):
            if other == winner:
                continue
            if tag == "Min":
                expected_operation = "<=" if winner < other else "<"
            else:
                expected_operation = ">=" if winner < other else ">"
            if operations[position] != expected_operation:
                raise ValueError("extremum guard changed its original comparator")
            _verify_difference(operands[winner], operand, guards[position], choices, cases, work)
            position += 1


def solve_absolute_real(expression, variable, domain):
    """Complete bounded Abs/Min/Max equations on a closed real domain.

    Four distinct functions share at most sixteen complete case assignments.
    None selects another surface grammar. Unsupported expressions retain their
    original condition. Admitted solver/resource failures propagate; branches
    which happened to finish first cannot become partial answers.
    """
    if not (_is_exact(domain, _SET_TYPES) or type(domain) is Reals):
        return None
    operation = next((op for cls, op in _RELATIONS if type(expression) is cls), "==")
    capture = _AbsoluteCapture()
    sides = (capture.sides(expression) if any(type(expression) is cls for cls, _ in _RELATIONS)
             else (expression, Integer(0)))
    natives = tuple(_native_expr(side) for side in sides)
    present = [any(native.has_function_bounded(name) for name in ("Abs", "abs", "Min", "Max"))
               for native in natives]
    if not any(present):
        return None
    capture.unchanged()
    # Borrowed traversal bounds unsupported nodes before .args clones
    # children. Its grammar result is separate from this broader grammar.
    for native in natives:
        _native.real_constraint_source_preflight_native(native)
    trees = tuple(capture.read(side) for side in sides)
    source_symbols = tuple(capture.symbols)
    if variable is None:
        if len(source_symbols) > 1:
            raise ValueError("at least one solve variable is required")
        variable = source_symbols[0] if source_symbols else Dummy("_fsym_absolute_equation")
    if type(variable) is not Symbol and type(variable) is not Dummy:
        raise TypeError("absolute-value solving requires an exact Symbol")
    capture.symbol(variable)
    binding = _symbol_binding(variable)
    snapshot = _Domain(domain)
    if not snapshot.real:
        return None

    def unchanged():
        capture.unchanged()
        snapshot.unchanged()

    unchanged()
    if not capture.supported or any(symbol != variable for symbol in source_symbols):
        condition = (expression if any(type(expression) is cls for cls, _ in _RELATIONS)
                     else Eq(expression, 0, evaluate=False))
        result = ConditionSet(variable, condition, domain)
        unchanged()
        return result

    cases = tuple(capture.case_nodes)
    options = tuple((1, -1) if tag == "abs" else tuple(range(len(operands)))
                    for tag, operands in cases)
    results, work, verification_work, covered = [], [0], [0], set()
    for choices in product(*options):
        if (type(choices) is not tuple or len(choices) != len(cases)
                or any(type(choice) is not int
                       or (choice not in (1, -1) if tag == "abs"
                           else not 0 <= choice < len(operands))
                       for choice, (tag, operands) in zip(choices, cases))
                or choices in covered):
            raise ValueError("absolute-value branch coverage is malformed")
        covered.add(choices)
        generated = _case_guards(cases, choices, work)
        if (type(generated) is not tuple or len(generated) != 2
                or any(type(part) is not list and type(part) is not tuple for part in generated)):
            raise ValueError("absolute-value/extrema guards require exact concrete sequences")
        guard_count = sum(1 if tag == "abs" or len(operands) == 1 else len(operands) - 1
                          for tag, operands in cases)
        _charge_branch(work, 2 * guard_count)
        if any(len(part) != guard_count for part in generated):
            raise ValueError("absolute-value/extrema guard coverage is incomplete")
        guards, operations = (tuple(part) for part in generated)
        left, right = (_rebuild(tree, choices, cases, work) for tree in trees)
        residual = _difference(left, right, work)
        _verify_guards(cases, choices, guards, operations, verification_work)
        _verify_difference(trees[0], trees[1], residual, choices, cases, verification_work)
        unchanged()
        checked = _native.solve_real_rational_constraints_native(
            [*guards, residual], binding, [*operations, operation],
        )
        if checked is None:
            raise NotImplementedError("an admitted absolute-value branch could not be completed")
        branch = _lift_constraint_chart(checked, variable)
        unchanged()
        branch = _restrict(domain, branch)
        _checked_domain(branch)
        results.append(branch)
        unchanged()

    expected_count = 1
    for tag, operands in cases:
        expected_count *= 2 if tag == "abs" else len(operands)
    if len(covered) != expected_count:
        raise ValueError("absolute-value branch coverage is incomplete")
    if all(_is_exact(result, (EmptySet, FiniteSet)) for result in results):
        values = []
        for result in results:
            if type(result) is FiniteSet:
                native = _slot(Set, "_native_set").__get__(result, Set)
                values.extend(_wrap(value) for value in native.elements)
        result = FiniteSet(*values)
    else:
        result = Union(*results)
    _checked_domain(result)
    unchanged()
    return result
