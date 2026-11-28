"""Bounded, source-preserving refinement under explicit assumptions.

The signed assumptions engine decides predicates. This module applies those
answers to exact built-in expressions and ordered Piecewise branches. Unknown
conditions stay symbolic; a Python class name alone grants no mathematical
handler. Explicitly registered user handlers run as supervised fresh effects.
"""

from __future__ import annotations

import contextlib
from typing import Any

from ..core import (
    Abs, Add, Basic, Dummy, Function, Mul, Pow, Relational, S, Symbol, Tuple,
    _active_callback_session, _charge_nested_if_active, _is_closed_function_class,
    _require_closed_function_class, supervised_callback_session, sympify,
)
from ..core._function_capabilities import _owner_matches, _owner_record
from ..core._opaque_arithmetic import _children, _subclass, stored_args
from ..functions.elementary.complexes import im, re, sign
from ..functions.elementary.piecewise import Piecewise, _require_fold_owners
from ..logic.boolalg import (
    BooleanFalse, BooleanFunction, BooleanTrue, _BOOLEAN_FUNCTIONS, false, true,
)
from .assume import AppliedPredicate, Predicate
from .ask import AssumptionsContext, global_assumptions
from ._query import (
    QueryProblem, UnsupportedAssumptions, _MAX_DEPTH as _QUERY_MAX_DEPTH,
    _PROPERTY_PREDICATES, prepare_problem,
)


_MAX_NODES = 16_384
_MAX_DEPTH = 64
_MAX_GUARD_WORK = 8_000_000
_DOMAIN_NAMES = frozenset({
    "ZZ", "Z", "INTEGER", "QQ", "Q", "RATIONAL", "RR", "R", "REAL",
    "CC", "C", "COMPLEX", "EX", "EXPR",
})
_NAME = type.__dict__["__name__"]
_BOOLEAN_ARGS = BooleanFunction.__dict__["_args"]
_RELATIONAL_ARGS = Relational.__dict__["args"]
_PIECEWISE_PAIRS = Piecewise.__dict__["_piecewise_branches"]
_PREDICATE = AppliedPredicate.__dict__["_predicate"]
_PREDICATE_EXPR = AppliedPredicate.__dict__["_expr"]
_PREDICATE_NAME = Predicate.__dict__["_name"]
_MISSING = object()
_BASIC_SLOTS = tuple(Basic.__dict__[name] for name in ("_value", "_surface_args", "_struct_args"))
_FUNCTION_ARGS = Function.__dict__["_args"]
_RELATIONAL_SIDES = Relational.__dict__["_relational_sides"]
_SYMBOL_ASSUMPTIONS = Symbol.__dict__["_assumptions"]
_CONTEXT_NAMESPACE = AssumptionsContext.__dict__["__dict__"]
_DUMMY_SLOTS = tuple(Dummy.__dict__[name] for name in ("_dummy_name", "_dummy_number"))
_ARITHMETIC_ARGS = tuple((cls, cls.__dict__["_args"]) for cls in (Add, Mul, Pow))
_MRO = type.__dict__["__mro__"]
_NAMESPACE = type.__dict__["__dict__"]
_PREDICATE_OWNERS = tuple((cls, _MRO.__get__(cls), _owner_record(cls))
                          for cls in (Predicate, AppliedPredicate))
_PREDICATE_SLOTS = (
    (Predicate, "_name", _PREDICATE_NAME),
    (AppliedPredicate, "_predicate", _PREDICATE),
    (AppliedPredicate, "_expr", _PREDICATE_EXPR),
)
_PREDICATE_OWNER_COST = len(_PREDICATE_SLOTS) + sum(
    len(parents) + len(record[1]) + sum(len(tokens) for _, tokens in record[1])
    for _, parents, record in _PREDICATE_OWNERS
)


def _require_predicate_owners():
    for owner, parents, record in _PREDICATE_OWNERS:
        current = _MRO.__get__(owner)
        if (len(current) != len(parents)
                or any(a is not b for a, b in zip(current, parents))
                or not _owner_matches(owner, record)):
            raise NotImplementedError("refinement requires original predicate owners")
    if any(_NAMESPACE.__get__(owner).get(name) is not descriptor
           for owner, name, descriptor in _PREDICATE_SLOTS):
        raise NotImplementedError("refinement requires original predicate descriptors")


def refine_abs(expr: Any, assumptions: Any = True) -> Any:
    """Refine the absolute value of an admitted built-in expression."""
    return _run(expr, assumptions, "Abs")


def refine_pow(expr: Any, assumptions: Any = True) -> Any:
    """Refine parity powers and principal square roots of real squares."""
    return _run(expr, assumptions, "Pow")


def refine_sign(expr: Any, assumptions: Any = True) -> Any:
    """Refine a sign from a definite positive, negative or zero fact."""
    return _run(expr, assumptions, "sign")


def refine_re(expr: Any, assumptions: Any = True) -> Any:
    """Refine a real part from a definite real or imaginary fact."""
    return _run(expr, assumptions, "re")


def refine_im(expr: Any, assumptions: Any = True) -> Any:
    """Refine an imaginary part from a definite real or imaginary fact."""
    return _run(expr, assumptions, "im")


_DEFAULT_HANDLERS = (
    ("Abs", Abs, refine_abs, "absolute"),
    ("Pow", Pow, refine_pow, "power"),
    ("sign", sign, refine_sign, "signed"),
    ("re", re, refine_re, "real_part"),
    ("im", im, refine_im, "imaginary_part"),
)
_REFINE_HANDLERS: dict[str, Any] = {
    name: handler for name, _, handler, _ in _DEFAULT_HANDLERS
}


def register_handler(name: str, handler: Any) -> None:
    """Register an explicit user handler, including a built-in override."""
    if type(name) is not str or not name or len(name) > 256:
        raise TypeError("a refinement handler needs a bounded nonempty class name")
    if not callable(handler):
        raise TypeError("a refinement handler must be callable")
    _REFINE_HANDLERS[name] = handler


def remove_handler(name: str) -> None:
    """Remove a registered handler; this also disables a default handler."""
    if type(name) is not str:
        raise TypeError("a refinement handler name must be a string")
    _REFINE_HANDLERS.pop(name, None)


def _is_boolean_function(cls):
    return any(cls is builtin for builtin in _BOOLEAN_FUNCTIONS)


def _relational_classes():
    from ..core import Eq, Ge, Gt, Le, Lt, Ne

    return Eq, Ne, Lt, Le, Gt, Ge


def _is_relational(cls):
    return any(cls is builtin for builtin in _relational_classes())


def _predicate_parts(node):
    predicate = _PREDICATE.__get__(node, AppliedPredicate)
    if type(predicate) is not Predicate:
        raise UnsupportedAssumptions
    name = _PREDICATE_NAME.__get__(predicate, Predicate)
    if type(name) is not str:
        raise UnsupportedAssumptions
    return _PREDICATE_EXPR.__get__(node, AppliedPredicate), name


def _pairs(node):
    try:
        pairs = _PIECEWISE_PAIRS.__get__(node, Piecewise)
    except AttributeError:
        # A native-only Piecewise has no retained owners. Its original,
        # capability-checked getter may lift only its closed native children.
        branches = Piecewise.__dict__["args"].__get__(node, Piecewise)
        pairs = tuple((branch.expr, branch.cond) for branch in branches)
    if (type(pairs) is not tuple or len(pairs) > _MAX_NODES
            or any(type(pair) is not tuple or len(pair) != 2 for pair in pairs)):
        raise ValueError("Piecewise refinement requires bounded expression/condition pairs")
    return pairs


def _source_children(node):
    """Read owned storage without consulting an opaque object's properties."""
    cls = type(node)
    if cls is Piecewise:
        return tuple(child for pair in _pairs(node) for child in pair)
    if _is_boolean_function(cls):
        children = _BOOLEAN_ARGS.__get__(node, BooleanFunction)
    elif _is_relational(cls):
        children = _RELATIONAL_ARGS.__get__(node, Relational)
        if type(children) is not tuple or len(children) != 2:
            raise ValueError("relational refinement requires exactly two operands")
    elif cls is AppliedPredicate:
        return (_PREDICATE.__get__(node, AppliedPredicate),
                _PREDICATE_EXPR.__get__(node, AppliedPredicate))
    elif cls is Predicate or cls is BooleanTrue or cls is BooleanFalse:
        return ()
    elif cls is Add or cls is Mul or cls is Pow or cls is Tuple or _is_closed_function_class(cls):
        children = _children(node)
    elif _subclass(cls, Basic):
        # Opaque children are validated, but are not interpreted or rebuilt.
        children = stored_args(node) or ()
    else:
        return ()
    if type(children) is not tuple:
        raise ValueError("refinement requires bounded immutable source arguments")
    if len(children) > _MAX_NODES:
        raise ValueError("refinement exceeds its source work/depth limit")
    if cls is Pow and len(children) != 2:
        raise ValueError("power refinement requires exactly two operands")
    return children


def _bounded_nodes(root):
    """Preflight every retained branch, including branches later discarded."""
    pending = [(root, 0, False)]
    active = set()
    count = 0
    while pending:
        node, depth, leaving = pending.pop()
        identity = id(node)
        if leaving:
            active.remove(identity)
            continue
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("refinement exceeds its source work/depth limit")
        if identity in active:
            raise ValueError("cyclic refinement source")
        children = _source_children(node)
        if len(children) > _MAX_NODES - count - len(pending):
            raise ValueError("refinement exceeds its source work/depth limit")
        if children:
            active.add(identity)
            pending.append((node, depth, True))
            pending.extend((child, depth + 1, False) for child in reversed(children))
    return count


def _slot_value(descriptor, node):
    try:
        return descriptor.__get__(node, type(node))
    except AttributeError:
        return _MISSING


def _context_domains(context):
    namespace = _CONTEXT_NAMESPACE.__get__(context, AssumptionsContext)
    domains = dict.get(namespace, "_domains", ())
    if type(domains) is not tuple or tuple.__len__(domains) > 128:
        raise ValueError("refinement requires bounded canonical assumptions domains")
    for declaration in domains:
        if type(declaration) is not tuple or tuple.__len__(declaration) != 2:
            raise ValueError("refinement requires canonical assumptions domain pairs")
        symbol, domain = declaration
        if (type(symbol) is not Symbol and type(symbol) is not Dummy
                or type(domain) is not str or len(domain) > 8
                or not str.isascii(domain) or str.upper(domain) not in _DOMAIN_NAMES):
            raise ValueError("refinement requires canonical typed assumptions domains")
    return namespace, domains


class _SourceSnapshot:
    """Retain original storage owners across every reentrant budget charge."""

    def __init__(self, roots):
        self.records = []
        self.guard_remaining = _MAX_GUARD_WORK
        self.containers = []
        self.declarations = []
        self.contexts = []
        pending = [(root, 0, False) for root in roots]
        active, seen = set(), set()
        count = 0
        while pending:
            node, depth, leaving = pending.pop()
            identity = id(node)
            if leaving:
                active.remove(identity)
                seen.add(identity)
                continue
            count += 1
            if count > _MAX_NODES or depth > _MAX_DEPTH:
                raise ValueError("refinement exceeds its source work/depth limit")
            if identity in active:
                raise ValueError("cyclic refinement source")
            if identity in seen:
                continue
            cls = type(node)
            slots = []
            if _subclass(cls, Basic):
                slots.extend(_BASIC_SLOTS)
                if _subclass(cls, Function):
                    slots.append(_FUNCTION_ARGS)
                if _is_relational(cls):
                    slots.append(_RELATIONAL_SIDES)
                slots.extend(slot for owner, slot in _ARITHMETIC_ARGS if cls is owner)
                if cls is Piecewise:
                    slots.append(_PIECEWISE_PAIRS)
                if _is_boolean_function(cls):
                    slots.append(_BOOLEAN_ARGS)
                if cls is AppliedPredicate:
                    slots.extend((_PREDICATE, _PREDICATE_EXPR))
                if cls is Predicate:
                    slots.append(_PREDICATE_NAME)
                if cls is Symbol or cls is Dummy:
                    slots.append(_SYMBOL_ASSUMPTIONS)
                    facts = _slot_value(_SYMBOL_ASSUMPTIONS, node)
                    if (type(facts) is not dict or len(facts) > _MAX_NODES
                            or any(type(k) is not str or type(v) is not bool
                                   for k, v in dict.items(facts))):
                        raise ValueError("refinement requires canonical symbol declarations")
                    self.declarations.append((facts, tuple(dict.items(facts))))
                if cls is Dummy:
                    slots.extend(_DUMMY_SLOTS)
                self.records.append((node, cls, tuple((slot, _slot_value(slot, node)) for slot in slots)))
                children = _source_children(node)
            elif cls is tuple or cls is list:
                size = tuple.__len__(node) if cls is tuple else list.__len__(node)
                if size > _MAX_NODES - count - len(pending):
                    raise ValueError("refinement exceeds its source work/depth limit")
                children = tuple(node)
                self.containers.append((node, cls, children))
            elif cls is set or cls is frozenset or cls is AssumptionsContext:
                size = (frozenset.__len__(node) if cls is frozenset
                        else set.__len__(node))
                if size > _MAX_NODES - count - len(pending):
                    raise ValueError("refinement exceeds its source work/depth limit")
                children = tuple(set.__iter__(node) if cls is not frozenset else frozenset.__iter__(node))
                self.containers.append((node, cls, children))
                if cls is AssumptionsContext:
                    namespace, domains = _context_domains(node)
                    self.contexts.append((node, namespace, domains))
                    children += (domains,)
            else:
                children = ()
            if len(children) > _MAX_NODES - count - len(pending):
                raise ValueError("refinement exceeds its source work/depth limit")
            if children:
                active.add(identity)
                pending.append((node, depth, True))
                pending.extend((child, depth + 1, False) for child in reversed(children))
            else:
                seen.add(identity)
        self.cost = max(1, _PREDICATE_OWNER_COST + count
                        + sum(len(slots) for _, _, slots in self.records)
                        + 2 * sum(len(facts) for facts, _ in self.declarations))

    def charge_guards(self):
        amount = 2 * self.cost
        if amount > self.guard_remaining:
            raise ValueError("refinement exceeds its cumulative source-check work limit")
        self.guard_remaining -= amount
        return amount

    def verify(self):
        _require_predicate_owners()
        for node, cls, slots in self.records:
            if type(node) is not cls or any(_slot_value(slot, node) is not value for slot, value in slots):
                raise ValueError("refinement source changed during evaluation")
        for node, cls, children in self.containers:
            if type(node) is not cls:
                raise ValueError("refinement source changed during evaluation")
            if cls is tuple or cls is list:
                size = tuple.__len__(node) if cls is tuple else list.__len__(node)
                same = size == len(children) and all(a is b for a, b in zip(node, children))
            else:
                current = set.__iter__(node) if cls is not frozenset else frozenset.__iter__(node)
                size = (frozenset.__len__(node) if cls is frozenset
                        else set.__len__(node))
                same = size == len(children) and {id(item) for item in current} == {id(item) for item in children}
            if not same:
                raise ValueError("refinement assumptions changed during evaluation")
        for facts, expected in self.declarations:
            if (len(facts) != len(expected)
                    or any(type(k) is not str or type(v) is not bool for k, v in dict.items(facts))
                    or dict(facts) != dict(expected)):
                raise ValueError("refinement symbol declarations changed during evaluation")
        if any(_CONTEXT_NAMESPACE.__get__(node, AssumptionsContext) is not namespace
               or dict.get(namespace, "_domains", ()) is not domains
               for node, namespace, domains in self.contexts):
            raise ValueError("refinement assumptions domains changed during evaluation")


class _GuardedProblem(QueryProblem):
    def __init__(self, snapshot):
        super().__init__()
        self.snapshot = snapshot

    def charge(self, amount=1, depth=0):
        if depth > _QUERY_MAX_DEPTH or amount < 0 or amount > self.remaining:
            raise ValueError("assumptions query exceeds its work/depth limit")
        guard_work = self.snapshot.charge_guards()
        self.snapshot.verify()
        self.remaining -= amount
        _charge_nested_if_active(amount + guard_work)
        self.snapshot.verify()


class _Refinement:
    def __init__(self, assumptions, effects, snapshot):
        _require_predicate_owners()
        self.assumptions = assumptions
        self.global_only = assumptions is True or type(assumptions) is BooleanTrue
        self.effects = effects
        self.snapshot = snapshot
        self.remaining = _MAX_NODES
        self.session = _active_callback_session()
        context = global_assumptions
        if type(assumptions) is AssumptionsContext:
            context, assumptions = assumptions, None
        namespace, domains = _context_domains(context)
        if set.__len__(context) > _MAX_NODES:
            raise ValueError("refinement exceeds its source work/depth limit")
        premises = tuple(set.__iter__(context))
        try:
            self.problem, self.branches = prepare_problem(
                (*premises, assumptions), domains, problem=_GuardedProblem(snapshot),
            )
        except UnsupportedAssumptions:
            # Unsupported conjuncts cannot be discarded to obtain a stronger
            # answer. prepare_problem still checks supported contradictions.
            self.problem, self.branches = None, None

    def charge(self, amount=1, depth=0):
        if amount < 0:
            raise ValueError("refinement cannot have a negative work charge")
        if amount > self.remaining or depth > _MAX_DEPTH:
            raise ValueError("refinement exceeds its work/depth limit")
        guard_work = self.snapshot.charge_guards()
        self.snapshot.verify()
        self.remaining -= amount
        _charge_nested_if_active(amount + guard_work)
        self.snapshot.verify()

    def query(self, expression, name, *, branches=None):
        self.charge()
        if self.problem is None:
            return None
        try:
            return self.problem.answer(
                expression, name, self.branches if branches is None else branches,
            )
        except UnsupportedAssumptions:
            return None

    def formula_value(self, expression):
        """Check a complete supported Boolean formula, including correlations."""
        if self.problem is None:
            return None
        try:
            yes = self.problem.branches(expression)
            no = self.problem.branches(expression, negated=True)
        except UnsupportedAssumptions:
            return None

        def possible(alternatives):
            return any(self.problem.merge(premise, alternative) is not None
                       for premise in self.branches for alternative in alternatives)

        if not possible(no):
            return True
        if not possible(yes):
            return False
        return None

    def user_handler(self, handler, node):
        if self.session is None:
            self.session = self.effects.enter_context(supervised_callback_session())

        def invoke():
            value = handler(node, self.assumptions)
            return node if value is None else sympify(value)

        result = self.session.invoke_fresh(
            "refine.handler", f"refine-handler:{id(handler)}", _bounded_nodes(node),
            invoke, (), _bounded_nodes,
        )
        _require_fold_owners()
        self.snapshot.verify()
        return result

    def visit(self, node, depth=0, only_handler=None):
        self.charge(depth=depth)
        cls = type(node)
        if cls is bool:
            return true if node else false
        name = _NAME.__get__(cls)
        handler = _REFINE_HANDLERS.get(name)
        default = next((row for row in _DEFAULT_HANDLERS if row[0] == name), None)
        if handler is not None and (default is None or handler is not default[2]):
            return self.user_handler(handler, node)
        if only_handler is not None and (default is None or default[0] != only_handler):
            return node
        if cls is BooleanTrue or cls is BooleanFalse or cls is Predicate:
            return node
        if cls is AppliedPredicate:
            try:
                expression, predicate = _predicate_parts(node)
            except UnsupportedAssumptions:
                return node
            answer = self.query(expression, predicate)
            return node if answer is None else true if answer else false
        if _is_boolean_function(cls):
            # A Boolean constructor may discard an absorbing operand. Admit
            # the complete original guard before such a reconstruction can
            # erase a reciprocal, branch cut or opaque source obligation.
            total = self.total_condition(node, depth)
            answer = self.formula_value(node) if total else None
            if answer is not None:
                return true if answer else false
            children = _source_children(node)
            refined = tuple(self.visit(child, depth + 1) for child in children)
            if not total or all(child is changed for child, changed in zip(children, refined)):
                return node
            return cls(*refined)
        if cls is Piecewise:
            return self.piecewise(node, depth)
        if _is_relational(cls):
            return self.relational(node, depth)
        if default is not None and cls is default[1] and handler is default[2]:
            if cls is not Pow:
                _require_closed_function_class(cls)
            return getattr(self, default[3])(node, depth)
        if not (cls is Add or cls is Mul or cls is Pow or cls is Tuple
                or _is_closed_function_class(cls)):
            # No builtin rule, args getter, constructor, printer or _eval_*
            # hook is acquired merely by spelling an opaque class "Abs".
            return node
        children = _source_children(node)
        refined = tuple(self.visit(child, depth + 1) for child in children)
        if all(a is b for a, b in zip(children, refined)):
            return node
        if cls is Add or cls is Mul or cls is Pow:
            return self.arithmetic(node, refined)
        return cls(*refined)

    def arithmetic(self, node, children):
        cls = type(node)
        # Retained arithmetic arguments and undecided original domains are
        # source obligations. A changed child must not let reconstruction
        # cancel a reciprocal pair or turn an undefined product into zero.
        if stored_args(node) is not None or self.query(node, "complex") is not True:
            return cls(*children, evaluate=False)
        return cls(*children)

    def absolute(self, node, depth):
        original, = _source_children(node)
        arg = self.visit(original, depth + 1)
        if self.query(arg, "nonnegative") is True:
            return arg
        if self.query(arg, "nonpositive") is True:
            return -arg
        if self.query(arg, "zero") is True:
            return S.Zero
        return node if arg is original else Abs(arg)

    def power(self, node, depth):
        from ..core._surface_transforms import _fraction

        original = _source_children(node)
        base, exponent = (self.visit(child, depth + 1) for child in original)
        if _fraction(base) == -1:
            if self.query(exponent, "even") is True:
                return S.One
            if self.query(exponent, "odd") is True:
                return S.NegativeOne
        if _fraction(exponent) == _fraction(S.Half) and type(base) is Pow:
            inner, power = _source_children(base)
            if _fraction(power) == 2:
                if self.query(inner, "nonnegative") is True:
                    return inner
                if self.query(inner, "nonpositive") is True:
                    return -inner
                if self.query(inner, "real") is True:
                    return Abs(inner)
        return (node if base is original[0] and exponent is original[1]
                else self.arithmetic(node, (base, exponent)))

    def signed(self, node, depth):
        original, = _source_children(node)
        arg = self.visit(original, depth + 1)
        for predicate, result in (("positive", S.One), ("negative", S.NegativeOne), ("zero", S.Zero)):
            if self.query(arg, predicate) is True:
                return result
        return node if arg is original else sign(arg)

    def real_part(self, node, depth):
        original, = _source_children(node)
        arg = self.visit(original, depth + 1)
        if self.query(arg, "real") is True:
            return arg
        if self.query(arg, "imaginary") is True:
            return S.Zero
        return node if arg is original else re(arg)

    def imaginary_part(self, node, depth):
        original, = _source_children(node)
        arg = self.visit(original, depth + 1)
        if self.query(arg, "real") is True:
            return S.Zero
        if self.query(arg, "imaginary") is True:
            from ..core import I

            return -I * arg
        return node if arg is original else im(arg)

    def relational(self, node, depth):
        from ..core import Eq, Ge, Gt, Le, Lt, Ne

        original = _source_children(node)
        cls = type(node)
        predicate = "complex" if cls is Eq or cls is Ne else "real"
        # Pinned SymPy 1.14.0 does not decide a relational verdict from
        # global assumptions alone when the explicit argument is True.
        # Global facts still refine scalar children and their source domains.
        branches = [{}] if self.global_only else self.branches

        def query(expression, name):
            return self.query(expression, name, branches=branches)

        # Check both original sides before a subtraction can cancel a held
        # denominator, complex pole, infinity or other undefined intermediate.
        if not all(self.query(side, predicate) is True for side in original):
            return node
        left, right = (self.visit(child, depth + 1) for child in original)
        difference = left - right
        zero = query(difference, "zero")
        if cls is Eq or cls is Ne:
            if zero is not None:
                return true if zero is (cls is Eq) else false
        else:
            order = 0 if zero is True else None
            if order is None and query(difference, "positive") is True:
                order = 1
            if order is None and query(difference, "negative") is True:
                order = -1
            if order is not None:
                accepted = (order < 0 if cls is Lt else order <= 0 if cls is Le
                            else order > 0 if cls is Gt else order >= 0)
                return true if accepted else false
            # Match the pinned nonnegative refinement without treating a
            # bare negated sign predicate as a decided order comparison.
            if (cls is Lt or cls is Ge) and query(difference, "nonnegative") is True:
                return true if cls is Ge else false
        if left is original[0] and right is original[1]:
            return node
        # The original side domains were admitted before child refinement.
        return cls(left, right, evaluate=False)

    def total_polynomial(self, node, depth):
        """Admit a total formal polynomial before discarding an equal branch."""
        from ..core._surface_transforms import _fraction

        self.charge(depth=depth)
        cls = type(node)
        if cls is Symbol or cls is Dummy:
            return True
        if _fraction(node) is not None:
            return True
        if cls is Add or cls is Mul:
            return all(self.total_polynomial(child, depth + 1)
                       for child in _source_children(node))
        if cls is Pow:
            base, exponent = _source_children(node)
            value = _fraction(exponent)
            return (value is not None and value.denominator == 1 and value > 0
                    and self.total_polynomial(base, depth + 1))
        return False

    def total_condition(self, node, depth):
        """Only total, closed formal Boolean guards may disappear."""
        self.charge(depth=depth)
        cls = type(node)
        if cls is BooleanTrue or cls is BooleanFalse or cls is bool:
            return True
        if _is_boolean_function(cls):
            return all(self.total_condition(child, depth + 1)
                       for child in _source_children(node))
        if _is_relational(cls):
            return all(self.total_polynomial(child, depth + 1)
                       for child in _source_children(node))
        if cls is AppliedPredicate:
            try:
                expression, name = _predicate_parts(node)
            except UnsupportedAssumptions:
                return False
            return (name in _PROPERTY_PREDICATES
                    and self.total_polynomial(expression, depth + 1))
        return False

    def piecewise(self, node, depth):
        result = []
        original_conditions = []
        changed = False
        for expression, condition in _pairs(node):
            refined_condition = self.visit(condition, depth + 1)
            if type(refined_condition) is BooleanFalse:
                changed = True
                continue
            refined_expression = self.visit(expression, depth + 1)
            changed |= refined_expression is not expression or refined_condition is not condition
            result.append((refined_expression, refined_condition))
            original_conditions.append(condition)
            if type(refined_condition) is BooleanTrue:
                # Earlier unresolved guards still precede this default. A
                # later true condition never overrides their possible match.
                if len(result) == 1:
                    return refined_expression
                break
        if not result:
            from ..core import nan

            return nan
        if type(result[-1][1]) is BooleanTrue:
            from ..core._surface_transforms import _same

            common = result[-1][0]
            while (len(result) > 1 and self.total_polynomial(common, depth + 1)
                   and self.total_polynomial(result[-2][0], depth + 1)
                   and _same(result[-2][0], common)
                   and self.total_condition(original_conditions[-2], depth + 1)):
                # Adjacent equal values before an unconditional default are
                # redundant only when their original guard has a total source.
                # Opaque owners, functions and partial powers stay retained.
                result[-2:] = [(common, true)]
                original_conditions[-2:] = [original_conditions[-1]]
                changed = True
            if len(result) == 1:
                return common
        return Piecewise(*result) if changed else node


def _run(expr, assumptions, only_handler=None):
    _require_fold_owners()
    _require_predicate_owners()
    if not _subclass(type(expr), Basic):
        expr = sympify(expr)
    count = _bounded_nodes(expr)
    context = assumptions if type(assumptions) is AssumptionsContext else global_assumptions
    snapshot = _SourceSnapshot((expr, assumptions, context))
    with contextlib.ExitStack() as effects:
        operation = _Refinement(assumptions, effects, snapshot)
        operation.charge(count)
        result = operation.visit(expr, only_handler=only_handler)
        operation.charge(_bounded_nodes(result))
        _require_fold_owners()
        snapshot.verify()
        return result


def refine(expr: Any, assumptions: Any = True) -> Any:
    """Refine exact built-ins and ordered branches using definite assumptions.

    Global or supplied AssumptionsContext facts are snapshotted for this call.
    Unsupported assumptions and undecided branch conditions remain symbolic;
    contradictory supported premises and resource failures are explicit.
    This compatibility operation does not produce a mathematical certificate.
    """
    return _run(expr, assumptions)
