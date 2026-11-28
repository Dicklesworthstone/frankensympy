"""Assumption-driven branches, Boolean formulas and retained source domains.

Shared cases are executable unchanged against isolated SymPy 1.14.0. Native
boundary cases check conservative opaque handling, cumulative limits and
supervised effects; they are not claims of whole-profile certification.
"""

from contextlib import contextmanager
import importlib

import pytest
import sympy as s


NATIVE = hasattr(s, "_native")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy boundary contract")


@pytest.mark.parametrize("relation,index", [(s.Eq, 0), (s.Ne, 1), (s.Lt, 2),
                                           (s.Le, 3), (s.Gt, 4), (s.Ge, 5)])
@pytest.mark.parametrize("predicate,answers", [
    (s.Q.positive, (False, True, False, False, True, True)),
    (s.Q.negative, (False, True, True, True, False, False)),
    (s.Q.zero, (True, False, False, True, False, True)),
])
def test_relational_refinement_from_decided_signs(relation, index, predicate, answers):
    x = s.Symbol("refined_relation_x")
    source = relation(x, 0, evaluate=False)
    assert s.refine(source, predicate(x)) is (s.true if answers[index] else s.false)


@pytest.mark.parametrize("relation,expected", [(s.Ge, True), (s.Lt, False)])
def test_pinned_nonnegative_relational_cases(relation, expected):
    x = s.Symbol("refined_nonnegative_x")
    assert s.refine(relation(x, 0), s.Q.nonnegative(x)) is (s.true if expected else s.false)


@pytest.mark.parametrize("facts", [lambda x: ~s.Q.positive(x),
                                    lambda x: s.Q.nonpositive(x),
                                    lambda x: s.Q.real(x)])
def test_unresolved_order_is_not_guessed_from_a_negated_or_weak_sign(facts):
    x = s.Symbol("refined_unresolved_x")
    source = x > 0
    assert s.refine(source, facts(x)) == source


def test_signed_predicate_refinement_keeps_unknown_distinct():
    x = s.Symbol("refined_predicate_x")
    p = s.Q.positive(x)
    assert s.refine(p, p) is s.true
    assert s.refine(p, ~p) is s.false
    assert s.refine(p, s.Q.real(x)) == p


def test_complete_boolean_correlations_are_retained():
    x, y = s.symbols("refined_boolean_x refined_boolean_y")
    p, q = s.Q.positive(x), s.Q.integer(y)
    assert s.refine(p | q, p | q) is s.true
    assert s.refine(~(p | q), p | q) is s.false
    assert s.refine(s.Implies(p, q), p) == q
    assert s.refine(s.Equivalent(p, q), p) == q
    assert s.refine(s.Xor(p, q), p) == ~q
    assert s.refine(s.And(p, q), p) == q
    assert s.refine(s.Or(p, q), p) is s.true


def test_mixed_relational_boolean_condition_refines_known_operands():
    x, y = s.symbols("refined_mixed_x refined_mixed_y")
    source = s.And(x > 0, y < 1)
    assert s.refine(source, s.Q.positive(x)) == (y < 1)
    assert s.refine(source, s.Q.negative(x)) is s.false


@pytest.mark.parametrize("predicate,expected", [(s.Q.negative, 11),
                                               (s.Q.positive, 22), (s.Q.zero, 33)])
def test_piecewise_selects_first_proven_sign_branch(predicate, expected):
    x = s.Symbol("refined_piecewise_x")
    source = s.Piecewise((11, x < 0), (22, x > 0), (33, True))
    assert s.refine(source, predicate(x)) == expected


def test_unresolved_earlier_branch_precedes_later_proven_default():
    x, y = s.symbols("refined_priority_x refined_priority_y")
    source = s.Piecewise((11, y > 0), (22, x > 0), (33, True))
    expected = s.Piecewise((11, y > 0), (22, True))
    assert s.refine(source, s.Q.positive(x)) == expected


def test_false_prefix_is_removed_without_deciding_unknown_tail():
    x, y = s.symbols("refined_prefix_x refined_prefix_y")
    source = s.Piecewise((11, x < 0), (22, y > 0), (33, True))
    expected = s.Piecewise((22, y > 0), (33, True))
    assert s.refine(source, s.Q.positive(x)) == expected


def test_nested_piecewise_and_ordinary_expression_children():
    x, y = s.symbols("refined_nested_x refined_nested_y")
    inner = s.Piecewise((1, y > 0), (2, True))
    source = s.Piecewise((inner, x > 0), (3, True))
    facts = s.Q.positive(x) & s.Q.negative(y)
    assert s.refine(source, facts) == 2
    assert s.refine(s.sin(source), facts) == s.sin(2)


def test_piecewise_predicate_guards_and_exhausted_branches():
    x = s.Symbol("refined_guard_x")
    source = s.Piecewise((11, s.Q.positive(x)), (22, True))
    assert s.refine(source, s.Q.positive(x)) == 11
    assert s.refine(source, s.Q.negative(x)) == 22
    assert s.refine(s.Piecewise((11, x > 0)), s.Q.negative(x)) is s.nan


def test_branch_values_refine_under_the_same_declared_context():
    x, y = s.symbols("refined_values_x refined_values_y")
    source = s.Piecewise((s.Abs(x), y > 0), (s.sqrt(x**2), True))
    assert s.refine(source, s.Q.negative(x)) == -x
    assert s.refine(s.Tuple(s.Abs(x), s.sqrt(x**2)), s.Q.negative(x)) == s.Tuple(-x, -x)


def test_global_context_is_restored_and_does_not_leak_between_calls():
    from sympy.assumptions import assuming

    x = s.Symbol("refined_global_x")
    source = s.Piecewise((11, x > 0), (22, True))
    with assuming(s.Q.positive(x)):
        assert s.refine(source) == source
        assert s.refine(s.Abs(x)) == x
        assert s.refine(x > 0) == (x > 0)
        assert s.refine(x > 0, s.Q.real(x)) is s.true
        assert s.refine(source, s.Q.positive(x)) == 11
    assert s.refine(source) == source
    with assuming(s.Q.negative(x)):
        assert s.refine(source) == source
        assert s.refine(s.Abs(x)) == -x
        assert s.refine(x > 0) == (x > 0)
        assert s.refine(x > 0, s.Q.real(x)) is s.false
        assert s.refine(source, s.Q.negative(x)) == 22


def test_full_typed_symbol_and_dummy_owners_control_refinement():
    x = s.Symbol("refined_identity_x")
    other = s.Symbol(x.name, positive=True)
    first, second = s.Dummy("refined_identity_d"), s.Dummy("refined_identity_d")
    for source, fact in ((s.Abs(x), s.Q.positive(other)),
                         (s.Abs(first), s.Q.positive(second))):
        assert s.refine(source, fact) == source


@native_only
def test_non_boolean_symbol_with_boolean_spelling_does_not_select_a_branch():
    token = s.Symbol("True")
    source = s.Piecewise((11, token), (22, True))
    assert s.refine(source) is source


@native_only
@pytest.mark.parametrize("value", [lambda x: s.Pow(0, -1, evaluate=False),
                                   lambda x: s.atan(s.I, evaluate=False),
                                   lambda x: s.Mul(0, s.oo, evaluate=False),
                                   lambda x: s.Pow(x, -1, evaluate=False)])
def test_original_relational_domains_are_checked_before_cancellation(value):
    x = s.Symbol("refined_domain_x")
    original = value(x)
    source = s.Eq(original, original, evaluate=False)
    assert s.refine(source, s.Q.zero(x)) is source


@native_only
def test_nonreal_sides_cannot_acquire_an_order_from_a_real_difference():
    x = s.Symbol("refined_complex_x")
    source = s.Gt(s.I + x, s.I, evaluate=False)
    assert s.refine(source, s.Q.positive(x)) is source


@native_only
@pytest.mark.parametrize("name", ["Abs", "Pow", "sign", "re", "im", "Piecewise"])
def test_same_named_opaque_classes_do_not_acquire_builtin_handlers(name):
    x = s.Symbol("refined_opaque_x")
    cls = type(s.Function)(name, (s.Function,), {"__module__": __name__})
    source = cls(x, evaluate=False)
    calls = []

    def trap(_):
        calls.append("args")
        raise AssertionError("opaque args getter executed")

    cls.args = property(trap)
    assert s.refine(source, s.Q.positive(x)) is source
    assert calls == []


@native_only
def test_selected_opaque_branch_preserves_its_actual_object():
    x = s.Symbol("refined_opaque_branch_x")
    first = s.Function("refined_opaque_branch")(x)
    second = s.Function("refined_other_branch")(x)
    source = s.Piecewise((first, x > 0), (second, True))
    assert s.refine(source, s.Q.positive(x)) is first


@native_only
def test_unchanged_held_forms_are_not_canonicalized_by_refinement():
    x = s.Symbol("refined_held_x")
    sources = (s.Add(x, x, evaluate=False), s.Mul(x, 1, evaluate=False),
               s.Pow(x, 0, evaluate=False))
    for source in sources:
        assert s.refine(source, s.Q.real(x)) is source


@native_only
@pytest.mark.parametrize("source", [lambda x: s.Integer(1), lambda x: s.Abs(x),
                                    lambda x: s.Piecewise((1, x > 0), (2, True))])
def test_contradictory_premises_do_not_prove_even_an_atomic_result(source):
    x = s.Symbol("refined_contradiction_x")
    with pytest.raises(ValueError, match="inconsistent assumptions"):
        s.refine(source(x), s.Q.positive(x) & s.Q.negative(x))


@native_only
def test_unsupported_premises_cannot_be_dropped_to_strengthen_a_result():
    x = s.Symbol("refined_unsupported_x")
    source = s.Abs(x)
    calls = []

    class Unsupported:
        def __iter__(self):
            calls.append("iterate")
            raise AssertionError("unsupported assumptions were inspected")

    assert s.refine(source, [s.Q.positive(x), Unsupported()]) is source
    assert calls == []


@native_only
def test_supplied_assumptions_context_is_snapshotted_without_global_mutation():
    from sympy.assumptions import AssumptionsContext

    x = s.Symbol("refined_context_x")
    source = s.Piecewise((11, x > 0), (22, True))
    context = AssumptionsContext([s.Q.positive(x)])
    assert s.refine(source, context) == 11
    context.clear()
    assert s.refine(source, context) is source
    assert s.refine(source) is source


@contextmanager
def registered(name, handler):
    module = importlib.import_module("sympy.assumptions.refine")
    old = module._REFINE_HANDLERS.copy()
    module.register_handler(name, handler)
    try:
        yield module
    finally:
        module._REFINE_HANDLERS.clear()
        module._REFINE_HANDLERS.update(old)


@native_only
def test_explicit_handler_override_and_removal_remain_observable():
    x = s.Symbol("refined_registered_x")
    source = s.Abs(x)
    with registered("Abs", lambda expression, assumptions: s.Integer(42)) as module:
        assert s.refine(source, s.Q.positive(x)) == 42
        module.remove_handler("Abs")
        assert s.refine(source, s.Q.positive(x)) is source
    assert s.refine(source, s.Q.positive(x)) == x


@native_only
def test_registered_effects_run_once_per_occurrence_and_are_not_memoized():
    from sympy.core import supervised_callback_session

    x = s.Symbol("refined_effect_x")
    node = s.Abs(x)
    calls = []

    def handler(expression, assumptions):
        calls.append(expression)
        return len(calls)

    with registered("Abs", handler), supervised_callback_session() as session:
        assert s.refine(s.Tuple(node, node)) == s.Tuple(1, 2)
        assert calls == [node, node]
        assert session.invocations == 2


@native_only
def test_registered_effect_failure_is_terminal_and_never_hidden_by_reconstruction():
    x = s.Symbol("refined_handler_failure_x")

    def handler(expression, assumptions):
        raise RuntimeError("intentional refinement failure")

    with registered("Abs", handler), pytest.raises(RuntimeError, match="intentional refinement failure"):
        s.refine(s.Abs(x), s.Q.positive(x))


@native_only
def test_callback_limit_prevents_partial_refinement_publication():
    from sympy.core import supervised_callback_session

    x = s.Symbol("refined_effect_limit_x")
    source = s.Tuple(s.Abs(x), s.Abs(x))
    calls = []

    def handler(expression, assumptions):
        calls.append(expression)
        return 1

    with registered("Abs", handler), supervised_callback_session(max_invocations=1):
        with pytest.raises((RuntimeError, ValueError)):
            s.refine(source)
    assert len(calls) == 1


@native_only
def test_discarded_piecewise_tail_still_obeys_source_limits(monkeypatch):
    module = importlib.import_module("sympy.assumptions.refine")
    x = s.Symbol("refined_tail_limit_x")
    tail = s.Add(*[x] * 12, evaluate=False)
    source = s.Piecewise((1, True), (tail, True), evaluate=False)
    monkeypatch.setattr(module, "_MAX_NODES", 8)
    with pytest.raises(ValueError, match="work/depth limit"):
        s.refine(source)


@native_only
def test_mutated_relational_owner_is_rejected_without_running_it(monkeypatch):
    from sympy.core import Relational

    x = s.Symbol("refined_owner_x")
    source = x > 0
    calls = []

    def trap(_):
        calls.append("args")
        raise AssertionError("mutated relational owner executed")

    monkeypatch.setattr(Relational, "args", property(trap))
    with pytest.raises(NotImplementedError, match="original built-in"):
        s.refine(source, s.Q.positive(x))
    assert calls == []


@native_only
def test_cyclic_retained_opaque_input_is_rejected_before_any_handler():
    x = s.Symbol("refined_cycle_x")
    source = s.Function("refined_cyclic")(x)
    s.Function.__dict__["_args"].__set__(source, (source,))
    with pytest.raises(ValueError, match="cyclic"):
        s.refine(source)


@native_only
@pytest.mark.parametrize("mutation", ["relational_sides", "native_atom", "declarations", "predicate"])
def test_reentrant_charge_cannot_change_original_sources(monkeypatch, mutation):
    import threading
    from sympy.core import Basic, Relational, Symbol, supervised_callback_session
    from sympy.assumptions.assume import AppliedPredicate, Predicate

    x = s.Symbol("refined_mutating_" + mutation)
    other = s.Symbol("refined_other_" + mutation)
    source = s.Gt(x, 0, evaluate=False)
    facts = s.Q.positive(x)
    sides_slot = Relational.__dict__["_relational_sides"]
    value_slot = Basic.__dict__["_value"]
    assumptions_slot = Symbol.__dict__["_assumptions"]
    original_sides = sides_slot.__get__(source, type(source))
    original_value = value_slot.__get__(x, type(x))
    declarations = assumptions_slot.__get__(x, type(x))
    original_declarations = dict(declarations)
    predicate = AppliedPredicate.__dict__["_predicate"].__get__(facts, AppliedPredicate)
    predicate_name = Predicate.__dict__["_name"]
    original_name = predicate_name.__get__(predicate, Predicate)
    original_ident = threading.get_ident
    changed = []

    def mutate_at_charge():
        if not changed:
            changed.append(True)
            if mutation == "relational_sides":
                sides_slot.__set__(source, (other, s.S.Zero))
            elif mutation == "native_atom":
                value_slot.__set__(x, value_slot.__get__(other, type(other)))
            elif mutation == "declarations":
                declarations["positive"] = False
            else:
                predicate_name.__set__(predicate, "negative")
        return original_ident()

    try:
        with supervised_callback_session():
            with monkeypatch.context() as patch:
                patch.setattr(threading, "get_ident", mutate_at_charge)
                with pytest.raises(ValueError, match="changed"):
                    s.refine(source, facts)
    finally:
        sides_slot.__set__(source, original_sides)
        value_slot.__set__(x, original_value)
        declarations.clear()
        declarations.update(original_declarations)
        predicate_name.__set__(predicate, original_name)
    assert changed



@native_only
@pytest.mark.parametrize("guard", [
    lambda y: s.Eq(s.Pow(0, 0, evaluate=False), 1, evaluate=False),
    lambda y: s.Gt(s.Pow(y, -1, evaluate=False), 0, evaluate=False),
    lambda y: s.Gt(s.Pow(0, -1, evaluate=False), 0, evaluate=False),
    lambda y: s.Gt(s.Pow(y, s.Rational(1, 2), evaluate=False), 0, evaluate=False),
    lambda y: s.Gt(s.sin(y, evaluate=False), 0, evaluate=False),
    lambda y: s.Gt(s.Function("refined_partial_guard")(y), 0, evaluate=False),
])
def test_equal_values_do_not_drop_partial_or_unsupported_guard_sources(guard):
    x, y = s.symbols("refined_coalescing_x refined_coalescing_y")
    condition = guard(y)
    source = s.Piecewise((s.Abs(x), condition), (s.sqrt(x**2), True), evaluate=False)
    result = s.refine(source, s.Q.negative(x))
    assert type(result) is s.Piecewise
    assert len(result.args) == 2
    assert result.args[0].cond is condition
    assert result.args[0].expr == -x
    assert result.args[1].expr == -x


@native_only
def test_equal_opaque_branch_values_keep_the_original_piecewise_owner():
    x, y = s.symbols("refined_opaque_values_x refined_opaque_values_y")
    value = s.Function("refined_equal_opaque")(x)
    source = s.Piecewise((value, y > 0), (value, True), evaluate=False)
    assert s.refine(source) is source



@native_only
def test_context_snapshot_does_not_invoke_replaced_container_protocols(monkeypatch):
    from sympy.assumptions import AssumptionsContext

    x = s.Symbol("refined_context_protocol_x")
    context = AssumptionsContext([s.Q.positive(x)])
    source = s.Abs(x)
    calls = []

    def trap(*args):
        calls.append(True)
        raise AssertionError("context protocol override executed")

    monkeypatch.setattr(AssumptionsContext, "__len__", trap)
    monkeypatch.setattr(AssumptionsContext, "__iter__", trap)
    assert s.refine(source, context) == x
    assert calls == []


@native_only
@pytest.mark.parametrize("container", [list, tuple, set, frozenset])
def test_oversized_assumption_container_is_rejected_before_semantics(monkeypatch, container):
    module = importlib.import_module("sympy.assumptions.refine")
    x = s.Symbol("refined_large_context_x")
    facts = container(s.Q.positive(s.Symbol("refined_large_" + str(index)))
                      for index in range(20))
    monkeypatch.setattr(module, "_MAX_NODES", 16)
    with pytest.raises(ValueError, match="source work/depth limit"):
        s.refine(s.Abs(x), facts)



@native_only
def test_guard_scans_do_not_spend_the_structural_traversal_allowance():
    source = s.Tuple(*[s.Symbol("refined_guard_budget_" + str(index))
                       for index in range(50)])
    assert s.refine(source) is source


@native_only
def test_guard_scans_still_debit_the_active_request_budget():
    from sympy.core import supervised_callback_session

    source = s.Tuple(*[s.Symbol("refined_active_guard_" + str(index))
                       for index in range(50)])
    with supervised_callback_session(max_nested_steps=100):
        with pytest.raises((RuntimeError, ValueError)):
            s.refine(source)


@native_only
def test_source_checks_share_one_bounded_guard_work_ledger(monkeypatch):
    module = importlib.import_module("sympy.assumptions.refine")
    x = s.Symbol("refined_guard_limit_x")
    monkeypatch.setattr(module, "_MAX_GUARD_WORK", 1)
    with pytest.raises(ValueError, match="source-check work limit"):
        s.refine(s.Abs(x), s.Q.positive(x))


@native_only
def test_changed_held_sum_preserves_original_reciprocal_sources():
    x, y = s.symbols("refined_changed_sum_x refined_changed_sum_y")
    reciprocal = s.Pow(y, -1, evaluate=False)
    negative = -reciprocal
    source = s.Add(s.Abs(x), reciprocal, negative, evaluate=False)
    result = s.refine(source, s.Q.positive(x))
    assert type(result) is s.Add
    assert len(result.args) == 3
    assert result.args[0] is x
    assert result.args[1] is reciprocal
    assert result.args[2] is negative


@native_only
def test_undecided_original_relation_domain_preserves_the_whole_source():
    x, y = s.symbols("refined_changed_relation_x refined_changed_relation_y")
    reciprocal = s.Pow(y, -1, evaluate=False)
    left = s.Add(s.Abs(x), reciprocal, -reciprocal, evaluate=False)
    source = s.Eq(left, x, evaluate=False)
    assert s.refine(source, s.Q.positive(x)) is source


@native_only
def test_zero_child_does_not_erase_an_undecided_product_domain():
    x, y = s.symbols("refined_zero_product_x refined_zero_product_y")
    reciprocal = s.Pow(y, -1, evaluate=False)
    source = (s.Abs(x) - x) * reciprocal
    result = s.refine(source, s.Q.positive(x))
    assert type(result) is s.Mul
    assert any(term is s.S.Zero for term in result.args)
    assert any(term == reciprocal for term in result.args)


@native_only
def test_boolean_absorbing_value_does_not_discard_a_partial_guard():
    x, y = s.symbols("refined_partial_boolean_x refined_partial_boolean_y")
    reciprocal = s.Pow(y, -1, evaluate=False)
    partial = s.Gt(reciprocal, 0, evaluate=False)
    condition = s.And(x > 0, partial, evaluate=False)
    source = s.Piecewise((11, condition), (22, True), evaluate=False)
    assert s.refine(condition, s.Q.negative(x)) is condition
    assert s.refine(source, s.Q.negative(x)) is source


@native_only
@pytest.mark.parametrize("location", ["outer", "pair", "symbol", "domain"])
def test_foreign_domain_storage_never_runs_boolean_or_iteration_hooks(location):
    from sympy.assumptions import AssumptionsContext

    calls = []

    class Foreign:
        def __bool__(self):
            calls.append("bool")
            raise AssertionError("foreign domain boolean hook executed")

        def __iter__(self):
            calls.append("iter")
            raise AssertionError("foreign domain iteration hook executed")

    x = s.Symbol("refined_domain_hook_x")
    context = AssumptionsContext()
    foreign = Foreign()
    invalid = (foreign if location == "outer" else
               (foreign,) if location == "pair" else
               ((foreign, "RR"),) if location == "symbol" else
               ((x, foreign),))
    context._domains = invalid
    with pytest.raises(ValueError, match="domains|domain pairs"):
        s.refine(s.Integer(1), context)
    assert calls == []


@native_only
def test_original_typed_domain_aliases_remain_accepted():
    from sympy.assumptions import AssumptionsContext

    x = s.Symbol("refined_domain_alias_x")
    context = AssumptionsContext()
    context.assume_domain(x, "rEaL")
    assert s.refine(s.re(x), context) is x



@native_only
def test_typed_domain_alias_refines_a_held_real_part():
    from sympy.assumptions import AssumptionsContext

    x = s.Symbol("refined_held_domain_alias_x")
    context = AssumptionsContext()
    context.assume_domain(x, "rEaL")
    source = s.re(x, evaluate=False)
    assert s.refine(source, context) is x


@native_only
def test_replaced_predicate_descriptor_is_rejected_without_invocation(monkeypatch):
    from sympy.assumptions.assume import AppliedPredicate

    x = s.Symbol("refined_predicate_descriptor_x")
    facts = s.Q.positive(x)
    source = s.Abs(x)
    calls = []

    def trap(_):
        calls.append(True)
        raise AssertionError("replaced predicate descriptor executed")

    monkeypatch.setattr(AppliedPredicate, "_expr", property(trap))
    with pytest.raises(NotImplementedError, match="original predicate"):
        s.refine(source, facts)
    assert calls == []
