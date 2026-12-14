"""Exact real clamp/saturation solutions with complete original domains."""

import pytest
import sympy as s

from sympy.core import Basic, Function, _native
from sympy.solvers import _absolute_real


def _no_fallback(*args, **kwargs):
    raise AssertionError("admitted extrema require complete independently checked cases")


@pytest.mark.parametrize("case, expected", [
    (lambda x: s.Max(x, 0) - 1, lambda: s.FiniteSet(1)),
    (lambda x: s.Max(x, 0), lambda: s.Interval(-s.oo, 0)),
    (lambda x: s.Min(x, 1) - 1, lambda: s.Interval(1, s.oo)),
    (lambda x: s.Max(x, -x) - 3, lambda: s.FiniteSet(-3, 3)),
    (lambda x: s.Min(x, -x) + 3, lambda: s.FiniteSet(-3, 3)),
    (lambda x: s.Max(x, -x, 1) - 1, lambda: s.Interval(-1, 1)),
    (lambda x: s.Min(x, -x, -1) + 1, lambda: s.Interval(-1, 1)),
    (lambda x: s.Min(s.Max(x, 0), 1), lambda: s.Interval(-s.oo, 0)),
    (lambda x: s.Min(s.Max(x, 0), 1) - 1, lambda: s.Interval(1, s.oo)),
    (lambda x: s.Max(s.Min(x, 1), 0) - s.Rational(1, 2),
     lambda: s.FiniteSet(s.Rational(1, 2))),
    (lambda x: s.Max(s.Abs(x), 1) - 1, lambda: s.Interval(-1, 1)),
    (lambda x: s.Min(s.Abs(x), 1) - 1,
     lambda: s.Union(s.Interval(-s.oo, -1), s.Interval(1, s.oo))),
    (lambda x: s.Eq(s.Max(x, 0), s.Min(x, 0), evaluate=False), lambda: s.FiniteSet(0)),
    (lambda x: s.Max(x, 0) + s.Min(x, 0) - 2, lambda: s.FiniteSet(2)),
    (lambda x: s.Max(x, 0) + 1, lambda: s.EmptySet()),
])
def test_complete_extrema_equations_and_plateaus(case, expected, monkeypatch):
    x = s.Symbol("extrema_equation", real=True)
    source = case(x)
    monkeypatch.setattr(_native, "solve_native", _no_fallback)
    assert s.solveset(source, x, s.S.Reals) == expected()


@pytest.mark.parametrize("case, expected", [
    (lambda x: s.Max(x, 0) <= 2, lambda: s.Interval(-s.oo, 2)),
    (lambda x: s.Max(x, 0) < 0, lambda: s.EmptySet()),
    (lambda x: s.Min(x, 1) > 0, lambda: s.Interval.open(0, s.oo)),
    (lambda x: s.Min(x, 1) >= 1, lambda: s.Interval(1, s.oo)),
    (lambda x: s.Min(s.Max(x, 0), 1) <= s.Rational(1, 2),
     lambda: s.Interval(-s.oo, s.Rational(1, 2))),
    (lambda x: s.Max(x*x - 2, 0) <= 1, lambda: s.Interval(-s.sqrt(3), s.sqrt(3))),
    (lambda x: s.Min(x*x - 2, 0) < 0, lambda: s.Interval.open(-s.sqrt(2), s.sqrt(2))),
])
def test_complete_extrema_inequalities_and_algebraic_boundaries(case, expected, monkeypatch):
    x = s.Symbol("extrema_inequality", real=True)
    source = case(x)
    monkeypatch.setattr(_native, "solve_inequality_native", _no_fallback)
    assert s.solve_univariate_inequality(source, x, relational=False) == expected()
    assert s.solveset(source, x, s.S.Reals) == expected()


def test_extrema_disequalities_and_mixed_real_constraints():
    x = s.Symbol("extrema_constraints", real=True)
    source = s.Ne(s.Max(x, 0), 1, evaluate=False)
    assert s.solveset(source, x, s.S.Reals) == s.Union(
        s.Interval.open(-s.oo, 1), s.Interval.open(1, s.oo),
    )
    result = s.reduce_inequalities([
        s.Max(x, 0) <= 2, s.Min(x, 0) >= -1, s.Ne(x, 0, evaluate=False),
    ], x)
    assert result == s.Or(s.And(s.Le(-1, x), s.Lt(x, 0)),
                          s.And(s.Lt(0, x), s.Le(x, 2)))
    assert s.reduce_inequalities([
        s.Eq(s.Max(x, 0), 1, evaluate=False), s.Min(x, 2) > 0,
    ], x) == s.Eq(x, 1)


@pytest.mark.parametrize("function, expected", [
    (s.Max, lambda: s.Interval.open(-s.oo, 0)),
    (s.Min, lambda: s.Interval.open(0, s.oo)),
])
def test_losing_rational_operands_retain_their_poles(function, expected):
    x = s.Symbol("extrema_rational")
    source = function(0, s.Pow(x, -1, evaluate=False), evaluate=False)
    result = s.solveset(source, x, s.S.Reals)
    assert result == expected()
    assert result.contains(0) is False


@pytest.mark.parametrize("function", [s.Min, s.Max])
@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("form", ["zero", "power", "equality"])
def test_held_extrema_identities_keep_all_original_operand_domains(function, arity, form):
    x = s.Symbol("extrema_held_" + form)
    reciprocal = s.Pow(x, -1, evaluate=False)
    operands = (reciprocal,) if arity == 1 else (s.Integer(0), reciprocal)
    atom = function(*operands, evaluate=False)
    source = {
        "zero": lambda: s.Mul(0, atom, evaluate=False),
        "power": lambda: s.Add(s.Pow(atom, 0, evaluate=False), -1, evaluate=False),
        "equality": lambda: s.Eq(atom, atom, evaluate=False),
    }[form]()
    result = s.solveset(source, x, s.S.Reals)
    assert result == s.Union(s.Interval.open(-s.oo, 0), s.Interval.open(0, s.oo))
    assert result.contains(0) is False


@pytest.mark.parametrize("singleton", [False, True])
def test_nested_losing_operands_retain_their_domains(singleton):
    x = s.Symbol("extrema_nested_loser")
    reciprocal = s.Pow(x, -2, evaluate=False)
    negative = s.Mul(-1, reciprocal, evaluate=False)
    inner = (s.Min(negative, evaluate=False) if singleton
             else s.Min(0, negative, evaluate=False))
    outer = s.Max(1, inner, evaluate=False)
    result = s.solveset(outer - 1, x, s.S.Reals)
    assert result == s.Union(s.Interval.open(-s.oo, 0), s.Interval.open(0, s.oo))


@pytest.mark.parametrize("function, operands", [
    (s.Max, lambda x: (x, x, 0)),
    (s.Min, lambda x: (-x, -x, 0)),
])
def test_duplicate_winners_and_empty_cases_cover_ties_once(function, operands):
    x = s.Symbol("extrema_duplicate")
    source = function(*operands(x), evaluate=False)
    assert s.solveset(source, x, s.S.Reals) == s.Interval(-s.oo, 0)


def test_earlier_losing_ties_do_not_hide_a_later_winner():
    x = s.Symbol("extrema_losing_tie")
    assert s.solveset(s.Max(1, 1, x, evaluate=False) - 2, x, s.S.Reals) == s.FiniteSet(2)
    assert s.solveset(s.Min(-1, -1, x, evaluate=False) + 2, x, s.S.Reals) == s.FiniteSet(-2)


def test_restricted_domains_and_inferred_dummy_identity():
    x = s.Dummy("extrema_restricted", real=True)
    atom = s.Max(x, 0)
    assert s.solveset(atom, x, s.Interval(-1, 1)) == s.Interval(-1, 0)
    assert s.solveset(atom - 1, x, s.FiniteSet(0, 1, 2)) == s.FiniteSet(1)
    assert s.solveset(atom - 1, domain=s.S.Reals) == s.FiniteSet(1)
    assert s.solveset(atom, x, s.EmptySet()) == s.EmptySet()


@pytest.mark.parametrize("case", [
    lambda x, a: s.Max(x, a),
    lambda x, a: s.Min(s.exp(x), 1),
    lambda x, a: s.Max(x, 0)**x - 1,
])
def test_unsupported_sources_preserve_the_original_condition(case):
    x, a = s.symbols("extrema_unknown_x extrema_unknown_a")
    source = case(x, a)
    result = s.solveset(source, x, s.S.Reals)
    assert type(result) is s.ConditionSet
    assert result.condition == s.Eq(source, 0, evaluate=False)
    assert result.base_set == s.S.Reals


def test_distinct_typed_symbols_do_not_merge_by_name():
    x = s.Dummy("extrema_typed", real=True)
    other = s.Symbol("extrema_typed", real=True)
    source = s.Max(x, other, evaluate=False)
    assert type(s.solveset(source, x, s.S.Reals)) is s.ConditionSet


def test_shared_function_budget_precedes_any_native_branch(monkeypatch):
    x = s.Symbol("extrema_function_limit")
    source = s.Add(s.Abs(x), s.Max(x, 1, evaluate=False), s.Min(x, 2, evaluate=False),
                   s.Max(x, 3, evaluate=False), s.Min(x, 4, evaluate=False), evaluate=False)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="four distinct absolute values or extrema"):
        s.solveset(source, x, s.S.Reals)


@pytest.mark.parametrize("case", [
    lambda x: s.Max(*(x - k for k in range(17)), evaluate=False),
    lambda x: s.Add(s.Max(*(x - k for k in range(5)), evaluate=False),
                    s.Min(*(x + k for k in range(4)), evaluate=False), evaluate=False),
])
def test_complete_case_product_limit_precedes_candidate_generation(case, monkeypatch):
    x = s.Symbol("extrema_case_limit")
    source = case(x)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="sixteen complete cases"):
        s.solveset(source, x, s.S.Reals)


def test_sixteen_case_boundary_checks_every_case_including_empty_ones(monkeypatch):
    x = s.Symbol("extrema_sixteen")
    source = s.Max(*(x - k for k in range(16)), evaluate=False) - 1
    original = _native.solve_real_rational_constraints_native
    calls = []

    def record(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", record)
    assert s.solveset(source, x, s.S.Reals) == s.FiniteSet(1)
    assert len(calls) == 16


def test_repeated_extrema_share_one_case_assignment(monkeypatch):
    x = s.Symbol("extrema_repeated")
    atom = s.Max(x, 0, evaluate=False)
    source = s.Add(*(atom for _ in range(10)), -20, evaluate=False)
    original = _native.solve_real_rational_constraints_native
    calls = []

    def record(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", record)
    assert s.solveset(source, x, s.S.Reals) == s.FiniteSet(2)
    assert len(calls) == 2


@pytest.mark.parametrize("assignments, message", [
    (((0,),), "coverage is incomplete"),
    (((0,), (0,)), "coverage is malformed"),
    (((True,),), "coverage is malformed"),
    (((2,),), "coverage is malformed"),
])
def test_forged_case_enumeration_cannot_publish_partial_or_duplicate_answers(assignments, message, monkeypatch):
    x = s.Symbol("extrema_case_forge")
    source = s.Max(x, 0, evaluate=False)
    monkeypatch.setattr(_absolute_real, "product", lambda *args, **kwargs: iter(assignments))
    with pytest.raises(ValueError, match=message):
        s.solveset(source, x, s.S.Reals)


@pytest.mark.parametrize("corruption", ["comparator", "tie", "missing", "oversized", "operand", "difference"])
def test_independent_checker_rejects_forged_guards(corruption, monkeypatch):
    x = s.Symbol("extrema_guard_forge")
    source = s.Max(x, 0, evaluate=False)
    original = _absolute_real._case_guards

    def forge(*args):
        guards, operations = original(*args)
        if corruption == "comparator":
            operations[0] = "<="
        elif corruption == "tie":
            operations[0] = ">"
        elif corruption == "missing":
            guards.pop()
            operations.pop()
        elif corruption == "oversized":
            guards.append(guards[0])
            operations.append(operations[0])
        elif corruption == "operand":
            guards[0] = _native.Add(
                _native.py_integer(1),
                _native.Mul(_native.py_integer(-1), _native.py_integer(0),
                            evaluate=False).as_expr(),
                evaluate=False,
            ).as_expr()
        else:
            guards[0] = _native.py_integer(0)
        return guards, operations

    monkeypatch.setattr(_absolute_real, "_case_guards", forge)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="comparator|guard coverage|original source|ordered difference"):
        s.solveset(source, x, s.S.Reals)


def test_replacement_checker_rejects_a_forged_selected_operand(monkeypatch):
    x = s.Symbol("extrema_replacement_forge")
    source = s.Max(x, 0, evaluate=False)
    monkeypatch.setattr(_absolute_real, "_rebuild", lambda *args: _native.py_integer(0))
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="original source"):
        s.solveset(source, x, s.S.Reals)


@pytest.mark.parametrize("corruption", ["sequence", "comparator"])
def test_guard_checker_refuses_foreign_sequence_and_comparator_protocols(corruption, monkeypatch):
    x = s.Symbol("extrema_guard_owner")
    source = s.Max(x, 0, evaluate=False)
    original = _absolute_real._case_guards

    class ForeignSequence(list):
        __iter__ = _no_fallback

    class ForeignComparator(str):
        __ne__ = _no_fallback

    def forge(*args):
        guards, operations = original(*args)
        if corruption == "sequence":
            guards = ForeignSequence(guards)
        else:
            operations[0] = ForeignComparator("<=")
        return guards, operations

    monkeypatch.setattr(_absolute_real, "_case_guards", forge)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="exact concrete sequences|exact immutable operands and comparators"):
        s.solveset(source, x, s.S.Reals)



def test_reentrant_charging_cannot_resize_guards_after_size_admission(monkeypatch):
    x = s.Symbol("extrema_guard_resize")
    source = s.Max(x, 0, evaluate=False)
    make_guards = _absolute_real._case_guards
    charge = _absolute_real._charge_branch
    retained = []

    def record(*args):
        generated = make_guards(*args)
        retained.extend(generated)
        return generated

    def resize_during_charge(work, count=1):
        charge(work, count)
        if retained:
            guards, operations = retained
            guards.append(guards[0])
            operations.append(operations[0])
            retained.clear()

    monkeypatch.setattr(_absolute_real, "_case_guards", record)
    monkeypatch.setattr(_absolute_real, "_charge_branch", resize_during_charge)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with pytest.raises(ValueError, match="guard coverage is incomplete"):
        s.solveset(source, x, s.S.Reals)


@pytest.mark.parametrize("slot_owner, slot_name", [(Function, "_args"), (Basic, "_surface_args")])
def test_stale_extrema_arguments_cannot_change_the_original_claim(slot_owner, slot_name):
    x = s.Symbol("extrema_stale_" + slot_name)
    source = s.Max(x, 0, evaluate=False)
    slot_owner.__dict__[slot_name].__set__(source, (x + 1, s.Integer(0)))
    with pytest.raises(ValueError, match="retained arguments"):
        s.solveset(source, x, s.S.Reals)


def test_opaque_extremum_names_do_not_acquire_builtin_semantics():
    x = s.Symbol("extrema_opaque")
    source = s.Function("Max")(x, 0)
    with pytest.raises(NotImplementedError):
        s.solveset(source, x, s.S.Reals)


@pytest.mark.parametrize("during", [False, True])
def test_changed_extremum_ordering_policy_is_refused(during, monkeypatch):
    x = s.Symbol("extrema_class_policy")
    source = s.Max(x, 0, evaluate=False)
    original = _native.solve_real_rational_constraints_native
    if during:
        def mutate(*args, **kwargs):
            result = original(*args, **kwargs)
            monkeypatch.setattr(s.Max, "_pick_greater", False)
            return result
        monkeypatch.setattr(_native, "solve_real_rational_constraints_native", mutate)
    else:
        monkeypatch.setattr(s.Max, "_pick_greater", False)
    with pytest.raises(NotImplementedError, match="modified|opaque|closed"):
        s.solveset(source, x, s.S.Reals)


def test_source_mutation_during_a_native_branch_is_terminal(monkeypatch):
    x = s.Symbol("extrema_source_mutation")
    source = s.Max(x, 0, evaluate=False)
    original = _native.solve_real_rational_constraints_native

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        Function.__dict__["_args"].__set__(source, (x + 1, s.Integer(0)))
        return result

    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", mutate)
    with pytest.raises(RuntimeError, match="mutated"):
        s.solveset(source, x, s.S.Reals)


def test_later_native_failure_never_publishes_earlier_cases(monkeypatch):
    x = s.Symbol("extrema_late_failure")
    source = s.Max(x, 0, evaluate=False)
    original = _native.solve_real_rational_constraints_native
    calls = []

    def stop(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise ValueError("injected later extrema branch exhaustion")
        return original(*args, **kwargs)

    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", stop)
    with pytest.raises(ValueError, match="later extrema branch"):
        s.solveset(source, x, s.S.Reals)


def test_extrema_source_work_charges_the_active_caller_allowance(monkeypatch):
    from sympy.core import supervised_callback_session

    x = s.Symbol("extrema_caller_budget")
    source = s.Max(x, 0, evaluate=False)
    monkeypatch.setattr(_native, "solve_real_rational_constraints_native", _no_fallback)
    with supervised_callback_session(max_nested_steps=1):
        with pytest.raises(ValueError, match="nested native request budget exhausted"):
            s.solveset(source, x, s.S.Reals)
