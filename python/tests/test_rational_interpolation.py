"""Exact rational interpolation profiles, complete witnesses and ownership."""

from fractions import Fraction
from itertools import permutations

import pytest
import sympy as sp

NATIVE = hasattr(sp.Integer(1), "_value")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy checked rational interpolation")


def samples(index, x):
    return (
        ([(0, 1), (1, sp.Rational(1, 2)), (2, sp.Rational(1, 3))], 0, 1/(x + 1)),
        ([(0, 0), (1, 1), (2, 4)], 1, -2*x/(x - 3)),
        ([(0, 0), (1, 1), (2, 4)], 2, x**2),
        ([(1, -210), (2, -35), (3, 105), (4, 231), (5, 350), (6, 465)],
         2, (105*x**2 - 525)/(x + 1)),
        ([(sp.Rational(1, 2), sp.Rational(2, 3)),
          (sp.Rational(3, 2), sp.Rational(2, 5))], 0, 1/(x + 1)),
        ([(1, -1), (2, 0), (3, 2), (4, sp.Rational(22, 5)), (5, 7), (6, sp.Rational(68, 7))],
         2, (3*x**2 - 7*x + 2)/(x + 1)),
    )[index]


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("target_kind", ("symbol", "positive", "dummy"))
def test_profile_exact_rational_and_polynomial_fits(index, target_kind):
    x = (sp.Dummy("interpolation_axis") if target_kind == "dummy"
         else sp.Symbol("interpolation_axis", **({"positive": True} if target_kind == "positive" else {})))
    data, degree, expected = samples(index, x)
    result = sp.rational_interpolate(data, degree, X=x)
    assert result == expected
    assert result.free_symbols <= {x}


@pytest.mark.parametrize("order", tuple(permutations(range(3))))
def test_profile_original_sample_order_does_not_change_the_rational_function(order):
    x = sp.Symbol("x")
    original = [(0, 1), (1, sp.Rational(1, 2)), (2, sp.Rational(1, 3))]
    data = [original[index] for index in order]
    assert sp.rational_interpolate(data, 0, X=x) == 1/(x + 1)


@pytest.mark.parametrize("outer", (tuple, list))
@pytest.mark.parametrize("row", (tuple, list))
def test_profile_builtin_coordinate_containers(outer, row):
    x = sp.Symbol("x")
    data = outer(row(pair) for pair in ((0, 0), (1, 1), (2, 4)))
    assert sp.rational_interpolate(data, 2, X=x) == x**2


@pytest.mark.parametrize("degree", (0, 1, 2))
def test_profile_zero_data_has_canonical_unit_denominator(degree):
    x = sp.Symbol("x")
    assert sp.rational_interpolate([(0, 0), (1, 0), (2, 0)], degree, X=x) == 0


@pytest.mark.parametrize("node,value", ((0, 7), (-3, -5), (sp.Rational(2, 3), sp.Rational(4, 7))))
def test_profile_one_point_is_an_exact_constant(node, value):
    x = sp.Symbol("x")
    assert sp.rational_interpolate([(node, value)], 0, X=x) == value


def test_profile_64_samples_of_a_low_degree_rational_function():
    x = sp.Symbol("x")
    data = [(index, sp.Rational(1, index + 1)) for index in range(64)]
    assert sp.rational_interpolate(data, 0, X=x) == 1/(x + 1)


@native_only
@pytest.mark.parametrize("index", (0, 1, 2))
def test_impossible_data_is_refused_after_complete_verification(index):
    data, degree = (
        ([(0, 0), (1, 1)], 0),
        ([(0, 0), (1, 0), (2, 1)], 1),
        ([(0, 17), (1, 1), (2, sp.Rational(1, 2)), (3, sp.Rational(1, 3))], 1),
    )[index]
    with pytest.raises(ValueError, match="no rational interpolant"):
        sp.rational_interpolate(data, degree)


@pytest.mark.skipif(NATIVE, reason="Pinned upstream accepts noninterpolants for these inputs")
@pytest.mark.parametrize("index", (0, 1, 2))
def test_oracle_discrepancy_impossible_data_returns_an_invalid_expression(index):
    x = sp.Symbol("x")
    data, degree = (
        ([(0, 0), (1, 1)], 0),
        ([(0, 0), (1, 0), (2, 1)], 1),
        ([(0, 17), (1, 1), (2, sp.Rational(1, 2)), (3, sp.Rational(1, 3))], 1),
    )[index]
    result = sp.rational_interpolate(data, degree, X=x)
    assert not all(result.subs(x, node) == value for node, value in data)


@native_only
@pytest.mark.parametrize("data", ([(0, 1), (0, 1)], [(0, 1), (0, 2)],
                                   [(1, 1), (sp.Rational(2, 2), 1)]))
def test_duplicate_abscissas_are_refused(data):
    with pytest.raises(ValueError, match="distinct"):
        sp.rational_interpolate(data, 0)


@native_only
def test_negative_degree_and_excess_sample_count_refuse():
    with pytest.raises(ValueError, match="nonnegative"):
        sp.rational_interpolate([(0, 1), (1, 2)], -1)
    with pytest.raises(ValueError, match="64"):
        sp.rational_interpolate([(index, 1) for index in range(65)], 0)


@native_only
@pytest.mark.parametrize("member", ("raw_numerator", "raw_denominator", "numerator", "denominator",
                                    "multiplier", "bezout_numerator", "bezout_denominator"))
def test_every_certificate_member_is_independently_checked(monkeypatch, member):
    from sympy.polys import _rational_interpolation as implementation

    generate = implementation._generate

    def forge(*args, **kwargs):
        proof = generate(*args, **kwargs)
        proof[member][0] = Fraction(97)
        return proof

    monkeypatch.setattr(implementation, "_generate", forge)
    data = [(0, sp.Rational(1, 2)), (1, sp.Rational(2, 3)), (2, sp.Rational(3, 4))]
    with pytest.raises(RuntimeError, match="verification"):
        sp.rational_interpolate(data, 1)


@native_only
def test_zero_raw_pair_cannot_certify_false_impossibility(monkeypatch):
    from sympy.polys import _rational_interpolation as implementation

    def forge(*args, **kwargs):
        return {
            "raw_numerator": {}, "raw_denominator": {},
            "numerator": {}, "denominator": {0: Fraction(1)}, "multiplier": {},
            "bezout_numerator": {}, "bezout_denominator": {0: Fraction(1)},
        }

    monkeypatch.setattr(implementation, "_generate", forge)
    with pytest.raises(RuntimeError, match="nonzero raw denominator"):
        sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)


@native_only
def test_removable_raw_witness_holes_do_not_refuse_a_valid_reduced_function(monkeypatch):
    from sympy.polys import _rational_interpolation as implementation

    def propose(*args, **kwargs):
        return {
            "raw_numerator": {1: Fraction(1)}, "raw_denominator": {1: Fraction(1)},
            "numerator": {0: Fraction(1)}, "denominator": {0: Fraction(1)},
            "multiplier": {1: Fraction(1)},
            "bezout_numerator": {}, "bezout_denominator": {0: Fraction(1)},
        }

    monkeypatch.setattr(implementation, "_generate", propose)
    assert sp.rational_interpolate([(0, 1), (1, 1), (2, 1)], 1) == 1


@native_only
def test_sample_equations_and_monic_denominator_do_not_prove_coprimeness(monkeypatch):
    from sympy.polys import _rational_interpolation as implementation

    p, q = ({2: Fraction(1), 1: Fraction(4), 0: Fraction(3)},
            {2: Fraction(1), 1: Fraction(5), 0: Fraction(6)})

    def forge(*args, **kwargs):
        return {
            "raw_numerator": dict(p), "raw_denominator": dict(q),
            "numerator": dict(p), "denominator": dict(q), "multiplier": {0: Fraction(1)},
            "bezout_numerator": {0: Fraction(-1)}, "bezout_denominator": {0: Fraction(1)},
        }

    monkeypatch.setattr(implementation, "_generate", forge)
    data = [(index, sp.Rational(index + 1, index + 2)) for index in range(5)]
    with pytest.raises(RuntimeError, match="coprime"):
        sp.rational_interpolate(data, 2)


@native_only
def test_generator_cannot_replace_the_verifiers_immutable_original_samples(monkeypatch):
    from sympy.polys import _rational_interpolation as implementation

    generate = implementation._generate

    def forge(points, degree, work):
        assert type(points) is tuple and all(type(pair) is tuple for pair in points)
        changed = (*points[:-1], (points[-1][0], (99, 1)))
        return generate(changed, degree, work)

    monkeypatch.setattr(implementation, "_generate", forge)
    data = [(0, sp.Rational(1, 2)), (1, sp.Rational(2, 3)), (2, sp.Rational(3, 4))]
    with pytest.raises(RuntimeError, match="raw sample"):
        sp.rational_interpolate(data, 1)


@native_only
@pytest.mark.parametrize("member", (0, 1))
def test_actual_numerator_and_denominator_are_projected_again(monkeypatch, member):
    from sympy.polys import _arithmetic

    build, calls = _arithmetic._expression, 0

    def substitute(*args, **kwargs):
        nonlocal calls
        value = build(*args, **kwargs)
        index = calls
        calls += 1
        return value + 1 if index == member else value

    monkeypatch.setattr(_arithmetic, "_expression", substitute)
    with pytest.raises(RuntimeError, match="verification"):
        sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)


@native_only
def test_actual_final_quotient_is_bound_to_verified_polynomials(monkeypatch):
    from sympy.polys import _rational_interpolation as implementation

    monkeypatch.setattr(implementation, "_quotient", lambda numerator, denominator: numerator)
    with pytest.raises(RuntimeError, match="actual quotient"):
        sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)


@native_only
@pytest.mark.parametrize("mode", ("outer", "row", "value"))
def test_original_nested_data_is_retained_before_the_first_charge(monkeypatch, mode):
    from sympy.polys import _coefficient_queries

    data = [[0, 1], [1, sp.Rational(1, 2)]]
    charge, changed = _coefficient_queries._charge, False

    def mutate(*args, **kwargs):
        nonlocal changed
        result = charge(*args, **kwargs)
        if not changed:
            changed = True
            if mode == "outer":
                data.reverse()
            elif mode == "row":
                data[0].append(99)
            else:
                data[0][1] = 99
        return result

    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        sp.rational_interpolate(data, 0)
    assert changed


@native_only
def test_typed_target_survives_original_session_creation(monkeypatch):
    import threading

    target = sp.Symbol("retained_interpolation_target", positive=True)
    data = [(0, 1), (1, sp.Rational(1, 2))]
    identify, changed = threading.get_ident, False
    owner = identify()

    def mutate():
        nonlocal changed
        current = identify()
        if current == owner and not changed:
            changed = True
            target._assumptions["positive"] = False
        return current

    monkeypatch.setattr(threading, "get_ident", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        sp.rational_interpolate(data, 0, X=target)
    assert changed


@native_only
def test_original_integer_owner_cannot_carry_a_rational_payload(monkeypatch):
    from sympy.core import Basic

    value = sp.Integer(1019)
    monkeypatch.setattr(value, "_value", Basic.__dict__["_value"].__get__(sp.Rational(2, 3), Basic))
    with pytest.raises(ValueError, match="integer owner"):
        sp.rational_interpolate([(0, value), (1, 1)], 0)


@native_only
def test_final_output_is_retained_through_publication(monkeypatch):
    from sympy.core import Basic
    from sympy.polys import _coefficient_queries, _rational_interpolation as implementation

    capture, charge, phase = implementation._Output, _coefficient_queries._charge, implementation._Work.next_phase
    outputs, publishing = [], False
    replacement = Basic.__dict__["_value"].__get__(sp.Integer(99), Basic)

    def snapshot(value, generators):
        result = capture(value, generators)
        outputs.append(value)
        return result

    def next_phase(work, name):
        nonlocal publishing
        phase(work, name)
        publishing = name == "publication"

    def mutate(*args, **kwargs):
        result = charge(*args, **kwargs)
        if publishing:
            monkeypatch.setattr(outputs[-1], "_value", replacement)
        return result

    monkeypatch.setattr(implementation, "_Output", snapshot)
    monkeypatch.setattr(implementation._Work, "next_phase", next_phase)
    monkeypatch.setattr(_coefficient_queries, "_charge", mutate)
    with pytest.raises(RuntimeError, match="mutat"):
        sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)
    assert publishing and len(outputs) == 3


@native_only
@pytest.mark.parametrize("action", ("cancel", "owner"))
def test_final_guard_cannot_cancel_or_change_native_owners(monkeypatch, action):
    from sympy.core import _native, supervised_callback_session
    from sympy.polys import _coefficient_queries, _rational_interpolation as implementation

    phase, unchanged = implementation._Work.next_phase, implementation._Output.unchanged
    publishing, changed = False, False

    def next_phase(work, name):
        nonlocal publishing
        phase(work, name)
        publishing = name == "publication"

    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        def mutate(output):
            nonlocal changed
            unchanged(output)
            if publishing and not changed:
                changed = True
                if action == "cancel":
                    _coefficient_queries._SESSION_CANCEL(request)
                else:
                    monkeypatch.setattr(_native, "polynomial_terms_native", lambda *args: [])

        monkeypatch.setattr(implementation._Work, "next_phase", next_phase)
        monkeypatch.setattr(implementation._Output, "unchanged", mutate)
        with pytest.raises(RuntimeError if action == "cancel" else TypeError, match="cancelled|original"):
            sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)
        assert changed


@native_only
def test_exact_request_budget_is_cumulative():
    from sympy.core import supervised_callback_session

    data = [(0, 1), (1, sp.Rational(1, 2))]
    with supervised_callback_session(max_nested_steps=64_000_000) as measured:
        sp.rational_interpolate(data, 0)
        cost = measured.consumed_nested_steps
    assert cost > 0
    with supervised_callback_session(max_nested_steps=cost) as exact:
        sp.rational_interpolate(data, 0)
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises((RuntimeError, ValueError)):
            sp.rational_interpolate(data, 0)
        assert short.cancelled or short.unknown_effect_tainted
    with supervised_callback_session(max_nested_steps=2*cost - 1) as shared:
        sp.rational_interpolate(data, 0)
        with pytest.raises((RuntimeError, ValueError)):
            sp.rational_interpolate(data, 0)
        assert shared.cancelled or shared.unknown_effect_tainted


@native_only
def test_native_projection_work_counts_toward_verification_allowance(monkeypatch):
    from sympy.core import supervised_callback_session
    from sympy.polys import _coefficient_queries, _rational_interpolation as implementation

    project = _coefficient_queries._project

    def spend(source, bindings, domain, order, session):
        result = project(source, bindings, domain, order, session)
        _coefficient_queries._charge(session, implementation._PHASE_STEPS)
        return result

    monkeypatch.setattr(_coefficient_queries, "_project", spend)
    with supervised_callback_session(max_nested_steps=64_000_000) as request:
        with pytest.raises(ValueError, match="bounded phase"):
            sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)
        assert request.cancelled and request.consumed_nested_steps < request.max_nested_steps


@native_only
def test_projection_failure_is_never_retried(monkeypatch):
    from sympy.polys import _coefficient_queries

    error = RuntimeError("stopped exact rational interpolation")

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(_coefficient_queries, "_project", refuse)
    with pytest.raises(RuntimeError) as caught:
        sp.rational_interpolate([(0, 1), (1, sp.Rational(1, 2))], 0)
    assert caught.value is error


@native_only
def test_candidate_fraction_storage_is_frozen_before_reentrant_charge():
    from sympy.polys import _rational_interpolation as implementation

    coefficient = Fraction(3, 7)
    candidate = {name: {} for name in implementation._MEMBERS}
    candidate["raw_denominator"] = {0: coefficient}

    class Work:
        def integers(self, *values):
            coefficient._numerator = 1 << 5000

    assert implementation._freeze(candidate, Work())["raw_denominator"] == {(0,): (3, 7)}


@native_only
def test_general_iterators_refuse_without_consuming_user_code():
    class Source:
        def __iter__(self):
            raise AssertionError("unsupported interpolation data must not be iterated")

    with pytest.raises(NotImplementedError, match="list or tuple"):
        sp.rational_interpolate(Source(), 0)
