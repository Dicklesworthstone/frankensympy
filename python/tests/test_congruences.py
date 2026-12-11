"""Public exact CRT, general congruences and terminal request behavior."""

from math import lcm

import pytest

import sympy as sp
from sympy.core import _native, supervised_callback_session
from sympy.ntheory import crt as package_crt
from sympy.ntheory import solve_congruence as package_solve_congruence
from sympy.ntheory.modular import crt, solve_congruence


def test_public_module_paths_and_builtin_integer_results():
    assert crt is package_crt is sp.crt
    assert solve_congruence is package_solve_congruence
    for result in [
        crt([3, 5], [1, 2]),
        crt([6, 8], [2, 6]),
        solve_congruence((2, 6), (6, 8)),
    ]:
        assert type(result) is tuple
        assert all(type(value) is int for value in result)


@pytest.mark.parametrize("moduli,residues,expected", [
    ([3, 5, 7], [2, 3, 2], (23, 105)),
    ([99, 97, 95], [49, 76, 65], (639985, 912285)),
    ([6, 8], [2, 6], (14, 24)),
    ([3, 6], [2, 5], (5, 6)),
    ([6, 8, 15], [2, 6, 14], (14, 120)),
    ([12, 6, 17], [3, 4, 2], None),
    ([1, 6], [123, 2], (2, 6)),
    ([], [], (0, 1)),
])
def test_checked_crt_solves_non_coprime_and_coprime_systems(moduli, residues, expected):
    assert crt(moduli, residues) == expected


def test_checked_crt_preserves_a_valid_product_period_and_unchecked_candidate():
    assert crt([6, 8], [0, 0]) == (0, 48)
    assert crt([6, 8], [2, 6], check=False) == (28, 48)
    assert crt([6, 8], [2, 6], symmetric=True, check=False) == (-20, 48)
    assert crt([12, 6, 17], [3, 4, 2], check=False) == (954, 1224)
    assert crt([], [], check=False) == (0, 1)


def test_integer_columns_preserve_pinned_zip_and_empty_conventions():
    assert crt([], [7]) == (0, 1)
    assert crt([3, 5], [1]) == (10, 15)
    assert crt([3], [1, 2]) == (1, 3)
    assert crt([3, 5], []) == (0, 15)


def test_small_general_systems_match_independent_complete_enumeration():
    for first in range(1, 9):
        for second in range(1, 9):
            period = lcm(first, second)
            for left in range(first):
                for right in range(second):
                    root = next(
                        (x for x in range(period)
                         if x % first == left and x % second == right),
                        None,
                    )
                    expected = None if root is None else (root, period)
                    assert solve_congruence((left, first), (right, second)) == expected
                    assert solve_congruence((right, second), (left, first)) == expected


def test_signed_moduli_and_symmetric_selection_follow_the_pinned_profile():
    assert crt([-3, 5], [1, 2]) == (-8, -15)
    assert crt([-6, 8], [2, 6]) == (-10, -24)
    assert crt([-6, 8], [2, 6], symmetric=True) == (38, -24)
    assert crt([-6, 8], [0, 0], symmetric=True) == (48, -48)
    assert solve_congruence((2, -6), (6, 8)) == (-10, -24)
    assert solve_congruence((2, -6), (6, 8), symmetric=True) == (14, -24)
    assert solve_congruence((0, -1), symmetric=True) == (1, -1)


def test_repeated_moduli_are_checked_before_deduplication():
    assert solve_congruence((2, 6), (8, 6)) == (2, 6)
    assert solve_congruence((2, 6), (3, 6)) is None
    assert solve_congruence((2, -6), (2, -6)) == (-4, -6)
    assert solve_congruence((2, -6), (2, -6), check=False) == (2, 6)
    assert solve_congruence((2, -6), (2, -6), (6, 8)) == (-10, -24)
    assert solve_congruence((2, -6), (2, -6), (6, 8), check=False) == (14, 24)


def test_sympy_integer_sources_and_bounded_iterables_are_admitted():
    assert crt([sp.Integer(6), sp.Integer(8)], [sp.Integer(2), sp.Integer(6)]) == (14, 24)
    assert solve_congruence((sp.Integer(2), 6), (6, sp.Integer(8))) == (14, 24)
    assert crt((m for m in [3, 5]), (r for r in [1, 2])) == (7, 15)
    assert solve_congruence(iter([2, 6]), iter([6, 8])) == (14, 24)


def test_thousands_of_digits_never_need_decimal_transit():
    value = 10**5000
    assert crt([value], [value - 17]) == (value - 17, value)
    assert crt([value, 3], [value - 1, 1]) == (2*value - 1, 3*value)
    assert solve_congruence((value - 1, value), (2*value - 1, 2*value)) == (
        2*value - 1, 2*value,
    )
    assert solve_congruence((value - 1, value), (2*value - 2, 2*value)) is None


@pytest.mark.parametrize("value", [True, False, 3.0, 3.5, "3", sp.Rational(3, 2)])
def test_exact_integer_admission_refuses_lossy_sources(value):
    with pytest.raises(ValueError):
        crt([value, 5], [1, 2])
    with pytest.raises(ValueError):
        crt([3, 5], [value, 2])
    with pytest.raises(ValueError):
        solve_congruence((value, 3), (2, 5))
    # The bounded native lane remains exact-integer-only with check=False.
    with pytest.raises(ValueError):
        crt([3, 5], [value, 2], check=False)


def test_custom_integer_conversion_hooks_are_not_invoked():
    calls = []

    class CustomInteger(int):
        def __int__(self):
            calls.append("int")
            raise AssertionError("custom converter")
        def __index__(self):
            calls.append("index")
            raise AssertionError("custom index")

    with pytest.raises(ValueError):
        crt([3, 5], [CustomInteger(1), 2])
    with pytest.raises(ValueError):
        solve_congruence((CustomInteger(1), 3))
    assert calls == []


def test_zero_modulus_empty_general_system_and_malformed_pairs_keep_errors():
    with pytest.raises(ZeroDivisionError):
        crt([0, 5], [2, 2])
    with pytest.raises(ZeroDivisionError):
        solve_congruence((2, 0))
    with pytest.raises(ValueError, match="not enough values"):
        solve_congruence()
    with pytest.raises(UnboundLocalError):
        solve_congruence(check=False)
    for pair in [(), (1,), (1, 2, 3)]:
        with pytest.raises(ValueError):
            solve_congruence(pair)


@pytest.mark.parametrize("function,arguments", [
    (crt, ([], [])),
    (crt, ([6, 8], [2, 6])),
    (crt, ([6, 8], [1, 2])),
    (solve_congruence, ((2, 6), (6, 8))),
    (solve_congruence, ((2, 6), (3, 6))),
])
def test_public_work_is_cumulative_and_publication_refusal_is_terminal(function, arguments):
    with supervised_callback_session(max_nested_steps=100_000_000) as measured:
        expected = function(*arguments)
        cost = measured.consumed_nested_steps
        assert cost > 0
        assert function(*arguments) == expected
        assert measured.consumed_nested_steps == 2*cost
    with supervised_callback_session(max_nested_steps=cost) as exact:
        assert function(*arguments) == expected
        assert exact.consumed_nested_steps == cost
    with supervised_callback_session(max_nested_steps=cost - 1) as short:
        with pytest.raises(ValueError, match="nested native request budget exhausted"):
            function(*arguments)
        assert short.cancelled
        spent = short.consumed_nested_steps
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            function(*arguments)
        assert short.consumed_nested_steps == spent


@pytest.mark.parametrize("function,arguments", [
    (crt, ([], [])),
    (crt, ([0], [0])),
    (solve_congruence, ()),
    (solve_congruence, ((2, 6), (3, 6))),
])
def test_cancellation_precedes_trivial_absent_and_invalid_results(function, arguments):
    with supervised_callback_session(max_nested_steps=100_000) as session:
        session.cancel()
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            function(*arguments)
        assert session.consumed_nested_steps == 0


def test_reentrant_flag_or_iterable_cancellation_cannot_publish():
    with supervised_callback_session(max_nested_steps=100_000) as session:
        class CancellingFlag:
            def __bool__(self):
                session.cancel()
                return True
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            crt([3, 5], [1, 2], symmetric=CancellingFlag())
    with supervised_callback_session(max_nested_steps=100_000) as session:
        class CancellingIterable:
            def __iter__(self):
                session.cancel()
                return iter([3, 5])
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            crt(CancellingIterable(), [1, 2])


def test_custom_flags_share_invocation_limits_and_are_never_memoized():
    calls = []

    class Flag:
        def __bool__(self):
            calls.append("truth")
            return True

    flag = Flag()
    with supervised_callback_session(max_nested_steps=100_000, max_invocations=2):
        assert crt([3, 5], [1, 2], check=flag) == (7, 15)
        assert crt([3, 5], [1, 2], check=flag) == (7, 15)
    assert calls == ["truth", "truth"]
    calls.clear()
    with supervised_callback_session(max_nested_steps=100_000, max_invocations=1):
        assert crt([3, 5], [1, 2], check=flag) == (7, 15)
        with pytest.raises(ValueError, match="invocation count.*budget"):
            solve_congruence((2, 6), (6, 8), symmetric=flag)
    assert calls == ["truth"]


def test_custom_flag_reentrancy_uses_the_same_supervised_owner():
    class InnerFlag:
        def __bool__(self):
            raise AssertionError("reentrant truth hook bypassed its depth limit")

    class OuterFlag:
        def __bool__(self):
            crt([3, 5], [1, 2], check=InnerFlag())
            return True

    with supervised_callback_session(max_nested_steps=100_000, max_reentrancy_depth=1):
        with pytest.raises(RuntimeError, match="reentrancy depth"):
            crt([3, 5], [1, 2], symmetric=OuterFlag())


def test_count_and_source_bounds_raise_errors_instead_of_none():
    with supervised_callback_session(max_nested_steps=100_000) as session:
        with pytest.raises(RuntimeError, match="1024"):
            crt([1] * 1025, [0] * 1025)
        assert session.cancelled
    with pytest.raises(RuntimeError, match="source exceeds 65536"):
        crt([1 << 65536], [0])
    with pytest.raises(RuntimeError, match="combined modulus height"):
        crt([1 << 32768, 1 << 32768], [0, 0])
    with pytest.raises(RuntimeError, match="aggregate input"):
        crt([1], [1 << 65535] * 4)


def test_native_refusal_is_not_retried_as_a_python_fallback(monkeypatch):
    def stopped(*_args, **_kwargs):
        raise RuntimeError("injected exact congruence refusal")
    monkeypatch.setattr(_native, "crt_fn", stopped)
    monkeypatch.setattr(_native, "solve_congruence_fn", stopped)
    with pytest.raises(RuntimeError, match="injected exact congruence refusal"):
        crt([6, 8], [2, 6])
    with pytest.raises(RuntimeError, match="injected exact congruence refusal"):
        solve_congruence((2, 6), (6, 8))

