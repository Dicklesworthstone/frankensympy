"""Arbitrary-precision integer roots, maximal powers, and request ownership."""

import pytest

import sympy as sp
from sympy.core import _native, supervised_callback_session
from sympy.ntheory import integer_nthroot, perfect_power


def test_existing_public_exports_keep_the_same_implementation():
    assert sp.integer_nthroot is integer_nthroot
    assert sp.perfect_power is perfect_power


@pytest.mark.parametrize("value,degree,expected", [
    (0, 1, (0, True)),
    (1, 2**65, (1, True)),
    (2, 2**65, (1, False)),
    (2**128, 2, (2**64, True)),
    (2**128 - 1, 2, (2**64 - 1, False)),
    (2**128 + 1, 2, (2**64, False)),
    (3**100, 100, (3, True)),
    (3**100 - 1, 100, (2, False)),
    (3**100 + 1, 100, (3, False)),
    (10**1000, 1000, (10, True)),
])
def test_exact_roots_and_neighbors_beyond_machine_integer_limits(value, degree, expected):
    actual = integer_nthroot(value, degree)
    assert actual == expected
    assert type(actual[0]) is int
    assert type(actual[1]) is bool
    assert integer_nthroot(sp.Integer(value), sp.Integer(degree)) == expected


def test_small_floor_roots_match_independent_integer_enumeration():
    for value in range(100):
        for degree in range(1, 9):
            expected = 0
            while (expected + 1)**degree <= value:
                expected += 1
            assert integer_nthroot(value, degree) == (expected, expected**degree == value)


def test_binary_transit_survives_cpythons_decimal_digit_limit():
    value = 10**5000
    assert integer_nthroot(value, 1) == (value, True)
    assert integer_nthroot(value, 5000) == (10, True)
    assert integer_nthroot(value - 1, 5000) == (9, False)
    assert integer_nthroot(value + 1, 5000) == (10, False)
    # Degree admission reads metadata; it does not copy this source-sized degree.
    assert integer_nthroot(value, 1 << 100_000) == (1, False)


@pytest.mark.parametrize("value,expected", [
    (0, False), (1, False), (-1, False), (2, False), (-16, False),
    (64, (2, 6)), (-64, (-4, 3)), (3**100, (3, 100)),
    (-(2**120), (-256, 15)), (2**4096, (2, 4096)),
    (2**127 - 1, False),
])
def test_perfect_power_returns_the_greatest_admitted_exponent(value, expected):
    actual = perfect_power(value)
    assert actual == expected
    if actual is not False:
        assert type(actual[0]) is type(actual[1]) is int
        assert actual[0]**actual[1] == value
    assert perfect_power(sp.Integer(value)) == expected


def test_signed_perfect_powers_match_an_independent_complete_small_table():
    expected = {}
    for base in range(-20, 21):
        if abs(base) < 2:
            continue
        for exponent in range(2, 9):
            value = base**exponent
            if abs(value) <= 256:
                previous = expected.get(value)
                if previous is None or exponent > previous[1]:
                    expected[value] = (abs(base) if value > 0 else base, exponent)
    for value in range(-256, 257):
        assert perfect_power(value) == expected.get(value, False)


@pytest.mark.parametrize("value", [True, False, 8.0, 8.5, "8"])
def test_noninteger_inputs_are_rejected_without_truncation(value):
    for call in [lambda: integer_nthroot(value, 3),
                 lambda: integer_nthroot(8, value),
                 lambda: perfect_power(value)]:
        with pytest.raises(ValueError, match="not an integer"):
            call()


def test_noninteger_rationals_are_admitted_only_by_the_perfect_power_operation():
    value = sp.Rational(8, 3)
    with pytest.raises(ValueError, match="not an integer"):
        integer_nthroot(value, 3)
    with pytest.raises(ValueError, match="not an integer"):
        integer_nthroot(8, value)
    assert perfect_power(value) is False


@pytest.mark.parametrize("value,expected", [
    (sp.Rational(8, 27), (sp.Rational(2, 3), 3)),
    (sp.Rational(16, 81), (sp.Rational(2, 3), 4)),
    (sp.Rational(-512, 729), (sp.Rational(-8, 9), 3)),
    (sp.Rational(1, 64), (sp.Rational(1, 2), 6)),
    (sp.Rational(-1, 64), (sp.Rational(-1, 4), 3)),
    (sp.Rational(4, 81), (sp.Rational(2, 9), 2)),
    (sp.Rational(1, 2), False),
    (sp.Rational(-16, 81), False),
    (sp.Rational(8, 81), False),
])
def test_rational_perfect_powers_preserve_the_greatest_exponent_and_exact_base(value, expected):
    actual = perfect_power(value)
    assert actual == expected
    if actual is not False:
        assert isinstance(actual[0], sp.Rational)
        assert type(actual[1]) is int
        assert actual[0] ** actual[1] == value


def test_large_rational_perfect_power_input_and_output_use_binary_transit():
    base = 10**4500 + 1
    assert perfect_power(sp.Rational(base**2, 4)) == (sp.Rational(base, 2), 2)
    assert perfect_power(sp.Rational(4, base**2)) == (sp.Rational(2, base), 2)


def test_rational_shell_result_cannot_publish_after_cancellation(monkeypatch):
    original = _native.rational_perfect_power_fn

    def cancelled_after_native(*args, **kwargs):
        result = original(*args, **kwargs)
        kwargs["session"].cancel()
        return result

    monkeypatch.setattr(_native, "rational_perfect_power_fn", cancelled_after_native)
    with supervised_callback_session(max_nested_steps=100_000):
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            perfect_power(sp.Rational(8, 27))


def test_custom_rational_hooks_are_not_part_of_exact_admission():
    class ForeignRational(sp.Rational):
        @property
        def p(self):
            raise AssertionError("custom rational numerator hook")

        @property
        def q(self):
            raise AssertionError("custom rational denominator hook")

    with pytest.raises(ValueError):
        perfect_power(ForeignRational(8, 27))


def test_custom_integer_and_printer_hooks_are_never_invoked():
    calls = []

    class ForeignInteger(int):
        def __int__(self):
            calls.append("int")
            raise AssertionError("custom coercion")

        def __index__(self):
            calls.append("index")
            raise AssertionError("custom coercion")

        def __str__(self):
            calls.append("str")
            raise AssertionError("custom printer")

        def __repr__(self):
            calls.append("repr")
            raise AssertionError("custom printer")

    value = ForeignInteger(8)
    with pytest.raises(ValueError):
        integer_nthroot(value, 3)
    with pytest.raises(ValueError):
        integer_nthroot(8, value)
    with pytest.raises(ValueError):
        perfect_power(value)
    assert calls == []


@pytest.mark.parametrize("value,degree,message", [
    (-8, 3, "y must be nonnegative"),
    (8, 0, "n must be positive"),
    (8, -3, "n must be positive"),
])
def test_integer_root_domain_errors(value, degree, message):
    with pytest.raises(ValueError, match=message):
        integer_nthroot(value, degree)


def test_native_refusal_cannot_fall_back_to_python_root_or_power_search(monkeypatch):
    def refused(*args, **kwargs):
        raise RuntimeError("injected integer-root resource refusal")

    monkeypatch.setattr(_native, "integer_nth_root_fn", refused)
    monkeypatch.setattr(_native, "perfect_power_fn", refused)
    monkeypatch.setattr(_native, "rational_perfect_power_fn", refused)
    with pytest.raises(RuntimeError, match="injected integer-root resource refusal"):
        integer_nthroot(64, 3)
    with pytest.raises(RuntimeError, match="injected integer-root resource refusal"):
        perfect_power(64)
    with pytest.raises(RuntimeError, match="injected integer-root resource refusal"):
        perfect_power(sp.Rational(8, 27))


@pytest.mark.parametrize("call", [
    lambda: integer_nthroot(0, 1),
    lambda: integer_nthroot(1, 2**65),
    lambda: integer_nthroot(68, 3),
    lambda: perfect_power(0),
    lambda: perfect_power(64),
    lambda: perfect_power(65),
    lambda: perfect_power(sp.Rational(128, 1458)),
    lambda: perfect_power(sp.Rational(8, 81)),
])
def test_compute_and_result_publication_debit_one_cumulative_request(call):
    with supervised_callback_session(max_nested_steps=100_000_000) as measured:
        expected = call()
        cost = measured.consumed_nested_steps
        assert cost > 0
        assert call() == expected
        assert measured.consumed_nested_steps == 2 * cost
    with supervised_callback_session(max_nested_steps=cost - 1) as session:
        with pytest.raises(ValueError, match="nested native request budget exhausted"):
            call()
        consumed = session.consumed_nested_steps
        assert consumed <= session.max_nested_steps
        assert session.cancelled
        with pytest.raises(RuntimeError, match="cancelled|tainted"):
            call()
        assert session.consumed_nested_steps == consumed


def test_cancelled_request_cannot_publish_trivial_or_absent_results():
    with supervised_callback_session(max_nested_steps=100_000) as session:
        session.cancel()
        for call in [lambda: integer_nthroot(0, 1),
                     lambda: integer_nthroot(1, 1 << 1000),
                     lambda: perfect_power(0),
                     lambda: perfect_power(-1),
                     lambda: perfect_power(2),
                     lambda: perfect_power(sp.Rational(8, 27)),
                     lambda: perfect_power(sp.Rational(8, 81))]:
            with pytest.raises(RuntimeError, match="cancelled|tainted"):
                call()
        assert session.consumed_nested_steps == 0


def test_source_size_refusal_is_distinct_from_nonexistence():
    oversized = 1 << 65_536
    with pytest.raises(RuntimeError, match="source exceeds 65536 bits"):
        integer_nthroot(oversized, 1)
    with pytest.raises(RuntimeError, match="source exceeds 65536 bits"):
        perfect_power(oversized)
    with pytest.raises(RuntimeError, match="source exceeds 65536 bits"):
        perfect_power(sp.Rational(1, oversized))


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("name,arguments", [
    ("integer_nth_root_fn", (68, 3)),
    ("perfect_power_fn", (64,)),
    ("rational_perfect_power_fn", (8, 27)),
])
def test_failed_ownership_probe_preserves_error_and_stops_request(name, arguments, repeated):
    import threading

    original_ident = threading.get_ident
    marker = LookupError("integer ownership probe failed")
    probes = []

    def failing_ident():
        probes.append(True)
        if repeated or len(probes) == 1:
            raise marker
        return original_ident()

    native_call = getattr(_native, name)
    with supervised_callback_session(max_nested_steps=100_000) as session:
        caught = None
        threading.get_ident = failing_ident
        try:
            try:
                native_call(*arguments, session=session)
            except BaseException as error:
                caught = error
        finally:
            threading.get_ident = original_ident

        assert caught is marker
        assert probes == [True]
        assert session.cancelled
        assert not session.unknown_effect_tainted
        assert session.current_reentrancy_depth == 0
        assert session.consumed_nested_steps == 0
        for _ in range(2):
            with pytest.raises(RuntimeError, match="cancelled|tainted"):
                native_call(*arguments, session=session)
        assert probes == [True]
        assert session.consumed_nested_steps == 0


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("once", [False, True])
def test_caught_integer_ownership_failure_refuses_outer_publication(repeated, once):
    import threading

    original_ident = threading.get_ident
    marker = LookupError("nested integer ownership probe failed")
    probes, calls = [], []

    def failing_ident():
        probes.append(True)
        if repeated or len(probes) == 1:
            raise marker
        return original_ident()

    with supervised_callback_session(max_nested_steps=100_000) as session:
        def callback():
            calls.append(True)
            caught = None
            threading.get_ident = failing_ident
            try:
                try:
                    _native.integer_nth_root_fn(68, 3, session=session)
                except BaseException as error:
                    caught = error
            finally:
                threading.get_ident = original_ident
            assert caught is marker
            return 4

        def invoke():
            if once:
                return session.invoke_once("integer-root", "owner", "args", 1, callback, ())
            return session.invoke_fresh("integer-root", "owner", 1, callback, ())

        for _ in range(2):
            with pytest.raises(RuntimeError, match="unknown|cancelled"):
                invoke()
        assert calls == [True]
        assert probes == [True]
        assert session.cancelled and session.unknown_effect_tainted
        assert session.current_reentrancy_depth == 0
        assert session.cached_effect_count() == 0
        assert session.invocations == 1
        assert session.consumed_nested_steps == 0
        assert all(row[3] != "ok" for row in session.trace())


def test_foreign_thread_failure_preserves_the_owners_integer_request():
    import threading

    with supervised_callback_session(max_nested_steps=100_000) as session:
        assert _native.integer_nth_root_fn(68, 3, session=session) == (4, False)
        consumed = session.consumed_nested_steps
        failures, results = [], []

        def wrong_owner():
            try:
                results.append(_native.integer_nth_root_fn(125, 3, session=session))
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(target=wrong_owner)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert results == [] and len(failures) == 1
        assert isinstance(failures[0], RuntimeError)
        assert "ownership violation" in str(failures[0])
        assert not session.cancelled and not session.unknown_effect_tainted
        assert session.consumed_nested_steps == consumed
        assert session.current_reentrancy_depth == 0
        assert session.invocations == 0 and session.cached_effect_count() == 0
        assert _native.integer_nth_root_fn(68, 3, session=session) == (4, False)
        assert session.consumed_nested_steps == 2 * consumed
