//! Execute the real PyO3 boundary against independent integer enumeration.

use super::*;
use std::ffi::CString;

fn run(source: &str) {
    Python::initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "integer_root_test_owner").unwrap();
        module
            .add_function(wrap_pyfunction!(integer_nth_root_fn, &module).unwrap())
            .unwrap();
        module
            .add_function(wrap_pyfunction!(perfect_power_fn, &module).unwrap())
            .unwrap();
        module
            .add_function(wrap_pyfunction!(rational_perfect_power_fn, &module).unwrap())
            .unwrap();
        module.add_class::<PySupervisedCallbackSession>().unwrap();
        let namespace = PyDict::new(py);
        namespace.set_item("native", &module).unwrap();
        py.run(
            CString::new(source).unwrap().as_c_str(),
            Some(&namespace),
            Some(&namespace),
        )
        .unwrap();
    });
}

#[test]
fn floor_and_exactness_match_independent_small_integer_enumeration() {
    run(r#"
for value in range(401):
    for degree in range(1, 13):
        expected = 0
        while (expected + 1) ** degree <= value:
            expected += 1
        root, exact = native.integer_nth_root_fn(value, degree)
        assert type(root) is int and type(exact) is bool
        assert (root, exact) == (expected, expected ** degree == value)
"#);
}

#[test]
fn greatest_power_matches_independent_signed_base_enumeration() {
    run(r#"
expected = {}
for base in range(-32, 33):
    if abs(base) < 2:
        continue
    for exponent in range(2, 10):
        value = base ** exponent
        if -512 <= value <= 512:
            previous = expected.get(value)
            if previous is None or exponent > previous[1]:
                expected[value] = (abs(base) if value > 0 else base, exponent)
for value in range(-512, 513):
    actual = native.perfect_power_fn(value)
    assert actual == expected.get(value), (value, actual, expected.get(value))
    if actual is not None:
        assert type(actual[0]) is int and type(actual[1]) is int
assert native.perfect_power_fn(64) == (2, 6)
assert native.perfect_power_fn(-64) == (-4, 3)
assert native.perfect_power_fn(-16) is None
"#);
}

#[test]
fn rational_powers_match_independent_fraction_base_enumeration() {
    run(r#"
from fractions import Fraction
expected = {}
for numerator in range(-8, 9):
    for denominator in range(1, 9):
        base = Fraction(numerator, denominator)
        if base in (-1, 0, 1):
            continue
        for degree in range(2, 7):
            value = base ** degree
            if abs(value.numerator) <= 64 and value.denominator <= 64:
                old = expected.get(value)
                root = abs(base) if value > 0 else base
                if old is None or degree > old[2]:
                    expected[value] = (root.numerator, root.denominator, degree)
for numerator in range(-64, 65):
    for denominator in range(1, 65):
        value = Fraction(numerator, denominator)
        actual = native.rational_perfect_power_fn(numerator, denominator)
        assert actual == expected.get(value), (value, actual, expected.get(value))
        if actual is not None:
            assert all(type(part) is int for part in actual)
assert native.rational_perfect_power_fn(128, -1458) == (-4, 9, 3)
assert native.rational_perfect_power_fn(1, -64) == (-1, 4, 3)
"#);
}

#[test]
fn rational_coefficient_transit_and_results_survive_the_decimal_digit_limit() {
    run(r#"
base = 10 ** 4500 + 1
assert native.rational_perfect_power_fn(base ** 2, 4) == (base, 2, 2)
assert native.rational_perfect_power_fn(4, base ** 2) == (2, base, 2)
"#);
}

#[test]
fn rational_work_includes_normalization_both_roots_and_publication_in_one_request() {
    run(r#"
for arguments, expected in [((128, 1458), (2, 3, 6)), ((-64, 729), (-4, 9, 3)),
                            ((8, 81), None), ((0, 2), None), ((-1, 1), None)]:
    measured = native.SupervisedCallbackSession(max_nested_steps=100_000_000)
    assert native.rational_perfect_power_fn(*arguments, session=measured) == expected
    cost = measured.consumed_nested_steps
    assert cost > 0
    assert native.rational_perfect_power_fn(*arguments, session=measured) == expected
    assert measured.consumed_nested_steps == 2 * cost
    exact = native.SupervisedCallbackSession(max_nested_steps=cost)
    assert native.rational_perfect_power_fn(*arguments, session=exact) == expected
    refused = native.SupervisedCallbackSession(max_nested_steps=cost - 1)
    try:
        native.rational_perfect_power_fn(*arguments, session=refused)
    except ValueError as error:
        assert 'nested native request budget exhausted' in str(error)
    else:
        raise AssertionError('rational publication escaped its request budget')
    consumed = refused.consumed_nested_steps
    assert refused.cancelled
    try:
        native.rational_perfect_power_fn(*arguments, session=refused)
    except RuntimeError:
        pass
    else:
        raise AssertionError('rational request restarted after refusal')
    assert refused.consumed_nested_steps == consumed
"#);
}

#[test]
fn rational_admission_cancellation_and_source_caps_precede_trivial_results() {
    run(r#"
calls = []
class ForeignInteger(int):
    def bit_length(self):
        calls.append('bits')
        raise AssertionError('custom bits hook')
    def to_bytes(self, *args, **kwargs):
        calls.append('bytes')
        raise AssertionError('custom byte hook')
for value in [True, 2.0, '2', ForeignInteger(2), object()]:
    for arguments in [(value, 4), (1, value)]:
        try:
            native.rational_perfect_power_fn(*arguments)
        except TypeError:
            pass
        else:
            raise AssertionError('non-exact coefficient admitted')
assert calls == []
try:
    native.rational_perfect_power_fn(0, 0)
except ValueError as error:
    assert 'denominator must be nonzero' in str(error)
else:
    raise AssertionError('undefined rational admitted')
for arguments in [(0, 1), (1, 1), (-1, 1), (8, 81), (0, 0), (True, 1)]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    session.cancel()
    try:
        native.rational_perfect_power_fn(*arguments, session=session)
    except RuntimeError:
        pass
    else:
        raise AssertionError('cancelled rational request published a result')
    assert session.consumed_nested_steps == 0
for arguments in [(1 << 65_536, 4), (0, 1 << 65_536)]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    try:
        native.rational_perfect_power_fn(*arguments, session=session)
    except RuntimeError as error:
        assert 'source exceeds 65536 bits' in str(error)
    else:
        raise AssertionError('oversized rational coefficient admitted')
    assert session.cancelled
"#);
}

#[test]
fn binary_transit_and_unbounded_degree_metadata_preserve_large_values() {
    run(r#"
value = 10 ** 5000
assert native.integer_nth_root_fn(value, 1) == (value, True)
assert native.integer_nth_root_fn(value, 5000) == (10, True)
assert native.integer_nth_root_fn(value + 1, 5000) == (10, False)
assert native.integer_nth_root_fn(value - 1, 5000) == (9, False)
degree = 1 << 100_000
assert native.integer_nth_root_fn(0, degree) == (0, True)
assert native.integer_nth_root_fn(1, degree) == (1, True)
assert native.integer_nth_root_fn(2, degree) == (1, False)
assert native.integer_nth_root_fn(value, degree) == (1, False)
assert native.perfect_power_fn(3 ** 100) == (3, 100)
assert native.perfect_power_fn(-(2 ** 120)) == (-256, 15)
"#);
}

#[test]
fn direct_native_admission_never_invokes_custom_integer_hooks() {
    run(r#"
calls = []
class ForgedInteger(int):
    def __int__(self):
        calls.append('int')
        raise AssertionError('integer hook executed')
    def __index__(self):
        calls.append('index')
        raise AssertionError('index hook executed')
    def bit_length(self):
        calls.append('bits')
        raise AssertionError('bit length hook executed')
    def to_bytes(self, *args, **kwargs):
        calls.append('bytes')
        raise AssertionError('byte hook executed')
for value in [True, False, 8.0, '8', ForgedInteger(8), object()]:
    for call in [lambda: native.integer_nth_root_fn(value, 3),
                 lambda: native.integer_nth_root_fn(8, value),
                 lambda: native.perfect_power_fn(value)]:
        try:
            call()
        except TypeError:
            pass
        else:
            raise AssertionError('non-exact input admitted')
assert calls == []
for value, degree, message in [(-8, 3, 'y must be nonnegative'),
                                (8, 0, 'n must be positive'),
                                (8, -3, 'n must be positive')]:
    try:
        native.integer_nth_root_fn(value, degree)
    except ValueError as error:
        assert str(error) == message
    else:
        raise AssertionError('invalid real integer-root domain admitted')
"#);
}

#[test]
fn native_work_and_publication_share_one_cumulative_request() {
    run(r#"
for function, arguments, expected in [
    (native.integer_nth_root_fn, (0, 1), (0, True)),
    (native.integer_nth_root_fn, (68, 3), (4, False)),
    (native.perfect_power_fn, (64,), (2, 6)),
    (native.perfect_power_fn, (65,), None),
    (native.perfect_power_fn, (0,), None),
]:
    measured = native.SupervisedCallbackSession(max_nested_steps=100_000_000)
    assert function(*arguments, session=measured) == expected
    cost = measured.consumed_nested_steps
    assert cost > 0
    assert function(*arguments, session=measured) == expected
    assert measured.consumed_nested_steps == 2 * cost
    session = native.SupervisedCallbackSession(max_nested_steps=cost - 1)
    try:
        function(*arguments, session=session)
    except ValueError as error:
        assert 'nested native request budget exhausted' in str(error)
    else:
        raise AssertionError('publication escaped an exhausted request')
    consumed = session.consumed_nested_steps
    assert consumed <= session.max_nested_steps
    assert session.cancelled
    try:
        function(*arguments, session=session)
    except RuntimeError as error:
        assert 'cancelled' in str(error) or 'tainted' in str(error)
    else:
        raise AssertionError('request budget was reset')
    assert session.consumed_nested_steps == consumed
"#);
}

#[test]
fn cancellation_precedes_trivial_values_absence_and_domain_errors() {
    run(r#"
for function, arguments in [
    (native.integer_nth_root_fn, (0, 1)),
    (native.integer_nth_root_fn, (1, 1 << 1000)),
    (native.integer_nth_root_fn, (2, 1 << 1000)),
    (native.integer_nth_root_fn, (-8, 3)),
    (native.integer_nth_root_fn, (8, 0)),
    (native.perfect_power_fn, (0,)),
    (native.perfect_power_fn, (1,)),
    (native.perfect_power_fn, (-1,)),
    (native.perfect_power_fn, (2,)),
]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    session.cancel()
    try:
        function(*arguments, session=session)
    except RuntimeError as error:
        assert 'cancelled' in str(error) or 'tainted' in str(error)
    else:
        raise AssertionError('cancelled request published a result')
    assert session.consumed_nested_steps == 0
"#);
}

#[test]
fn oversized_source_is_refused_before_binary_conversion_and_search() {
    run(r#"
value = 1 << 65_536
for function, arguments in [
    (native.integer_nth_root_fn, (value, 1)),
    (native.integer_nth_root_fn, (value, 1 << 100_000)),
    (native.perfect_power_fn, (value,)),
]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    try:
        function(*arguments, session=session)
    except RuntimeError as error:
        assert 'source exceeds 65536 bits' in str(error)
    else:
        raise AssertionError('oversized source was copied or classified')
    assert session.consumed_nested_steps == 0
    assert session.cancelled
"#);
}

#[test]
fn failed_ownership_probe_stops_integer_requests_without_cleanup_reentry() {
    run(r#"
import threading
original_ident = threading.get_ident
for repeated in (False, True):
    for function, arguments in [
        (native.integer_nth_root_fn, (68, 3)),
        (native.perfect_power_fn, (64,)),
        (native.rational_perfect_power_fn, (8, 27)),
    ]:
        session = native.SupervisedCallbackSession(max_nested_steps=100_000)
        marker = LookupError('integer ownership probe failed')
        probes = []
        def failing_ident():
            probes.append(True)
            if repeated or len(probes) == 1:
                raise marker
            return original_ident()
        caught = None
        threading.get_ident = failing_ident
        try:
            try:
                function(*arguments, session=session)
            except BaseException as error:
                caught = error
        finally:
            threading.get_ident = original_ident
        assert caught is marker
        assert probes == [True], 'failure cleanup reran an unknown ownership effect'
        assert session.cancelled
        assert not session.unknown_effect_tainted
        assert session.consumed_nested_steps == 0
        assert session.current_reentrancy_depth == 0
        for _ in range(2):
            try:
                function(*arguments, session=session)
            except RuntimeError as error:
                assert 'cancelled' in str(error) or 'tainted' in str(error)
            else:
                raise AssertionError('failed ownership request was restarted')
        assert session.consumed_nested_steps == 0
        assert probes == [True]
"#);
}

#[test]
fn caught_integer_ownership_failures_cannot_publish_outer_callback_results() {
    run(r#"
import threading
original_ident = threading.get_ident
for repeated in (False, True):
    for once in (False, True):
        session = native.SupervisedCallbackSession(max_nested_steps=100_000)
        marker = LookupError('nested integer ownership probe failed')
        probes, callbacks = [], []
        def failing_ident():
            probes.append(True)
            if repeated or len(probes) == 1:
                raise marker
            return original_ident()
        def callback():
            callbacks.append(True)
            caught = None
            threading.get_ident = failing_ident
            try:
                try:
                    native.integer_nth_root_fn(68, 3, session=session)
                except BaseException as error:
                    caught = error
            finally:
                threading.get_ident = original_ident
            assert caught is marker
            return 4
        def invoke():
            if once:
                return session.invoke_once('integer-root', 'owner', 'args', 1, callback, ())
            return session.invoke_fresh('integer-root', 'owner', 1, callback, ())
        for _ in range(2):
            try:
                invoke()
            except RuntimeError as error:
                assert 'unknown' in str(error) or 'cancelled' in str(error)
            else:
                raise AssertionError('caught native failure published a callback result')
        assert callbacks == [True]
        assert probes == [True], 'cleanup must not repeat the failed ownership probe'
        assert session.cancelled and session.unknown_effect_tainted
        assert session.current_reentrancy_depth == 0
        assert session.cached_effect_count() == 0
        assert session.invocations == 1
        assert session.consumed_nested_steps == 0
        assert all(row[3] != 'ok' for row in session.trace())
"#);
}

#[test]
fn foreign_thread_integer_failure_cannot_cancel_the_owners_request() {
    run(r#"
import threading
session = native.SupervisedCallbackSession(max_nested_steps=100_000)
assert native.integer_nth_root_fn(68, 3, session=session) == (4, False)
consumed = session.consumed_nested_steps
failures, results = [], []
def wrong_owner():
    try:
        results.append(native.integer_nth_root_fn(125, 3, session=session))
    except BaseException as error:
        failures.append(error)
worker = threading.Thread(target=wrong_owner)
worker.start()
worker.join(timeout=5)
assert not worker.is_alive()
assert results == [] and len(failures) == 1
assert isinstance(failures[0], RuntimeError)
assert 'ownership violation' in str(failures[0])
assert not session.cancelled and not session.unknown_effect_tainted
assert session.consumed_nested_steps == consumed
assert session.current_reentrancy_depth == 0
assert session.invocations == 0 and session.cached_effect_count() == 0
assert native.integer_nth_root_fn(68, 3, session=session) == (4, False)
assert session.consumed_nested_steps == 2 * consumed
"#);
}
