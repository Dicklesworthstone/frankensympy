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
fn refused_memory_batch_cannot_spend_the_callers_compute_allowance() {
    Python::initialize();
    Python::attach(|py| {
        let session = PySupervisedCallbackSession::new(py, 8, 128, 100, 2048, 2048, 5000).unwrap();
        let mut meter = RootRequestMeter::new(py, Some(&session));
        let mut limits = BudgetLimits::uniform(100, 0);
        limits.dimensions[Dimension::MemoryBytes.index()] = 0;
        meter.budget = Budget::new(limits);
        assert!(
            meter
                .charge_batch(&[(Dimension::ComputeSteps, 7), (Dimension::MemoryBytes, 1),])
                .is_err()
        );
        assert_eq!(meter.budget.remaining(Dimension::ComputeSteps), 100);
        assert_eq!(session.consumed_nested_steps(), 0);
        assert!(session.cancelled());
        let error = meter.finish::<()>(Ok(())).unwrap_err();
        assert!(error.is_instance_of::<PyRuntimeError>(py));
        assert!(error.to_string().contains("memory_bytes"));
    });
}
