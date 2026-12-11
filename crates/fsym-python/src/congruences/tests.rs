//! Real PyO3 boundary tests with an independent complete scalar oracle.

use super::*;
use fsym_budget::MeterError;
use pyo3::types::PyDict;
use std::ffi::CString;

fn run(source: &str) {
    Python::initialize();
    Python::attach(|py| {
        let module = PyModule::new(py, "congruence_test_owner").unwrap();
        module
            .add_function(wrap_pyfunction!(crt_fn, &module).unwrap())
            .unwrap();
        module
            .add_function(wrap_pyfunction!(solve_congruence_fn, &module).unwrap())
            .unwrap();
        module
            .add_function(wrap_pyfunction!(mod_inverse_fn, &module).unwrap())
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
fn complete_small_systems_match_independent_residue_enumeration() {
    run(r#"
from math import lcm
for first in range(1, 11):
    for second in range(1, 11):
        period = lcm(first, second)
        for a in range(first):
            for b in range(second):
                expected = next((x for x in range(period)
                                 if x % first == a and x % second == b), None)
                answer = native.solve_congruence_fn([first, second], [a, b])
                assert answer == (None if expected is None else (expected, period))
                crt = native.crt_fn([first, second], [a, b])
                if expected is None:
                    assert crt is None
                else:
                    value, modulus = crt
                    assert type(value) is int and type(modulus) is int
                    assert value % first == a and value % second == b
                    assert 0 <= value < modulus
                    assert modulus in (period, first * second)
"#);
}

#[test]
fn crt_preserves_checked_fallback_product_period_and_unchecked_profile() {
    run(r#"
fixtures = [
    ([3, 5, 7], [2, 3, 2], False, True, (23, 105)),
    ([99, 97, 95], [49, 76, 65], False, True, (639985, 912285)),
    ([6, 8], [2, 6], False, True, (14, 24)),
    ([6, 8], [2, 6], True, True, (-10, 24)),
    ([6, 8], [2, 6], False, False, (28, 48)),
    ([6, 8], [2, 6], True, False, (-20, 48)),
    ([6, 8], [0, 0], False, True, (0, 48)),
    ([12, 6, 17], [3, 4, 2], False, True, None),
    ([12, 6, 17], [3, 4, 2], False, False, (954, 1224)),
    ([], [], False, True, (0, 1)),
    ([], [], True, False, (0, 1)),
    ([], [7], False, True, (0, 1)),
    ([3, 5], [1], False, True, (10, 15)),
    ([3], [1, 2], False, True, (1, 3)),
    ([1, 6], [123, 2], False, True, (2, 6)),
]
for moduli, values, symmetric, check, expected in fixtures:
    actual = native.crt_fn(moduli, values, symmetric, check)
    assert actual == expected, (moduli, values, symmetric, check, actual)
"#);
}

#[test]
fn signed_periods_redundancy_and_symmetric_selection_match_pinned_profile() {
    run(r#"
assert native.crt_fn([-3, 5], [1, 2]) == (-8, -15)
assert native.crt_fn([-6, 8], [2, 6]) == (-10, -24)
# CRT's signed fallback applies the profile's symmetric selection twice.
assert native.crt_fn([-6, 8], [2, 6], True) == (38, -24)
assert native.crt_fn([-6, 8], [0, 0], True) == (48, -48)
assert native.crt_fn([-6, -8], [2, 6], True) == (-10, 24)
assert native.solve_congruence_fn([-6, 8], [2, 6]) == (-10, -24)
assert native.solve_congruence_fn([-6, 8], [2, 6], True) == (14, -24)
assert native.solve_congruence_fn([-6, -6], [2, 2]) == (-4, -6)
assert native.solve_congruence_fn([-6, -6], [2, 2], False, False) == (2, 6)
assert native.solve_congruence_fn([-6, -6, 8], [2, 2, 6]) == (-10, -24)
assert native.solve_congruence_fn([-6, -6, 8], [2, 2, 6], False, False) == (14, 24)
assert native.solve_congruence_fn([-1], [0], True) == (1, -1)
assert native.solve_congruence_fn([6, 6], [2, 8]) == (2, 6)
assert native.solve_congruence_fn([6, 6], [2, 3]) is None
for check in (False, True):
    assert native.solve_congruence_fn([6, 8, 15], [2, 6, 14], False, check) == (14, 120)
"#);
}

#[test]
fn binary_transit_preserves_thousands_of_digits_without_decimal_conversion() {
    run(r#"
value = 10 ** 5000
assert native.crt_fn([value], [value - 17]) == (value - 17, value)
assert native.crt_fn([value, 3], [value - 1, 1]) == (2*value - 1, 3*value)
assert native.solve_congruence_fn([value, 2*value], [value - 1, 2*value - 1]) == (2*value - 1, 2*value)
assert native.solve_congruence_fn([value, 2*value], [value - 1, 2*value - 2]) is None
assert native.solve_congruence_fn([-value], [17]) == (17 - value, -value)
"#);
}

#[test]
fn native_admission_rejects_custom_hooks_and_validates_all_scalar_sources() {
    run(r#"
calls = []
class ForgedInt(int):
    def bit_length(self):
        calls.append('bits')
        raise AssertionError('custom integer hook')
    def to_bytes(self, *args, **kwargs):
        calls.append('bytes')
        raise AssertionError('custom byte hook')
    def __index__(self):
        calls.append('index')
        raise AssertionError('custom index hook')
class ForgedList(list):
    def __len__(self):
        calls.append('length')
        raise AssertionError('custom length hook')
    def __getitem__(self, key):
        calls.append('item')
        raise AssertionError('custom item hook')
for function in (native.crt_fn, native.solve_congruence_fn):
    for bad in (True, 3.0, '3', ForgedInt(3), object()):
        for moduli, values in [([bad], [1]), ([3], [bad]), ([2, 2, bad], [0, 1, 0])]:
            try:
                function(moduli, values)
            except TypeError:
                pass
            else:
                raise AssertionError('non-exact source reached arithmetic')
    try:
        function(ForgedList([3]), [1])
    except TypeError:
        pass
    else:
        raise AssertionError('custom container reached native iteration')
assert calls == []
"#);
}

#[test]
fn reentrant_ownership_checks_cannot_change_the_admitted_source_snapshot() {
    run(r#"
import threading
original_ident = threading.get_ident
large = 1 << 40000
for function in (native.crt_fn, native.solve_congruence_fn):
    moduli = [3, 5]
    values = [1, 2]
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    calls = 0
    def mutate():
        global calls
        calls += 1
        if calls == 6:
            # Each new scalar fits the per-input cap, but their combined
            # modulus exceeds it. This occurs after the original metadata
            # pass and before binary import in the former list-reread path.
            moduli[:] = [large + 7, large + 9]
            values[:] = [large - 1, large - 2]
        return original_ident()
    threading.get_ident = mutate
    try:
        assert function(moduli, values, session=session) == (7, 15)
    finally:
        threading.get_ident = original_ident
    assert calls >= 6
    assert moduli == [large + 7, large + 9]
    assert not session.cancelled
"#);
}

#[test]
fn domain_errors_and_empty_identity_do_not_become_false_inconsistency() {
    run(r#"
for function in (native.crt_fn, native.solve_congruence_fn):
    try:
        function([0], [1])
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError('zero modulus became a value or None')
assert native.crt_fn([], []) == (0, 1)
for check, exception in [(True, ValueError), (False, UnboundLocalError)]:
    try:
        native.solve_congruence_fn([], [], check=check)
    except exception:
        pass
    else:
        raise AssertionError('empty solve changed its profile error')
try:
    native.solve_congruence_fn([3, 5], [1])
except ValueError:
    pass
else:
    raise AssertionError('malformed native pair columns admitted')
"#);
}

#[test]
fn candidate_checks_fallback_and_publication_share_one_request() {
    run(r#"
for function, moduli, values, expected in [
    (native.crt_fn, [], [], (0, 1)),
    (native.crt_fn, [3, 5], [1, 2], (7, 15)),
    (native.crt_fn, [6, 8], [2, 6], (14, 24)),
    (native.crt_fn, [6, 8], [1, 2], None),
    (native.solve_congruence_fn, [6, 8], [2, 6], (14, 24)),
    (native.solve_congruence_fn, [6, 6], [2, 3], None),
]:
    measured = native.SupervisedCallbackSession(max_nested_steps=100_000_000)
    assert function(moduli, values, session=measured) == expected
    cost = measured.consumed_nested_steps
    assert cost > 0
    assert function(moduli, values, session=measured) == expected
    assert measured.consumed_nested_steps == 2*cost
    exact = native.SupervisedCallbackSession(max_nested_steps=cost)
    assert function(moduli, values, session=exact) == expected
    assert exact.consumed_nested_steps == cost
    short = native.SupervisedCallbackSession(max_nested_steps=cost - 1)
    try:
        function(moduli, values, session=short)
    except ValueError as error:
        assert 'nested native request budget exhausted' in str(error)
    else:
        raise AssertionError('result escaped final publication refusal')
    assert short.cancelled
    spent = short.consumed_nested_steps
    try:
        function(moduli, values, session=short)
    except RuntimeError as error:
        assert 'cancelled' in str(error) or 'tainted' in str(error)
    else:
        raise AssertionError('retry reset an exhausted request')
    assert short.consumed_nested_steps == spent

def cost(function, check):
    session = native.SupervisedCallbackSession(max_nested_steps=100_000_000)
    function([6, 8], [2, 6], check=check, session=session)
    return session.consumed_nested_steps
# The checked compatibility route must pay for its failed candidate as well
# as the generalized merge; it cannot restart on a fresh request.
assert cost(native.crt_fn, True) > cost(native.crt_fn, False)
assert cost(native.crt_fn, True) > cost(native.solve_congruence_fn, False)
"#);
}

#[test]
fn cancellation_precedes_identity_inconsistency_and_invalid_domains() {
    run(r#"
for function in (native.crt_fn, native.solve_congruence_fn):
    for moduli, values in [([], []), ([0], [0]), ([6, 6], [2, 3]), ([3], [True])]:
        session = native.SupervisedCallbackSession(max_nested_steps=100_000)
        session.cancel()
        try:
            function(moduli, values, session=session)
        except RuntimeError as error:
            assert 'cancelled' in str(error) or 'tainted' in str(error)
        else:
            raise AssertionError('cancelled request published a result')
        assert session.consumed_nested_steps == 0
"#);
}

#[test]
fn source_count_aggregate_and_product_height_refuse_before_binary_copy() {
    run(r#"
cases = [
    ([1] * 1025, [0] * 1025, '1024'),
    ([1 << 65536], [0], 'source exceeds 65536'),
    ([1 << 32768, 1 << 32768], [0, 0], 'combined modulus height'),
    ([1], [1 << 65535] * 4, 'aggregate input'),
]
for function in (native.crt_fn, native.solve_congruence_fn):
    for moduli, values, message in cases:
        session = native.SupervisedCallbackSession(max_nested_steps=100_000)
        try:
            function(moduli, values, session=session)
        except RuntimeError as error:
            assert message in str(error), (message, str(error))
        else:
            raise AssertionError('oversized original source admitted')
        assert session.cancelled
        assert session.consumed_nested_steps == 0
"#);
}

#[derive(Default)]
struct Checkpoints {
    observed: usize,
    cancel_at: Option<usize>,
}

impl BudgetMeter for Checkpoints {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }

    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.observed += 1;
        if self.cancel_at == Some(self.observed) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

fn arithmetic_phases(case: usize, meter: &mut impl BudgetMeter) -> PyResult<()> {
    let moduli = [BigInt::from(6), BigInt::from(8)];
    let values = [BigInt::from(2), BigInt::from(6)];
    match case {
        0 => {
            let (candidate, _) = product_candidate(&moduli, &values, meter)?;
            assert!(!satisfies(&candidate, &moduli, &values, meter)?);
            let result = generalized(&moduli, &values, false, meter)?.unwrap();
            assert_eq!(result, (BigInt::from(14), BigInt::from(24)));
        }
        1 => {
            let answer = generalized(&moduli, &[BigInt::from(1), BigInt::from(2)], true, meter)?;
            assert!(answer.is_none());
        }
        2 => {
            let moduli = [BigInt::from(-6), BigInt::from(-6)];
            let answer =
                generalized(&moduli, &[BigInt::from(2), BigInt::from(8)], true, meter)?.unwrap();
            let value = symmetric_residue(answer.0, &answer.1, meter)?;
            assert_eq!(value, BigInt::from(-4));
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[test]
fn every_observed_arithmetic_checkpoint_can_abort_without_a_result() {
    Python::initialize();
    for case in 0..3 {
        let mut completed = Checkpoints::default();
        arithmetic_phases(case, &mut completed).unwrap();
        assert!(completed.observed > 0);
        for cancel_at in 1..=completed.observed {
            let mut cancelled = Checkpoints {
                observed: 0,
                cancel_at: Some(cancel_at),
            };
            assert!(arithmetic_phases(case, &mut cancelled).is_err());
            assert_eq!(cancelled.observed, cancel_at);
        }
    }
}

#[test]
fn modular_inverse_matches_complete_signed_scalar_enumeration() {
    run(r#"
for value in range(-24, 25):
    for modulus in range(-16, 17):
        magnitude = abs(modulus)
        candidate = next((x for x in range(magnitude)
                          if magnitude > 1 and (value*x) % magnitude == 1), None)
        if candidate is None:
            expected_error = ZeroDivisionError if modulus == 0 and abs(value) == 1 else ValueError
            try:
                native.mod_inverse_fn(value, modulus)
            except (ValueError, ZeroDivisionError) as error:
                assert type(error) is expected_error, (value, modulus, type(error))
                if expected_error is ValueError:
                    assert 'does not exist' in str(error)
            else:
                raise AssertionError('nonexistent inverse became a result')
        else:
            expected = candidate if modulus > 0 else candidate - magnitude
            actual = native.mod_inverse_fn(value, modulus)
            assert type(actual) is int
            assert actual == expected, (value, modulus, actual, expected)
"#);
}

#[test]
fn modular_inverse_binary_transit_preserves_five_thousand_digit_inputs_and_outputs() {
    run(r#"
power = 10 ** 5000
modulus = power + 1
half = (modulus + 1) // 2
for value, period, expected in [
    (2, modulus, half),
    (-2, modulus, modulus - half),
    (2, -modulus, half - modulus),
    (-2, -modulus, -half),
    (power - 1, power, power - 1),
    (power + 3, 7, 3),
]:
    actual = native.mod_inverse_fn(value, period)
    assert type(actual) is int and actual == expected
    assert (value*actual - 1) % period == 0
# Even absence is reported without formatting either enormous coefficient.
try:
    native.mod_inverse_fn(power, 2*power)
except ValueError as error:
    assert 'does not exist' in str(error)
else:
    raise AssertionError('noncoprime large sources acquired an inverse')
"#);
}

#[test]
fn modular_inverse_admission_never_executes_custom_integer_hooks() {
    run(r#"
calls = []
class ForeignInteger(int):
    def __int__(self):
        calls.append('int')
        raise AssertionError('custom integer converter')
    def __index__(self):
        calls.append('index')
        raise AssertionError('custom index converter')
    def bit_length(self):
        calls.append('bits')
        raise AssertionError('custom size hook')
    def to_bytes(self, *args, **kwargs):
        calls.append('bytes')
        raise AssertionError('custom byte hook')
for bad in [True, False, 3.0, 3.5, '3', ForeignInteger(3), object()]:
    for arguments in [(bad, 11), (3, bad), (0, bad), (bad, 1)]:
        try:
            native.mod_inverse_fn(*arguments)
        except TypeError:
            pass
        else:
            raise AssertionError('lossy or custom integer source admitted')
assert calls == []
"#);
}

#[test]
fn modular_inverse_math_errors_and_values_share_exact_cumulative_publication_costs() {
    run(r#"
def outcome(arguments, session):
    try:
        return ('value', native.mod_inverse_fn(*arguments, session=session))
    except ZeroDivisionError:
        return ('zero',)
    except ValueError as error:
        assert 'does not exist' in str(error)
        return ('absent',)

for arguments, expected in [
    ((3, 11), ('value', 4)),
    ((3, -11), ('value', -7)),
    ((-3, -11), ('value', -4)),
    ((2, 4), ('absent',)),
    ((0, 1), ('absent',)),
    ((1, -1), ('absent',)),
    ((2, 0), ('absent',)),
    ((-1, 0), ('zero',)),
]:
    measured = native.SupervisedCallbackSession(max_nested_steps=100_000_000)
    assert outcome(arguments, measured) == expected
    cost = measured.consumed_nested_steps
    assert cost > 0 and not measured.cancelled
    assert outcome(arguments, measured) == expected
    assert measured.consumed_nested_steps == 2*cost
    exact = native.SupervisedCallbackSession(max_nested_steps=cost)
    assert outcome(arguments, exact) == expected
    assert exact.consumed_nested_steps == cost and not exact.cancelled
    short = native.SupervisedCallbackSession(max_nested_steps=cost - 1)
    try:
        native.mod_inverse_fn(*arguments, session=short)
    except ValueError as error:
        assert 'nested native request budget exhausted' in str(error)
    else:
        raise AssertionError('modular inverse publication escaped its budget')
    assert short.cancelled
    spent = short.consumed_nested_steps
    try:
        native.mod_inverse_fn(*arguments, session=short)
    except RuntimeError as error:
        assert 'cancelled' in str(error) or 'tainted' in str(error)
    else:
        raise AssertionError('refused inverse request restarted')
    assert short.consumed_nested_steps == spent
"#);
}

#[test]
fn modular_inverse_cancellation_precedes_results_absence_and_domain_errors() {
    run(r#"
for arguments in [(3, 11), (3, -11), (2, 4), (1, 0), (-1, 0),
                  (0, 0), (0, 1), (0, -1), (True, 11), (1 << 65536, 0)]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    session.cancel()
    try:
        native.mod_inverse_fn(*arguments, session=session)
    except RuntimeError as error:
        assert 'cancelled' in str(error) or 'tainted' in str(error)
    else:
        raise AssertionError('cancelled inverse request published a result')
    assert session.consumed_nested_steps == 0
"#);
}

#[test]
fn modular_inverse_source_caps_precede_copying_and_trivial_classification() {
    run(r#"
assert native.mod_inverse_fn(1 << 65535, 3) == 2
large = 1 << 65536
for arguments in [(large, 3), (2, large), (0, -large), (large, 0), (large, 1)]:
    session = native.SupervisedCallbackSession(max_nested_steps=100_000)
    try:
        native.mod_inverse_fn(*arguments, session=session)
    except RuntimeError as error:
        assert 'source exceeds 65536 bits' in str(error)
    else:
        raise AssertionError('oversized inverse source was copied or classified')
    assert session.cancelled
    if arguments[0] == large:
        assert session.consumed_nested_steps == 0
"#);
}

#[test]
fn modular_inverse_every_arithmetic_checkpoint_prevents_partial_publication() {
    Python::initialize();
    for (value, modulus) in [(3, 11), (3, -11), (-3, -11), (2, 4), (1, 0), (0, -1)] {
        let value = BigInt::from(value);
        let modulus = BigInt::from(modulus);
        let mut completed = Checkpoints::default();
        inverse_value(&value, &modulus, &mut completed).unwrap();
        assert!(completed.observed > 0);
        for cancel_at in 1..=completed.observed {
            let mut cancelled = Checkpoints {
                observed: 0,
                cancel_at: Some(cancel_at),
            };
            assert!(inverse_value(&value, &modulus, &mut cancelled).is_err());
            assert_eq!(cancelled.observed, cancel_at);
        }
    }
}
