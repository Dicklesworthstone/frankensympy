//! Shared request ownership and bounded binary transit for exact integer APIs.
//!
//! Every caller retains one cumulative meter through admission, arithmetic and
//! publication. Local multidimensional refusal occurs before any caller debit;
//! cancellation and the first error remain terminal for the captured request.

use crate::callbacks::PySupervisedCallbackSession;
use fsym_budget::{Budget, BudgetError, BudgetLimits, BudgetMeter, Dimension, MeterError};
use fsym_core::BigInt;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt};

/// Source admission bounds arithmetic and every binary conversion buffer.
pub(crate) const MAX_INTEGER_SOURCE_BITS: usize = 65_536;
const INTEGER_COMPUTE_STEPS: u64 = 64_000_000;
const INTEGER_MEMORY_BYTES: u64 = 128 * 1024 * 1024;
const INTEGER_ALLOCATIONS: u64 = 1_000_000;

pub(crate) struct IntegerRequestMeter<'py, 'session> {
    py: Python<'py>,
    session: Option<&'session PySupervisedCallbackSession>,
    budget: Budget,
    label: &'static str,
    failure: Option<PyErr>,
}

impl<'py, 'session> IntegerRequestMeter<'py, 'session> {
    pub(crate) fn new(
        py: Python<'py>,
        session: Option<&'session PySupervisedCallbackSession>,
        label: &'static str,
    ) -> Self {
        Self {
            py,
            session,
            label,
            budget: Budget::new(BudgetLimits {
                dimensions: [
                    INTEGER_COMPUTE_STEPS,
                    INTEGER_MEMORY_BYTES,
                    INTEGER_ALLOCATIONS,
                    64,
                    0,
                    0,
                ],
                verifier_pool: 0,
            }),
            failure: None,
        }
    }

    fn stop(&mut self, error: PyErr) -> MeterError {
        if self.failure.is_none() {
            self.failure = Some(error);
            if let Some(session) = self.session {
                // Mark the captured request terminal without invoking the
                // ownership probe again. That probe may be the failed effect;
                // cleanup must neither run it twice nor lose the stop state.
                session.cancel_captured_request();
            }
        }
        MeterError::Cancelled
    }

    pub(crate) fn resource_refusal(&mut self, error: impl std::fmt::Display) -> MeterError {
        self.stop(PyRuntimeError::new_err(format!("{}: {error}", self.label)))
    }

    fn forward(&mut self, steps: u64) -> Result<(), MeterError> {
        if self.failure.is_some() {
            return Err(MeterError::Cancelled);
        }
        if let Err(error) = self.py.check_signals() {
            return Err(self.stop(error));
        }
        if let Some(session) = self.session
            && let Err(error) = session.charge_nested_steps_atomic(self.py, steps)
        {
            return Err(self.stop(error));
        }
        Ok(())
    }

    pub(crate) fn finish<T>(self, result: PyResult<T>) -> PyResult<T> {
        match self.failure {
            Some(error) => Err(error),
            None => result,
        }
    }
}

impl BudgetMeter for IntegerRequestMeter<'_, '_> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        self.checkpoint()?;
        let mut totals = [0u64; fsym_budget::DIMENSION_COUNT];
        for &(dimension, amount) in charges {
            if amount == 0 {
                return Err(self.resource_refusal(BudgetError::ZeroCharge));
            }
            let Some(total) = totals[dimension.index()].checked_add(amount) else {
                return Err(self.resource_refusal(BudgetError::ChargeOverflow { dimension }));
            };
            totals[dimension.index()] = total;
        }
        for dimension in Dimension::ALL {
            let requested = totals[dimension.index()];
            let remaining = self.budget.remaining(dimension);
            if requested > remaining {
                return Err(self.resource_refusal(BudgetError::Exhausted {
                    dimension,
                    requested,
                    remaining,
                }));
            }
        }
        // Preflight every local dimension before charging the caller. Its
        // atomic charge rechecks ownership and any reentrant consumption.
        // Only then commit the already-admitted local batch.
        self.forward(totals[Dimension::ComputeSteps.index()])?;
        self.budget.charge_batch(charges)
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.forward(0)
    }
}

pub(crate) fn meter_error(error: MeterError) -> PyErr {
    PyRuntimeError::new_err(format!("integer arithmetic request: {error}"))
}

pub(crate) fn exact_integer_bits(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<usize> {
    if !value.is_exact_instance(&value.py().get_type::<PyInt>()) {
        return Err(PyTypeError::new_err(format!(
            "{argument} must be an exact built-in int"
        )));
    }
    value.call_method0("bit_length")?.extract()
}

fn binary_transit_charge(bits: usize, meter: &mut IntegerRequestMeter<'_, '_>) -> PyResult<usize> {
    let bytes = bits.div_ceil(u8::BITS as usize) + 1;
    // Source and output are capped to 8193 bytes. Reserve for the Python
    // bytes object, native bytes/digit storage and their temporary copies.
    meter
        .charge_batch(&[
            (Dimension::ComputeSteps, bytes as u64),
            (Dimension::MemoryBytes, 4 * bytes as u64 + 512),
            (Dimension::AllocationCount, 8),
        ])
        .map_err(meter_error)?;
    Ok(bytes)
}

pub(crate) fn integer_source(
    value: &Bound<'_, PyAny>,
    meter: &mut IntegerRequestMeter<'_, '_>,
) -> PyResult<BigInt> {
    meter.checkpoint().map_err(meter_error)?;
    let bits = exact_integer_bits(value, "value")?;
    if bits > MAX_INTEGER_SOURCE_BITS {
        return Err(meter_error(meter.resource_refusal(format!(
            "source exceeds {MAX_INTEGER_SOURCE_BITS} bits"
        ))));
    }
    let bytes = binary_transit_charge(bits, meter)?;
    let kwargs = PyDict::new(value.py());
    kwargs.set_item("signed", true)?;
    let encoded = value.call_method("to_bytes", (bytes, "big"), Some(&kwargs))?;
    let value = BigInt::from_signed_bytes_be(encoded.cast::<PyBytes>()?.as_bytes());
    meter.checkpoint().map_err(meter_error)?;
    Ok(value)
}

pub(crate) fn integer_output<'py>(
    value: &BigInt,
    meter: &mut IntegerRequestMeter<'py, '_>,
) -> PyResult<Bound<'py, PyAny>> {
    binary_transit_charge(value.bits() as usize, meter)?;
    let encoded = value.to_signed_bytes_be();
    let bytes = PyBytes::new(meter.py, &encoded);
    let kwargs = PyDict::new(meter.py);
    kwargs.set_item("signed", true)?;
    let output =
        meter
            .py
            .get_type::<PyInt>()
            .call_method("from_bytes", (bytes, "big"), Some(&kwargs))?;
    meter.checkpoint().map_err(meter_error)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refused_memory_batch_cannot_spend_the_callers_compute_allowance() {
        Python::initialize();
        Python::attach(|py| {
            let session =
                PySupervisedCallbackSession::new(py, 8, 128, 100, 2048, 2048, 5000).unwrap();
            let mut meter = IntegerRequestMeter::new(py, Some(&session), "integer request");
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
}
