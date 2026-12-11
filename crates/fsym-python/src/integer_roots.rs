//! Bounded arbitrary-precision integer roots at the Python boundary.
//!
//! Only exact built-in integers cross this boundary. Binary transit avoids
//! CPython's decimal conversion limit, and root exactness is returned by the
//! owned integer kernel rather than recomputed with Python exponentiation.

use crate::callbacks::PySupervisedCallbackSession;
use fsym_budget::{Budget, BudgetError, BudgetLimits, BudgetMeter, Dimension, MeterError};
use fsym_core::BigInt;
use fsym_core::arith::{metered_greatest_perfect_power_up_to, metered_nth_root_floor};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt};

/// Source admission bounds arithmetic and every binary conversion buffer. A
/// larger positive degree needs only its sign and bit length, never a copy.
const MAX_ROOT_SOURCE_BITS: usize = 65_536;
const ROOT_COMPUTE_STEPS: u64 = 64_000_000;
const ROOT_MEMORY_BYTES: u64 = 128 * 1024 * 1024;
const ROOT_ALLOCATIONS: u64 = 1_000_000;

struct RootRequestMeter<'py, 'session> {
    py: Python<'py>,
    session: Option<&'session PySupervisedCallbackSession>,
    budget: Budget,
    failure: Option<PyErr>,
}

impl<'py, 'session> RootRequestMeter<'py, 'session> {
    fn new(py: Python<'py>, session: Option<&'session PySupervisedCallbackSession>) -> Self {
        Self {
            py,
            session,
            budget: Budget::new(BudgetLimits {
                dimensions: [
                    ROOT_COMPUTE_STEPS,
                    ROOT_MEMORY_BYTES,
                    ROOT_ALLOCATIONS,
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
                // Preserve the first refusal even if ownership validation
                // itself fails while marking the captured request terminal.
                let _ = session.cancel(self.py);
            }
        }
        MeterError::Cancelled
    }

    fn resource_refusal(&mut self, error: impl std::fmt::Display) -> MeterError {
        self.stop(PyRuntimeError::new_err(format!(
            "integer root request: {error}"
        )))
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

    fn finish<T>(self, result: PyResult<T>) -> PyResult<T> {
        match self.failure {
            Some(error) => Err(error),
            None => result,
        }
    }
}

impl BudgetMeter for RootRequestMeter<'_, '_> {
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

fn meter_error(error: MeterError) -> PyErr {
    PyRuntimeError::new_err(format!("integer root request: {error}"))
}

fn exact_integer_bits(value: &Bound<'_, PyAny>, argument: &str) -> PyResult<usize> {
    if !value.is_exact_instance(&value.py().get_type::<PyInt>()) {
        return Err(PyTypeError::new_err(format!(
            "{argument} must be an exact built-in int"
        )));
    }
    value.call_method0("bit_length")?.extract()
}

fn binary_transit_charge(bits: usize, meter: &mut RootRequestMeter<'_, '_>) -> PyResult<usize> {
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

fn integer_source(
    value: &Bound<'_, PyAny>,
    meter: &mut RootRequestMeter<'_, '_>,
) -> PyResult<BigInt> {
    meter.checkpoint().map_err(meter_error)?;
    let bits = exact_integer_bits(value, "value")?;
    if bits > MAX_ROOT_SOURCE_BITS {
        return Err(meter_error(meter.resource_refusal(format!(
            "source exceeds {MAX_ROOT_SOURCE_BITS} bits"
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

fn positive_degree(
    degree: &Bound<'_, PyAny>,
    meter: &mut RootRequestMeter<'_, '_>,
) -> PyResult<u32> {
    meter
        .charge(Dimension::ComputeSteps, 1)
        .map_err(meter_error)?;
    let bits = exact_integer_bits(degree, "degree")?;
    if degree.le(0)? {
        return Err(PyValueError::new_err("n must be positive"));
    }
    // For admitted sources, every degree above u32::MAX is greater than
    // bits(value). Its root is therefore exactly the same as for u32::MAX:
    // zero and one remain exact; every other nonnegative integer has floor
    // root one and is inexact. No huge degree is copied or exponentiated.
    let degree = if bits > u32::BITS as usize {
        u32::MAX
    } else {
        degree.extract::<u32>()?
    };
    meter.checkpoint().map_err(meter_error)?;
    Ok(degree)
}

fn integer_output<'py>(
    value: &BigInt,
    meter: &mut RootRequestMeter<'py, '_>,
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

/// Mathematical floor root and exactness of a nonnegative arbitrary-precision integer.
#[pyfunction]
#[pyo3(signature = (value, degree, session=None))]
pub fn integer_nth_root_fn<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    degree: &Bound<'py, PyAny>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let mut meter = RootRequestMeter::new(py, session);
    let result = (|| {
        let value = integer_source(value, &mut meter)?;
        if value.is_negative() {
            return Err(PyValueError::new_err("y must be nonnegative"));
        }
        let degree = positive_degree(degree, &mut meter)?;
        let (root, exact) = metered_nth_root_floor(&value, degree, &mut meter)
            .map_err(meter_error)?
            .ok_or_else(|| PyValueError::new_err("integer root domain was not admitted"))?;
        let root = integer_output(&root, &mut meter)?;
        meter
            .charge(Dimension::ComputeSteps, 1)
            .map_err(meter_error)?;
        meter.checkpoint().map_err(meter_error)?;
        Ok((root, exact))
    })();
    meter.finish(result)
}

/// Greatest exponent decomposition, or None after the complete integer search.
#[pyfunction]
#[pyo3(signature = (value, session=None))]
pub fn perfect_power_fn<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Option<(Bound<'py, PyAny>, u32)>> {
    let mut meter = RootRequestMeter::new(py, session);
    let result = (|| {
        let value = integer_source(value, &mut meter)?;
        // A nontrivial integer base has magnitude at least two, so the
        // greatest possible exponent is bits(abs(value)) - 1. Searching the
        // entire bound preserves maximality; budget refusal never means None.
        let max_degree = value.bits().saturating_sub(1) as u32;
        let power = metered_greatest_perfect_power_up_to(&value, max_degree, &mut meter)
            .map_err(meter_error)?;
        let output = match power {
            Some((base, degree)) => Some((integer_output(&base, &mut meter)?, degree)),
            None => None,
        };
        meter
            .charge(Dimension::ComputeSteps, 1)
            .map_err(meter_error)?;
        meter.checkpoint().map_err(meter_error)?;
        Ok(output)
    })();
    meter.finish(result)
}

#[cfg(test)]
mod tests;
