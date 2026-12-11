//! Exact, bounded congruence solving at the Python boundary.
//!
//! Compatibility CRT constructs the product-modulus candidate and checks its
//! residues before generalized CRT. Binary transit, checks, fallback and
//! publication all share one caller-owned work ledger.

use crate::callbacks::PySupervisedCallbackSession;
use crate::integer_request::{
    IntegerRequestMeter, MAX_INTEGER_SOURCE_BITS, exact_integer_bits, integer_output,
    integer_source, meter_error,
};
use fsym_budget::{BudgetMeter, Dimension};
use fsym_core::BigInt;
use fsym_core::arith::{
    NonZeroBigInt, metered_crt_pair, metered_div_rem_nonzero, metered_extended_gcd,
    metered_mod_inverse, metered_mul, metered_subtract,
};
use pyo3::exceptions::{PyTypeError, PyUnboundLocalError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use std::mem::size_of;

const MAX_CONGRUENCES: usize = 1024;
const MAX_INPUT_BITS: usize = 4 * MAX_INTEGER_SOURCE_BITS;

type IntegerPair<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

fn sequence_length(value: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    let py = value.py();
    if !value.is_exact_instance(&py.get_type::<PyTuple>())
        && !value.is_exact_instance(&py.get_type::<PyList>())
    {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an exact list or tuple"
        )));
    }
    value.len()
}

fn sources<'py>(
    moduli: &Bound<'py, PyAny>,
    remainders: &Bound<'py, PyAny>,
    meter: &mut IntegerRequestMeter<'py, '_>,
) -> PyResult<(Vec<BigInt>, Vec<BigInt>)> {
    meter.checkpoint().map_err(meter_error)?;
    let modulus_count = sequence_length(moduli, "moduli")?;
    let remainder_count = sequence_length(remainders, "remainders")?;
    if modulus_count > MAX_CONGRUENCES || remainder_count > MAX_CONGRUENCES {
        return Err(meter_error(meter.resource_refusal(format!(
            "at most {MAX_CONGRUENCES} congruences are admitted"
        ))));
    }

    // Ownership checkpoints may execute Python and mutate an exact list.
    // Reserve bounded reference storage, then capture its elements without
    // another Python callback/checkpoint. Every later admission and binary
    // import uses these same retained objects, never a mutable-list reread.
    meter
        .charge_batch(&[
            (
                Dimension::MemoryBytes,
                ((modulus_count + remainder_count).max(1) * size_of::<Bound<'py, PyAny>>()) as u64,
            ),
            (Dimension::AllocationCount, 2),
        ])
        .map_err(meter_error)?;
    let mut modulus_values = Vec::new();
    let mut remainder_values = Vec::new();
    modulus_values
        .try_reserve_exact(modulus_count)
        .map_err(|error| meter_error(meter.resource_refusal(error)))?;
    remainder_values
        .try_reserve_exact(remainder_count)
        .map_err(|error| meter_error(meter.resource_refusal(error)))?;
    for index in 0..modulus_count {
        modulus_values.push(moduli.get_item(index)?);
    }
    for index in 0..remainder_count {
        remainder_values.push(remainders.get_item(index)?);
    }

    // Validate every original scalar before copying big integers or returning
    // an inconsistency. The modulus-height sum also bounds every CRT period.
    let mut input_bits = 0_usize;
    let mut modulus_bits = 0_usize;
    for (column, is_modulus) in [(&modulus_values, true), (&remainder_values, false)] {
        for value in column {
            meter.checkpoint().map_err(meter_error)?;
            let bits = exact_integer_bits(value, "congruence value")?;
            if bits > MAX_INTEGER_SOURCE_BITS {
                return Err(meter_error(meter.resource_refusal(format!(
                    "source exceeds {MAX_INTEGER_SOURCE_BITS} bits"
                ))));
            }
            input_bits += bits.max(1);
            if input_bits > MAX_INPUT_BITS {
                return Err(meter_error(meter.resource_refusal(format!(
                    "aggregate input exceeds {MAX_INPUT_BITS} bits"
                ))));
            }
            if is_modulus {
                modulus_bits += bits.max(1);
                if modulus_bits > MAX_INTEGER_SOURCE_BITS {
                    return Err(meter_error(meter.resource_refusal(format!(
                        "combined modulus height exceeds {MAX_INTEGER_SOURCE_BITS} bits"
                    ))));
                }
            }
        }
    }
    meter
        .charge_batch(&[
            (
                Dimension::MemoryBytes,
                ((modulus_count + remainder_count).max(1) * size_of::<BigInt>()) as u64,
            ),
            (Dimension::AllocationCount, 2),
        ])
        .map_err(meter_error)?;
    let mut native_moduli = Vec::new();
    let mut native_remainders = Vec::new();
    native_moduli
        .try_reserve_exact(modulus_count)
        .map_err(|error| meter_error(meter.resource_refusal(error)))?;
    native_remainders
        .try_reserve_exact(remainder_count)
        .map_err(|error| meter_error(meter.resource_refusal(error)))?;
    for value in &modulus_values {
        native_moduli.push(integer_source(value, meter)?);
    }
    for value in &remainder_values {
        native_remainders.push(integer_source(value, meter)?);
    }
    Ok((native_moduli, native_remainders))
}

fn divide(
    value: &BigInt,
    modulus: &BigInt,
    meter: &mut impl BudgetMeter,
) -> PyResult<(BigInt, BigInt)> {
    let divisor = NonZeroBigInt::new(modulus)
        .ok_or_else(|| PyZeroDivisionError::new_err("integer division or modulo by zero"))?;
    metered_div_rem_nonzero(value, divisor, meter).map_err(meter_error)
}

/// Python's nonzero remainder follows the divisor's sign; the owned division
/// truncates toward zero. Correct it through governed addition.
fn remainder(value: &BigInt, modulus: &BigInt, meter: &mut impl BudgetMeter) -> PyResult<BigInt> {
    let (_, result) = divide(value, modulus, meter)?;
    if !result.is_zero() && result.is_negative() != modulus.is_negative() {
        metered_subtract(modulus, &-result, meter).map_err(meter_error)
    } else {
        Ok(result)
    }
}

/// The pinned integer profile excludes moduli zero and +/-1. Its remaining
/// representatives follow the original modulus sign, while the owned inverse
/// kernel takes a positive modulus and returns a nonnegative representative.
fn inverse_value(
    value: &BigInt,
    modulus: &BigInt,
    meter: &mut impl BudgetMeter,
) -> PyResult<Option<BigInt>> {
    meter.checkpoint().map_err(meter_error)?;
    let inverse = if modulus.bits() <= 1 {
        None
    } else {
        let magnitude;
        let positive_modulus = if modulus.is_negative() {
            magnitude = metered_subtract(&BigInt::from(0), modulus, meter).map_err(meter_error)?;
            &magnitude
        } else {
            modulus
        };
        match metered_mod_inverse(value, positive_modulus, meter).map_err(meter_error)? {
            Some(inverse) if modulus.is_negative() => {
                Some(metered_subtract(&inverse, positive_modulus, meter).map_err(meter_error)?)
            }
            inverse => inverse,
        }
    };
    meter.checkpoint().map_err(meter_error)?;
    Ok(inverse)
}

fn product_candidate(
    moduli: &[BigInt],
    remainders: &[BigInt],
    meter: &mut impl BudgetMeter,
) -> PyResult<(BigInt, BigInt)> {
    let mut product = BigInt::from(1);
    for modulus in moduli {
        meter.checkpoint().map_err(meter_error)?;
        product = metered_mul(&product, modulus, meter).map_err(meter_error)?;
    }
    let mut candidate = BigInt::from(0);
    for (modulus, value) in moduli.iter().zip(remainders) {
        meter.checkpoint().map_err(meter_error)?;
        let (cofactor, _) = divide(&product, modulus, meter)?;
        let (_, coefficient, _) =
            metered_extended_gcd(&cofactor, modulus, meter).map_err(meter_error)?;
        let scaled = metered_mul(value, &coefficient, meter).map_err(meter_error)?;
        let reduced = remainder(&scaled, modulus, meter)?;
        let term = metered_mul(&cofactor, &reduced, meter).map_err(meter_error)?;
        candidate = metered_subtract(&candidate, &-term, meter).map_err(meter_error)?;
    }
    let candidate = remainder(&candidate, &product, meter)?;
    Ok((candidate, product))
}

fn satisfies(
    candidate: &BigInt,
    moduli: &[BigInt],
    remainders: &[BigInt],
    meter: &mut impl BudgetMeter,
) -> PyResult<bool> {
    for (modulus, value) in moduli.iter().zip(remainders) {
        let difference = metered_subtract(value, candidate, meter).map_err(meter_error)?;
        if !remainder(&difference, modulus, meter)?.is_zero() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn generalized(
    moduli: &[BigInt],
    remainders: &[BigInt],
    deduplicate: bool,
    meter: &mut impl BudgetMeter,
) -> PyResult<Option<(BigInt, BigInt)>> {
    let count = moduli.len().min(remainders.len());
    meter
        .charge_batch(&[
            (
                Dimension::MemoryBytes,
                (count.max(1) * size_of::<usize>()) as u64,
            ),
            (Dimension::AllocationCount, 1),
        ])
        .map_err(meter_error)?;
    // The public count preflight bounds this allocation to 1024 indices.
    let mut indices = Vec::with_capacity(count);
    if deduplicate {
        for index in 0..count {
            // The checked profile normalizes before discarding redundant
            // equal signed moduli. Opposite signs remain distinct inputs.
            let reduced = remainder(&remainders[index], &moduli[index], meter)?;
            let mut duplicate = false;
            for &previous in &indices {
                let difference = metered_subtract(&moduli[index], &moduli[previous], meter)
                    .map_err(meter_error)?;
                if difference.is_zero() {
                    let previous_reduced =
                        remainder(&remainders[previous], &moduli[previous], meter)?;
                    let difference = metered_subtract(&reduced, &previous_reduced, meter)
                        .map_err(meter_error)?;
                    if !difference.is_zero() {
                        return Ok(None);
                    }
                    duplicate = true;
                    break;
                }
            }
            if !duplicate {
                indices.push(index);
            }
        }
    } else {
        indices.extend(0..count);
    }

    let mut value = BigInt::from(0);
    let mut period = BigInt::from(1);
    let mut negative_period = false;
    for index in indices {
        meter.checkpoint().map_err(meter_error)?;
        let original_modulus = &moduli[index];
        if original_modulus.is_zero() {
            return Err(PyZeroDivisionError::new_err("integer modulo by zero"));
        }
        let magnitude = if original_modulus.is_negative() {
            metered_subtract(&BigInt::from(0), original_modulus, meter)
        } else {
            metered_subtract(original_modulus, &BigInt::from(0), meter)
        }
        .map_err(meter_error)?;
        let Some((next_value, next_period)) =
            metered_crt_pair(&value, &period, &remainders[index], &magnitude, meter)
                .map_err(meter_error)?
        else {
            return Ok(None);
        };
        value = next_value;
        period = next_period;
        negative_period ^= original_modulus.is_negative();
    }
    if negative_period {
        if !value.is_zero() {
            value = metered_subtract(&value, &period, meter).map_err(meter_error)?;
        }
        period = -period;
    }
    Ok(Some((value, period)))
}

fn symmetric_residue(
    value: BigInt,
    period: &BigInt,
    meter: &mut impl BudgetMeter,
) -> PyResult<BigInt> {
    let (mut half, rest) = divide(period, &BigInt::from(2), meter)?;
    if period.is_negative() && !rest.is_zero() {
        half = metered_subtract(&half, &BigInt::from(1), meter).map_err(meter_error)?;
    }
    let difference = metered_subtract(&value, &half, meter).map_err(meter_error)?;
    if difference.is_positive() {
        metered_subtract(&value, period, meter).map_err(meter_error)
    } else {
        Ok(value)
    }
}

fn publish<'py>(
    result: Option<(BigInt, BigInt)>,
    make_symmetric: bool,
    meter: &mut IntegerRequestMeter<'py, '_>,
) -> PyResult<Option<IntegerPair<'py>>> {
    let output = if let Some((value, period)) = result {
        let value = if make_symmetric {
            symmetric_residue(value, &period, meter)?
        } else {
            value
        };
        if value.bits() > MAX_INTEGER_SOURCE_BITS as u64
            || period.bits() > MAX_INTEGER_SOURCE_BITS as u64
        {
            return Err(meter_error(meter.resource_refusal(format!(
                "output exceeds {MAX_INTEGER_SOURCE_BITS} bits"
            ))));
        }
        Some((
            integer_output(&value, meter)?,
            integer_output(&period, meter)?,
        ))
    } else {
        None
    };
    meter
        .charge(Dimension::ComputeSteps, 1)
        .map_err(meter_error)?;
    meter.checkpoint().map_err(meter_error)?;
    Ok(output)
}

/// Exact integer modular inverse with one request through binary publication.
#[pyfunction]
#[pyo3(signature = (value, modulus, session=None))]
pub fn mod_inverse_fn<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    modulus: &Bound<'py, PyAny>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut meter = IntegerRequestMeter::new(py, session, "modular inverse request");
    let result = (|| {
        let value = integer_source(value, &mut meter)?;
        let modulus = integer_source(modulus, &mut meter)?;
        let output = inverse_value(&value, &modulus, &mut meter)?
            .map(|inverse| integer_output(&inverse, &mut meter))
            .transpose()?;
        // Mathematical absence and the pinned zero-modulus exception are
        // published only after the same final accounting as a valid inverse.
        meter
            .charge(Dimension::ComputeSteps, 1)
            .map_err(meter_error)?;
        meter.checkpoint().map_err(meter_error)?;
        match output {
            Some(output) => Ok(output),
            None if modulus.is_zero() && value.bits() == 1 => {
                Err(PyZeroDivisionError::new_err("integer modulo by zero"))
            }
            None => Err(PyValueError::new_err(
                "inverse does not exist for the admitted integers",
            )),
        }
    })();
    meter.finish(result)
}

#[pyfunction]
#[pyo3(signature = (moduli, remainders, symmetric=false, check=true, session=None))]
pub fn crt_fn<'py>(
    py: Python<'py>,
    moduli: &Bound<'py, PyAny>,
    remainders: &Bound<'py, PyAny>,
    symmetric: bool,
    check: bool,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Option<IntegerPair<'py>>> {
    let mut meter = IntegerRequestMeter::new(py, session, "congruence request");
    let result = (|| {
        let (moduli, remainders) = sources(moduli, remainders, &mut meter)?;
        let (candidate, product) = product_candidate(&moduli, &remainders, &mut meter)?;
        let result = if check && !satisfies(&candidate, &moduli, &remainders, &mut meter)? {
            let fallback = generalized(&moduli, &remainders, false, &mut meter)?;
            // The pinned CRT applies symmetric selection inside its fallback
            // and once again at its own boundary. For a negative period the
            // second application is observable, so preserve both operations.
            match fallback {
                Some((value, period)) if symmetric => {
                    Some((symmetric_residue(value, &period, &mut meter)?, period))
                }
                other => other,
            }
        } else {
            Some((candidate, product))
        };
        publish(result, symmetric, &mut meter)
    })();
    meter.finish(result)
}

#[pyfunction]
#[pyo3(signature = (moduli, remainders, symmetric=false, check=true, session=None))]
pub fn solve_congruence_fn<'py>(
    py: Python<'py>,
    moduli: &Bound<'py, PyAny>,
    remainders: &Bound<'py, PyAny>,
    symmetric: bool,
    check: bool,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Option<IntegerPair<'py>>> {
    let mut meter = IntegerRequestMeter::new(py, session, "congruence request");
    let result = (|| {
        let (moduli, remainders) = sources(moduli, remainders, &mut meter)?;
        if moduli.len() != remainders.len() {
            return Err(PyValueError::new_err(
                "each congruence needs a remainder and modulus",
            ));
        }
        if moduli.is_empty() {
            return if check {
                Err(PyValueError::new_err(
                    "not enough values to unpack (expected 2, got 0)",
                ))
            } else {
                Err(PyUnboundLocalError::new_err(
                    "cannot access local variable 'n' where it is not associated with a value",
                ))
            };
        }
        let result = generalized(&moduli, &remainders, check, &mut meter)?;
        publish(result, symmetric, &mut meter)
    })();
    meter.finish(result)
}

#[cfg(test)]
mod tests;
