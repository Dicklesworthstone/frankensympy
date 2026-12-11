//! Bounded arbitrary-precision integer roots at the Python boundary.
//!
//! Only exact built-in integers cross this boundary. Binary transit avoids
//! CPython's decimal conversion limit, and root exactness is returned by the
//! owned integer kernel rather than recomputed with Python exponentiation.

use crate::callbacks::PySupervisedCallbackSession;
use crate::integer_request::{
    IntegerRequestMeter, exact_integer_bits, integer_output, integer_source, meter_error,
};
use fsym_budget::{BudgetMeter, Dimension};
use fsym_core::BigRational;
use fsym_core::arith::{metered_greatest_perfect_power_up_to, metered_nth_root_floor};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(test)]
use pyo3::types::PyDict;

fn positive_degree(
    degree: &Bound<'_, PyAny>,
    meter: &mut IntegerRequestMeter<'_, '_>,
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

/// Mathematical floor root and exactness of a nonnegative arbitrary-precision integer.
#[pyfunction]
#[pyo3(signature = (value, degree, session=None))]
pub fn integer_nth_root_fn<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    degree: &Bound<'py, PyAny>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let mut meter = IntegerRequestMeter::new(py, session, "integer root request");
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
    let mut meter = IntegerRequestMeter::new(py, session, "integer root request");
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

type RationalPowerOutput<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, u32);

/// Greatest rational power after governed normalization of both exact coefficients.
#[pyfunction]
#[pyo3(signature = (numerator, denominator, session=None))]
pub fn rational_perfect_power_fn<'py>(
    py: Python<'py>,
    numerator: &Bound<'py, PyAny>,
    denominator: &Bound<'py, PyAny>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Option<RationalPowerOutput<'py>>> {
    let mut meter = IntegerRequestMeter::new(py, session, "rational perfect-power request");
    let result = (|| {
        let numerator = integer_source(numerator, &mut meter)?;
        let denominator = integer_source(denominator, &mut meter)?;
        if denominator.is_zero() {
            return Err(PyValueError::new_err(
                "rational denominator must be nonzero",
            ));
        }
        let value = BigRational::metered_new(&numerator, &denominator, &mut meter)
            .map_err(|error| meter_error(meter.resource_refusal(error)))?;
        // Each admitted coefficient has at most65536 bits, so u32::MAX
        // includes every mathematically possible nontrivial exponent.
        let power = value
            .metered_greatest_perfect_power_up_to(u32::MAX, &mut meter)
            .map_err(|error| meter_error(meter.resource_refusal(error)))?;
        let output = match power {
            Some((base, degree)) => Some((
                integer_output(base.numer(), &mut meter)?,
                integer_output(base.denom(), &mut meter)?,
                degree,
            )),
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
