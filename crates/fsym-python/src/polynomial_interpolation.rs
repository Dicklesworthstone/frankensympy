//! Exact rational interpolation through one captured Python request.
//!
//! The generator and independent verifier have separate finite envelopes.
//! Admission, both phases and coefficient publication also debit the same
//! cumulative request. Immutable native literals are captured before any
//! ownership checkpoint can reenter Python.

use crate::callbacks::PySupervisedCallbackSession;
use crate::expr::PyExpr;
use crate::integer_request::{IntegerRequestMeter, meter_error};
use fsym_budget::{Budget, BudgetError, BudgetLimits, BudgetMeter, Dimension, MeterError};
use fsym_core::{BigRational, Expr};
use fsym_polys::interpolation::{
    InterpolationError, generate_interpolation_certificate, verify_interpolation_certificate,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

const MAX_POINTS: usize = 64;
const MAX_SOURCE_BITS: u64 = 4096;

struct PhaseMeter<'a, 'py, 'session> {
    request: &'a mut IntegerRequestMeter<'py, 'session>,
    private: Budget,
}

impl<'a, 'py, 'session> PhaseMeter<'a, 'py, 'session> {
    fn new(request: &'a mut IntegerRequestMeter<'py, 'session>) -> Self {
        Self {
            request,
            private: Budget::new(BudgetLimits {
                dimensions: [20_000_000, 48 * 1024 * 1024, 400_000, 64, 0, 0],
                verifier_pool: 0,
            }),
        }
    }
}

impl BudgetMeter for PhaseMeter<'_, '_, '_> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        self.request.checkpoint()?;
        let mut totals = [0u64; fsym_budget::DIMENSION_COUNT];
        for &(dimension, amount) in charges {
            if amount == 0 {
                return Err(self.request.resource_refusal(BudgetError::ZeroCharge));
            }
            let Some(total) = totals[dimension.index()].checked_add(amount) else {
                return Err(self
                    .request
                    .resource_refusal(BudgetError::ChargeOverflow { dimension }));
            };
            totals[dimension.index()] = total;
        }
        for dimension in Dimension::ALL {
            let requested = totals[dimension.index()];
            let remaining = self.private.remaining(dimension);
            if requested > remaining {
                return Err(self.request.resource_refusal(BudgetError::Exhausted {
                    dimension,
                    requested,
                    remaining,
                }));
            }
        }
        self.request.charge_batch(charges)?;
        self.private.charge_batch(charges)
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.request.checkpoint()
    }
}

fn interpolation_error(
    error: InterpolationError,
    request: &mut IntegerRequestMeter<'_, '_>,
) -> PyErr {
    match error {
        InterpolationError::InvalidSource(message) => PyValueError::new_err(message),
        error => meter_error(request.resource_refusal(error)),
    }
}

fn copy_literal(source: &Expr, request: &mut IntegerRequestMeter<'_, '_>) -> PyResult<BigRational> {
    let limbs = match source {
        Expr::Integer(value) if value.bits() <= MAX_SOURCE_BITS => value.limb_count(),
        Expr::Rational(value)
            if value.numer().bits() <= MAX_SOURCE_BITS
                && value.denom().bits() <= MAX_SOURCE_BITS =>
        {
            value.numer().limb_count() + value.denom().limb_count()
        }
        Expr::Integer(_) | Expr::Rational(_) => {
            return Err(meter_error(
                request.resource_refusal("interpolation source exceeds 4096 bits"),
            ));
        }
        _ => {
            return Err(PyTypeError::new_err(
                "interpolation requires exact native rational literals",
            ));
        }
    };
    request
        .charge_batch(&[
            (Dimension::ComputeSteps, limbs + 1),
            (Dimension::MemoryBytes, 8 * limbs + 256),
            (Dimension::AllocationCount, 4),
        ])
        .map_err(meter_error)?;
    Ok(match source {
        Expr::Integer(value) => BigRational::from_integer(value.clone()),
        Expr::Rational(value) => value.clone(),
        _ => unreachable!("literal source was admitted above"),
    })
}

/// Return independently checked, ascending rational coefficients.
///
/// The zero polynomial has one zero coefficient. The empty-data result is
/// only a convention; uniqueness is established for nonempty distinct nodes.
/// No Python expression construction or printed-string transport occurs here.
#[pyfunction]
#[pyo3(signature = (points, *, session=None))]
pub fn polynomial_interpolate_native(
    py: Python<'_>,
    points: &Bound<'_, PyTuple>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<Vec<PyExpr>> {
    if !points.is_exact_instance(&py.get_type::<PyTuple>()) {
        return Err(PyTypeError::new_err(
            "interpolation points must be an exact tuple",
        ));
    }
    if points.len() > MAX_POINTS {
        return Err(PyValueError::new_err(
            "interpolation supports at most 64 points",
        ));
    }
    // Exact tuples and PyExpr values are immutable. No live list or public
    // scalar property is read after an ownership checkpoint.
    let mut originals = Vec::with_capacity(points.len());
    for row in points.iter() {
        if !row.is_exact_instance(&py.get_type::<PyTuple>()) || row.len()? != 2 {
            return Err(PyTypeError::new_err(
                "each interpolation point must be an exact pair tuple",
            ));
        }
        let pair = row.cast::<PyTuple>()?;
        originals.push((
            pair.get_item(0)?.extract::<PyRef<'_, PyExpr>>()?,
            pair.get_item(1)?.extract::<PyRef<'_, PyExpr>>()?,
        ));
    }
    let mut request = IntegerRequestMeter::new(py, session, "polynomial interpolation request");
    let result = (|| {
        request
            .charge_batch(&[
                (Dimension::ComputeSteps, originals.len() as u64 + 1),
                (Dimension::MemoryBytes, originals.len() as u64 * 256 + 256),
                (Dimension::AllocationCount, 2),
            ])
            .map_err(meter_error)?;
        let mut source = Vec::new();
        source
            .try_reserve_exact(originals.len())
            .map_err(|error| meter_error(request.resource_refusal(error)))?;
        for (abscissa, ordinate) in &originals {
            let x = copy_literal(&abscissa.inner, &mut request)?;
            let y = copy_literal(&ordinate.inner, &mut request)?;
            source.push((x, y));
        }
        let candidate = {
            let mut phase = PhaseMeter::new(&mut request);
            generate_interpolation_certificate(&source, &mut phase)
        }
        .map_err(|error| interpolation_error(error, &mut request))?;
        let accepted = {
            let mut phase = PhaseMeter::new(&mut request);
            verify_interpolation_certificate(&source, candidate, &mut phase)
        }
        .map_err(|error| interpolation_error(error, &mut request))?;

        let mut output = Vec::new();
        request
            .charge_batch(&[
                (
                    Dimension::MemoryBytes,
                    accepted.coefficients().len() as u64 * 128 + 128,
                ),
                (Dimension::AllocationCount, 1),
            ])
            .map_err(meter_error)?;
        output
            .try_reserve_exact(accepted.coefficients().len())
            .map_err(|error| meter_error(request.resource_refusal(error)))?;
        for value in accepted.coefficients() {
            let limbs = value.numer().limb_count() + value.denom().limb_count();
            request
                .charge_batch(&[
                    (Dimension::ComputeSteps, limbs + 1),
                    (Dimension::MemoryBytes, 8 * limbs + 256),
                    (Dimension::AllocationCount, 4),
                ])
                .map_err(meter_error)?;
            let expression = if value.is_integer() {
                Expr::Integer(value.numer().clone())
            } else {
                Expr::Rational(value.clone())
            };
            output.push(PyExpr::from_expr(expression));
        }
        request
            .charge(Dimension::ComputeSteps, 1)
            .map_err(meter_error)?;
        request.checkpoint().map_err(meter_error)?;
        Ok(output)
    })();
    request.finish(result)
}

fn admit_interpolation_argument(
    source: &Expr,
    depth: usize,
    visited: &mut usize,
    request: &mut IntegerRequestMeter<'_, '_>,
) -> PyResult<u64> {
    request
        .charge(Dimension::ComputeSteps, 1)
        .map_err(meter_error)?;
    if depth > 64 || *visited >= 4096 {
        return Err(PyValueError::new_err(
            "interpolation arithmetic exceeds 4096 nodes or depth 64",
        ));
    }
    *visited += 1;
    let leaf_work = match source {
        Expr::Integer(value) => {
            if value.bits() > 16_384 {
                return Err(PyValueError::new_err(
                    "interpolation arithmetic exceeds 16384-bit integer bounds",
                ));
            }
            value.limb_count() + 1
        }
        Expr::Rational(value) => {
            if value.numer().bits() > 16_384 || value.denom().bits() > 16_384 {
                return Err(PyValueError::new_err(
                    "interpolation arithmetic exceeds 16384-bit rational bounds",
                ));
            }
            value.numer().limb_count() + value.denom().limb_count() + 1
        }
        Expr::Sym(symbol) => {
            if symbol.name.len() > 65_536 {
                return Err(PyValueError::new_err(
                    "interpolation arithmetic symbol name exceeds 65536 bytes",
                ));
            }
            symbol.name.len() as u64 + 1
        }
        Expr::Add(_) | Expr::Mul(_) | Expr::Pow(_, _) => 0,
        _ => {
            return Err(PyValueError::new_err(
                "interpolation requires exact rational arithmetic and symbols",
            ));
        }
    };
    if leaf_work != 0 {
        request
            .charge(Dimension::ComputeSteps, leaf_work)
            .map_err(meter_error)?;
    }
    let mut work = 1 + leaf_work;
    match source {
        Expr::Add(children) | Expr::Mul(children) => {
            if children.len() > 4096 - *visited {
                return Err(PyValueError::new_err(
                    "interpolation arithmetic exceeds 4096 nodes",
                ));
            }
            for child in children {
                work += admit_interpolation_argument(child, depth + 1, visited, request)?;
            }
        }
        Expr::Pow(base, exponent) => {
            work += admit_interpolation_argument(base.as_ref(), depth + 1, visited, request)?;
            work += admit_interpolation_argument(exponent.as_ref(), depth + 1, visited, request)?;
        }
        _ => {}
    }
    Ok(work)
}

/// Bind retained public arithmetic to immutable native output without imposing
/// the narrower 4096-bit input limit on already verified coefficients.
#[pyfunction]
#[pyo3(signature = (source, operator, children, *, session=None))]
pub fn polynomial_interpolation_arguments_native(
    py: Python<'_>,
    source: &PyExpr,
    operator: &str,
    children: &Bound<'_, PyTuple>,
    session: Option<&PySupervisedCallbackSession>,
) -> PyResult<()> {
    if !children.is_exact_instance(&py.get_type::<PyTuple>()) {
        return Err(PyTypeError::new_err(
            "retained interpolation children must be an exact tuple",
        ));
    }
    if children.len() > 4096 {
        return Err(PyValueError::new_err(
            "too many retained interpolation children",
        ));
    }
    if !matches!(operator, "" | "native" | "add" | "mul" | "pow") {
        return Err(PyValueError::new_err(
            "unknown interpolation arithmetic operator",
        ));
    }
    // Hold every native source borrow before ownership checks may reenter Python.
    let captured_source = &source.inner;
    let mut retained = Vec::with_capacity(children.len());
    for child in children.iter() {
        if !child.is_exact_instance(&py.get_type::<PyExpr>()) {
            return Err(PyTypeError::new_err(
                "retained interpolation children must be native expressions",
            ));
        }
        retained.push(child.extract::<PyRef<'_, PyExpr>>()?);
    }
    let mut request = IntegerRequestMeter::new(py, session, "interpolation arithmetic guard");
    let result = (|| {
        request
            .charge_batch(&[
                (Dimension::ComputeSteps, retained.len() as u64 + 1),
                (Dimension::MemoryBytes, 16_384 + retained.len() as u64 * 64),
                (Dimension::AllocationCount, 1),
            ])
            .map_err(meter_error)?;
        let mut visited = 0;
        let mut work =
            admit_interpolation_argument(captured_source, 0, &mut visited, &mut request)?;
        for child in &retained {
            work += admit_interpolation_argument(&child.inner, 0, &mut visited, &mut request)?;
        }
        // Raw native equality performs no construction or normalization.
        request
            .charge(Dimension::ComputeSteps, work)
            .map_err(meter_error)?;
        let agrees = match (captured_source, operator) {
            (_, "native") => retained.is_empty(),
            (Expr::Integer(_) | Expr::Rational(_) | Expr::Sym(_), "") => retained.is_empty(),
            (Expr::Add(expected), "add") | (Expr::Mul(expected), "mul") => {
                expected.len() == retained.len()
                    && expected
                        .iter()
                        .zip(&retained)
                        .all(|(expected, actual)| expected == &actual.inner)
            }
            (Expr::Pow(base, exponent), "pow") => {
                retained.len() == 2
                    && &retained[0].inner == base.as_ref()
                    && &retained[1].inner == exponent.as_ref()
            }
            _ => false,
        };
        if !agrees {
            return Err(PyValueError::new_err(
                "retained interpolation arguments disagree with their native expression",
            ));
        }
        request.checkpoint().map_err(meter_error)?;
        Ok(())
    })();
    request.finish(result)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(polynomial_interpolate_native, module)?)?;
    module.add_function(wrap_pyfunction!(
        polynomial_interpolation_arguments_native,
        module
    )?)?;
    Ok(())
}
