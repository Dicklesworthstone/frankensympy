//! Exact source-bound bridge for certified convergent rational tails.

#![forbid(unsafe_code)]

use crate::binding::PySymbolBinding;
use crate::expr::PyExpr;
use crate::numeric::exact_rational;
use crate::numeric_budget::{
    PyEvaluationBudget, with_certification_meter, with_evaluation_meter_attached,
};
use fsym_budget::{BudgetMeter, Dimension, MeterError};
use fsym_calculus::improper_quadrature::{
    ImproperIntegralEnclosureReceipt, ImproperIntegralEndpoint,
    propose_improper_integral_enclosure, verify_improper_integral_enclosure,
};
use fsym_calculus::quadrature::QuadratureOptions;
use fsym_core::{BigRational, Constant, Expr, MAX_QUADRATURE_INTERVALS};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;

fn bounded_control(
    value: Option<&Bound<'_, PyAny>>,
    default: usize,
    minimum: usize,
    maximum: usize,
    name: &str,
) -> PyResult<usize> {
    let Some(value) = value else {
        return Ok(default);
    };
    if !value.is_exact_instance(&value.py().get_type::<PyInt>()) {
        return Err(PyTypeError::new_err(format!(
            "{name} requires an exact integer"
        )));
    }
    let count = value
        .extract::<usize>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be in {minimum}..={maximum}")))?;
    if !(minimum..=maximum).contains(&count) {
        return Err(PyValueError::new_err(format!(
            "{name} must be in {minimum}..={maximum}"
        )));
    }
    Ok(count)
}

fn number(value: &BigRational) -> PyExpr {
    PyExpr::from_expr(crate::rational_to_expr(value.clone()))
}

fn endpoint(
    value: &Bound<'_, PyAny>,
    budget: Option<&PyEvaluationBudget>,
) -> PyResult<ImproperIntegralEndpoint> {
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    if !value.is_exact_instance(&value.py().get_type::<PyExpr>()) {
        return Err(PyTypeError::new_err(
            "improper integral endpoints require exact native expressions",
        ));
    }
    let expression = value.extract::<PyRef<'_, PyExpr>>()?;
    match &expression.inner {
        Expr::Const(Constant::Infinity) => Ok(ImproperIntegralEndpoint::PositiveInfinity),
        Expr::Const(Constant::NegativeInfinity) => Ok(ImproperIntegralEndpoint::NegativeInfinity),
        _ => exact_rational(value, budget).map(ImproperIntegralEndpoint::Finite),
    }
}

fn endpoint_expression(value: &ImproperIntegralEndpoint) -> PyExpr {
    PyExpr::from_expr(match value {
        ImproperIntegralEndpoint::Finite(value) => crate::rational_to_expr(value.clone()),
        ImproperIntegralEndpoint::NegativeInfinity => Expr::Const(Constant::NegativeInfinity),
        ImproperIntegralEndpoint::PositiveInfinity => Expr::Const(Constant::Infinity),
    })
}

/// No public constructor: acceptance requires independent source, tail and cell checks.
#[pyclass(
    name = "ImproperIntegralEnclosureReceipt",
    module = "fsym_python",
    frozen
)]
pub struct PyImproperIntegralEnclosureReceipt {
    receipt: ImproperIntegralEnclosureReceipt,
}

#[pymethods]
impl PyImproperIntegralEnclosureReceipt {
    #[getter]
    fn integrand(&self) -> PyExpr {
        PyExpr::from_expr(self.receipt.integrand().clone())
    }

    #[getter]
    fn variable(&self) -> PySymbolBinding {
        PySymbolBinding::from_symbol(self.receipt.variable())
    }

    #[getter]
    fn interval(&self) -> (PyExpr, PyExpr) {
        (
            endpoint_expression(self.receipt.lower()),
            endpoint_expression(self.receipt.upper()),
        )
    }

    #[getter]
    fn bounds(&self) -> (PyExpr, PyExpr) {
        (
            number(&self.receipt.enclosure().lower()),
            number(&self.receipt.enclosure().upper()),
        )
    }

    #[getter]
    fn midpoint(&self) -> PyExpr {
        number(self.receipt.enclosure().midpoint())
    }

    #[getter]
    fn error_bound(&self) -> PyExpr {
        number(self.receipt.enclosure().radius())
    }

    #[getter]
    fn absolute_tolerance(&self) -> PyExpr {
        number(self.receipt.absolute_tolerance())
    }

    #[getter]
    fn precision_digits(&self) -> u32 {
        self.receipt.precision_digits()
    }

    #[getter]
    fn piece_count(&self) -> usize {
        self.receipt.piece_count()
    }

    #[getter]
    fn interval_count(&self) -> usize {
        self.receipt.interval_count()
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (source, variable, lower, upper, absolute_tolerance, precision_digits=None, max_intervals=None, *, budget=None))]
pub fn certified_improper_integral_native(
    source: &Bound<'_, PyAny>,
    variable: &PySymbolBinding,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    absolute_tolerance: &Bound<'_, PyAny>,
    precision_digits: Option<&Bound<'_, PyAny>>,
    max_intervals: Option<&Bound<'_, PyAny>>,
    budget: Option<PyRef<'_, PyEvaluationBudget>>,
) -> PyResult<PyImproperIntegralEnclosureReceipt> {
    let py = source.py();
    let fallback = budget
        .is_none()
        .then(PyEvaluationBudget::certification_default);
    let budget = budget.as_deref().or(fallback.as_ref());
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    if !source.is_exact_instance(&py.get_type::<PyExpr>()) {
        return Err(PyTypeError::new_err(
            "certified improper integral source requires an exact native expression",
        ));
    }
    let precision_digits =
        bounded_control(precision_digits, 32, 8, 128, "precision_digits")? as u32;
    let max_intervals = bounded_control(
        max_intervals,
        512,
        1,
        MAX_QUADRATURE_INTERVALS,
        "max_intervals",
    )?;
    let source_ref = source.extract::<PyRef<'_, PyExpr>>()?;
    let source = &source_ref.inner;
    let lower = endpoint(lower, budget)?;
    let upper = endpoint(upper, budget)?;
    let tolerance = exact_rational(absolute_tolerance, budget)?;
    if variable.name.len() > 4096 {
        return Err(PyValueError::new_err(
            "improper integral variable name exceeds 4096 bytes",
        ));
    }
    let variable = with_evaluation_meter_attached(budget, |meter| {
        meter.charge_batch(&[
            (Dimension::ComputeSteps, variable.name.len().max(1) as u64),
            (
                Dimension::MemoryBytes,
                (variable.name.len() + std::mem::size_of::<fsym_core::Symbol>()) as u64,
            ),
            (Dimension::AllocationCount, 1),
        ])?;
        let captured = variable.to_symbol();
        meter.checkpoint()?;
        Ok::<_, MeterError>(captured)
    })?;
    let witness = with_certification_meter(py, budget, |meter| {
        propose_improper_integral_enclosure(
            source,
            &variable,
            &lower,
            &upper,
            &tolerance,
            QuadratureOptions {
                precision_digits,
                max_intervals,
            },
            meter,
        )
    })?;
    // The checker reconstructs the original rational statement and its guards,
    // checks the exact compactification, and re-evaluates every proposed cell.
    // Both phases retain the same cumulative ledger and release the GIL.
    let receipt = with_certification_meter(py, budget, |meter| {
        verify_improper_integral_enclosure(
            source, &variable, &lower, &upper, &tolerance, &witness, meter,
        )
    })?;
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    Ok(PyImproperIntegralEnclosureReceipt { receipt })
}
