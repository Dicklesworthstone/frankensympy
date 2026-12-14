//! Complete polynomial-root disks with independent exact acceptance.

#![forbid(unsafe_code)]

use crate::expr::PyExpr;
use crate::numeric::exact_rational;
use crate::numeric_budget::{
    PyEvaluationBudget, evaluation_buffer, with_certification_meter, with_evaluation_meter_attached,
};
use fsym_budget::BudgetMeter;
use fsym_core::BigRational;
use fsym_core::complex_root_disks::{
    ComplexRootDisk, ComplexRootDiskCertificate, verify_complex_root_disks_with_meter,
};
use fsym_solvers::complex_root_isolation::propose_complex_root_disks_with_meter;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyTuple};

fn number(value: &BigRational) -> PyExpr {
    PyExpr::from_expr(crate::rational_to_expr(value.clone()))
}

fn sequence_length(value: &Bound<'_, PyAny>, minimum: usize, maximum: usize) -> PyResult<usize> {
    let py = value.py();
    if !value.is_exact_instance(&py.get_type::<PyList>())
        && !value.is_exact_instance(&py.get_type::<PyTuple>())
    {
        return Err(PyTypeError::new_err(
            "root inputs require exact list or tuple containers",
        ));
    }
    let count = value.len()?;
    if !(minimum..=maximum).contains(&count) {
        return Err(PyValueError::new_err(
            "root input length is outside its bounded envelope",
        ));
    }
    Ok(count)
}

fn coefficients(
    values: &Bound<'_, PyAny>,
    budget: Option<&PyEvaluationBudget>,
) -> PyResult<Vec<BigRational>> {
    let count = sequence_length(values, 2, 65)?;
    let mut result = with_evaluation_meter_attached(budget, |meter| {
        evaluation_buffer::<BigRational>(count, meter)
    })?;
    for index in 0..count {
        result.push(exact_rational(&values.get_item(index)?, budget)?);
    }
    if values.len()? != count {
        return Err(PyValueError::new_err(
            "coefficient length changed during capture",
        ));
    }
    Ok(result)
}

/// Only the independent core verifier can construct this accepted value.
#[pyclass(name = "PolynomialRootDiskReceipt", module = "fsym_python", frozen)]
pub struct PyPolynomialRootDiskReceipt {
    receipt: ComplexRootDiskCertificate,
}

#[pymethods]
impl PyPolynomialRootDiskReceipt {
    #[getter]
    fn coefficients(&self) -> Vec<PyExpr> {
        self.receipt.coefficients().iter().map(number).collect()
    }

    #[getter]
    fn disks(&self) -> Vec<(PyExpr, PyExpr, PyExpr)> {
        self.receipt
            .disks()
            .iter()
            .map(|disk| (number(&disk.re), number(&disk.im), number(&disk.radius)))
            .collect()
    }

    #[getter]
    fn absolute_tolerance(&self) -> PyExpr {
        number(self.receipt.tolerance())
    }

    #[getter]
    fn degree(&self) -> usize {
        self.receipt.coefficients().len() - 1
    }
}

#[pyfunction]
#[pyo3(signature = (values, tolerance, max_steps=None, *, budget=None))]
pub fn certified_polynomial_root_disks_native(
    values: &Bound<'_, PyAny>,
    tolerance: &Bound<'_, PyAny>,
    max_steps: Option<&Bound<'_, PyAny>>,
    budget: Option<PyRef<'_, PyEvaluationBudget>>,
) -> PyResult<PyPolynomialRootDiskReceipt> {
    let py = values.py();
    let fallback = budget
        .is_none()
        .then(PyEvaluationBudget::certification_default);
    let budget = budget.as_deref().or(fallback.as_ref());
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    let max_steps = match max_steps {
        Some(value) => {
            if !value.is_exact_instance(&py.get_type::<PyInt>()) {
                return Err(PyTypeError::new_err("max_steps requires an exact integer"));
            }
            let count = value
                .extract::<usize>()
                .map_err(|_| PyValueError::new_err("max_steps must be in 1..=1024"))?;
            if !(1..=1024).contains(&count) {
                return Err(PyValueError::new_err("max_steps must be in 1..=1024"));
            }
            count
        }
        None => 128,
    };
    let source = coefficients(values, budget)?;
    let tolerance = exact_rational(tolerance, budget)?;
    let disks = with_certification_meter(py, budget, |meter| {
        propose_complex_root_disks_with_meter(&source, &tolerance, max_steps, meter)
    })?;
    let receipt = with_certification_meter(py, budget, |meter| {
        verify_complex_root_disks_with_meter(&source, &disks, &tolerance, meter)
    })?;
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    Ok(PyPolynomialRootDiskReceipt { receipt })
}

/// Replay exact untrusted disks without invoking root iteration or refinement.
#[pyfunction]
#[pyo3(signature = (values, disks, tolerance, *, budget=None))]
pub fn verify_polynomial_root_disks_native(
    values: &Bound<'_, PyAny>,
    disks: &Bound<'_, PyAny>,
    tolerance: &Bound<'_, PyAny>,
    budget: Option<PyRef<'_, PyEvaluationBudget>>,
) -> PyResult<PyPolynomialRootDiskReceipt> {
    let py = values.py();
    let fallback = budget
        .is_none()
        .then(PyEvaluationBudget::certification_default);
    let budget = budget.as_deref().or(fallback.as_ref());
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    let source = coefficients(values, budget)?;
    let count = sequence_length(disks, source.len() - 1, source.len() - 1)?;
    let mut proposal = with_evaluation_meter_attached(budget, |meter| {
        evaluation_buffer::<ComplexRootDisk>(count, meter)
    })?;
    for index in 0..count {
        let item = disks.get_item(index)?;
        sequence_length(&item, 3, 3)?;
        proposal.push(ComplexRootDisk {
            re: exact_rational(&item.get_item(0)?, budget)?,
            im: exact_rational(&item.get_item(1)?, budget)?,
            radius: exact_rational(&item.get_item(2)?, budget)?,
        });
        if item.len()? != 3 {
            return Err(PyValueError::new_err("disk length changed during capture"));
        }
    }
    if disks.len()? != count {
        return Err(PyValueError::new_err("disk count changed during capture"));
    }
    let tolerance = exact_rational(tolerance, budget)?;
    let receipt = with_certification_meter(py, budget, |meter| {
        verify_complex_root_disks_with_meter(&source, &proposal, &tolerance, meter)
    })?;
    with_evaluation_meter_attached(budget, |meter| meter.checkpoint())?;
    Ok(PyPolynomialRootDiskReceipt { receipt })
}
