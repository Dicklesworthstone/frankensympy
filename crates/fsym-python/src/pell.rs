//! Exact Pell fundamentals checked independently before Python publication.

#![forbid(unsafe_code)]

use crate::callbacks::PySupervisedCallbackSession;
use crate::expr::PyExpr;
use fsym_budget::{BudgetMeter, Dimension, MeterError};
use fsym_core::Expr;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

type Point = (PyExpr, PyExpr);
type Fundamentals = (Point, Option<Point>);

struct RequestMeter<'py, 'session> {
    py: Python<'py>,
    session: Option<&'session PySupervisedCallbackSession>,
    failure: Option<PyErr>,
}

impl RequestMeter<'_, '_> {
    fn forward(&mut self, steps: u64) -> Result<(), MeterError> {
        if self.failure.is_some() {
            return Err(MeterError::Cancelled);
        }
        if let Some(session) = self.session
            && let Err(error) = session.charge_nested_steps_atomic(self.py, steps)
        {
            self.failure = Some(error);
            return Err(MeterError::Cancelled);
        }
        Ok(())
    }
}

impl BudgetMeter for RequestMeter<'_, '_> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.forward(if dimension == Dimension::ComputeSteps {
            amount
        } else {
            0
        })
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        let steps = charges
            .iter()
            .filter(|(dimension, _)| *dimension == Dimension::ComputeSteps)
            .fold(0u64, |sum, (_, amount)| sum.saturating_add(*amount));
        self.forward(steps)
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.forward(0)
    }
}

/// Least positive solutions for both unit norms, with absence kept distinct
/// from an input, budget, cancellation, or verification refusal.
#[pyfunction]
#[pyo3(signature = (radicand, *, session=None))]
pub fn pell_fundamentals_native(
    radicand: &PyExpr,
    py: Python<'_>,
    session: Option<PyRef<'_, PySupervisedCallbackSession>>,
) -> PyResult<Fundamentals> {
    let mut generator = RequestMeter {
        py,
        session: session.as_deref(),
        failure: None,
    };
    let mut verifier = RequestMeter {
        py,
        session: session.as_deref(),
        failure: None,
    };
    let result = (|| {
        generator.checkpoint().map_err(crate::to_value_error)?;
        verifier.checkpoint().map_err(crate::to_value_error)?;
        let Expr::Integer(d) = &radicand.inner else {
            return Err(PyTypeError::new_err(
                "Pell radicand must be a literal integer",
            ));
        };
        let checked =
            fsym_solvers::pell::metered_pell_fundamentals(d, &mut generator, &mut verifier)
                .map_err(crate::to_value_error)?;
        let mut lift = |point: &fsym_solvers::pell::PellPoint| -> PyResult<Point> {
            if point.x.bits() > 4096 || point.y.bits() > 4096 {
                return Err(PyValueError::new_err(
                    "Pell public coefficient height exceeds 4096 bits",
                ));
            }
            generator
                .charge(Dimension::ComputeSteps, point.x.bits() + point.y.bits() + 2)
                .map_err(crate::to_value_error)?;
            Ok((
                PyExpr::from_expr(Expr::Integer(point.x.clone())),
                PyExpr::from_expr(Expr::Integer(point.y.clone())),
            ))
        };
        let positive = lift(checked.positive())?;
        let negative = checked.negative().map(lift).transpose()?;
        generator.checkpoint().map_err(crate::to_value_error)?;
        verifier.checkpoint().map_err(crate::to_value_error)?;
        Ok((positive, negative))
    })();
    match generator.failure.or(verifier.failure) {
        Some(error) => Err(error),
        None => result,
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pell_fundamentals_native, module)?)?;
    Ok(())
}
