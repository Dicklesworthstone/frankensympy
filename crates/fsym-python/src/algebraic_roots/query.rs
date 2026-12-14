//! Source-bound public polynomial root queries with cumulative phase meters.

use crate::callbacks::PySupervisedCallbackSession;
use crate::expr::PyExpr;
use fsym_budget::{
    Budget, BudgetError, BudgetLimits, BudgetMeter, DIMENSION_COUNT, Dimension, MeterError,
};
use fsym_core::real_roots::{
    MAX_REAL_ROOT_DEGREE, MAX_REAL_ROOT_INPUT_BITS, RealRootQuery, isolate_real_roots_in_interval,
    refine_real_root_interval,
};
use fsym_core::{BigRational, Expr};
use num_traits::{Signed, Zero};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

struct QueryMeter<'py, 'session> {
    py: Python<'py>,
    session: Option<&'session PySupervisedCallbackSession>,
    local: Budget,
    failure: Option<PyErr>,
}

impl<'py, 'session> QueryMeter<'py, 'session> {
    fn new(py: Python<'py>, session: Option<&'session PySupervisedCallbackSession>) -> Self {
        let mut limits = BudgetLimits::uniform(256 * 1024 * 1024, 0);
        limits.dimensions[Dimension::ComputeSteps.index()] = 100_000_000;
        Self {
            py,
            session,
            local: Budget::new(limits),
            failure: None,
        }
    }

    fn complex(py: Python<'py>, session: Option<&'session PySupervisedCallbackSession>) -> Self {
        let mut result = Self::new(py, session);
        let mut limits = BudgetLimits::uniform(512 * 1024 * 1024, 0);
        limits.dimensions[Dimension::ComputeSteps.index()] = 200_000_000;
        result.local = Budget::new(limits);
        result
    }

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

impl BudgetMeter for QueryMeter<'_, '_> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        // Preflight the private envelope before debiting the shared request.
        // Failed batches leave both counters unchanged.
        let mut totals = [0u64; DIMENSION_COUNT];
        for &(dimension, amount) in charges {
            if amount == 0 {
                return Err(BudgetError::ZeroCharge.into());
            }
            let index = dimension.index();
            totals[index] = totals[index]
                .checked_add(amount)
                .ok_or(BudgetError::ChargeOverflow { dimension })?;
        }
        for dimension in Dimension::ALL {
            let requested = totals[dimension.index()];
            let remaining = self.local.remaining(dimension);
            if requested > remaining {
                return Err(BudgetError::Exhausted {
                    dimension,
                    requested,
                    remaining,
                }
                .into());
            }
        }
        self.forward(totals[Dimension::ComputeSteps.index()])?;
        self.local.charge_batch(charges)
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.forward(0)
    }
}

fn charge(meter: &mut impl BudgetMeter, steps: usize, bytes: usize) -> PyResult<()> {
    meter
        .charge_batch(&[
            (Dimension::ComputeSteps, steps.max(1) as u64),
            (Dimension::MemoryBytes, bytes.max(1) as u64),
            (Dimension::AllocationCount, 1),
        ])
        .map_err(crate::to_value_error)
}

fn rational(value: Option<&PyExpr>, meter: &mut impl BudgetMeter) -> PyResult<Option<BigRational>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let bits = match &value.inner {
        Expr::Integer(n) => n.bits(),
        Expr::Rational(q) => q.numer().bits().max(q.denom().bits()),
        _ => {
            return Err(PyValueError::new_err(
                "real-root bounds and precision must be literal exact rationals",
            ));
        }
    };
    if bits > MAX_REAL_ROOT_INPUT_BITS {
        return Err(PyValueError::new_err("real-root control exceeds 4096 bits"));
    }
    charge(meter, 1, 128 + bits.div_ceil(8) as usize * 2)?;
    Ok(Some(match &value.inner {
        Expr::Integer(n) => BigRational::from_integer(n.clone()),
        Expr::Rational(q) => q.clone(),
        _ => unreachable!(),
    }))
}

enum CheckedComplexDecimals {
    Algebraic(fsym_solvers::complex_roots::VerifiedComplexRoots),
    Disks(fsym_core::complex_root_decimals::ComplexRootDecimalCertificate),
}

impl CheckedComplexDecimals {
    fn len(&self) -> usize {
        match self {
            Self::Algebraic(receipt) => receipt.roots().len(),
            Self::Disks(receipt) => receipt.roots().len(),
        }
    }

    fn row(&self, index: usize) -> (&str, &str, usize) {
        match self {
            Self::Algebraic(receipt) => {
                let root = &receipt.roots()[index];
                (
                    root.real().decimal(),
                    root.imaginary().decimal(),
                    root.multiplicity(),
                )
            }
            Self::Disks(receipt) => {
                let root = &receipt.roots()[index];
                (
                    root.real_decimal(),
                    root.imaginary_decimal(),
                    root.multiplicity(),
                )
            }
        }
    }
}

/// Complete bounded complex roots of exact rational coefficient input.
///
/// The native composition checks both real equations, complete algebraic
/// coordinate coverage, original multiplicities and component rounding before
/// this bridge copies any decimal output. Sources outside that RUR degree
/// envelope may use independently checked factor disks and endpoint rounding.
/// Only a degree capability refusal selects that second lane: operational
/// failures remain terminal, and both attempts retain the original meters.
/// Both phases share the captured
/// request's cumulative work ledger when one is active. Returned strings are
/// rounded values, not a portable certificate or an exact complex-root order.
#[pyfunction]
#[pyo3(signature = (values, digits, session=None))]
pub fn complex_roots_decimal_native(
    py: Python<'_>,
    values: &Bound<'_, PyList>,
    digits: u32,
    session: Option<PyRef<'_, PySupervisedCallbackSession>>,
) -> PyResult<Vec<(String, String, usize)>> {
    use fsym_solvers::complex_root_disk_decimals::metered_complex_root_disk_decimals;
    use fsym_solvers::complex_root_isolation::{
        DEFAULT_COMPLEX_ROOT_ITERATIONS, MAX_COMPLEX_ROOT_ISOLATION_DEGREE,
    };
    use fsym_solvers::complex_roots::{
        ComplexRootError, MAX_COMPLEX_ROOT_INPUT_DEGREE, metered_complex_root_decimals,
    };

    let mut generator = QueryMeter::complex(py, session.as_deref());
    let mut verifier = QueryMeter::complex(py, session.as_deref());
    let output = (|| {
        generator.checkpoint().map_err(crate::to_value_error)?;
        if values.is_empty() || values.len() > MAX_COMPLEX_ROOT_INPUT_DEGREE + 1 {
            return Err(PyValueError::new_err(
                "high-precision complex roots support original degree at most 64",
            ));
        }
        // The bounded literal reader admits at most 4096 bits per component.
        // Reserve those copies before extracting Python-owned expressions.
        charge(&mut generator, values.len() + 1, (values.len() + 1) * 2048)?;
        let coefficients = super::coefficients(values)?;
        let checked = match metered_complex_root_decimals(
            &coefficients,
            digits,
            &mut generator,
            &mut verifier,
        ) {
            Ok(receipt) => Ok(CheckedComplexDecimals::Algebraic(receipt)),
            Err(ComplexRootError::UnsupportedDistinctDegree)
                if coefficients.len() <= MAX_COMPLEX_ROOT_ISOLATION_DEGREE + 1 =>
            {
                metered_complex_root_disk_decimals(
                    &coefficients,
                    digits,
                    DEFAULT_COMPLEX_ROOT_ITERATIONS,
                    &mut generator,
                    &mut verifier,
                )
                .map(CheckedComplexDecimals::Disks)
                .map_err(crate::to_value_error)
            }
            Err(error) => Err(match error {
                ComplexRootError::UnsupportedDistinctDegree => PyNotImplementedError::new_err(
                    "high-precision mixed or nonreal nroots requires degree at most 32 or rational factors of degree at most four",
                ),
                other => crate::to_value_error(other),
            }),
        }?;
        let bytes = (0..checked.len()).try_fold(0usize, |total, index| {
            let (real, imaginary, _) = checked.row(index);
            total
                .checked_add(real.len())
                .and_then(|value| value.checked_add(imaginary.len()))
        });
        let bytes = bytes.ok_or_else(|| PyValueError::new_err("complex root output overflow"))?;
        charge(&mut generator, checked.len() + 1, bytes + 1024)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(checked.len())
            .map_err(|_| PyValueError::new_err("complex root output allocation refused"))?;
        for index in 0..checked.len() {
            let (real, imaginary, multiplicity) = checked.row(index);
            result.push((real.to_owned(), imaginary.to_owned(), multiplicity));
        }
        generator.checkpoint().map_err(crate::to_value_error)?;
        verifier.checkpoint().map_err(crate::to_value_error)?;
        Ok(result)
    })();
    match generator.failure.or(verifier.failure) {
        Some(error) => Err(error),
        None => output,
    }
}

/// Convert the original typed polynomial once, preserve the public query and
/// use one cumulative pair of meters through all mathematics and publication.
/// The zero-polynomial empty-list convention is a shell compatibility result;
/// it does not construct a certificate claiming that zero has no real roots.
#[pyfunction]
#[pyo3(signature = (
    expression, variable, operation, lower=None, upper=None, eps=None, steps=None,
    require_square_free=false, integral_coefficients=false, session=None
))]
#[allow(clippy::too_many_arguments)]
pub fn real_root_analysis_native(
    py: Python<'_>,
    expression: &PyExpr,
    variable: &Bound<'_, PyAny>,
    operation: &str,
    lower: Option<&PyExpr>,
    upper: Option<&PyExpr>,
    eps: Option<&PyExpr>,
    steps: Option<usize>,
    require_square_free: bool,
    integral_coefficients: bool,
    session: Option<PyRef<'_, PySupervisedCallbackSession>>,
) -> PyResult<Vec<(PyExpr, PyExpr, usize)>> {
    let mut generator = QueryMeter::new(py, session.as_deref());
    let mut verifier = QueryMeter::new(py, session.as_deref());
    let output = (|| {
        generator.checkpoint().map_err(crate::to_value_error)?;
        if !matches!(operation, "count" | "intervals" | "refine") {
            return Err(PyValueError::new_err(
                "unknown real-root analysis operation",
            ));
        }
        if operation != "refine" && steps.is_some() {
            return Err(PyValueError::new_err("steps apply only to root refinement"));
        }
        let symbol = crate::extract_symbol_arg(variable)?;
        let query = RealRootQuery {
            lower: rational(lower, &mut generator)?,
            upper: rational(upper, &mut generator)?,
            max_width: rational(eps, &mut generator)?,
            require_square_free,
        };
        if let (Some(lower), Some(upper)) = (&query.lower, &query.upper)
            && lower > upper
        {
            return Err(PyValueError::new_err(
                "root interval endpoints must be ordered",
            ));
        }
        if query
            .max_width
            .as_ref()
            .is_some_and(|eps| !eps.is_positive())
        {
            return Err(PyValueError::new_err("'eps' must be a positive rational"));
        }
        let polynomial =
            fsym_polys::bounded_polynomial_from_expr(&expression.inner, &[symbol], &mut generator)
                .map_err(crate::to_value_error)?;
        let degree = polynomial.degree_in(0) as usize;
        if degree > MAX_REAL_ROOT_DEGREE {
            return Err(PyValueError::new_err(
                "exact root queries support degree at most 64",
            ));
        }
        if integral_coefficients
            && polynomial
                .terms()
                .values()
                .any(|coefficient| !coefficient.denom().is_one())
        {
            return Err(PyValueError::new_err(
                "polynomial coefficients are not in declared ZZ",
            ));
        }
        charge(&mut generator, degree + 1, (degree + 1) * 96)?;
        let mut coefficients = vec![BigRational::zero(); degree + 1];
        for (powers, coefficient) in polynomial.terms() {
            charge(
                &mut generator,
                1,
                64 + (coefficient.numer().bits() + coefficient.denom().bits()).div_ceil(8) as usize,
            )?;
            coefficients[powers[0] as usize] = coefficient.clone();
        }
        if polynomial.is_zero() && operation != "refine" {
            generator.checkpoint().map_err(crate::to_value_error)?;
            verifier.checkpoint().map_err(crate::to_value_error)?;
            return Ok(Vec::new());
        }
        let roots = if operation == "refine" {
            refine_real_root_interval(&coefficients, &query, steps, &mut generator, &mut verifier)
        } else {
            isolate_real_roots_in_interval(&coefficients, &query, &mut generator, &mut verifier)
        }
        .map_err(crate::to_value_error)?;
        charge(
            &mut generator,
            roots.distinct_count() + 1,
            (roots.distinct_count() + 1) * 128,
        )?;
        for root in roots.intervals() {
            for endpoint in [&root.lower, &root.upper] {
                let payload_bits = endpoint.numer().bits() + endpoint.denom().bits();
                charge(
                    &mut generator,
                    1 + payload_bits.div_ceil(32) as usize,
                    64 + payload_bits.div_ceil(8) as usize,
                )?;
            }
        }
        let result = roots
            .intervals()
            .iter()
            .map(|root| {
                (
                    PyExpr::from_expr(crate::rational_to_expr(root.lower.clone())),
                    PyExpr::from_expr(crate::rational_to_expr(root.upper.clone())),
                    root.multiplicity,
                )
            })
            .collect();
        generator.checkpoint().map_err(crate::to_value_error)?;
        verifier.checkpoint().map_err(crate::to_value_error)?;
        Ok(result)
    })();
    match generator.failure.or(verifier.failure) {
        Some(error) => Err(error),
        None => output,
    }
}
