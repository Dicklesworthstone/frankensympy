//! Shared-budget dispatch for exact polynomial solution sets.
//!
//! Affine matrices, unions of polynomial/rational graphs and algebraic cylinders,
//! finite tuples and univariate representations remain distinct results.
//! Every attempt uses the same generator/verifier meters. A representation's
//! coefficient identities prove both solution directions over the complex
//! numbers. Real-only root receipts are never relabeled as complete complex
//! root lists: the algebraic result kinds require the shell to enumerate every
//! local index of the independently checked square-free eliminant factors.

use crate::expr::PyExpr;
use crate::ideal_operations::lift_basis;
use crate::{extract_symbol_arg, rational_to_expr, to_value_error};
use fsym_core::{BigRational, Expr, Symbol};
use fsym_matrices::{Matrix, RationalLinearSolution};
use fsym_polys::{
    MultivariatePoly, RationalSystemAdmission, VerifiedRationalSource,
    bounded_polynomial_from_expr, metered_localize_rational_system, metered_rational_source,
};
use fsym_runtime::{Budget, BudgetLimits, Dimension};
use fsym_solvers::SolverError;
use fsym_solvers::localized_components::{
    LocalizedComponentsOutcome, metered_localized_rational_components,
};
use fsym_solvers::polynomial_components::{
    PolynomialComponentsOutcome, metered_rational_components_system,
};
use fsym_solvers::real_rur::metered_solve_real_rur_system;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Immutable bridge data constructed only by the checked dispatcher.
/// `finite` and `family` use solutions. The `real_shape`, `real_rur`,
/// `algebraic_shape` and `algebraic_rur` kinds use ascending rational coefficient
/// vectors. `multiplicities` always describes the independently checked REAL
/// roots; only the `real_*` kinds establish that these are all complex roots.
/// The `algebraic_*` kinds instead require complete eliminant-factor/index
/// enumeration during lifting. In either `*_rur` kind every coordinate is a
/// polynomial in a bound separator, which need not be an original variable.
/// `rational_family` retains separate polynomial numerators, denominators and
/// all required nonzero conditions so surface lifting cannot erase a pole.
/// `rational_families` carries these same parts separately for every component.
#[pyclass(name = "PolynomialSystemResult", module = "fsym_python", frozen)]
pub struct PyPolynomialSystemResult {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    solutions: Vec<Vec<PyExpr>>,
    #[pyo3(get)]
    eliminant: Vec<PyExpr>,
    #[pyo3(get)]
    coordinates: Vec<Vec<PyExpr>>,
    #[pyo3(get)]
    multiplicities: Vec<usize>,
    #[pyo3(get)]
    numerators: Vec<PyExpr>,
    #[pyo3(get)]
    denominators: Vec<PyExpr>,
    #[pyo3(get)]
    nonzero_conditions: Vec<PyExpr>,
    #[pyo3(get)]
    family_numerators: Vec<Vec<PyExpr>>,
    #[pyo3(get)]
    family_denominators: Vec<Vec<PyExpr>>,
    #[pyo3(get)]
    family_nonzero_conditions: Vec<Vec<PyExpr>>,
}

fn rows(kind: &str, values: Vec<Vec<Expr>>) -> PyPolynomialSystemResult {
    PyPolynomialSystemResult {
        kind: kind.into(),
        solutions: values
            .into_iter()
            .map(|row| row.into_iter().map(PyExpr::from_expr).collect())
            .collect(),
        eliminant: Vec::new(),
        coordinates: Vec::new(),
        multiplicities: Vec::new(),
        numerators: Vec::new(),
        denominators: Vec::new(),
        nonzero_conditions: Vec::new(),
        family_numerators: Vec::new(),
        family_denominators: Vec::new(),
        family_nonzero_conditions: Vec::new(),
    }
}

fn component_parts(parts: Vec<(Vec<Expr>, Vec<Expr>, Vec<Expr>)>) -> PyPolynomialSystemResult {
    let mut result = rows("rational_families", Vec::new());
    if parts.len() == 1 {
        let (numerators, denominators, conditions) =
            parts.into_iter().next().expect("one checked component");
        result.kind = "rational_family".into();
        result.numerators = numerators.into_iter().map(PyExpr::from_expr).collect();
        result.denominators = denominators.into_iter().map(PyExpr::from_expr).collect();
        result.nonzero_conditions = conditions.into_iter().map(PyExpr::from_expr).collect();
    } else {
        for (numerators, denominators, conditions) in parts {
            result
                .family_numerators
                .push(numerators.into_iter().map(PyExpr::from_expr).collect());
            result
                .family_denominators
                .push(denominators.into_iter().map(PyExpr::from_expr).collect());
            result
                .family_nonzero_conditions
                .push(conditions.into_iter().map(PyExpr::from_expr).collect());
        }
    }
    result
}

fn budget() -> Budget {
    Budget::new(BudgetLimits::uniform(512 * 1024 * 1024, 0))
}

fn charge(meter: &mut Budget, cells: usize, bytes: usize) -> PyResult<()> {
    meter
        .try_charge_batch(&[
            (Dimension::ComputeSteps, cells.max(1) as u64),
            (Dimension::MemoryBytes, bytes.max(1) as u64),
            (Dimension::AllocationCount, 1),
        ])
        .map_err(to_value_error)?;
    Ok(())
}

fn checked_affine(
    polys: &[MultivariatePoly],
    vars: &[Symbol],
    generator: &mut Budget,
    verifier: &mut Budget,
) -> PyResult<PyPolynomialSystemResult> {
    // The public empty-input convention is distinct from a present zero row.
    if polys.is_empty() {
        return Ok(rows("finite", Vec::new()));
    }
    let width = vars.len();
    charge(
        generator,
        polys.len() * (width + 1),
        polys.len() * (width + 1) * 2048,
    )?;
    let mut coefficients = Vec::with_capacity(polys.len() * width);
    let mut rhs = Vec::with_capacity(polys.len());
    let zero = BigRational::from(0_i64);
    for poly in polys {
        let mut row = vec![zero.clone(); width];
        let mut constant = zero.clone();
        for (powers, coefficient) in poly.terms() {
            if let Some(column) = powers.iter().position(|&power| power == 1) {
                row[column] = coefficient.clone();
            } else {
                constant = -coefficient.clone();
            }
        }
        coefficients.extend(row.into_iter().map(rational_to_expr));
        rhs.push(rational_to_expr(constant));
    }
    let matrix = Matrix::new(polys.len(), width, coefficients).map_err(to_value_error)?;
    let rhs = Matrix::new(polys.len(), 1, rhs).map_err(to_value_error)?;
    let checked = matrix
        .solve_affine_with_meters(&rhs, generator, verifier)
        .map_err(to_value_error)?;
    let values = match checked.solution() {
        RationalLinearSolution::Inconsistent { .. } => return Ok(rows("finite", Vec::new())),
        RationalLinearSolution::Unique { values } => {
            // The checked matrix lane admits up to 8192-bit numerators and
            // denominators. Reserve the owned exact copies before lifting.
            charge(generator, width, width * 4096)?;
            values.iter().cloned().map(rational_to_expr).collect()
        }
        RationalLinearSolution::Affine {
            particular,
            basis,
            free_columns,
        } => {
            let directions = basis.len() + 1;
            let ring_bytes: usize = vars.iter().map(|variable| variable.name.len() + 128).sum();
            // Reserve the full typed-name payload and exact coefficients,
            // including copies made while canonicalizing successive sums.
            charge(
                generator,
                width * directions * directions,
                width * directions * directions * (4096 + ring_bytes),
            )?;
            particular
                .iter()
                .enumerate()
                .map(|(column, value)| {
                    if free_columns.contains(&column) {
                        return Expr::Sym(vars[column].clone());
                    }
                    let mut coordinate = rational_to_expr(value.clone());
                    for (direction, &free) in basis.iter().zip(free_columns) {
                        if direction[column] != zero {
                            coordinate = coordinate
                                + rational_to_expr(direction[column].clone())
                                    * Expr::Sym(vars[free].clone());
                        }
                    }
                    coordinate
                })
                .collect()
        }
    };
    charge(generator, width, width * 128)?;
    charge(verifier, 1, 1)?;
    Ok(rows("family", vec![values]))
}

/// Complete supported solution sets, preserving separate cumulative budgets
/// across recognition, alternate variable orders and the exact-root fallback.
#[pyfunction]
#[pyo3(signature = (eqs, vars, allow_families=false))]
pub fn polynomial_system_solutions_native(
    eqs: Vec<PyExpr>,
    vars: Vec<Bound<'_, PyAny>>,
    allow_families: bool,
) -> PyResult<PyPolynomialSystemResult> {
    system_request(eqs, vars, allow_families, false)
}

/// Candidate roots for the public solve compatibility lane. Every original
/// rational source is independently admitted before clearing denominators.
/// Completeness applies to the resulting numerator system, not its original
/// domain: solve's source checker must filter the candidates unless the caller
/// explicitly requested check=False. The polynomial-only API remains separate.
#[pyfunction]
pub fn solve_source_system_candidates_native(
    eqs: Vec<PyExpr>,
    vars: Vec<Bound<'_, PyAny>>,
) -> PyResult<PyPolynomialSystemResult> {
    system_request(eqs, vars, false, true)
}

fn system_request(
    eqs: Vec<PyExpr>,
    vars: Vec<Bound<'_, PyAny>>,
    allow_families: bool,
    source_candidates: bool,
) -> PyResult<PyPolynomialSystemResult> {
    if vars.is_empty() || vars.len() > 8 || eqs.len() > 64 {
        return Err(PyValueError::new_err(
            "polynomial systems require 1..8 variables and at most 64 equations",
        ));
    }
    let variables = vars
        .iter()
        .map(extract_symbol_arg)
        .collect::<PyResult<Vec<_>>>()?;
    if variables
        .iter()
        .enumerate()
        .any(|(index, variable)| variables[..index].contains(variable))
    {
        return Err(PyValueError::new_err("duplicate solve variables"));
    }
    let expressions: Vec<_> = eqs.into_iter().map(|expression| expression.inner).collect();
    let mut generator = budget();
    let mut verifier = budget();
    // Bind and bound the ring even when the equation list is empty.
    bounded_polynomial_from_expr(&Expr::from_i64(0), &variables, &mut generator)
        .map_err(to_value_error)?;
    if source_candidates {
        // Admit the complete original collection before zero, inconsistency,
        // or finite-system shortcuts. There is one pair of cumulative meters
        // for source replay, lifting and the complete candidate-root search.
        charge(
            &mut generator,
            expressions.len(),
            expressions.len() * std::mem::size_of::<VerifiedRationalSource>(),
        )?;
        let originals = expressions
            .iter()
            .map(|expression| {
                metered_rational_source(expression, &variables, &mut generator, &mut verifier)
                    .map_err(to_value_error)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let ring_bytes = variables.iter().map(|symbol| symbol.name.len() + 128).sum();
        charge(
            &mut generator,
            originals.len(),
            originals.len() * std::mem::size_of::<Expr>(),
        )?;
        let mut numerators = Vec::with_capacity(originals.len());
        for original in &originals {
            let polynomial = &original.fraction().numerator;
            let expression = lift_basis(
                std::slice::from_ref(polynomial),
                ring_bytes,
                &mut generator,
                &mut verifier,
            )?
            .pop()
            .ok_or_else(|| PyValueError::new_err("missing checked source numerator"))?
            .inner;
            let replay = bounded_polynomial_from_expr(&expression, &variables, &mut verifier)
                .map_err(to_value_error)?;
            let comparison_work = polynomial
                .terms()
                .iter()
                .map(|(powers, coefficient)| {
                    powers.len()
                        + coefficient.numer().limb_count() as usize
                        + coefficient.denom().limb_count() as usize
                        + 1
                })
                .sum();
            charge(&mut verifier, comparison_work, 0)?;
            if replay.terms() != polynomial.terms() {
                return Err(PyValueError::new_err(
                    "source-system numerator lifting changed an exact coefficient",
                ));
            }
            numerators.push(expression);
        }
        return finite_solutions(
            &numerators,
            &variables,
            variables.len(),
            &mut generator,
            &mut verifier,
        );
    }
    if allow_families {
        match metered_localize_rational_system(
            &expressions,
            &variables,
            &mut generator,
            &mut verifier,
        )
        .map_err(to_value_error)?
        {
            RationalSystemAdmission::Polynomial => {}
            RationalSystemAdmission::Localized(localized) => {
                // Complete source-bound component projection retains every
                // original reciprocal guard and only original free parameters.
                match metered_localized_rational_components(
                    &localized,
                    &mut generator,
                    &mut verifier,
                )
                .map_err(to_value_error)?
                {
                    LocalizedComponentsOutcome::Empty => {
                        return Ok(rows("finite", Vec::new()));
                    }
                    LocalizedComponentsOutcome::Families(families) => {
                        if families.is_finite() {
                            return Ok(rows(
                                "finite",
                                families.into_finite_values().map_err(to_value_error)?,
                            ));
                        }
                        return Ok(component_parts(families.into_parts()));
                    }
                    LocalizedComponentsOutcome::NotApplicable => {}
                }
                // A recognition miss may still use the established complete
                // finite/RUR route in its original auxiliary-last ring. Work
                // is cumulative; operational failures never reach this route.
                return finite_solutions(
                    localized.equations(),
                    localized.variables(),
                    localized.original_width(),
                    &mut generator,
                    &mut verifier,
                );
            }
        }
    }
    // Complete original admission precedes every empty/affine/family decision.
    let polys = expressions
        .iter()
        .map(|expression| {
            bounded_polynomial_from_expr(expression, &variables, &mut generator)
                .map_err(to_value_error)
        })
        .collect::<PyResult<Vec<_>>>()?;
    if allow_families
        && polys
            .iter()
            .all(|poly| poly.total_degree().is_none_or(|degree| degree <= 1))
    {
        return checked_affine(&polys, &variables, &mut generator, &mut verifier);
    }
    if allow_families {
        match metered_rational_components_system(
            &expressions,
            &variables,
            &mut generator,
            &mut verifier,
        )
        .map_err(to_value_error)?
        {
            PolynomialComponentsOutcome::Empty => return Ok(rows("finite", Vec::new())),
            PolynomialComponentsOutcome::Families(families) => {
                if families
                    .families()
                    .iter()
                    .any(|family| family.is_rational())
                {
                    return Ok(component_parts(families.into_parts()));
                }
                // Transfer already checked and charged coordinates without
                // duplicating exact coefficients or typed symbol names.
                return Ok(rows("family", families.into_values()));
            }
            PolynomialComponentsOutcome::NotApplicable => {}
        }
    }
    finite_solutions(
        &expressions,
        &variables,
        variables.len(),
        &mut generator,
        &mut verifier,
    )
}

/// Complete finite solving with optional projection of a checked localization.
/// The original meters span source admission, localization and both solvers.
fn finite_solutions(
    expressions: &[Expr],
    variables: &[Symbol],
    output_width: usize,
    generator: &mut Budget,
    verifier: &mut Budget,
) -> PyResult<PyPolynomialSystemResult> {
    if output_width == 0 || output_width > variables.len() {
        return Err(PyValueError::new_err("invalid finite projection width"));
    }
    let explicit_error = match fsym_solvers::polysys::metered_solve_polynomial_system(
        expressions,
        variables,
        generator,
        verifier,
    ) {
        Ok(solutions) => {
            let mut solutions = fsym_solvers::polysys::sort_solutions(solutions);
            if solutions.iter().any(|row| row.len() != variables.len()) {
                return Err(PyValueError::new_err(
                    "finite coordinate count disagrees with the checked system",
                ));
            }
            for row in &mut solutions {
                row.truncate(output_width);
            }
            return Ok(rows("finite", solutions));
        }
        // The complete component search already tried a checked rational
        // graph for the whole original node, even after an unsupported split.
        // Do not repeat that failed search or consume its budget twice.
        // Only an unsupported exact root formula triggers the algebraic route.
        // Resource, cancellation and undecided-verification errors propagate.
        Err(error @ SolverError::UnsupportedDegree(_)) => error,
        Err(SolverError::InfiniteSolutions) if output_width < variables.len() => {
            // Rational sources previously used ValueError for unsupported
            // inputs. Preserve that public exception contract while keeping
            // their now-admitted parameter exclusions explicit.
            return Err(PyValueError::new_err(
                "positive-dimensional rational sources require explicit parameter exclusions",
            ));
        }
        Err(error) => return Err(to_value_error(error)),
    };
    let Some(representation) =
        metered_solve_real_rur_system(expressions, variables, generator, verifier)
            .map_err(to_value_error)?
    else {
        return Err(to_value_error(explicit_error));
    };
    let all_roots_real = representation.all_complex_roots_real();
    let degree = representation
        .eliminant()
        .len()
        .checked_sub(1)
        .filter(|degree| *degree <= 64)
        .ok_or_else(|| PyValueError::new_err("finite algebraic eliminant degree exceeds 0..64"))?;
    if representation.variables() != variables
        || representation.coordinates().len() != variables.len()
        || representation
            .coordinates()
            .iter()
            .any(|coordinate| coordinate.is_empty() || coordinate.len() > degree.max(2))
    {
        return Err(PyValueError::new_err(
            "finite algebraic coordinates disagree with the checked bounded system",
        ));
    }
    if degree == 0 {
        // The independently checked unit ideal has no roots over either R or
        // C. Preserve this valid representation even if an earlier strategy
        // did not already recognize the source inconsistency.
        if representation.eliminant()[0] != BigRational::from(1_i64)
            || !representation.roots().intervals().is_empty()
        {
            return Err(PyValueError::new_err(
                "invalid empty algebraic representation",
            ));
        }
        charge(generator, 1, 1)?;
        charge(verifier, 1, 1)?;
        return Ok(rows("finite", Vec::new()));
    }
    let cells = representation.eliminant().len()
        + representation
            .coordinates()
            .iter()
            .map(Vec::len)
            .sum::<usize>();
    // Reserve the complete bounded Horner output, not merely the coefficient
    // transport, on the native dispatcher's original cumulative ledger. Root
    // lifting retains the existing separately bounded factor/index bridge.
    let output_cells = degree
        * representation
            .coordinates()
            .iter()
            .take(output_width)
            .map(|coordinate| coordinate.len() + 1)
            .sum::<usize>();
    charge(
        generator,
        cells + output_cells,
        (cells + output_cells) * 2048,
    )?;
    charge(verifier, 1, 1)?;
    let zero = BigRational::from(0_i64);
    let original_shape = output_width == variables.len()
        && representation.shear().iter().all(|value| value == &zero);
    Ok(PyPolynomialSystemResult {
        kind: match (original_shape, all_roots_real) {
            (true, true) => "real_shape",
            (false, true) => "real_rur",
            (true, false) => "algebraic_shape",
            (false, false) => "algebraic_rur",
        }
        .into(),
        solutions: Vec::new(),
        eliminant: representation
            .eliminant()
            .iter()
            .cloned()
            .map(rational_to_expr)
            .map(PyExpr::from_expr)
            .collect(),
        coordinates: representation
            .coordinates()
            .iter()
            .take(output_width)
            .map(|coordinate| {
                coordinate
                    .iter()
                    .cloned()
                    .map(rational_to_expr)
                    .map(PyExpr::from_expr)
                    .collect()
            })
            .collect(),
        multiplicities: representation
            .roots()
            .intervals()
            .iter()
            .map(|root| root.multiplicity)
            .collect(),
        numerators: Vec::new(),
        denominators: Vec::new(),
        nonzero_conditions: Vec::new(),
        family_numerators: Vec::new(),
        family_denominators: Vec::new(),
        family_nonzero_conditions: Vec::new(),
    })
}
