//! Square polynomial systems with constant-unit pivots and an adjugate lane.
//!
//! Row and column swaps expose nonzero Q(i) pivots without assuming a symbolic
//! denominator is nonzero. When no such pivot remains, a division-free
//! characteristic recurrence admits a constant nonzero determinant. The
//! generator retains a polynomial inverse; a separate coefficient-dot lane
//! checks L A = I and A X = B against freshly read original sources. Neither
//! pivot selection nor the characteristic recurrence grants acceptance.

use super::super::lu::quotient;
use super::{
    BigRational, BudgetMeter, Expr, Gaussian, MAX_DEGREE, MAX_TOTAL_TERMS, Matrix, MatrixError,
    Monomial, Polynomial, PolynomialLinearSystemCandidate, PolynomialMatrix, Result, Work,
    accumulate, add_into, axes, copy_coefficient, copy_symbols, limit, monomial, one, product,
    same_coefficient, scan, total_terms, zero, zero_monomial,
};
use num_traits::{One, Zero};
use std::collections::BTreeSet;

fn sources(
    matrix: &Matrix,
    rhs: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(PolynomialMatrix, PolynomialMatrix)> {
    matrix.validate_shape()?;
    rhs.validate_shape()?;
    axes(matrix.rows, matrix.cols, work)?;
    axes(rhs.rows, rhs.cols, work)?;
    if matrix.rows != matrix.cols {
        return Err(MatrixError::NotSquare(matrix.rows, matrix.cols));
    }
    if rhs.rows != matrix.rows {
        return Err(MatrixError::ShapeMismatch(
            matrix.rows,
            matrix.cols,
            rhs.rows,
            rhs.cols,
        ));
    }
    // Scan the complete pair before interpreting either side. In particular,
    // undefined held children cannot disappear in a polynomial cancellation.
    let source = scan(matrix.data().iter().chain(rhs.data()), work)?;
    if !source.supported {
        return Err(MatrixError::UnsupportedCertificateDomain);
    }
    let basis = copy_symbols(source.symbols.into_iter(), work)?;
    let a = PolynomialMatrix::interpret(matrix, copy_symbols(basis.iter(), work)?, work)?;
    let b = PolynomialMatrix::interpret(rhs, basis, work)?;
    Ok((a, b))
}

pub(super) fn identity(
    source: &PolynomialMatrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    let mut entries = work.vector(source.rows * source.rows)?;
    for row in 0..source.rows {
        for column in 0..source.rows {
            work.tick(1)?;
            entries.push(if row == column {
                one(source.generators.len(), work)?
            } else {
                Polynomial::new()
            });
        }
    }
    Ok(PolynomialMatrix {
        rows: source.rows,
        cols: source.rows,
        generators: copy_symbols(source.generators.iter(), work)?,
        entries,
    })
}

pub(super) fn identity_rhs(
    matrix: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Matrix> {
    matrix.validate_shape()?;
    axes(matrix.rows, matrix.cols, work)?;
    if matrix.rows != matrix.cols {
        return Err(MatrixError::NotSquare(matrix.rows, matrix.cols));
    }
    let mut entries = work.vector(matrix.rows * matrix.rows)?;
    for row in 0..matrix.rows {
        for column in 0..matrix.rows {
            work.tick(1)?;
            work.storage(128)?;
            entries.push(Expr::from_i64(i64::from(row == column)));
        }
    }
    work.tick(1)?;
    Matrix::new(matrix.rows, matrix.rows, entries)
}

fn pivot(
    matrix: &PolynomialMatrix,
    first: usize,
    constant: &[u32],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(usize, usize, Gaussian)> {
    let mut nonzero = false;
    for row in first..matrix.rows {
        for column in first..matrix.cols {
            work.tick(constant.len() as u64 + 1)?;
            let entry = matrix.get(row, column);
            nonzero |= !entry.is_empty();
            if entry.len() == 1
                && let Some(value) = entry.get(constant)
            {
                return Ok((row, column, copy_coefficient(value, work)?));
            }
        }
    }
    // A nonzero polynomial is not a unit merely because it is generically
    // nonzero. Refusal here does not claim singularity or noninvertibility.
    Err(if nonzero {
        MatrixError::SymbolicZeroUndetermined
    } else {
        MatrixError::SingularMatrix
    })
}

fn swap_rows(
    matrix: &mut PolynomialMatrix,
    first: usize,
    second: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    for column in 0..matrix.cols {
        work.tick(1)?;
        matrix
            .entries
            .swap(first * matrix.cols + column, second * matrix.cols + column);
    }
    Ok(())
}

fn divide_row(
    matrix: &mut PolynomialMatrix,
    row: usize,
    divisor: &Gaussian,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    for column in 0..matrix.cols {
        work.tick(1)?;
        for value in matrix.entries[row * matrix.cols + column].values_mut() {
            *value = quotient(value, divisor, work)?;
        }
    }
    Ok(())
}

fn subtract_row_multiple(
    matrix: &mut PolynomialMatrix,
    row: usize,
    pivot_row: usize,
    factor: &Polynomial,
    count: &mut usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    for column in 0..matrix.cols {
        work.tick(1)?;
        let correction = product(factor, matrix.get(pivot_row, column), work)?;
        let index = row * matrix.cols + column;
        let mut value = std::mem::take(&mut matrix.entries[index]);
        *count -= value.len();
        for (powers, coefficient) in correction {
            let negative = (work.negate(&coefficient.0)?, work.negate(&coefficient.1)?);
            accumulate(&mut value, &powers, negative, work)?;
        }
        total_terms(count, value.len())?;
        matrix.entries[index] = value;
    }
    Ok(())
}

fn restore_unknown_order(
    mut matrix: PolynomialMatrix,
    permutation: &[usize],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    let mut entries = work.vector(matrix.entries.len())?;
    entries.resize_with(matrix.entries.len(), Polynomial::new);
    // permutation[current] = original. If E A P = I, both E B and E must
    // be left-multiplied by P: X = P E B and L = P E.
    for (current, &original) in permutation.iter().enumerate() {
        for column in 0..matrix.cols {
            work.tick(1)?;
            entries[original * matrix.cols + column] =
                std::mem::take(&mut matrix.entries[current * matrix.cols + column]);
        }
    }
    matrix.entries = entries;
    Ok(matrix)
}

/// Generator scatter products. Acceptance retains the independent coefficient
/// universe/dot-product implementation below instead of reusing this routine.
pub(super) fn matrix_product(
    left: &PolynomialMatrix,
    right: &PolynomialMatrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    work.tick(
        left.generators
            .iter()
            .chain(&right.generators)
            .map(|symbol| symbol.name.len() as u64 + 33)
            .sum::<u64>()
            + 1,
    )?;
    if left.cols != right.rows || left.generators != right.generators {
        return Err(MatrixError::ArithmeticInvariantViolation(
            "polynomial adjugate product changed its shape or typed ring".into(),
        ));
    }
    let mut entries = work.vector(left.rows * right.cols)?;
    let mut count = 0usize;
    for row in 0..left.rows {
        for column in 0..right.cols {
            let mut value = Polynomial::new();
            for inner in 0..left.cols {
                let term = product(left.get(row, inner), right.get(inner, column), work)?;
                add_into(&mut value, &term, work)?;
            }
            total_terms(&mut count, value.len())?;
            entries.push(value);
        }
    }
    work.tick(1)?;
    Ok(PolynomialMatrix {
        rows: left.rows,
        cols: right.cols,
        generators: copy_symbols(left.generators.iter(), work)?,
        entries,
    })
}

/// Faddeev--LeVerrier over Q(i)[x]: B_0=I, c_k=-tr(A B_(k-1))/k,
/// B_k=A B_(k-1)+c_k I. Its only intermediate divisions are by positive
/// integers. If c_n is a nonzero constant, -B_(n-1)/c_n is a polynomial
/// inverse. A nonconstant determinant never authorizes symbolic division.
fn adjugate_inverse(
    source: &PolynomialMatrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    let mut previous = identity(source, work)?;
    let constant = zero_monomial(source.generators.len(), work)?;
    for step in 1..=source.rows {
        let mut next = matrix_product(source, &previous, work)?;
        let mut coefficient = Polynomial::new();
        for row in 0..source.rows {
            add_into(&mut coefficient, next.get(row, row), work)?;
        }
        work.storage(128)?;
        let divisor = (
            BigRational::from_integer((step as i64).into()),
            BigRational::zero(),
        );
        for value in coefficient.values_mut() {
            let negative = (work.negate(&value.0)?, work.negate(&value.1)?);
            *value = quotient(&negative, &divisor, work)?;
        }
        if step == source.rows {
            work.tick(constant.len() as u64 + 1)?;
            if coefficient.is_empty() {
                return Err(MatrixError::SingularMatrix);
            }
            let value = coefficient
                .get(&constant)
                .filter(|_| coefficient.len() == 1)
                .ok_or(MatrixError::SymbolicZeroUndetermined)?;
            let negative = (work.negate(&value.0)?, work.negate(&value.1)?);
            for row in 0..previous.rows {
                divide_row(&mut previous, row, &negative, work)?;
            }
            work.tick(1)?;
            return Ok(previous);
        }
        let mut count = next.entries.iter().map(Polynomial::len).sum::<usize>();
        for row in 0..source.rows {
            let entry = &mut next.entries[row * next.cols + row];
            count -= entry.len();
            add_into(entry, &coefficient, work)?;
            total_terms(&mut count, entry.len())?;
        }
        previous = next;
    }
    // The empty square matrix has the empty identity as its inverse.
    work.tick(1)?;
    Ok(previous)
}

fn adjugate_candidate(
    matrix: &Matrix,
    rhs: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialLinearSystemCandidate> {
    // Re-read the original pair, not a partly reduced/permuted system. All
    // failed pivot-search work stays in the same caller and intrinsic ledger.
    let (a, b) = sources(matrix, rhs, work)?;
    let inverse = adjugate_inverse(&a, work)?;
    let solution = matrix_product(&inverse, &b, work)?.into_matrix(work)?;
    let left_inverse = inverse.into_matrix(work)?;
    work.tick(1)?;
    Ok(PolynomialLinearSystemCandidate {
        left_inverse,
        solution,
    })
}

pub(super) fn generate(
    matrix: &Matrix,
    rhs: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialLinearSystemCandidate> {
    let (mut a, mut b) = sources(matrix, rhs, work)?;
    let mut transform = identity(&a, work)?;
    let constant = zero_monomial(a.generators.len(), work)?;
    let mut permutation = work.vector(a.cols)?;
    work.tick(a.cols as u64 + 1)?;
    permutation.extend(0..a.cols);
    let mut a_count = a.entries.iter().map(Polynomial::len).sum::<usize>();
    let mut b_count = b.entries.iter().map(Polynomial::len).sum::<usize>();
    let mut transform_count = a.rows;
    for step in 0..a.rows {
        let (row, column, divisor) = match pivot(&a, step, &constant, work) {
            Ok(pivot) => pivot,
            Err(MatrixError::SymbolicZeroUndetermined) => {
                // Only a structural absence of constant pivots selects this
                // lane. Domain, allocation, budget and cancellation failures
                // are terminal and cannot start another algorithm.
                return adjugate_candidate(matrix, rhs, work);
            }
            Err(error) => return Err(error),
        };
        if row != step {
            swap_rows(&mut a, row, step, work)?;
            swap_rows(&mut b, row, step, work)?;
            swap_rows(&mut transform, row, step, work)?;
        }
        if column != step {
            for row in 0..a.rows {
                work.tick(1)?;
                a.entries.swap(row * a.cols + column, row * a.cols + step);
            }
            permutation.swap(column, step);
        }
        divide_row(&mut a, step, &divisor, work)?;
        divide_row(&mut b, step, &divisor, work)?;
        divide_row(&mut transform, step, &divisor, work)?;
        for row in 0..a.rows {
            work.tick(1)?;
            if row == step || a.get(row, step).is_empty() {
                continue;
            }
            let mut factor = Polynomial::new();
            add_into(&mut factor, a.get(row, step), work)?;
            subtract_row_multiple(&mut a, row, step, &factor, &mut a_count, work)?;
            subtract_row_multiple(&mut b, row, step, &factor, &mut b_count, work)?;
            subtract_row_multiple(
                &mut transform,
                row,
                step,
                &factor,
                &mut transform_count,
                work,
            )?;
        }
    }
    let solution = restore_unknown_order(b, &permutation, work)?.into_matrix(work)?;
    let left_inverse = restore_unknown_order(transform, &permutation, work)?.into_matrix(work)?;
    work.tick(1)?;
    Ok(PolynomialLinearSystemCandidate {
        left_inverse,
        solution,
    })
}

#[derive(Clone, Copy)]
pub(super) enum Expected<'a> {
    Identity,
    Matrix(&'a PolynomialMatrix),
}

fn insert_power(
    powers: &mut BTreeSet<Monomial>,
    key: Monomial,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.tick((u64::from(powers.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1))?;
    if !powers.contains(&key) {
        if powers.len() == MAX_TOTAL_TERMS {
            return Err(limit(
                "polynomial unit solve reference coefficient universe",
            ));
        }
        work.storage(64)?;
        powers.insert(key);
    }
    Ok(())
}

/// Reference coefficient-dot evaluation. Unlike the generator's scatter
/// multiplication, the verifier first enumerates a complete exponent universe
/// and then independently computes each requested coefficient by lookup.
pub(super) fn reference_product(
    left: &PolynomialMatrix,
    right: &PolynomialMatrix,
    expected: Expected<'_>,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<bool> {
    work.tick(
        left.generators
            .iter()
            .chain(&right.generators)
            .map(|symbol| symbol.name.len() as u64 + 33)
            .sum::<u64>()
            + 1,
    )?;
    if left.cols != right.rows || left.generators != right.generators {
        return Ok(false);
    }
    match expected {
        Expected::Identity if left.rows != right.cols => return Ok(false),
        Expected::Matrix(matrix)
            if matrix.rows != left.rows
                || matrix.cols != right.cols
                || matrix.generators != left.generators =>
        {
            return Ok(false);
        }
        _ => {}
    }
    work.storage(128)?;
    let unit = (BigRational::one(), BigRational::zero());
    for row in 0..left.rows {
        for column in 0..right.cols {
            let mut powers = BTreeSet::new();
            for inner in 0..left.cols {
                work.tick(1)?;
                for p in left.get(row, inner).keys() {
                    for q in right.get(inner, column).keys() {
                        work.tick(p.len() as u64 + 1)?;
                        let mut key = work.vector(p.len())?;
                        let mut degree = 0u32;
                        for (&lp, &rp) in p.iter().zip(q) {
                            let exponent = lp
                                .checked_add(rp)
                                .ok_or_else(|| limit("polynomial reference exponent overflow"))?;
                            degree = degree
                                .checked_add(exponent)
                                .filter(|degree| *degree <= MAX_DEGREE)
                                .ok_or_else(|| {
                                    limit("polynomial reference total degree exceeds 64")
                                })?;
                            key.push(exponent);
                        }
                        insert_power(&mut powers, key, work)?;
                    }
                }
            }
            match expected {
                Expected::Identity => {
                    let constant = zero_monomial(left.generators.len(), work)?;
                    insert_power(&mut powers, constant, work)?;
                }
                Expected::Matrix(matrix) => {
                    for key in matrix.get(row, column).keys() {
                        let key = monomial(key, work)?;
                        insert_power(&mut powers, key, work)?;
                    }
                }
            }
            for key in powers {
                work.storage(128)?;
                let mut sum = (BigRational::zero(), BigRational::zero());
                for inner in 0..left.cols {
                    work.tick(1)?;
                    for (p, coefficient) in left.get(row, inner) {
                        work.tick(key.len() as u64 + 1)?;
                        if p.iter().zip(&key).any(|(power, total)| power > total) {
                            continue;
                        }
                        let mut complement = work.vector(key.len())?;
                        complement.extend(key.iter().zip(p).map(|(total, power)| total - power));
                        let right_entry = right.get(inner, column);
                        work.tick(
                            (u64::from(right_entry.len().max(1).ilog2()) + 2)
                                * (key.len() as u64 + 1),
                        )?;
                        if let Some(other) = right_entry.get(&complement) {
                            let value = work.multiply(coefficient, other)?;
                            sum = work.add(&sum, &value)?;
                        }
                    }
                }
                let wanted = match expected {
                    Expected::Identity => (row == column
                        && key.iter().all(|exponent| *exponent == 0))
                    .then_some(&unit),
                    Expected::Matrix(matrix) => matrix.get(row, column).get(&key),
                };
                if let Some(value) = wanted {
                    if !same_coefficient(&sum, value, work)? {
                        return Ok(false);
                    }
                } else if !zero(&sum) {
                    return Ok(false);
                }
            }
        }
    }
    work.tick(1)?;
    Ok(true)
}

pub(super) fn verify(
    matrix: &Matrix,
    rhs: &Matrix,
    candidate: &PolynomialLinearSystemCandidate,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let (a, b) = sources(matrix, rhs, work)?;
    let inverse = PolynomialMatrix::read_in_ring(&candidate.left_inverse, &a.generators, work)?;
    let solution = PolynomialMatrix::read_in_ring(&candidate.solution, &a.generators, work)?;
    if inverse.rows != a.cols
        || inverse.cols != a.rows
        || solution.rows != a.cols
        || solution.cols != b.cols
    {
        return Err(MatrixError::InvalidCertificate(
            "polynomial unit solve witness shape".into(),
        ));
    }
    if !reference_product(&inverse, &a, Expected::Identity, work)? {
        return Err(MatrixError::InvalidCertificate(
            "polynomial unit solve left inverse does not establish uniqueness".into(),
        ));
    }
    if !reference_product(&a, &solution, Expected::Matrix(&b), work)? {
        return Err(MatrixError::InvalidCertificate(
            "polynomial unit solve has a nonzero original-source residual".into(),
        ));
    }
    work.tick(1)
}

impl Matrix {
    /// Generate an untrusted square polynomial-system witness by constant-unit
    /// pivoting or a division-free characteristic recurrence. The returned
    /// candidate is not yet accepted.
    pub fn polynomial_unit_linear_system_candidate_with_meter(
        &self,
        rhs: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<PolynomialLinearSystemCandidate> {
        generate(self, rhs, &mut Work::new(meter))
    }

    /// Check an external polynomial witness independently of pivot selection:
    /// original L A = I proves uniqueness and original A X = B proves the
    /// proposed solution. This checker also accepts valid polynomial inverse
    /// witnesses for matrices outside the generator's unit-pivot subset.
    pub fn verify_polynomial_unit_linear_system_candidate(
        &self,
        rhs: &Self,
        candidate: &PolynomialLinearSystemCandidate,
        meter: &mut impl BudgetMeter,
    ) -> Result<()> {
        verify(self, rhs, candidate, &mut Work::new(meter))
    }

    /// Solve a square system over Q(i)[x_1, ..., x_k] without symbolic division.
    ///
    /// Deterministic row/column pivoting selects the first nonzero constant
    /// pivot in row-major order. A remaining nonconstant pivot block selects
    /// a division-free characteristic recurrence on the original matrix,
    /// retaining all previous work charges. Only a nonzero constant
    /// determinant admits a polynomial inverse; nonconstant determinants
    /// refuse. No generic nonsingularity or specialization is assumed.
    ///
    /// Original sources, generation, independent coefficient-dot verification
    /// and publication share one 20M-step/256MiB intrinsic ledger and the
    /// caller's cumulative meter. Existing polynomial bounds apply: axes 32,
    /// eight typed coordinates, degree 64, 256 terms per cell and 16384 terms
    /// per matrix. Undefined held sources are rejected before reduction.
    /// This is an in-process exact reference check, not a portable certificate.
    pub fn metered_polynomial_unit_solve(
        &self,
        rhs: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Self> {
        let mut work = Work::new(meter);
        let candidate = generate(self, rhs, &mut work)?;
        verify(self, rhs, &candidate, &mut work)?;
        work.tick(1)?;
        Ok(candidate.solution)
    }

    /// Invert an admitted polynomial matrix with a constant nonzero
    /// determinant. Identity construction, generation, exact verification
    /// against the original source and publication share one bounded ledger.
    pub fn metered_polynomial_unit_inverse(&self, meter: &mut impl BudgetMeter) -> Result<Self> {
        let mut work = Work::new(meter);
        let rhs = identity_rhs(self, &mut work)?;
        let candidate = generate(self, &rhs, &mut work)?;
        verify(self, &rhs, &candidate, &mut work)?;
        work.tick(1)?;
        Ok(candidate.solution)
    }
}
