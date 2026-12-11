//! Polynomial determinants and characteristic polynomials checked independently.
//!
//! Faddeev--LeVerrier proposes descending coefficients of det(t I - A).
//! Acceptance reinterprets the original source and the proposed coefficients,
//! then uses division-free Berkowitz Toeplitz recursion. Its complementary-
//! exponent coefficient dots do not call the generator's scatter products.
//! Neither a pivot assumption nor a Cayley--Hamilton residual grants acceptance.

use super::unit_pivot::{identity, matrix_product};
use super::{
    BigRational, BudgetMeter, Expr, MAX_DEGREE, MAX_TERMS, MAX_TOTAL_TERMS, Matrix, MatrixError,
    Operation, Polynomial, PolynomialMatrix, Result, Symbol, Work, accumulate, add_into,
    copy_symbols, limit, one, read_polynomial, same_coefficient, scan, total_terms, zero,
};
use num_traits::Zero;
use std::collections::BTreeSet;

fn invalid(message: &str) -> MatrixError {
    MatrixError::InvalidCertificate(format!("polynomial characteristic polynomial: {message}"))
}

fn original(matrix: &Matrix, work: &mut Work<'_, impl BudgetMeter>) -> Result<PolynomialMatrix> {
    // Read even the empty and scalar cases through the original-source boundary.
    let source = PolynomialMatrix::read(matrix, work)?;
    if source.rows != source.cols {
        return Err(MatrixError::NotSquare(source.rows, source.cols));
    }
    work.tick(1)?;
    Ok(source)
}

fn negative(source: &Polynomial, work: &mut Work<'_, impl BudgetMeter>) -> Result<Polynomial> {
    let mut result = Polynomial::new();
    for (powers, coefficient) in source {
        let coefficient = (work.negate(&coefficient.0)?, work.negate(&coefficient.1)?);
        accumulate(&mut result, powers, coefficient, work)?;
    }
    work.tick(1)?;
    Ok(result)
}

fn publish(
    entries: Vec<Polynomial>,
    generators: Vec<Symbol>,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<Expr>> {
    // A coefficient vector has n + 1 entries, including for n = 32. It is
    // not an additional matrix axis; use the existing canonical publisher.
    let values = PolynomialMatrix {
        rows: 1,
        cols: entries.len(),
        entries,
        generators,
    }
    .into_matrix(work)?;
    work.tick(1)?;
    Ok(values.data)
}

fn generate(matrix: &Matrix, work: &mut Work<'_, impl BudgetMeter>) -> Result<Vec<Expr>> {
    let source = original(matrix, work)?;
    let mut previous = identity(&source, work)?;
    let mut coefficients = work.vector(source.rows + 1)?;
    coefficients.push(one(source.generators.len(), work)?);
    let mut coefficient_terms = 1usize;
    for step in 1..=source.rows {
        let mut next = matrix_product(&source, &previous, work)?;
        let mut coefficient = Polynomial::new();
        for row in 0..source.rows {
            add_into(&mut coefficient, next.get(row, row), work)?;
        }
        work.storage(64)?;
        let divisor = BigRational::from_integer((step as i64).into());
        for value in coefficient.values_mut() {
            // Only positive integer constants are divided out. No parameter
            // is ever selected as a nonzero pivot or used as a denominator.
            let real = work.negate(&value.0)?;
            let imaginary = work.negate(&value.1)?;
            *value = (
                work.rational(&real, &divisor, Operation::Divide)?,
                work.rational(&imaginary, &divisor, Operation::Divide)?,
            );
        }
        if step < source.rows {
            let mut count = next.entries.iter().map(Polynomial::len).sum::<usize>();
            for row in 0..source.rows {
                let entry = &mut next.entries[row * next.cols + row];
                count -= entry.len();
                add_into(entry, &coefficient, work)?;
                total_terms(&mut count, entry.len())?;
            }
        }
        total_terms(&mut coefficient_terms, coefficient.len())?;
        coefficients.push(coefficient);
        previous = next;
    }
    publish(coefficients, source.generators, work)
}

/// Reference convolution: discover the coefficient universe, then compute one
/// coefficient at a time by complementary-exponent lookup. The generator's
/// product/add scatter and matrix multiplication are not used here.
fn reference_dot<'a, I>(products: I, work: &mut Work<'_, impl BudgetMeter>) -> Result<Polynomial>
where
    I: Clone + IntoIterator<Item = (&'a Polynomial, &'a Polynomial)>,
{
    let mut powers = BTreeSet::new();
    for (left, right) in products.clone() {
        work.tick(1)?;
        for p in left.keys() {
            for q in right.keys() {
                work.tick(p.len() as u64 + 1)?;
                let mut key = work.vector(p.len())?;
                let mut degree = 0u32;
                for (&lp, &rp) in p.iter().zip(q) {
                    let exponent = lp
                        .checked_add(rp)
                        .ok_or_else(|| limit("Berkowitz reference exponent overflow"))?;
                    degree = degree
                        .checked_add(exponent)
                        .filter(|degree| *degree <= MAX_DEGREE)
                        .ok_or_else(|| limit("Berkowitz reference total degree exceeds 64"))?;
                    key.push(exponent);
                }
                work.tick((u64::from(powers.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1))?;
                if !powers.contains(&key) {
                    if powers.len() == MAX_TOTAL_TERMS {
                        return Err(limit("Berkowitz reference coefficient universe"));
                    }
                    work.storage(64)?;
                    powers.insert(key);
                }
            }
        }
    }
    let mut result = Polynomial::new();
    for key in powers {
        work.storage(128)?;
        let mut coefficient = (BigRational::zero(), BigRational::zero());
        for (left, right) in products.clone() {
            work.tick(1)?;
            for (p, value) in left {
                work.tick(key.len() as u64 + 1)?;
                if p.iter().zip(&key).any(|(power, total)| power > total) {
                    continue;
                }
                let mut complement = work.vector(key.len())?;
                complement.extend(key.iter().zip(p).map(|(total, power)| total - power));
                work.tick((u64::from(right.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1))?;
                if let Some(other) = right.get(&complement) {
                    let value = work.multiply(value, other)?;
                    coefficient = work.add(&coefficient, &value)?;
                }
            }
        }
        if !zero(&coefficient) {
            if result.len() == MAX_TERMS {
                return Err(limit("Berkowitz reference exceeds 256 coefficient terms"));
            }
            work.tick((u64::from(result.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1))?;
            work.storage(192)?;
            result.insert(key, coefficient);
        }
    }
    work.tick(1)?;
    Ok(result)
}

fn berkowitz(
    source: &PolynomialMatrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<Polynomial>> {
    let n = source.rows;
    let mut coefficients = work.vector(1)?;
    coefficients.push(one(source.generators.len(), work)?);
    // For A = [a R; C M], the lower triangular Toeplitz multiplier has
    // first column (1, -a, -R C, -R M C, ...). Multiply it by charpoly(M).
    // Walking trailing principal blocks avoids copying or mutating A.
    for first in (0..n).rev() {
        let dimension = n - first;
        let mut toeplitz = work.vector(dimension + 1)?;
        toeplitz.push(one(source.generators.len(), work)?);
        toeplitz.push(negative(source.get(first, first), work)?);
        let mut count = toeplitz.iter().map(Polynomial::len).sum::<usize>();
        let mut column = work.vector(dimension - 1)?;
        let mut column_terms = 0usize;
        for row in first + 1..n {
            let mut entry = Polynomial::new();
            add_into(&mut entry, source.get(row, first), work)?;
            total_terms(&mut column_terms, entry.len())?;
            column.push(entry);
        }
        for order in 2..=dimension {
            let dot = reference_dot(
                (first + 1..n).map(|index| (source.get(first, index), &column[index - first - 1])),
                work,
            )?;
            let value = negative(&dot, work)?;
            total_terms(&mut count, value.len())?;
            toeplitz.push(value);
            if order < dimension {
                let mut next = work.vector(dimension - 1)?;
                let mut next_terms = 0usize;
                for row in first + 1..n {
                    let value = reference_dot(
                        (first + 1..n)
                            .map(|index| (source.get(row, index), &column[index - first - 1])),
                        work,
                    )?;
                    total_terms(&mut next_terms, value.len())?;
                    next.push(value);
                }
                column = next;
            }
        }
        let mut next = work.vector(dimension + 1)?;
        let mut next_terms = 0usize;
        for row in 0..=dimension {
            let value = reference_dot(
                (0..=row.min(dimension - 1))
                    .map(|index| (&toeplitz[row - index], &coefficients[index])),
                work,
            )?;
            total_terms(&mut next_terms, value.len())?;
            next.push(value);
        }
        coefficients = next;
    }
    work.tick(1)?;
    Ok(coefficients)
}

fn verify(
    matrix: &Matrix,
    candidate: &[Expr],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    let source = original(matrix, work)?;
    if candidate.len() != source.rows + 1 {
        return Err(invalid("wrong number of descending coefficients"));
    }
    // A vector has n + 1 coefficients, not an n + 1 matrix axis. Scan all
    // original candidate children before any coefficient can be discarded.
    let proposed_source = scan(candidate, work)?;
    if !proposed_source.supported {
        return Err(MatrixError::UnsupportedCertificateDomain);
    }
    for symbol in proposed_source.symbols {
        work.tick((source.generators.len() + 1) as u64 * (symbol.name.len() + 33) as u64)?;
        if !source.generators.contains(symbol) {
            return Err(invalid("candidate introduced another typed coordinate"));
        }
    }
    let mut proposed = work.vector(candidate.len())?;
    let mut count = 0usize;
    for expression in candidate {
        let value = read_polynomial(expression, &source.generators, work)?;
        total_terms(&mut count, value.len())?;
        proposed.push(value);
    }
    let expected = berkowitz(&source, work)?;
    for (actual, expected) in proposed.iter().zip(&expected) {
        work.tick(1)?;
        if actual.len() != expected.len() {
            return Err(invalid("coefficient support differs from original source"));
        }
        for ((p, actual), (q, expected)) in actual.iter().zip(expected) {
            work.tick(p.len() as u64 + 1)?;
            if p != q || !same_coefficient(actual, expected, work)? {
                return Err(invalid("coefficient differs from original source"));
            }
        }
    }
    work.tick(1)?;
    Ok(PolynomialMatrix {
        rows: 1,
        cols: candidate.len(),
        generators: copy_symbols(source.generators.iter(), work)?,
        entries: proposed,
    })
}

impl Matrix {
    /// Propose untrusted descending coefficients `[1, c_1, ..., c_n]` of
    /// `det(t I - self)` over the original bounded Q(i) polynomial ring.
    pub fn polynomial_charpoly_candidate_with_meter(
        &self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Vec<Expr>> {
        generate(self, &mut Work::new(meter))
    }

    /// Check every proposed characteristic coefficient against freshly read
    /// original sources using division-free Berkowitz recursion. A polynomial
    /// that merely annihilates the matrix is insufficient for acceptance.
    pub fn verify_polynomial_charpoly_candidate(
        &self,
        candidate: &[Expr],
        meter: &mut impl BudgetMeter,
    ) -> Result<()> {
        verify(self, candidate, &mut Work::new(meter)).map(|_| ())
    }

    /// Independently checked descending coefficients of `det(t I - self)`.
    ///
    /// Admission, Faddeev--LeVerrier generation, source rereading, Berkowitz
    /// reference checking and publication share one 20M-step/256MiB ledger
    /// and the caller's meter. Existing limits apply: axes 32, eight typed
    /// coordinates, degree 64, 256 terms per polynomial, 16384 terms per
    /// matrix/vector, 4096-bit input/output rational components and 8192-bit
    /// intermediates. No symbolic denominator or generic nonzero assumption
    /// is introduced. The empty matrix returns `[1]`.
    ///
    /// This is an in-process exact reference check, not a portable proof
    /// certificate or protected verifier-resource reservation.
    pub fn metered_polynomial_charpoly(&self, meter: &mut impl BudgetMeter) -> Result<Vec<Expr>> {
        let mut work = Work::new(meter);
        let candidate = generate(self, &mut work)?;
        verify(self, &candidate, &mut work)?;
        work.tick(1)?;
        Ok(candidate)
    }

    /// Exact determinant over bounded Q(i)[x_1, ..., x_k], accepted by the
    /// independent characteristic-polynomial reference check. Singular and
    /// nonconstant determinants are admitted without symbolic pivot choices.
    /// The empty determinant is one. Source checks and all work share the
    /// same bounds and cumulative ledger as `metered_polynomial_charpoly`.
    pub fn metered_polynomial_det(&self, meter: &mut impl BudgetMeter) -> Result<Expr> {
        let mut work = Work::new(meter);
        let candidate = generate(self, &mut work)?;
        let mut checked = verify(self, &candidate, &mut work)?;
        let last = checked
            .entries
            .pop()
            .ok_or(MatrixError::ArithmeticInvariantViolation(
                "empty characteristic coefficient vector",
            ))?;
        let determinant = if self.rows.is_multiple_of(2) {
            last
        } else {
            negative(&last, &mut work)?
        };
        let mut entries = work.vector(1)?;
        entries.push(determinant);
        let mut values = publish(entries, checked.generators, &mut work)?;
        let value = values
            .pop()
            .ok_or(MatrixError::ArithmeticInvariantViolation(
                "empty polynomial determinant publication",
            ))?;
        work.tick(1)?;
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_budget::Unbounded;

    #[test]
    fn malformed_original_storage_cannot_use_a_scalar_or_empty_shortcut() {
        for matrix in [
            Matrix {
                rows: 0,
                cols: 0,
                data: vec![Expr::from_i64(1)],
            },
            Matrix {
                rows: 1,
                cols: 1,
                data: Vec::new(),
            },
        ] {
            assert!(matches!(
                matrix.metered_polynomial_det(&mut Unbounded),
                Err(MatrixError::InvalidStorageLength(..))
            ));
            assert!(matches!(
                matrix.metered_polynomial_charpoly(&mut Unbounded),
                Err(MatrixError::InvalidStorageLength(..))
            ));
            assert!(matches!(
                matrix.verify_polynomial_charpoly_candidate(&[Expr::from_i64(1)], &mut Unbounded),
                Err(MatrixError::InvalidStorageLength(..))
            ));
        }
    }
}
