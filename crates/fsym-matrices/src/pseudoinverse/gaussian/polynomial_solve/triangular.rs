//! Triangular systems over Q(i)[x_1, ..., x_k] with constant unit pivots.
//! Unlike polynomial RHS solving with constant A, both operands can introduce
//! typed coordinates. The checker recomputes every coefficient of A X = B
//! without rerunning substitution. Unit pivots prove unconditional uniqueness.

use super::super::lu::quotient;
use super::{
    BudgetMeter, Gaussian, MAX_DEGREE, Matrix, MatrixError, Polynomial, PolynomialMatrix, Result,
    Work, accumulate, axes, copy_symbols, limit, product, same_coefficient, scan, total_terms,
    zero_monomial,
};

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
    let source = scan(matrix.data().iter().chain(rhs.data()), work)?;
    if !source.supported {
        return Err(MatrixError::UnsupportedCertificateDomain);
    }
    let basis = copy_symbols(source.symbols.into_iter(), work)?;
    let left = PolynomialMatrix::interpret(matrix, copy_symbols(basis.iter(), work)?, work)?;
    let right = PolynomialMatrix::interpret(rhs, basis, work)?;
    Ok((left, right))
}

fn pivots<'a>(
    matrix: &'a PolynomialMatrix,
    lower: bool,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<&'a Gaussian>> {
    let constant = zero_monomial(matrix.generators.len(), work)?;
    let mut pivots = work.vector(matrix.rows)?;
    for row in 0..matrix.rows {
        let outside = if lower { row + 1..matrix.cols } else { 0..row };
        for column in outside {
            work.tick(1)?;
            if !matrix.get(row, column).is_empty() {
                return Err(MatrixError::Solver(if lower {
                    "Matrix must be lower triangular.".into()
                } else {
                    "Matrix is not upper triangular.".into()
                }));
            }
        }
    }
    for row in 0..matrix.rows {
        work.tick(1)?;
        let pivot = matrix.get(row, row);
        if pivot.is_empty() {
            return Err(MatrixError::SingularMatrix);
        }
        // The units of a polynomial ring over Q(i) are its nonzero constants.
        // Dividing by a variable would change both the ring and the domain.
        if pivot.len() != 1 {
            return Err(MatrixError::SymbolicZeroUndetermined);
        }
        pivots.push(
            pivot
                .get(&constant)
                .ok_or(MatrixError::SymbolicZeroUndetermined)?,
        );
    }
    Ok(pivots)
}

fn substitute(
    a: &PolynomialMatrix,
    mut b: PolynomialMatrix,
    lower: bool,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Matrix> {
    let diagonal = pivots(a, lower, work)?;
    let mut count = b.entries.iter().map(Polynomial::len).sum::<usize>();
    for step in 0..a.rows {
        let row = if lower { step } else { a.rows - step - 1 };
        for col in 0..b.cols {
            work.tick(1)?;
            let index = row * b.cols + col;
            let mut value = std::mem::take(&mut b.entries[index]);
            count -= value.len();
            let inner = if lower { 0..row } else { row + 1..a.cols };
            for k in inner {
                work.tick(1)?;
                let coefficient = a.get(row, k);
                if coefficient.is_empty() {
                    continue;
                }
                for (powers, term) in product(coefficient, b.get(k, col), work)? {
                    let negative = (work.negate(&term.0)?, work.negate(&term.1)?);
                    accumulate(&mut value, &powers, negative, work)?;
                }
            }
            for coefficient in value.values_mut() {
                *coefficient = quotient(coefficient, diagonal[row], work)?;
            }
            total_terms(&mut count, value.len())?;
            b.entries[index] = value;
        }
    }
    b.into_matrix(work)
}

fn verify(
    matrix: &Matrix,
    rhs: &Matrix,
    lower: bool,
    candidate: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let (a, b) = sources(matrix, rhs, work)?;
    pivots(&a, lower, work)?;
    let x = PolynomialMatrix::read_in_ring(candidate, &a.generators, work)?;
    if x.rows != a.cols || x.cols != b.cols {
        return Err(MatrixError::InvalidCertificate(
            "polynomial triangular solution shape".into(),
        ));
    }
    // Convolve the original left and candidate right coefficients directly.
    // Neither a cached substitution product nor the generator's term list
    // supplies the verifier with its set of expected nonzero coefficients.
    for row in 0..a.rows {
        for col in 0..x.cols {
            let mut residual = Polynomial::new();
            for inner in 0..a.cols {
                work.tick(1)?;
                for (p, left) in a.get(row, inner) {
                    for (q, right) in x.get(inner, col) {
                        work.tick(p.len() as u64 + 1)?;
                        let mut powers = work.vector(p.len())?;
                        powers.extend(p.iter().zip(q).map(|(l, r)| l + r));
                        if powers.iter().sum::<u32>() > MAX_DEGREE {
                            return Err(limit("polynomial triangular residual degree exceeds 64"));
                        }
                        let coefficient = work.multiply(left, right)?;
                        accumulate(&mut residual, &powers, coefficient, work)?;
                    }
                }
            }
            let expected = b.get(row, col);
            if residual.len() == expected.len() {
                let mut equal = true;
                for (powers, value) in &residual {
                    work.tick(powers.len() as u64 + 1)?;
                    if let Some(original) = expected.get(powers)
                        && same_coefficient(value, original, work)?
                    {
                        continue;
                    }
                    equal = false;
                    break;
                }
                if equal {
                    continue;
                }
            }
            return Err(MatrixError::InvalidCertificate(
                "polynomial triangular solution has a nonzero original residual".into(),
            ));
        }
    }
    work.tick(1)
}

impl Matrix {
    /// Direct bounded polynomial substitution, with a fresh original-system
    /// coefficient check before publishing the expanded polynomial matrix.
    pub fn metered_polynomial_triangular_solve(
        &self,
        rhs: &Self,
        lower: bool,
        meter: &mut impl BudgetMeter,
    ) -> Result<Self> {
        let mut work = Work::new(meter);
        let (a, b) = sources(self, rhs, &mut work)?;
        let solution = substitute(&a, b, lower, &mut work)?;
        verify(self, rhs, lower, &solution, &mut work)?;
        Ok(solution)
    }

    /// Verify an externally supplied triangular polynomial solution, including
    /// the original domain, unit pivots, generator identities, and full A X=B.
    pub fn verify_polynomial_triangular_solution(
        &self,
        rhs: &Self,
        lower: bool,
        solution: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<()> {
        verify(self, rhs, lower, solution, &mut Work::new(meter))
    }
}
