//! Complete constant-Q(i) systems with polynomial right-hand sides.
//!
//! An invertible row transform establishes the coefficient rank independently
//! of the generator. A separate coefficient-dot checker binds its application
//! to the original polynomial RHS and verifies every particular residual.
//! The checked constant kernel has an identity on all free coordinates, so
//! the resulting family is complete at every parameter specialization.
//!
//! Only a nonzero *constant* obstruction proves inconsistency for every
//! specialization. A nonconstant zero-row obstruction remains unsupported;
//! it cannot be reported as an empty solution set just because it is not the
//! zero polynomial. These are bounded in-process reference receipts.

use super::super::rref::{
    GaussianRrefCandidate, check_kernel, check_reduction, free_columns, generate_reduction,
    kernel_from_reduction,
};
use super::{
    BudgetMeter, Expr, GaussianMatrix, MAX_HERMITIAN_INERTIA_DIMENSION, Matrix, MatrixError,
    Polynomial, PolynomialMatrix, Result, Symbol, Work, check_product, coefficient_expression,
    copy_coefficient, copy_symbols, limit, monomial, order_output, zero,
};
use num_traits::{One, Zero};
use std::fmt::Write;

/// An untrusted complete-family or constant-inconsistency witness.
///
/// `transformed_rhs` is checked coefficientwise against U times the original
/// RHS. Both optional matrices are absent only for a constant contradiction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolynomialAffineCandidate {
    pub reduction: GaussianRrefCandidate,
    pub transformed_rhs: Matrix,
    pub particular: Option<Matrix>,
    pub kernel: Option<Matrix>,
}

/// Independently checked solutions P + K*T for every original RHS assignment.
///
/// K spans the complete constant kernel, and T has one independent scalar per
/// free coordinate and RHS column. The particular polynomial is zero on all
/// free coordinates. Original typed RHS coordinates remain reserved even if
/// their coefficient cancels; no unchecked constructor/deserializer exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedPolynomialAffineSolution {
    coefficients: Matrix,
    rhs: Matrix,
    particular: Matrix,
    kernel: Matrix,
    free_columns: Vec<usize>,
    generators: Vec<Symbol>,
}

impl VerifiedPolynomialAffineSolution {
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }
    pub fn rhs(&self) -> &Matrix {
        &self.rhs
    }
    pub fn particular(&self) -> &Matrix {
        &self.particular
    }
    pub fn kernel(&self) -> &Matrix {
        &self.kernel
    }
    pub fn free_columns(&self) -> &[usize] {
        &self.free_columns
    }
    pub fn generators(&self) -> &[Symbol] {
        &self.generators
    }
    pub fn into_parts(self) -> (Matrix, Matrix, Vec<usize>) {
        (self.particular, self.kernel, self.free_columns)
    }
}

fn invalid(reason: &str) -> MatrixError {
    MatrixError::InvalidCertificate(format!("polynomial affine system: {reason}"))
}

#[derive(PartialEq, Eq)]
enum Consistency {
    Identical,
    ConstantContradiction,
    Conditional,
}

fn consistency(
    transformed: &PolynomialMatrix,
    rank: usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Consistency> {
    let mut result = Consistency::Identical;
    // Inspect every obstruction; an earlier conditional row must not conceal
    // a later constant contradiction, and all source cells were already read.
    for row in rank..transformed.rows {
        for column in 0..transformed.cols {
            let value = transformed.get(row, column);
            work.tick(1)?;
            if value.is_empty() {
                continue;
            }
            if value.len() == 1
                && value
                    .keys()
                    .all(|powers| powers.iter().all(|power| *power == 0))
            {
                result = Consistency::ConstantContradiction;
            } else if result != Consistency::ConstantContradiction {
                result = Consistency::Conditional;
            }
        }
    }
    work.tick(1)?;
    Ok(result)
}

fn copy_polynomial(
    source: &Polynomial,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Polynomial> {
    let mut output = Polynomial::new();
    for (powers, value) in source {
        work.tick(powers.len() as u64 + 1)?;
        work.storage(64)?;
        output.insert(monomial(powers, work)?, copy_coefficient(value, work)?);
    }
    Ok(output)
}

fn generate(
    source: &Matrix,
    rhs: &Matrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialAffineCandidate> {
    let original = GaussianMatrix::read(source, work)?;
    let b = PolynomialMatrix::read(rhs, work)?;
    generate_sources(original, b, work)
}

fn generate_sources(
    original: GaussianMatrix,
    b: PolynomialMatrix,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialAffineCandidate> {
    if original.rows != b.rows {
        return Err(MatrixError::ShapeMismatch(
            original.rows,
            original.cols,
            b.rows,
            b.cols,
        ));
    }
    let columns = original.cols;
    let reduction = generate_reduction(original, work)?;
    let transform = GaussianMatrix::read(&reduction.transform, work)?;
    let transformed = b.left_multiply(&transform, work)?;
    match consistency(&transformed, reduction.pivots.len(), work)? {
        Consistency::Conditional => return Err(MatrixError::UnsupportedCertificateDomain),
        Consistency::ConstantContradiction => {
            let transformed_rhs = transformed.into_matrix(work)?;
            work.tick(1)?;
            return Ok(PolynomialAffineCandidate {
                reduction,
                transformed_rhs,
                particular: None,
                kernel: None,
            });
        }
        Consistency::Identical => {}
    }
    let reduced = GaussianMatrix::read(&reduction.reduced, work)?;
    let free = free_columns(columns, &reduction.pivots, work)?;
    let kernel = kernel_from_reduction(&reduced, &reduction.pivots, &free, work)?;
    let mut entries = work.vector(columns * b.cols)?;
    entries.resize_with(columns * b.cols, Polynomial::new);
    for (row, &pivot) in reduction.pivots.iter().enumerate() {
        for column in 0..b.cols {
            entries[pivot * b.cols + column] = copy_polynomial(transformed.get(row, column), work)?;
        }
    }
    let particular = PolynomialMatrix {
        rows: columns,
        cols: b.cols,
        generators: copy_symbols(b.generators.iter(), work)?,
        entries,
    }
    .into_matrix(work)?;
    let candidate = PolynomialAffineCandidate {
        reduction,
        transformed_rhs: transformed.into_matrix(work)?,
        particular: Some(particular),
        kernel: Some(kernel.into_matrix(work)?),
    };
    work.tick(1)?;
    Ok(candidate)
}

fn check(
    source: &Matrix,
    rhs: &Matrix,
    candidate: &PolynomialAffineCandidate,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Option<VerifiedPolynomialAffineSolution>> {
    check_oriented(source, rhs, candidate, false, work)
}

fn read_oriented_rhs(
    rhs: &Matrix,
    transpose_rhs: bool,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PolynomialMatrix> {
    let mut b = PolynomialMatrix::read(rhs, work)?;
    if transpose_rhs {
        if b.rows != 1 {
            return Err(MatrixError::InvalidAffineParameters(
                "a row right-hand side must have exactly one row",
            ));
        }
        // A one-row vector already stores coefficients in column-vector
        // order. Preserve every original expression and typed coordinate;
        // only the interpreted vector axes change, with no transpose copy.
        work.tick(1)?;
        std::mem::swap(&mut b.rows, &mut b.cols);
    }
    Ok(b)
}

fn check_oriented(
    source: &Matrix,
    rhs: &Matrix,
    candidate: &PolynomialAffineCandidate,
    transpose_rhs: bool,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Option<VerifiedPolynomialAffineSolution>> {
    let reduction = check_reduction(source, &candidate.reduction, work)?;
    // Reinterpret the original RHS independently of the generator, including
    // the explicit row-vector orientation when that public entry was used.
    let b = read_oriented_rhs(rhs, transpose_rhs, work)?;
    if reduction.original.rows != b.rows {
        return Err(invalid("original coefficient and RHS row counts differ"));
    }
    let transformed =
        PolynomialMatrix::read_in_ring(&candidate.transformed_rhs, &b.generators, work)?;
    // This independent coefficient-dot loop does not use generator scatter
    // multiplication, its pivots, or any claimed consistency flag.
    if !check_product(&reduction.transform, &b, &transformed, work)? {
        return Err(invalid(
            "transformed RHS does not equal the original product",
        ));
    }
    match consistency(&transformed, reduction.pivots.len(), work)? {
        Consistency::Conditional => return Err(MatrixError::UnsupportedCertificateDomain),
        Consistency::ConstantContradiction => {
            if candidate.particular.is_some() || candidate.kernel.is_some() {
                return Err(invalid("constant contradiction carries a proposed family"));
            }
            work.tick(1)?;
            return Ok(None);
        }
        Consistency::Identical => {}
    }
    let (Some(particular), Some(kernel)) = (&candidate.particular, &candidate.kernel) else {
        return Err(invalid("consistent source is missing its complete family"));
    };
    let x = PolynomialMatrix::read_in_ring(particular, &b.generators, work)?;
    let kernel = GaussianMatrix::read(kernel, work)?;
    let free = free_columns(reduction.original.cols, &reduction.pivots, work)?;
    if x.rows != reduction.original.cols || x.cols != b.cols {
        return Err(invalid("particular solution has the wrong shape"));
    }
    for &row in &free {
        for column in 0..x.cols {
            work.tick(1)?;
            if !x.get(row, column).is_empty() {
                return Err(invalid("particular has a nonzero free coordinate"));
            }
        }
    }
    if !check_product(&reduction.original, &x, &b, work)? {
        return Err(invalid("particular fails an original coefficient residual"));
    }
    check_kernel(&reduction.original, &kernel, &free, work)?;
    let generators = copy_symbols(b.generators.iter(), work)?;
    let accepted = VerifiedPolynomialAffineSolution {
        coefficients: reduction.original.into_matrix(work)?,
        rhs: b.into_matrix(work)?,
        particular: x.into_matrix(work)?,
        kernel: kernel.into_matrix(work)?,
        free_columns: free,
        generators,
    };
    work.tick(1)?;
    Ok(Some(accepted))
}

fn copy_parameter_symbol(symbol: &Symbol, work: &mut Work<'_, impl BudgetMeter>) -> Result<Symbol> {
    work.tick((symbol.name.len() + std::mem::size_of::<Symbol>()) as u64)?;
    work.storage(symbol.name.len() as u64)?;
    let mut name = String::new();
    name.try_reserve_exact(symbol.name.len())
        .map_err(|_| limit("polynomial affine coordinate name allocation refused"))?;
    name.push_str(&symbol.name);
    Ok(Symbol {
        name,
        identity: symbol.identity,
    })
}

fn admit_coordinates(
    columns: usize,
    coordinates: &[Expr],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<Symbol>> {
    work.tick(1)?;
    if columns > MAX_HERMITIAN_INERTIA_DIMENSION {
        return Err(limit("polynomial affine coordinate count exceeds 32"));
    }
    if coordinates.len() != columns {
        return Err(MatrixError::InvalidAffineParameters(
            "the coordinate count must equal the number of unknowns",
        ));
    }
    // Inspect the entire caller list before copying any name, reading source
    // expressions, or deciding rank/consistency. Pivot-only coordinates and
    // inconsistent sources have the same admission boundary as free ones.
    // The 32-coordinate bound caps total name storage at 128 KiB.
    for coordinate in coordinates {
        work.tick(1)?;
        let Expr::Sym(symbol) = coordinate else {
            return Err(MatrixError::InvalidAffineParameters(
                "every coordinate must be an exact symbol atom",
            ));
        };
        if symbol.name.len() > 4096 {
            return Err(limit(
                "polynomial affine coordinate name exceeds 4096 UTF-8 bytes",
            ));
        }
    }
    let mut admitted = work.vector(coordinates.len())?;
    for coordinate in coordinates {
        let Expr::Sym(symbol) = coordinate else {
            return Err(MatrixError::InvalidAffineParameters(
                "every coordinate must be an exact symbol atom",
            ));
        };
        // At most 32 complete typed comparisons; equal spelling with another
        // assumption identity remains an independent coordinate.
        work.tick(
            ((admitted.len() + 1) * (symbol.name.len() + std::mem::size_of::<Symbol>())) as u64,
        )?;
        if admitted.iter().any(|previous| previous == symbol) {
            return Err(MatrixError::InvalidAffineParameters(
                "duplicate typed affine coordinates",
            ));
        }
        admitted.push(copy_parameter_symbol(symbol, work)?);
    }
    work.tick(1)?;
    Ok(admitted)
}

fn require_disjoint_coordinates(
    coordinates: &[Symbol],
    source_symbols: &[Symbol],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    for coordinate in coordinates {
        work.tick(
            ((source_symbols.len() + 1) * (coordinate.name.len() + std::mem::size_of::<Symbol>()))
                as u64,
        )?;
        if source_symbols.iter().any(|source| source == coordinate) {
            return Err(MatrixError::InvalidAffineParameters(
                "caller coordinate overlaps an original RHS coordinate",
            ));
        }
    }
    work.tick(1)
}

fn fresh_parameters(
    count: usize,
    source_symbols: &[Symbol],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Vec<Expr>> {
    let mut result = work.vector(count)?;
    let mut index = 0usize;
    while result.len() < count {
        // At most 1024 parameters and eight occupied names. Preserve plain
        // tauN names, skipping every original spelling even for typed Dummies.
        let digits = if index == 0 {
            1
        } else {
            index.ilog10() as usize + 1
        };
        work.tick((digits + 3 + source_symbols.len()) as u64)?;
        work.storage((digits + 3 + std::mem::size_of::<Symbol>()) as u64)?;
        let mut name = String::new();
        name.try_reserve_exact(digits + 3)
            .map_err(|_| limit("polynomial affine parameter allocation refused"))?;
        write!(name, "tau{index}")
            .map_err(|_| limit("polynomial affine parameter construction failed"))?;
        index += 1;
        if source_symbols.iter().any(|symbol| symbol.name == name) {
            continue;
        }
        result.push(Expr::symbol(name));
    }
    Ok(result)
}

fn render(
    family: VerifiedPolynomialAffineSolution,
    coordinates: Option<&[Symbol]>,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(Matrix, Matrix, Vec<usize>)> {
    let kernel = GaussianMatrix::read(&family.kernel, work)?;
    let rows = family.particular.rows;
    let columns = family.particular.cols;
    let parameters = if let Some(coordinates) = coordinates {
        if columns != 1 || coordinates.len() != rows {
            return Err(invalid(
                "named affine rendering has incompatible coordinates",
            ));
        }
        let mut parameters = work.vector(kernel.cols)?;
        for &column in &family.free_columns {
            let symbol = coordinates
                .get(column)
                .ok_or_else(|| invalid("checked free column has no original coordinate"))?;
            parameters.push(Expr::Sym(copy_parameter_symbol(symbol, work)?));
        }
        parameters
    } else {
        fresh_parameters(kernel.cols * columns, &family.generators, work)?
    };
    let mut entries = work.vector(rows * columns)?;
    for (offset, particular) in family.particular.data.into_iter().enumerate() {
        let (row, column) = (offset / columns, offset % columns);
        let particular_terms = match &particular {
            Expr::Add(values) => values.len(),
            _ => 1,
        };
        let capacity = particular_terms
            .checked_add(kernel.cols)
            .ok_or_else(|| limit("polynomial affine output capacity overflow"))?;
        let mut terms = work.vector(capacity)?;
        match particular {
            Expr::Integer(value) if value.is_zero() => {}
            Expr::Add(values) => terms.extend(values),
            value => terms.push(value),
        }
        for index in 0..kernel.cols {
            work.tick(1)?;
            let coefficient = kernel.get(row, index);
            if zero(coefficient) {
                continue;
            }
            // Parameters are either bounded fresh names or admitted caller
            // atoms. Copy their full typed identity under the same ledger;
            // never substitute into the accepted particular polynomial.
            let Expr::Sym(symbol) = &parameters[index * columns + column] else {
                return Err(invalid("affine rendering received a non-symbol parameter"));
            };
            let parameter = Expr::Sym(copy_parameter_symbol(symbol, work)?);
            if coefficient.0.is_one() && coefficient.1.is_zero() {
                terms.push(parameter);
            } else {
                let coefficient =
                    coefficient_expression(copy_coefficient(coefficient, work)?, work)?;
                let mut factors = work.vector(3)?;
                match coefficient {
                    Expr::Mul(values) => factors.extend(values),
                    value => factors.push(value),
                }
                factors.push(parameter);
                order_output(&mut factors, true, work)?;
                terms.push(Expr::Mul(factors));
            }
        }
        order_output(&mut terms, false, work)?;
        entries.push(match terms.len() {
            0 => Expr::from_i64(0),
            1 => terms
                .pop()
                .ok_or_else(|| invalid("output lost its only term"))?,
            _ => Expr::Add(terms),
        });
    }
    let solution = Matrix::new(rows, columns, entries)?;
    let parameters = Matrix::new(kernel.cols, columns, parameters)?;
    work.tick(1)?;
    Ok((solution, parameters, family.free_columns))
}

fn named_linsolve(
    source: &Matrix,
    rhs: &Matrix,
    coordinates: &[Expr],
    transpose_rhs: bool,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Option<(Matrix, Vec<usize>)>> {
    let coordinates = admit_coordinates(source.cols, coordinates, work)?;
    if transpose_rhs {
        if rhs.rows != 1 {
            return Err(MatrixError::InvalidAffineParameters(
                "a row right-hand side must have exactly one row",
            ));
        }
    } else if rhs.cols != 1 {
        return Err(MatrixError::InvalidAffineParameters(
            "a named linear system requires exactly one right-hand-side column",
        ));
    }
    let original = GaussianMatrix::read(source, work)?;
    let b = read_oriented_rhs(rhs, transpose_rhs, work)?;
    require_disjoint_coordinates(&coordinates, &b.generators, work)?;
    let candidate = generate_sources(original, b, work)?;
    let Some(family) = check_oriented(source, rhs, &candidate, transpose_rhs, work)? else {
        return Ok(None);
    };
    let (solution, _, free_columns) = render(family, Some(&coordinates), work)?;
    work.tick(1)?;
    Ok(Some((solution, free_columns)))
}

impl Matrix {
    /// Generate an untrusted polynomial family without granting acceptance.
    pub fn polynomial_affine_candidate_with_meter(
        &self,
        rhs: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<PolynomialAffineCandidate> {
        generate(self, rhs, &mut Work::new(meter))
    }

    /// Independently check rank, transformed source, residual and complete kernel.
    /// None means a checked constant contradiction; symbolic obstructions refuse.
    pub fn verify_polynomial_affine_candidate(
        &self,
        rhs: &Self,
        candidate: &PolynomialAffineCandidate,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<VerifiedPolynomialAffineSolution>> {
        check(self, rhs, candidate, &mut Work::new(meter))
    }

    /// Complete polynomial particular plus constant kernel for all assignments.
    /// Uses the existing 32-axis, eight-source-symbol and polynomial bounds.
    pub fn metered_polynomial_affine_solution(
        &self,
        rhs: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<VerifiedPolynomialAffineSolution>> {
        let mut work = Work::new(meter);
        let candidate = generate(self, rhs, &mut work)?;
        check(self, rhs, &candidate, &mut work)
    }

    /// Render a complete polynomial RHS family with fresh row-major parameters.
    /// Source admission, independent checking and publication share one ledger.
    pub fn metered_polynomial_gauss_jordan_solve(
        &self,
        rhs: &Self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<(Matrix, Matrix, Vec<usize>)>> {
        let mut work = Work::new(meter);
        let candidate = generate(self, rhs, &mut work)?;
        let Some(family) = check(self, rhs, &candidate, &mut work)? else {
            return Ok(None);
        };
        render(family, None, &mut work).map(Some)
    }

    /// Complete single-RHS family in the caller's ordered typed coordinates.
    ///
    /// Every supplied coordinate must be a distinct exact symbol atom, with
    /// at most 4096 UTF-8 name bytes; all coordinates are admitted before
    /// source interpretation, including pivot-only or unused coordinates.
    /// Original RHS coordinates, even cancelled/held ones, must be disjoint
    /// by full typed identity. Only checked free-column coordinates appear as
    /// independent parameters; there is no symbolic substitution or fallback.
    ///
    /// Symbols denote formal commuting scalars; assumption identities are
    /// preserved, not interpreted as restrictions on the free scalar domain.
    /// A 0-by-n source with a 0-by-1 RHS returns all supplied coordinates. A
    /// source with no unknowns returns a 0-by-1 solution exactly when its RHS
    /// is identically zero. Every RHS must have exactly one column, including
    /// empty sources. None and conditional refusal retain the affine contract.
    pub fn metered_polynomial_linsolve_with_coordinates(
        &self,
        rhs: &Self,
        coordinates: &[Expr],
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<(Matrix, Vec<usize>)>> {
        let mut work = Work::new(meter);
        named_linsolve(self, rhs, coordinates, false, &mut work)
    }

    /// The same checked named family with an original 1-by-m RHS row vector.
    ///
    /// Its m cells correspond, in order, to the coefficient matrix's m rows.
    /// A 1-by-0 RHS therefore describes an unconstrained zero-row system.
    /// Admission, axis normalization, independent rereading of the original
    /// row source, verification and publication all use the same work ledger.
    /// The column-vector entry's single-column contract remains unchanged.
    pub fn metered_polynomial_linsolve_row_with_coordinates(
        &self,
        rhs: &Self,
        coordinates: &[Expr],
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<(Matrix, Vec<usize>)>> {
        let mut work = Work::new(meter);
        named_linsolve(self, rhs, coordinates, true, &mut work)
    }
}
