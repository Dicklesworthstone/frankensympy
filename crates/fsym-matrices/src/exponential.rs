//! Checked bounded matrix exponentials from an accepted fundamental matrix.
//!
//! The source is a square matrix of defined exact Q(i) expressions. Real
//! matrices have dimension at most eight; genuinely complex matrices at most
//! four, before allocating their doubled realification. An independent source
//! reread binds that realification, then an independently checked general ODE
//! receipt supplies its exponential. Complete polynomial-exponential block
//! identities check the complex reconstruction before exact evaluation at t=1.
//! No eigenvector, Jordan-form heuristic or approximate rank decision is used.
//! Sparse admission visits stored entries only; bounded result fill is charged
//! before materializing coordinates. Spectral factors must be rational linear
//! or quadratic; higher-degree irreducible factors refuse.

use crate::{Matrix, MatrixError, SparseMatrix};
use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::rational_laplace::{LaplaceBlock, RationalLaplaceCertificate};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{BigRational, Constant, Expr, Symbol};
use fsym_proof_kernel::hermitian_inertia::{
    GaussianRationalMatrix, HermitianInertiaError, read_gaussian_rational_matrix,
};
use fsym_proof_kernel::rational_inertia::RationalInertiaError;
use fsym_proof_kernel::sparse_rref::SparseRrefError;
use fsym_solvers::ode::system::general::{GeneralOdeSystemError, metered_general_ode_system};
use num_traits::{One, Zero};
use std::collections::BTreeMap;
use thiserror::Error;

const MAX_DIMENSION: usize = 8;
const MAX_INPUT_BITS: u64 = 1024;
const MAX_COMPUTE: u64 = 200_000_000;
const MAX_MEMORY: u64 = 512 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum MatrixExponentialError {
    #[error("matrix exponential requires square input, got {0}x{1}")]
    NotSquare(usize, usize),
    #[error("matrix exponential supports defined exact rational/I arithmetic only")]
    UnsupportedDomain,
    #[error("matrix exponential resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("matrix exponential verification failed: {0}")]
    Verification(&'static str),
    #[error(transparent)]
    Source(HermitianInertiaError),
    #[error(transparent)]
    Arithmetic(RationalArithmeticError),
    #[error(transparent)]
    Meter(#[from] MeterError),
    #[error(transparent)]
    Ode(GeneralOdeSystemError),
    #[error(transparent)]
    Matrix(#[from] MatrixError),
}

impl MatrixExponentialError {
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::UnsupportedDomain)
            || matches!(self, Self::Ode(error) if error.is_unsupported())
    }
}

impl From<GeneralOdeSystemError> for MatrixExponentialError {
    fn from(error: GeneralOdeSystemError) -> Self {
        match error {
            GeneralOdeSystemError::Meter(error) => Self::Meter(error),
            error => Self::Ode(error),
        }
    }
}

impl From<RationalArithmeticError> for MatrixExponentialError {
    fn from(error: RationalArithmeticError) -> Self {
        match error {
            RationalArithmeticError::Meter(error) => Self::Meter(error),
            error => Self::Arithmetic(error),
        }
    }
}

impl From<HermitianInertiaError> for MatrixExponentialError {
    fn from(error: HermitianInertiaError) -> Self {
        match error {
            HermitianInertiaError::UnsupportedSource => Self::UnsupportedDomain,
            HermitianInertiaError::Reference(SparseRrefError::Meter(error))
            | HermitianInertiaError::Rational(RationalInertiaError::Reference(
                SparseRrefError::Meter(error),
            )) => Self::Meter(error),
            HermitianInertiaError::Reference(SparseRrefError::Arithmetic(error))
            | HermitianInertiaError::Rational(RationalInertiaError::Reference(
                SparseRrefError::Arithmetic(error),
            )) => error.into(),
            error => Self::Source(error),
        }
    }
}

type Result<T> = std::result::Result<T, MatrixExponentialError>;

struct Capped<'a, M> {
    inner: &'a mut M,
    used: [u64; 3],
}

impl<M: BudgetMeter> BudgetMeter for Capped<'_, M> {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }

    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        let mut next = self.used;
        for &(dimension, amount) in charges {
            let (index, limit) = match dimension {
                Dimension::ComputeSteps => (0, MAX_COMPUTE),
                Dimension::MemoryBytes => (1, MAX_MEMORY),
                Dimension::AllocationCount => (2, MAX_COMPUTE),
                _ => continue,
            };
            let remaining = limit.saturating_sub(next[index]);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            next[index] += amount;
        }
        self.inner.charge_batch(charges)?;
        self.used = next;
        Ok(())
    }

    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        self.inner.checkpoint()
    }
}

fn charge(meter: &mut impl BudgetMeter, steps: usize, bytes: usize) -> Result<()> {
    meter.checkpoint()?;
    meter.charge_batch(&[
        (Dimension::ComputeSteps, steps.max(1) as u64),
        (Dimension::MemoryBytes, bytes.max(1) as u64),
        (Dimension::AllocationCount, steps.max(1) as u64),
    ])?;
    Ok(())
}

/// Borrowed dimensions precede expression lowering, clones and result fill.
fn admit(rows: usize, columns: usize, meter: &mut impl BudgetMeter) -> Result<()> {
    meter.checkpoint()?;
    if rows != columns {
        return Err(MatrixExponentialError::NotSquare(rows, columns));
    }
    if rows > MAX_DIMENSION {
        return Err(MatrixExponentialError::ResourceLimit(
            "dimension exceeds eight",
        ));
    }
    Ok(())
}

fn bounded(value: &BigRational, limit: u64) -> Result<()> {
    if !value.denom().is_positive() || value.numer().bits().max(value.denom().bits()) > limit {
        return Err(MatrixExponentialError::ResourceLimit(
            if limit == MAX_INPUT_BITS {
                "input rational coefficient exceeds 1024 bits"
            } else {
                "block coefficient height"
            },
        ));
    }
    Ok(())
}

fn realify(
    original: &GaussianRationalMatrix,
    meter: &mut impl BudgetMeter,
) -> Result<(Vec<Vec<BigRational>>, bool)> {
    let n = original.real.rows;
    let complex = !original.imaginary.entries.is_empty();
    if complex && n > MAX_DIMENSION / 2 {
        return Err(MatrixExponentialError::ResourceLimit(
            "complex dimension exceeds four before realification",
        ));
    }
    for entry in original
        .real
        .entries
        .iter()
        .chain(&original.imaginary.entries)
    {
        bounded(&entry.value, MAX_INPUT_BITS)?;
    }
    let size = if complex { 2 * n } else { n };
    charge(meter, size * size + 1, 512 * (size * size + size + 1))?;
    let mut result = vec![vec![BigRational::zero(); size]; size];
    for entry in &original.real.entries {
        charge(meter, 2, 512)?;
        result[entry.row][entry.column] = entry.value.clone();
        if complex {
            result[entry.row + n][entry.column + n] = entry.value.clone();
        }
    }
    for entry in &original.imaginary.entries {
        charge(meter, 2, 512)?;
        result[entry.row][entry.column + n] = -entry.value.clone();
        result[entry.row + n][entry.column] = entry.value.clone();
    }
    Ok((result, complex))
}

/// Independent coordinate lookup against a fresh interpretation of the source;
/// this checker never calls the generator's realification constructor.
fn verify_realification(
    original: &GaussianRationalMatrix,
    coefficients: &[Vec<BigRational>],
    complex: bool,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    let n = original.real.rows;
    let size = if complex { 2 * n } else { n };
    if complex == original.imaginary.entries.is_empty()
        || size > MAX_DIMENSION
        || coefficients.len() != size
        || coefficients.iter().any(|row| row.len() != size)
    {
        return Err(MatrixExponentialError::Verification(
            "realification shape or domain",
        ));
    }
    for (row, values) in coefficients.iter().enumerate() {
        for (column, actual) in values.iter().enumerate() {
            bounded(actual, MAX_INPUT_BITS)?;
            let imaginary = complex && (row < n) != (column < n);
            let entries = if imaginary {
                &original.imaginary.entries
            } else {
                &original.real.entries
            };
            charge(meter, entries.len() + 1, 256)?;
            let wanted = entries
                .iter()
                .find(|entry| entry.row == row % n && entry.column == column % n);
            let matches = match wanted {
                None => actual.is_zero(),
                Some(entry) => {
                    bounded(&entry.value, MAX_INPUT_BITS)?;
                    if imaginary && row < n {
                        actual == &-entry.value.clone()
                    } else {
                        actual == &entry.value
                    }
                }
            };
            if !matches {
                return Err(MatrixExponentialError::Verification(
                    "source realification cell",
                ));
            }
        }
    }
    meter.checkpoint()?;
    Ok(())
}

/// Check whole functions, including repeated basis keys and every polynomial
/// coefficient. Sampling at t=0 or checking only its first derivative would
/// miss a corrupted t^2 coefficient. Zero residual coefficients suffice even
/// if a certificate uses a redundant representation of a function.
fn same_blocks(
    left: &RationalLaplaceCertificate,
    right: &RationalLaplaceCertificate,
    opposite: bool,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    type Key = (BigRational, Option<BigRational>);
    let mut residual: BTreeMap<Key, [Vec<BigRational>; 2]> = BTreeMap::new();
    for (certificate, subtract) in [(left, false), (right, !opposite)] {
        if certificate.blocks.len() > 32 {
            return Err(MatrixExponentialError::ResourceLimit("complex block count"));
        }
        for block in &certificate.blocks {
            let (rate, frequency, first, second): (_, _, &[BigRational], &[BigRational]) =
                match block {
                    LaplaceBlock::Exponential { rate, coefficients } => {
                        (rate, None, coefficients, &[])
                    }
                    LaplaceBlock::Quadratic {
                        rate,
                        squared_frequency,
                        cosine,
                        sine,
                    } => (rate, Some(squared_frequency), cosine, sine),
                };
            bounded(rate, 65_536)?;
            if let Some(frequency) = frequency {
                bounded(frequency, 65_536)?;
                if frequency.is_zero() {
                    return Err(MatrixExponentialError::Verification(
                        "zero quadratic frequency",
                    ));
                }
            }
            if first.len() > 32 || second.len() > 32 {
                return Err(MatrixExponentialError::ResourceLimit(
                    "complex block polynomial",
                ));
            }
            // Keys are already bounded accepted rationals. Charge copying and
            // bounded comparison work before the map performs either operation.
            charge(meter, (residual.len() + 1) * 8192, 32 * 1024)?;
            let entry = residual
                .entry((rate.clone(), frequency.cloned()))
                .or_insert_with(|| [vec![BigRational::zero(); 32], vec![BigRational::zero(); 32]]);
            for (source, target) in [first, second].into_iter().zip(entry) {
                for (coefficient, accumulated) in source.iter().zip(target) {
                    bounded(coefficient, 65_536)?;
                    let value = if subtract {
                        accumulated.metered_sub(coefficient, meter)?
                    } else {
                        accumulated.metered_add(coefficient, meter)?
                    };
                    bounded(&value, 65_536)?;
                    *accumulated = value;
                }
            }
        }
    }
    if residual
        .values()
        .flatten()
        .flatten()
        .any(|value| !value.is_zero())
    {
        return Err(MatrixExponentialError::Verification(
            "complex fundamental block identity",
        ));
    }
    meter.checkpoint()?;
    Ok(())
}

fn verify_complex_blocks(
    fundamental: &[Vec<RationalLaplaceCertificate>],
    n: usize,
    meter: &mut impl BudgetMeter,
) -> Result<()> {
    if n > MAX_DIMENSION / 2
        || fundamental.len() != 2 * n
        || fundamental.iter().any(|row| row.len() != 2 * n)
    {
        return Err(MatrixExponentialError::Verification(
            "complex fundamental shape",
        ));
    }
    for row in 0..n {
        for column in 0..n {
            same_blocks(
                &fundamental[row][column],
                &fundamental[row + n][column + n],
                false,
                meter,
            )?;
            same_blocks(
                &fundamental[row][column + n],
                &fundamental[row + n][column],
                true,
                meter,
            )?;
        }
    }
    Ok(())
}

fn evaluate(
    coefficients: &[Vec<BigRational>],
    complex: bool,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<Vec<Vec<Expr>>> {
    let n = coefficients.len();
    if n == 0 {
        charge(verifier, 1, 64)?;
        return Ok(Vec::new());
    }
    charge(generator, n * 2 + 1, 512 * (n * 2 + 1))?;
    let forcing = vec![vec![BigRational::zero()]; n];
    let initial = vec![Expr::from_i64(0); n];
    // No source symbols exist in admitted Q(i) arithmetic.
    let time = Symbol::new("_fsym_matrix_exponential");
    let checked = metered_general_ode_system(
        coefficients,
        &time,
        &BigRational::zero(),
        &forcing,
        &initial,
        generator,
        verifier,
    )?;
    if complex {
        verify_complex_blocks(&checked.certificate().fundamental, n / 2, verifier)?;
    }
    let values = checked.fundamental_at(&BigRational::one(), verifier)?;
    if !complex {
        return Ok(values);
    }
    let half = n / 2;
    charge(verifier, n * n + 1, 512 * (n * n + 1))?;
    let mut rows = values.into_iter();
    let real: Vec<_> = rows.by_ref().take(half).collect();
    let imaginary: Vec<_> = rows.collect();
    Ok(real
        .into_iter()
        .zip(imaginary)
        .map(|(real, imaginary)| {
            real.into_iter()
                .zip(imaginary)
                .take(half)
                .map(|(real, imaginary)| {
                    if imaginary.is_zero() {
                        real
                    } else {
                        let imaginary = if imaginary.is_one() {
                            Expr::Const(Constant::I)
                        } else {
                            Expr::Mul(vec![Expr::Const(Constant::I), imaginary])
                        };
                        if real.is_zero() {
                            imaginary
                        } else {
                            Expr::Add(vec![real, imaginary])
                        }
                    }
                })
                .collect()
        })
        .collect())
}

fn compute<'a>(
    rows: usize,
    columns: usize,
    entries: impl Iterator<Item = ((usize, usize), &'a Expr)> + Clone,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<Vec<Vec<Expr>>> {
    admit(rows, columns, generator)?;
    let original = read_gaussian_rational_matrix(rows, columns, entries.clone(), generator)?;
    let (coefficients, complex) = realify(&original, generator)?;
    // Do not trust the generator's interpretation or coefficient snapshot.
    let source = read_gaussian_rational_matrix(rows, columns, entries, verifier)?;
    verify_realification(&source, &coefficients, complex, verifier)?;
    evaluate(&coefficients, complex, generator, verifier)
}

impl Matrix {
    /// Exact bounded Q(i) matrix exponential with checked ODE evidence.
    pub fn exp(&self) -> Result<Self> {
        self.metered_exp(&mut Unbounded, &mut Unbounded)
    }

    /// The same cumulative meters cover admission, the complete fundamental
    /// matrix, exact evaluation, result allocation and final publication.
    pub fn metered_exp(
        &self,
        generator: &mut impl BudgetMeter,
        verifier: &mut impl BudgetMeter,
    ) -> Result<Self> {
        let mut generation = Capped {
            inner: generator,
            used: [0; 3],
        };
        let mut verification = Capped {
            inner: verifier,
            used: [0; 3],
        };
        let n = self.rows();
        let values = compute(
            self.rows(),
            self.cols(),
            self.data()
                .iter()
                .enumerate()
                .map(|(index, value)| ((index / n.max(1), index % n.max(1)), value)),
            &mut generation,
            &mut verification,
        )?;
        charge(&mut verification, n * n + 1, 256 * (n * n + 1))?;
        let result = Matrix::new(n, n, values.into_iter().flatten().collect())?;
        generation.checkpoint()?;
        verification.checkpoint()?;
        Ok(result)
    }
}

impl SparseMatrix {
    /// Exact bounded Q(i) exponential; result fill remains explicitly bounded.
    pub fn exp(&self) -> Result<Self> {
        self.metered_exp(&mut Unbounded, &mut Unbounded)
    }

    pub fn metered_exp(
        &self,
        generator: &mut impl BudgetMeter,
        verifier: &mut impl BudgetMeter,
    ) -> Result<Self> {
        let mut generation = Capped {
            inner: generator,
            used: [0; 3],
        };
        let mut verification = Capped {
            inner: verifier,
            used: [0; 3],
        };
        let n = self.rows();
        let values = compute(
            self.rows(),
            self.cols(),
            self.entries()
                .iter()
                .map(|(&coordinate, value)| (coordinate, value)),
            &mut generation,
            &mut verification,
        )?;
        charge(&mut verification, n * n * 2 + 1, 1024 * (n * n + 1))?;
        let mut entries = BTreeMap::new();
        for (row, values) in values.into_iter().enumerate() {
            for (column, value) in values.into_iter().enumerate() {
                if !value.is_zero() {
                    entries.insert((row, column), value);
                }
            }
        }
        let result = SparseMatrix::new(n, n, entries)?;
        generation.checkpoint()?;
        verification.checkpoint()?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn block(cosine: &[i64], sine: &[i64]) -> RationalLaplaceCertificate {
        RationalLaplaceCertificate {
            blocks: vec![LaplaceBlock::Quadratic {
                rate: q(0),
                squared_frequency: q(1),
                cosine: cosine.iter().copied().map(q).collect(),
                sine: sine.iter().copied().map(q).collect(),
            }],
        }
    }

    #[test]
    fn realification_checker_rejects_sign_coordinate_shape_and_domain_mutations() {
        let cells: Vec<_> = ["1+2*I", "3+4*I", "5+6*I", "7+8*I"]
            .map(|source| fsym_core::parse(source).unwrap())
            .into();
        let original = read_gaussian_rational_matrix(
            2,
            2,
            cells
                .iter()
                .enumerate()
                .map(|(i, value)| ((i / 2, i % 2), value)),
            &mut Unbounded,
        )
        .unwrap();
        // Independently written fixture; do not obtain expectations from realify.
        let coefficients: Vec<Vec<_>> =
            [[1, 3, -2, -4], [5, 7, -6, -8], [2, 4, 1, 3], [6, 8, 5, 7]]
                .into_iter()
                .map(|row| row.into_iter().map(q).collect())
                .collect();
        verify_realification(&original, &coefficients, true, &mut Unbounded).unwrap();
        for (row, column, value) in [(0, 2, 2), (2, 1, 6), (3, 3, 5), (0, 1, 5)] {
            let mut forged = coefficients.clone();
            forged[row][column] = q(value);
            assert!(matches!(
                verify_realification(&original, &forged, true, &mut Unbounded),
                Err(MatrixExponentialError::Verification(_))
            ));
        }
        assert!(verify_realification(&original, &coefficients, false, &mut Unbounded).is_err());
        assert!(verify_realification(&original, &coefficients[..3], true, &mut Unbounded).is_err());
        let zero = read_gaussian_rational_matrix(0, 0, std::iter::empty(), &mut Unbounded).unwrap();
        verify_realification(&zero, &[], false, &mut Unbounded).unwrap();
    }

    #[test]
    fn block_checker_rejects_complete_function_corruption_invisible_at_zero() {
        let fundamental = vec![
            vec![block(&[1], &[0]), block(&[0], &[-1])],
            vec![block(&[0], &[1]), block(&[1], &[0])],
        ];
        verify_complex_blocks(&fundamental, 1, &mut Unbounded).unwrap();
        let mut forged = fundamental.clone();
        // t^2*cos(t) changes neither value nor derivative at zero.
        forged[0][0] = block(&[1, 0, 1], &[0]);
        assert!(matches!(
            verify_complex_blocks(&forged, 1, &mut Unbounded),
            Err(MatrixExponentialError::Verification(_))
        ));
        let mut forged = fundamental.clone();
        forged[0][1] = block(&[0], &[1]);
        assert!(verify_complex_blocks(&forged, 1, &mut Unbounded).is_err());
        let mut forged = fundamental;
        if let LaplaceBlock::Quadratic {
            squared_frequency, ..
        } = &mut forged[1][1].blocks[0]
        {
            *squared_frequency = q(2);
        }
        assert!(verify_complex_blocks(&forged, 1, &mut Unbounded).is_err());
    }

    #[test]
    fn block_checker_combines_duplicate_basis_keys_exactly() {
        let exponential = |coefficients: &[i64]| LaplaceBlock::Exponential {
            rate: q(2),
            coefficients: coefficients.iter().copied().map(q).collect(),
        };
        let left = RationalLaplaceCertificate {
            blocks: vec![exponential(&[1, 2]), exponential(&[2, -2])],
        };
        let right = RationalLaplaceCertificate {
            blocks: vec![exponential(&[3])],
        };
        same_blocks(&left, &right, false, &mut Unbounded).unwrap();
        assert!(same_blocks(&left, &right, true, &mut Unbounded).is_err());
        let negative = RationalLaplaceCertificate {
            blocks: vec![exponential(&[-3])],
        };
        same_blocks(&left, &negative, true, &mut Unbounded).unwrap();
    }
}
