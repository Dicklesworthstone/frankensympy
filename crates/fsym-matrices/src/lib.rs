//! # fsym-matrices
//!
//! Symbolic matrix operations, determinants, eigenvalues, matrix calculus, and decompositions.

#![forbid(unsafe_code)]

mod affine;
pub use affine::{
    AffineSolutionCandidate, RationalLinearSolution, VerifiedAffineSolution,
    verify_affine_solution_candidate,
};
pub mod sparse;
pub use sparse::*;
pub mod structured;
pub use structured::*;
mod determinant_blocks;
mod sparse_rref;
mod tridiagonal;
pub use sparse_rref::{
    MAX_SPARSE_AFFINE_PARAMETER_NAME_BYTES, MAX_SPARSE_AFFINE_PARAMETER_TOTAL_BYTES,
    SparseAffineSolutionCandidate, SparseDeterminantCandidate, SparseRrefCandidate,
    VerifiedSparseAffineSolution, VerifiedSparseDeterminant, VerifiedSparseRref,
    generate_sparse_determinant_candidate, generate_sparse_rref_candidate,
    verify_sparse_affine_solution_candidate, verify_sparse_determinant_candidate,
    verify_sparse_rref_candidate,
};
mod pseudoinverse;
pub use pseudoinverse::{
    GaussianAffineCandidate, GaussianCholeskyCandidate, GaussianLdlCandidate,
    GaussianLeastSquaresCandidate, GaussianLinearSystemCandidate, GaussianLuCandidate,
    GaussianQrCandidate, GaussianRrefCandidate, PolynomialAffineCandidate,
    PolynomialLinearSystemCandidate, PseudoinverseCertificate, VerifiedGaussianAffineSolution,
    VerifiedGaussianLeastSquaresFamily, VerifiedPolynomialAffineSolution,
    verify_pseudoinverse_certificate,
};
mod least_squares;
pub use least_squares::{
    LeastSquaresCandidate, VerifiedLeastSquaresFamily, verify_least_squares_candidate,
};
mod exponential;
pub use exponential::MatrixExponentialError;
mod minimal_polynomial;
pub use minimal_polynomial::{
    MAX_MINIMAL_POLYNOMIAL_DIMENSION, MinimalPolynomialCandidate, VerifiedMinimalPolynomial,
    verify_minimal_polynomial_candidate,
};
mod jordan;
pub use jordan::{
    MAX_RATIONAL_JORDAN_DIMENSION, RationalJordanBlock, RationalJordanCandidate,
    VerifiedRationalJordanDecomposition, verify_rational_jordan_candidate,
};
mod inertia;
pub use inertia::{RationalInertiaCandidate, VerifiedRationalInertia};
mod hermitian_inertia;
pub use hermitian_inertia::{
    HermitianInertiaCandidate, HermitianMatrixRef, VerifiedHermitianInertia,
    generate_hermitian_inertia_candidate, metered_hermitian_inertia,
    verify_hermitian_inertia_candidate,
};
mod normal_forms;
pub use normal_forms::{
    HermiteNormalFormCandidate, IntegerLinearCandidate, IntegerMatrixRef,
    IntegerModularInverseCandidate, IntegerModularSystemCandidate, SmithNormalFormCandidate,
    VerifiedHermiteNormalForm, VerifiedIntegerLinearSystem, VerifiedIntegerModularInverse,
    VerifiedIntegerModularSystem, VerifiedSmithNormalForm, generate_hermite_normal_form_candidate,
    generate_integer_linear_candidate, generate_integer_modular_inverse_candidate,
    generate_integer_modular_system_candidate, generate_smith_normal_form_candidate,
    metered_inverse_mod, metered_solve_integer, metered_solve_mod,
    verify_hermite_normal_form_candidate, verify_integer_linear_candidate,
    verify_integer_modular_inverse_candidate, verify_integer_modular_system_candidate,
    verify_smith_normal_form_candidate,
};

use fsym_core::algebraic::{AlgebraicNumber, count_real_roots_in_interval, sturm_sequence};
use fsym_core::ball::RealBall;
use fsym_core::{BigInt, BigRational, Expr, Symbol};
use fsym_polys::UnivariatePoly;
use fsym_polys::factorization::square_free_decomposition;
use fsym_simplify::simplify;
use fsym_solvers::{SolverError, solve_poly};
use num_traits::{One, Signed, Zero};
use serde::de::{IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use thiserror::Error;

const MATRIX_SCHEMA_VERSION: u32 = 1;
const MAX_MATRIX_ENTRIES: usize = 262_144;
const MAX_MATRIX_DIMENSION: usize = MAX_MATRIX_ENTRIES;
const MAX_DETERMINANT_DIMENSION: usize = 8;
const MAX_EXACT_DETERMINANT_OPS: u128 = 10_000_000;
const MAX_EXACT_DETERMINANT_COEFFICIENT_BITS: u64 = 65_536;
const MAX_EXACT_DETERMINANT_WORK_BITS: u64 = 16_777_216;
const MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION: usize = 32;
const MAX_MATRIX_MULTIPLICATION_OPS: u128 = 10_000_000;
const MAX_MATRIX_POLYNOMIAL_EVALUATION_OPS: u128 = 10_000_000;
const MAX_RREF_OPS: u128 = 10_000_000;
const MAX_NULLSPACE_BASIS_ENTRIES: usize = MAX_MATRIX_ENTRIES;
// floor(sqrt(MAX_NULLSPACE_BASIS_ENTRIES)): a full nullspace basis has at
// least `vectors * vectors` scalar entries because nullity <= column count.
const MAX_NULLSPACE_BASIS_VECTORS: usize = 512;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MatrixError {
    #[error("Dimension mismatch: cannot multiply {0}x{1} by {2}x{3}")]
    ShapeMismatch(usize, usize, usize, usize),
    #[error("Matrix must be square to compute determinant or inverse: shape is {0}x{1}")]
    NotSquare(usize, usize),
    #[error("Singular matrix cannot be inverted")]
    SingularMatrix,
    #[error("Matrix must be Hermitian.")]
    NotHermitian,
    #[error("Matrix must be positive-definite.")]
    NotPositiveDefinite,
    #[error("The linear system is inconsistent")]
    InconsistentLinearSystem,
    #[error("Invalid affine solution parameters: {0}")]
    InvalidAffineParameters(&'static str),
    #[error("Index out of bounds ({0}, {1}) for shape {2}x{3}")]
    OutOfBounds(usize, usize, usize, usize),
    #[error(
        "Characteristic polynomial has symbolic coefficients; exact eigenvalues require numeric entries"
    )]
    SymbolicCharacteristicPolynomial,
    #[error("Exact eigenvalues unsupported for characteristic polynomial degree {0}")]
    EigenvaluesUnsupportedDegree(usize),
    #[error("Underlying solver failure: {0}")]
    Solver(String),
    #[error("Matrix shape {0}x{1} overflows the addressable element count")]
    ShapeOverflow(usize, usize),
    #[error("Matrix shape {0}x{1} requires {2} entries, but storage contains {3}")]
    InvalidStorageLength(usize, usize, usize, usize),
    #[error("Matrix has {0} entries, exceeding the limit of {MAX_MATRIX_ENTRIES}")]
    EntryLimitExceeded(usize),
    #[error(
        "Sparse scalar multiplication cannot represent indeterminate products at implicit zero entries"
    )]
    SparseImplicitZeroIndeterminate,
    #[error("Matrix shape {0}x{1} has a dimension exceeding the limit of {MAX_MATRIX_DIMENSION}")]
    DimensionLimitExceeded(usize, usize),
    #[error("Matrix operation exceeds a supported resource bound: {0}")]
    ResourceLimit(String),
    #[error("Matrix operation cancelled")]
    Cancelled,
    #[error("A symbolic pivot or determinant may be zero; an unconditional result is unsafe")]
    SymbolicZeroUndetermined,
    #[error("Exact matrix division by zero")]
    DivisionByZero,
    #[error("Matrix certificate verification currently supports exact rational entries only")]
    UnsupportedCertificateDomain,
    #[error("Integer matrix normal forms require literal integer entries")]
    UnsupportedIntegerDomain,
    #[error("Invalid modular matrix modulus: {0}")]
    InvalidModulus(&'static str),
    #[error("Metered determinant computation supports exact rational entries only")]
    UnsupportedDeterminantDomain,
    #[error("Exact matrix arithmetic invariant failed: {0}")]
    ArithmeticInvariantViolation(&'static str),
    #[error("Matrix certificate rejected: {0}")]
    InvalidCertificate(String),
    #[error("Invalid polynomial for matrix evaluation: {0}")]
    InvalidPolynomial(String),
    #[error("LU certificate matrix P is not a 0/1 permutation matrix")]
    InvalidPermutationMatrix,
}

/// Numeric value of an expression when it is fully constant.
fn numeric_value(entry: &Expr) -> Option<BigRational> {
    match entry {
        Expr::Integer(i) => Some(BigRational::from_integer(i.clone())),
        Expr::Rational(r) => Some(r.clone()),
        _ => None,
    }
}

/// Canonical expression for an exact rational: integers stay integers.
fn from_rational(r: BigRational) -> Expr {
    if r.is_integer() {
        Expr::Integer(r.to_integer())
    } else {
        Expr::Rational(r)
    }
}

fn determinant_meter_error(error: fsym_budget::MeterError) -> MatrixError {
    match error {
        fsym_budget::MeterError::Cancelled => MatrixError::Cancelled,
        fsym_budget::MeterError::Budget(error) => MatrixError::ResourceLimit(error.to_string()),
    }
}

fn determinant_rational_error(error: fsym_core::arith::RationalArithmeticError) -> MatrixError {
    use fsym_core::arith::RationalArithmeticError;
    match error {
        RationalArithmeticError::Meter(error) => determinant_meter_error(error),
        RationalArithmeticError::InvariantViolation(message) => {
            MatrixError::ArithmeticInvariantViolation(message)
        }
        RationalArithmeticError::DivisionByZero => {
            MatrixError::ArithmeticInvariantViolation("zero determinant denominator")
        }
        error => MatrixError::ResourceLimit(error.to_string()),
    }
}

fn determinant_check_bits(bits: u64) -> Result<(), MatrixError> {
    if bits > MAX_EXACT_DETERMINANT_COEFFICIENT_BITS {
        return Err(MatrixError::ResourceLimit(format!(
            "exact determinant coefficient exceeds {MAX_EXACT_DETERMINANT_COEFFICIENT_BITS} bits"
        )));
    }
    Ok(())
}

fn determinant_clone<M: fsym_budget::BudgetMeter>(
    value: &BigInt,
    meter: &mut M,
) -> Result<BigInt, MatrixError> {
    meter.checkpoint().map_err(determinant_meter_error)?;
    meter
        .charge_batch(&[
            (
                fsym_budget::Dimension::MemoryBytes,
                value.limb_count().max(1).saturating_mul(8),
            ),
            (fsym_budget::Dimension::AllocationCount, 1),
        ])
        .map_err(determinant_meter_error)?;
    Ok(value.clone())
}

fn determinant_product<M: fsym_budget::BudgetMeter>(
    left: &BigInt,
    right: &BigInt,
    meter: &mut M,
) -> Result<BigInt, MatrixError> {
    // Bound the temporary product before allocation, including products
    // subsequently cancelled by an exact Bareiss division.
    if !left.is_zero() && !right.is_zero() {
        determinant_check_bits(left.bits().saturating_add(right.bits()))?;
    }
    fsym_core::arith::metered_mul(left, right, meter).map_err(determinant_meter_error)
}

fn determinant_quotient<M: fsym_budget::BudgetMeter>(
    numerator: &BigInt,
    denominator: &BigInt,
    meter: &mut M,
) -> Result<BigInt, MatrixError> {
    fsym_core::arith::metered_exact_div(numerator, denominator, meter)
        .map_err(determinant_meter_error)?
        .ok_or(MatrixError::ArithmeticInvariantViolation(
            "a required integer determinant quotient was not exact",
        ))
}

fn determinant_work_bits(current: u64, removed: u64, added: u64) -> Result<u64, MatrixError> {
    let total = current
        .checked_sub(removed)
        .and_then(|value| value.checked_add(added))
        .ok_or(MatrixError::ArithmeticInvariantViolation(
            "determinant coefficient accounting overflowed",
        ))?;
    if total > MAX_EXACT_DETERMINANT_WORK_BITS {
        return Err(MatrixError::ResourceLimit(format!(
            "exact determinant work matrix exceeds {MAX_EXACT_DETERMINANT_WORK_BITS} coefficient bits"
        )));
    }
    Ok(total)
}

fn determinant_entry_parts<'a>(
    entry: &'a Expr,
    one: &'a BigInt,
) -> Result<(&'a BigInt, &'a BigInt), MatrixError> {
    match entry {
        Expr::Integer(value) => Ok((value, one)),
        Expr::Rational(value) => Ok((value.numer(), value.denom())),
        _ => Err(MatrixError::UnsupportedDeterminantDomain),
    }
}

fn is_perfect_square(n: &BigInt) -> Option<BigInt> {
    let root = n.sqrt()?;
    if &root * &root == *n {
        Some(root)
    } else {
        None
    }
}

fn perfect_square_root(r: &BigRational) -> Option<BigRational> {
    Some(BigRational::new(
        is_perfect_square(r.numer())?,
        is_perfect_square(r.denom())?,
    ))
}

fn check_nullspace_basis_size(columns: usize, vectors: usize) -> Result<usize, MatrixError> {
    let entries = columns.checked_mul(vectors).ok_or_else(|| {
        MatrixError::ResourceLimit("nullspace basis entry count overflowed".to_string())
    })?;
    if entries > MAX_NULLSPACE_BASIS_ENTRIES || vectors > MAX_NULLSPACE_BASIS_VECTORS {
        return Err(MatrixError::ResourceLimit(format!(
            "nullspace basis exceeds the limits of {MAX_NULLSPACE_BASIS_ENTRIES} aggregate entries and {MAX_NULLSPACE_BASIS_VECTORS} vectors"
        )));
    }
    Ok(entries)
}

/// Folds provably numeric subexpressions into canonical form: sums,
/// products, and square roots of perfect-square rationals collapse;
/// everything else survives unchanged as an exact expression.
fn exact_fold(expr: &Expr) -> Expr {
    match expr {
        Expr::Add(terms) => {
            let mut sum = BigRational::zero();
            let mut rest: Vec<Expr> = Vec::new();
            for t in terms {
                let folded = exact_fold(t);
                match numeric_value(&folded) {
                    Some(v) => sum += v,
                    None => rest.push(folded),
                }
            }
            if rest.is_empty() {
                from_rational(sum)
            } else {
                if sum != BigRational::zero() {
                    rest.push(from_rational(sum));
                }
                if rest.len() == 1 {
                    rest.pop().unwrap()
                } else {
                    fsym_core::canonicalize_add_args(&mut rest);
                    Expr::Add(rest)
                }
            }
        }
        Expr::Mul(factors) => {
            let mut product = BigRational::one();
            let mut rest: Vec<Expr> = Vec::new();
            for f in factors {
                let folded = exact_fold(f);
                match numeric_value(&folded) {
                    Some(v) => product *= v,
                    None => rest.push(folded),
                }
            }
            if rest.is_empty() || product.is_zero() {
                from_rational(product)
            } else {
                if product != BigRational::one() {
                    rest.insert(0, from_rational(product));
                }
                if rest.len() == 1 {
                    rest.pop().unwrap()
                } else {
                    Expr::Mul(rest)
                }
            }
        }
        Expr::Pow(base, exponent) => {
            let b = exact_fold(base);
            let e = exact_fold(exponent);
            match (numeric_value(&b), &e) {
                (Some(v), Expr::Rational(half))
                    if half.numer() == &BigInt::from(1) && half.denom() == &BigInt::from(2) =>
                {
                    match perfect_square_root(&v) {
                        Some(root) => from_rational(root),
                        None => Expr::Pow(
                            std::sync::Arc::new(from_rational(v)),
                            std::sync::Arc::new(Expr::Rational(half.clone())),
                        ),
                    }
                }
                (Some(v), Expr::Integer(n)) => {
                    let exp = i64::try_from(n.clone()).ok();
                    match exp {
                        Some(k) if (0..=64).contains(&k) => match v.pow(k as i32) {
                            Ok(power) => from_rational(power),
                            Err(_) => Expr::Pow(
                                std::sync::Arc::new(from_rational(v)),
                                std::sync::Arc::new(Expr::Integer(n.clone())),
                            ),
                        },
                        Some(-1) => match v.pow(-1) {
                            Ok(power) => from_rational(power),
                            Err(_) => Expr::Pow(
                                std::sync::Arc::new(from_rational(v)),
                                std::sync::Arc::new(Expr::Integer(n.clone())),
                            ),
                        },
                        _ => Expr::Pow(
                            std::sync::Arc::new(from_rational(v)),
                            std::sync::Arc::new(Expr::Integer(n.clone())),
                        ),
                    }
                }
                _ => Expr::Pow(std::sync::Arc::new(b), std::sync::Arc::new(e)),
            }
        }
        other => other.clone(),
    }
}

/// 2D Symbolic Matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<Expr>,
}

#[derive(Serialize)]
struct MatrixWireRef<'a> {
    schema_version: u32,
    rows: usize,
    cols: usize,
    data: &'a [Expr],
}

struct BoundedExprVec(Vec<Expr>);

impl<'de> Deserialize<'de> for BoundedExprVec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BoundedExprVecVisitor;

        impl<'de> Visitor<'de> for BoundedExprVecVisitor {
            type Value = BoundedExprVec;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "an expression sequence with at most {MAX_MATRIX_ENTRIES} entries"
                )
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let hinted = sequence.size_hint().unwrap_or(0);
                if hinted > MAX_MATRIX_ENTRIES {
                    return Err(serde::de::Error::custom(format!(
                        "matrix data exceeds the entry limit of {MAX_MATRIX_ENTRIES}"
                    )));
                }
                let mut data = Vec::with_capacity(hinted.min(MAX_MATRIX_ENTRIES));
                loop {
                    if data.len() == MAX_MATRIX_ENTRIES {
                        if sequence.next_element::<IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "matrix data exceeds the entry limit of {MAX_MATRIX_ENTRIES}"
                            )));
                        }
                        break;
                    }
                    let Some(entry) = sequence.next_element()? else {
                        break;
                    };
                    data.push(entry);
                }
                Ok(BoundedExprVec(data))
            }
        }

        deserializer.deserialize_seq(BoundedExprVecVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MatrixWire {
    schema_version: u32,
    rows: usize,
    cols: usize,
    data: BoundedExprVec,
}

impl Serialize for Matrix {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.validate_shape().map_err(serde::ser::Error::custom)?;
        MatrixWireRef {
            schema_version: MATRIX_SCHEMA_VERSION,
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Matrix {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = MatrixWire::deserialize(deserializer)?;
        if wire.schema_version != MATRIX_SCHEMA_VERSION {
            return Err(serde::de::Error::custom(format!(
                "unsupported matrix schema version {}",
                wire.schema_version
            )));
        }
        Self::new(wire.rows, wire.cols, wire.data.0).map_err(serde::de::Error::custom)
    }
}

impl Matrix {
    fn checked_element_count(rows: usize, cols: usize) -> Result<usize, MatrixError> {
        let entries = rows
            .checked_mul(cols)
            .ok_or(MatrixError::ShapeOverflow(rows, cols))?;
        if entries > MAX_MATRIX_ENTRIES {
            return Err(MatrixError::EntryLimitExceeded(entries));
        }
        // A product bound alone does not constrain a zero-area shape: `0 x usize::MAX`
        // contains no entries but can still drive effectively unbounded dimension loops.
        if rows > MAX_MATRIX_DIMENSION || cols > MAX_MATRIX_DIMENSION {
            return Err(MatrixError::DimensionLimitExceeded(rows, cols));
        }
        Ok(entries)
    }

    fn validate_shape(&self) -> Result<(), MatrixError> {
        let expected = Self::checked_element_count(self.rows, self.cols)?;
        if self.data.len() != expected {
            return Err(MatrixError::InvalidStorageLength(
                self.rows,
                self.cols,
                expected,
                self.data.len(),
            ));
        }
        Ok(())
    }

    fn validate_certificate_domain(&self) -> Result<(), MatrixError> {
        self.validate_shape()?;
        if self
            .data
            .iter()
            .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
        {
            return Err(MatrixError::UnsupportedCertificateDomain);
        }
        Ok(())
    }

    fn charge_matrix_storage<M: fsym_budget::BudgetMeter>(
        meter: &mut M,
        entries: usize,
    ) -> Result<(), MatrixError> {
        if entries == 0 {
            return Ok(());
        }
        let bytes = entries
            .checked_mul(std::mem::size_of::<Expr>())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| {
                MatrixError::ResourceLimit(
                    "matrix storage charge exceeds the supported u64 range".to_string(),
                )
            })?;
        meter
            .charge_batch(&[
                (fsym_budget::Dimension::MemoryBytes, bytes),
                (fsym_budget::Dimension::AllocationCount, 1),
            ])
            .map_err(|error| MatrixError::ResourceLimit(error.to_string()))
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Flat row-major entries.
    pub fn data(&self) -> &[Expr] {
        &self.data
    }

    /// Create a new matrix with shape `(rows, cols)` and flat elements.
    pub fn new(rows: usize, cols: usize, data: Vec<Expr>) -> Result<Self, MatrixError> {
        let expected = Self::checked_element_count(rows, cols)?;
        if data.len() != expected {
            return Err(MatrixError::InvalidStorageLength(
                rows,
                cols,
                expected,
                data.len(),
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// Create an identity matrix of size N x N.
    pub fn eye(n: usize) -> Result<Self, MatrixError> {
        let entries = Self::checked_element_count(n, n)?;
        let mut data = Vec::with_capacity(entries);
        for r in 0..n {
            for c in 0..n {
                if r == c {
                    data.push(Expr::from_i64(1));
                } else {
                    data.push(Expr::from_i64(0));
                }
            }
        }
        Self::new(n, n, data)
    }

    /// Create a zero matrix of size `rows x cols`.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, MatrixError> {
        let entries = Self::checked_element_count(rows, cols)?;
        Self::new(rows, cols, vec![Expr::from_i64(0); entries])
    }

    /// Create a diagonal matrix of size N x N from the given diagonal entries.
    pub fn diag(entries: Vec<Expr>) -> Result<Self, MatrixError> {
        let n = entries.len();
        let total = Self::checked_element_count(n, n)?;
        let mut data = Vec::with_capacity(total);
        for (r, entry) in entries.into_iter().enumerate() {
            for c in 0..n {
                if r == c {
                    data.push(entry.clone());
                } else {
                    data.push(Expr::from_i64(0));
                }
            }
        }
        Self::new(n, n, data)
    }

    /// Checks if this matrix is symmetric ($A = A^T$).
    pub fn is_symmetric(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in 0..r {
                if self.data[r * self.cols + c] != self.data[c * self.cols + r] {
                    return false;
                }
            }
        }
        true
    }

    /// Checks if this matrix is skew-symmetric ($A^T = -A$).
    pub fn is_skew_symmetric(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in 0..self.cols {
                let elem_rc = &self.data[r * self.cols + c];
                let elem_cr = &self.data[c * self.cols + r];
                let sum = simplify(&Expr::Add(vec![elem_rc.clone(), elem_cr.clone()]));
                if !sum.is_zero() {
                    return false;
                }
            }
        }
        true
    }

    /// Checks if this matrix is a diagonal matrix (all non-diagonal entries are zero).
    pub fn is_diagonal(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in 0..self.cols {
                if r != c && !self.data[r * self.cols + c].is_zero() {
                    return false;
                }
            }
        }
        true
    }

    /// Checks if this matrix is upper triangular (all entries below main diagonal are zero).
    pub fn is_upper_triangular(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in 0..r {
                if !self.data[r * self.cols + c].is_zero() {
                    return false;
                }
            }
        }
        true
    }

    /// Checks if this matrix is lower triangular (all entries above main diagonal are zero).
    pub fn is_lower_triangular(&self) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            for c in (r + 1)..self.cols {
                if !self.data[r * self.cols + c].is_zero() {
                    return false;
                }
            }
        }
        true
    }

    /// Get element at (row, col).
    pub fn get(&self, r: usize, c: usize) -> Result<&Expr, MatrixError> {
        if r >= self.rows || c >= self.cols {
            return Err(MatrixError::OutOfBounds(r, c, self.rows, self.cols));
        }
        Ok(&self.data[r * self.cols + c])
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for c in 0..self.cols {
            for r in 0..self.rows {
                data.push(self.data[r * self.cols + c].clone());
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    /// Matrix trace: sum of diagonal elements.
    pub fn trace(&self) -> Result<Expr, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if self.rows == 0 {
            return Ok(Expr::from_i64(0));
        }
        let mut diag = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            diag.push(self.data[i * self.cols + i].clone());
        }
        Ok(simplify(&Expr::Add(diag)))
    }

    /// Matrix addition: self + other.
    pub fn add(&self, other: &Self) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        other.validate_shape()?;
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixError::ShapeMismatch(
                self.rows, self.cols, other.rows, other.cols,
            ));
        }
        let total = self.data.len();
        let mut data = Vec::with_capacity(total);
        for i in 0..total {
            data.push(simplify(&(self.data[i].clone() + other.data[i].clone())));
        }
        Self::new(self.rows, self.cols, data)
    }

    /// Matrix subtraction: self - other.
    pub fn sub(&self, other: &Self) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        other.validate_shape()?;
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixError::ShapeMismatch(
                self.rows, self.cols, other.rows, other.cols,
            ));
        }
        let total = self.data.len();
        let mut data = Vec::with_capacity(total);
        for i in 0..total {
            data.push(simplify(&(self.data[i].clone() - other.data[i].clone())));
        }
        Self::new(self.rows, self.cols, data)
    }

    /// Scalar multiplication: scalar * self.
    pub fn scalar_mul(&self, scalar: &Expr) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        let total = self.data.len();
        let mut data = Vec::with_capacity(total);
        for entry in &self.data {
            data.push(simplify(&(scalar.clone() * entry.clone())));
        }
        Self::new(self.rows, self.cols, data)
    }

    /// Hadamard (elementwise) product: self .* other.
    pub fn hadamard(&self, other: &Self) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        other.validate_shape()?;
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixError::ShapeMismatch(
                self.rows, self.cols, other.rows, other.cols,
            ));
        }
        let total = self.data.len();
        let mut data = Vec::with_capacity(total);
        for i in 0..total {
            data.push(simplify(&(self.data[i].clone() * other.data[i].clone())));
        }
        Self::new(self.rows, self.cols, data)
    }

    /// Matrix multiplication: self * other.
    pub fn matmul(&self, other: &Self) -> Result<Self, MatrixError> {
        let mut meter = fsym_budget::Unbounded;
        self.matmul_with_meter(other, &mut meter)
    }

    fn matmul_with_meter<M: fsym_budget::BudgetMeter>(
        &self,
        other: &Self,
        meter: &mut M,
    ) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        other.validate_shape()?;
        if self.cols != other.rows {
            return Err(MatrixError::ShapeMismatch(
                self.rows, self.cols, other.rows, other.cols,
            ));
        }
        let result_entries = Self::checked_element_count(self.rows, other.cols)?;
        let operation_count = (self.rows as u128)
            .checked_mul(self.cols as u128)
            .and_then(|value| value.checked_mul(other.cols as u128))
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| {
                MatrixError::ResourceLimit(
                    "matrix multiplication operation count overflowed".to_string(),
                )
            })?;
        if operation_count > MAX_MATRIX_MULTIPLICATION_OPS {
            return Err(MatrixError::ResourceLimit(format!(
                "matrix multiplication exceeds the operation limit of {MAX_MATRIX_MULTIPLICATION_OPS}"
            )));
        }
        meter
            .checkpoint()
            .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
        Self::charge_matrix_storage(meter, result_entries)?;
        let per_entry_work = u64::try_from(self.cols)
            .ok()
            .and_then(|inner| inner.checked_mul(2))
            .ok_or_else(|| {
                MatrixError::ResourceLimit(
                    "matrix per-entry operation count exceeds u64".to_string(),
                )
            })?;
        let mut result_data = Vec::with_capacity(result_entries);
        for r in 0..self.rows {
            meter
                .checkpoint()
                .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
            for c in 0..other.cols {
                if per_entry_work != 0 {
                    meter
                        .charge(fsym_budget::Dimension::ComputeSteps, per_entry_work)
                        .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
                }
                let mut acc = Expr::from_i64(0);
                for k in 0..self.cols {
                    let a = &self.data[r * self.cols + k];
                    let b = &other.data[k * other.cols + c];
                    acc = Self::exact_add(&acc, &Self::exact_mul(a, b));
                }
                result_data.push(acc);
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            data: result_data,
        })
    }

    /// Kronecker product $A \otimes B$.
    ///
    /// For an $m \times n$ matrix $A$ and a $p \times q$ matrix $B$,
    /// produces an $(m \cdot p) \times (n \cdot q)$ block matrix where
    /// block $(i, j)$ is $a_{ij} B$.
    pub fn kron(&self, other: &Self) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        other.validate_shape()?;
        let out_rows = self
            .rows
            .checked_mul(other.rows)
            .ok_or(MatrixError::ShapeOverflow(self.rows, other.rows))?;
        let out_cols = self
            .cols
            .checked_mul(other.cols)
            .ok_or(MatrixError::ShapeOverflow(self.cols, other.cols))?;
        let total = Self::checked_element_count(out_rows, out_cols)?;

        let mut data = Vec::with_capacity(total);
        for r_a in 0..self.rows {
            for r_b in 0..other.rows {
                for c_a in 0..self.cols {
                    let a_elem = self.get(r_a, c_a)?;
                    for c_b in 0..other.cols {
                        let b_elem = other.get(r_b, c_b)?;
                        let prod = simplify(&(a_elem.clone() * b_elem.clone()));
                        data.push(prod);
                    }
                }
            }
        }
        Matrix::new(out_rows, out_cols, data)
    }

    /// Determinant computation for a square matrix.
    ///
    /// Exact integer/rational matrices use row-denominator clearing followed
    /// by fraction-free Bareiss elimination. Closed Gaussian-rational sources
    /// use independently checked LU through dimension32 with cumulative work
    /// limits. Larger matrices over Q[x] use checked determinant specializations
    /// with band recurrences or exact polynomial interpolation. Bounded
    /// multivariate Q(i) polynomial matrices use characteristic coefficients
    /// checked independently by division-free Berkowitz recursion.
    /// Other symbolic matrices retain bounded Laplace expansion, which makes
    /// no unproved symbolic pivot decision.
    pub fn det(&self) -> Result<Expr, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if self
            .data
            .iter()
            .all(|entry| matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
        {
            return self.metered_det(&mut fsym_budget::Unbounded);
        }
        // Select the closed exact domain from original syntax before doing
        // arithmetic. Admitted poles, budget failures and coefficient growth
        // are terminal; they cannot retry through a simplifying expansion.
        if self.has_gaussian_rational_syntax_with_meter(&mut fsym_budget::Unbounded)? {
            return self.metered_gaussian_det(&mut fsym_budget::Unbounded);
        }
        if self.rows > MAX_DETERMINANT_DIMENSION
            && let Some(det) = self.univariate_polynomial_det()?
        {
            return Ok(det);
        }
        if self.rows <= MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION
            && self.has_polynomial_rhs_syntax_with_meter(&mut fsym_budget::Unbounded)?
        {
            return self.metered_polynomial_det(&mut fsym_budget::Unbounded);
        }
        if self.rows > MAX_DETERMINANT_DIMENSION {
            return Err(MatrixError::ResourceLimit(format!(
                "Laplace determinant expansion supports dimensions up to {MAX_DETERMINANT_DIMENSION}"
            )));
        }
        match self.rows {
            0 => Ok(Expr::from_i64(1)),
            1 => Ok(self.data[0].clone()),
            2 => {
                // ad - bc
                let a = &self.data[0];
                let b = &self.data[1];
                let c = &self.data[2];
                let d = &self.data[3];
                Ok(simplify(&(a.clone() * d.clone() - b.clone() * c.clone())))
            }
            n => {
                // Laplace expansion along row 0
                let mut terms = Vec::new();
                for c in 0..n {
                    let elem = &self.data[c];
                    if elem.is_zero() {
                        continue;
                    }
                    let sub = self.minor_matrix(0, c)?;
                    let sub_det = sub.det()?;
                    let sign = if c % 2 == 0 { 1 } else { -1 };
                    terms.push(Expr::from_i64(sign) * elem.clone() * sub_det);
                }
                Ok(simplify(
                    &terms.into_iter().fold(Expr::from_i64(0), |acc, t| acc + t),
                ))
            }
        }
    }

    /// Exact-rational determinant with caller-owned budgets and cancellation.
    ///
    /// Exact zero rectangles split the source into contiguous block triangular
    /// factors. If these contiguous blocks exceed the work limit, strongly
    /// connected components expose smaller blocks hidden by the input ordering.
    /// Each diagonal block uses the same Bareiss kernel, with the
    /// operation bound applied to the sum of the block costs. If those
    /// blocks still exceed the bound, a sufficiently narrow original band
    /// is evaluated by sparse pivoted LU with a checked decomposition.
    /// Row least-common denominators produce an integer matrix; every Bareiss
    /// quotient must divide exactly, and the final determinant is divided by
    /// the product of the row scales. Arithmetic uses the metered integer
    /// reference lanes, with safe points inside multiplication/division/GCD
    /// as well as at matrix boundaries. Operation, coefficient, and aggregate
    /// work-matrix bounds apply even to an unbounded caller. Symbolic entries
    /// are refused here; [`Self::det`] retains their bounded expansion lane.
    ///
    /// This returns an exact computation, not a mathematical certificate.
    pub fn metered_det<M: fsym_budget::BudgetMeter>(
        &self,
        meter: &mut M,
    ) -> Result<Expr, MatrixError> {
        use fsym_budget::Dimension;

        meter.checkpoint().map_err(determinant_meter_error)?;
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        let n = self.rows;
        if n == 0 {
            let result = Expr::from_i64(1);
            meter.checkpoint().map_err(determinant_meter_error)?;
            return Ok(result);
        }

        let one = BigInt::one();
        let mut input_bits = 0u64;
        // An entry (r,c) crosses every cut k in [min(r,c), max(r,c)).
        // Prefix maxima therefore recognize an all-zero upper-right or
        // lower-left rectangle at every cut during a single scan of the source.
        meter
            .charge_batch(&[
                (Dimension::MemoryBytes, (n * 3 * size_of::<usize>()) as u64),
                (Dimension::AllocationCount, 2),
            ])
            .map_err(determinant_meter_error)?;
        let mut reach = vec![(0usize, 0usize); n];
        let (mut lower_bandwidth, mut upper_bandwidth) = (0, 0);
        for (index, entry) in self.data.iter().enumerate() {
            meter.checkpoint().map_err(determinant_meter_error)?;
            meter
                .charge(Dimension::ComputeSteps, 1)
                .map_err(determinant_meter_error)?;
            let (numerator, denominator) = determinant_entry_parts(entry, &one)?;
            determinant_check_bits(numerator.bits())?;
            determinant_check_bits(denominator.bits())?;
            input_bits = determinant_work_bits(
                input_bits,
                0,
                numerator.bits().saturating_add(denominator.bits()),
            )?;
            if !numerator.is_zero() {
                let (row, col) = (index / n, index % n);
                if row < col {
                    upper_bandwidth = upper_bandwidth.max(col - row);
                    reach[row].0 = reach[row].0.max(col);
                } else if col < row {
                    lower_bandwidth = lower_bandwidth.max(row - col);
                    reach[col].1 = reach[col].1.max(row);
                }
            }
        }

        let mut ends = Vec::with_capacity(n);
        let (mut above, mut below, mut start, mut operations) = (0, 0, 0, 0u128);
        for (i, (right, down)) in reach.into_iter().enumerate() {
            meter.checkpoint().map_err(determinant_meter_error)?;
            meter
                .charge(Dimension::ComputeSteps, 1)
                .map_err(determinant_meter_error)?;
            above = above.max(right);
            below = below.max(down);
            if above <= i || below <= i {
                let end = i + 1;
                operations += 4 * ((end - start) as u128).pow(3);
                ends.push(end);
                start = end;
            }
        }
        // The cheap contiguous cuts may miss every block after a simultaneous
        // permutation. Refine the partition before rejecting the source.
        let axes = if operations > MAX_EXACT_DETERMINANT_OPS {
            let (permutation, block_ends) = self.determinant_blocks(meter)?;
            let mut start = 0;
            let mut refined_operations = 0;
            for &end in &block_ends {
                refined_operations += 4 * ((end - start) as u128).pow(3);
                start = end;
            }
            if refined_operations > MAX_EXACT_DETERMINANT_OPS {
                // A pivot in the lower band may widen the upper factor by
                // that lower bandwidth. Use the combined width for routing;
                // the LU kernel meters actual fill and verifies P*A = L*U.
                let width = 1 + lower_bandwidth + upper_bandwidth;
                if 4 * n as u128 * (width as u128).pow(2) <= MAX_EXACT_DETERMINANT_OPS {
                    return self.banded_rational_det(lower_bandwidth, upper_bandwidth, meter);
                }
                return Err(MatrixError::ResourceLimit(format!(
                    "exact determinant exceeds the operation limit of {MAX_EXACT_DETERMINANT_OPS}"
                )));
            }
            ends = block_ends;
            Some(permutation)
        } else {
            None
        };
        let mut product = BigRational::one();
        let mut start = 0;
        for end in ends {
            meter.checkpoint().map_err(determinant_meter_error)?;
            let factor = match &axes {
                Some(order) => self.bareiss_block_det(order[start..end].iter().copied(), meter)?,
                None => self.bareiss_block_det(start..end, meter)?,
            };
            if product.is_one() || factor.is_zero() {
                product = factor;
            } else if !factor.is_one() {
                determinant_check_bits(product.numer().bits() + factor.numer().bits())?;
                determinant_check_bits(product.denom().bits() + factor.denom().bits())?;
                product = product
                    .metered_mul(&factor, meter)
                    .map_err(determinant_rational_error)?;
            }
            if product.is_zero() {
                break;
            }
            start = end;
        }
        let result = if product.is_integer() {
            Expr::Integer(determinant_clone(product.numer(), meter)?)
        } else {
            Expr::Rational(product)
        };
        meter.checkpoint().map_err(determinant_meter_error)?;
        Ok(result)
    }

    fn bareiss_block_det<M: fsym_budget::BudgetMeter>(
        &self,
        axes: impl ExactSizeIterator<Item = usize> + Clone,
        meter: &mut M,
    ) -> Result<BigRational, MatrixError> {
        use fsym_budget::Dimension;
        use fsym_core::arith::{metered_gcd, metered_subtract};

        let n = axes.len();
        let one = BigInt::one();
        if n == 1 {
            let index = axes
                .clone()
                .next()
                .ok_or(MatrixError::ArithmeticInvariantViolation(
                    "singleton determinant block has no axis",
                ))?;
            let (p, q) = determinant_entry_parts(&self.data[index * self.cols + index], &one)?;
            if q.is_one() {
                return Ok(BigRational::from_integer(determinant_clone(p, meter)?));
            }
            return BigRational::metered_new(p, q, meter).map_err(determinant_rational_error);
        }
        let entries = n * n;
        let storage_bytes = entries
            .checked_mul(std::mem::size_of::<BigInt>())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| {
                MatrixError::ResourceLimit("determinant storage bound overflowed".to_string())
            })?;
        meter
            .charge_batch(&[
                (Dimension::MemoryBytes, storage_bytes),
                (Dimension::AllocationCount, 1),
            ])
            .map_err(determinant_meter_error)?;
        let mut work = Vec::new();
        work.try_reserve_exact(entries).map_err(|_| {
            MatrixError::ResourceLimit("determinant work-matrix allocation refused".to_string())
        })?;
        let mut work_bits = 0u64;
        let mut scale_product = BigInt::one();
        for row_index in axes.clone() {
            let row = &self.data[row_index * self.cols..(row_index + 1) * self.cols];
            let mut scale = BigInt::one();
            for col in axes.clone() {
                meter.checkpoint().map_err(determinant_meter_error)?;
                let (_, denominator) = determinant_entry_parts(&row[col], &one)?;
                if denominator.is_one() {
                    continue;
                }
                let gcd =
                    metered_gcd(&scale, denominator, meter).map_err(determinant_meter_error)?;
                let factor = determinant_quotient(denominator, &gcd, meter)?;
                scale = determinant_product(&scale, &factor, meter)?;
            }
            scale_product = determinant_product(&scale_product, &scale, meter)?;
            for col in axes.clone() {
                let (numerator, denominator) = determinant_entry_parts(&row[col], &one)?;
                let value = if scale.is_one() {
                    determinant_clone(numerator, meter)?
                } else {
                    let factor = determinant_quotient(&scale, denominator, meter)?;
                    determinant_product(numerator, &factor, meter)?
                };
                work_bits = determinant_work_bits(work_bits, 0, value.bits())?;
                work.push(value);
            }
        }

        let mut previous_pivot = BigInt::one();
        let mut negate = false;
        for col in 0..n.saturating_sub(1) {
            let mut pivot_row = None;
            for row in col..n {
                meter.checkpoint().map_err(determinant_meter_error)?;
                meter
                    .charge(Dimension::ComputeSteps, 1)
                    .map_err(determinant_meter_error)?;
                if !work[row * n + col].is_zero() {
                    pivot_row = Some(row);
                    break;
                }
            }
            let Some(pivot_row) = pivot_row else {
                return Ok(BigRational::zero());
            };
            if pivot_row != col {
                for j in 0..n {
                    meter.checkpoint().map_err(determinant_meter_error)?;
                    meter
                        .charge(Dimension::ComputeSteps, 1)
                        .map_err(determinant_meter_error)?;
                    work.swap(pivot_row * n + j, col * n + j);
                }
                negate = !negate;
            }
            let pivot = determinant_clone(&work[col * n + col], meter)?;
            for row in (col + 1)..n {
                for j in (col + 1)..n {
                    let index = row * n + j;
                    let left = determinant_product(&pivot, &work[index], meter)?;
                    let right =
                        determinant_product(&work[row * n + col], &work[col * n + j], meter)?;
                    determinant_check_bits(left.bits().max(right.bits()).saturating_add(1))?;
                    let numerator =
                        metered_subtract(&left, &right, meter).map_err(determinant_meter_error)?;
                    let value = if previous_pivot.is_one() {
                        numerator
                    } else {
                        determinant_quotient(&numerator, &previous_pivot, meter)?
                    };
                    work_bits = determinant_work_bits(work_bits, work[index].bits(), value.bits())?;
                    work[index] = value;
                }
                let index = row * n + col;
                work_bits = determinant_work_bits(work_bits, work[index].bits(), 0)?;
                work[index] = BigInt::zero();
            }
            previous_pivot = pivot;
        }

        let determinant = work.pop().ok_or(MatrixError::ArithmeticInvariantViolation(
            "a nonempty determinant work matrix became empty",
        ))?;
        let determinant = if negate { -determinant } else { determinant };
        if scale_product.is_one() {
            Ok(BigRational::from_integer(determinant))
        } else {
            BigRational::metered_new(&determinant, &scale_product, meter)
                .map_err(determinant_rational_error)
        }
    }

    /// Extract submatrix by removing given row and col.
    pub fn minor_matrix(&self, rem_r: usize, rem_c: usize) -> Result<Self, MatrixError> {
        if rem_r >= self.rows || rem_c >= self.cols {
            return Err(MatrixError::OutOfBounds(rem_r, rem_c, self.rows, self.cols));
        }
        let mut new_data = Vec::with_capacity((self.rows - 1) * (self.cols - 1));
        for r in 0..self.rows {
            if r == rem_r {
                continue;
            }
            for c in 0..self.cols {
                if c == rem_c {
                    continue;
                }
                new_data.push(self.data[r * self.cols + c].clone());
            }
        }
        Ok(Self {
            rows: self.rows - 1,
            cols: self.cols - 1,
            data: new_data,
        })
    }

    /// Numeric value of an entry when it is fully constant.
    fn numeric(entry: &Expr) -> Option<BigRational> {
        match entry {
            Expr::Integer(i) => Some(BigRational::from_integer(i.clone())),
            Expr::Rational(r) => Some(r.clone()),
            _ => None,
        }
    }

    /// Exact `a * b`, folding to a number when both sides are numeric.
    pub(crate) fn exact_mul(a: &Expr, b: &Expr) -> Expr {
        match (Self::numeric(a), Self::numeric(b)) {
            (Some(x), Some(y)) => from_rational(x * y),
            _ => simplify(&(a.clone() * b.clone())),
        }
    }

    /// Exact `a - b`, folding to a number when both sides are numeric.
    pub(crate) fn exact_sub(a: &Expr, b: &Expr) -> Expr {
        match (Self::numeric(a), Self::numeric(b)) {
            (Some(x), Some(y)) => from_rational(x - y),
            _ => simplify(&(a.clone() - b.clone())),
        }
    }

    /// Exact `a / b` when the divisor is provably nonzero.
    pub(crate) fn exact_div(a: &Expr, b: &Expr) -> Result<Expr, MatrixError> {
        match (Self::numeric(a), Self::numeric(b)) {
            (Some(x), Some(y)) if !y.is_zero() => Ok(from_rational(x / y)),
            (_, Some(y)) if y.is_zero() => Err(MatrixError::DivisionByZero),
            // Multiply by the exact reciprocal through canonical Mul
            // construction: a raw Mul(a, Pow(1/2, -1)) survived simplify
            // unfolded and leaked non-canonical entries out of rref.
            (_, Some(y)) => Ok(simplify(
                &(a.clone() * from_rational(BigRational::one() / y)),
            )),
            (_, None) => Err(MatrixError::SymbolicZeroUndetermined),
        }
    }

    /// Exact `a + b`, folding to a number when both sides are numeric.
    pub(crate) fn exact_add(a: &Expr, b: &Expr) -> Expr {
        match (Self::numeric(a), Self::numeric(b)) {
            (Some(x), Some(y)) => from_rational(x + y),
            _ => simplify(&(a.clone() + b.clone())),
        }
    }

    /// Returns the entry scaled by `factor`, simplified.
    fn scaled_entry(factor: Expr, entry: &Expr) -> Expr {
        Self::exact_mul(&factor, entry)
    }

    /// Cofactor C(i, j) = (-1)^(i+j) * minor(i, j).
    pub fn cofactor(&self, i: usize, j: usize) -> Result<Expr, MatrixError> {
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if i >= self.rows || j >= self.cols {
            return Err(MatrixError::OutOfBounds(i, j, self.rows, self.cols));
        }
        let sign = if (i + j).is_multiple_of(2) { 1 } else { -1 };
        let minor = self.minor_matrix(i, j)?.det()?;
        Ok(Self::scaled_entry(Expr::from_i64(sign), &minor))
    }

    /// Computes the adjugate matrix (classical adjoint, transpose of the cofactor matrix): `adj(A)`.
    ///
    /// The adjugate satisfies `A * adj(A) = det(A) * I` for all square matrices.
    pub fn adjugate(&self) -> Result<Self, MatrixError> {
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        let mut data = Vec::with_capacity(Self::checked_element_count(self.rows, self.cols)?);
        for r in 0..self.rows {
            for c in 0..self.cols {
                // Adjugate is the transpose of the cofactor matrix.
                data.push(self.cofactor(c, r)?);
            }
        }
        Self::new(self.rows, self.cols, data)
    }

    /// Computes the matrix power `self^n` for a square matrix using binary exponentiation.
    pub fn pow(&self, mut n: usize) -> Result<Self, MatrixError> {
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if n == 0 {
            return Self::eye(self.rows);
        }
        if n == 1 {
            return Ok(self.clone());
        }
        let mut base = self.clone();
        let mut result = Self::eye(self.rows)?;
        while n > 0 {
            if n % 2 == 1 {
                result = result.matmul(&base)?;
            }
            if n > 1 {
                base = base.matmul(&base)?;
            }
            n /= 2;
        }
        Ok(result)
    }

    /// Computes the squared Frobenius norm of the matrix: `\sum_{i,j} |A_{i,j}|^2`.
    pub fn frobenius_norm_squared(&self) -> Result<Expr, MatrixError> {
        self.validate_shape()?;
        let mut sq_terms = Vec::with_capacity(self.data.len());
        for entry in &self.data {
            // Matrix entries need not be real. Squaring the entry itself
            // gives -1 for I and can cancel positive contributions. Preserve
            // an unevaluated modulus when its exact value is not known.
            let magnitude =
                fsym_core::elementary::eval_function("Abs", std::slice::from_ref(entry))
                    .unwrap_or_else(|| Expr::Function("Abs".to_string(), vec![entry.clone()]));
            sq_terms.push(fsym_core::elementary::eval_pow(
                magnitude,
                Expr::from_i64(2),
            ));
        }
        Ok(simplify(&Expr::Add(sq_terms)))
    }

    /// Multiplicative inverse by exact row reduction for rational matrices.
    /// Closed Gaussian-rational sources use independent two-sided checks;
    /// bounded polynomial sources use an independently checked inverse witness.
    /// Other symbolic matrices retain the bounded adjugate path.
    ///
    /// Singularity must be decided exactly. Symbolic determinants are
    /// refused because an unconditional inverse would be invalid when the
    /// determinant specializes to zero.
    pub fn inverse(&self) -> Result<Self, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if self
            .data
            .iter()
            .all(|entry| matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
        {
            let inverse = self.solve(&Self::eye(self.rows)?)?;
            verify_inverse_certificate(
                self,
                &InverseCertificate {
                    inverse: inverse.clone(),
                },
            )?;
            return Ok(inverse);
        }
        if self.has_gaussian_rational_syntax_with_meter(&mut fsym_budget::Unbounded)? {
            return self.metered_gaussian_inverse(&mut fsym_budget::Unbounded);
        }
        if self.has_polynomial_rhs_syntax_with_meter(&mut fsym_budget::Unbounded)? {
            return self.metered_polynomial_unit_inverse(&mut fsym_budget::Unbounded);
        }
        let det = self.det()?;
        match Self::numeric(&det) {
            Some(value) if value.is_zero() => return Err(MatrixError::SingularMatrix),
            Some(_) => {}
            None => return Err(MatrixError::SymbolicZeroUndetermined),
        }
        let adj = self.adjugate()?;
        let mut data = Vec::with_capacity(adj.data.len());
        for entry in &adj.data {
            data.push(Self::exact_div(entry, &det)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Rank via exact row reduction. A pivot whose zero status depends on a
    /// symbolic specialization is refused rather than guessed nonzero.
    pub fn rank(&self) -> Result<usize, MatrixError> {
        Ok(self.rref()?.1.len())
    }

    /// Coefficients of `det(λI − A)` in descending powers of `λ`.
    ///
    /// Symbolic polynomial and Gaussian sources use independently checked,
    /// bounded exact coefficients over Q(i). Other sources retain
    /// Faddeev–LeVerrier: division by the loop index stays inside exact rationals.
    pub fn char_poly(&self) -> Result<Vec<Expr>, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        let n = self.rows;
        if n > MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION {
            return Err(MatrixError::ResourceLimit(format!(
                "characteristic polynomial supports dimensions up to {MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION}"
            )));
        }
        if !self
            .data
            .iter()
            .all(|entry| matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
            && self.has_polynomial_rhs_syntax_with_meter(&mut fsym_budget::Unbounded)?
        {
            return self.metered_polynomial_charpoly(&mut fsym_budget::Unbounded);
        }
        // M starts as the identity; coefficients collected descending
        // (c_n first), reversed by callers that need ascending order.
        let mut m = Matrix::eye(n)?;
        let mut coeffs: Vec<Expr> = vec![Expr::from_i64(1)]; // c_n = 1
        for k in 1..=n {
            m = self.matmul(&m)?;
            let trace = m.trace()?;
            let signed_k = i64::try_from(k).map_err(|_| {
                MatrixError::ResourceLimit("matrix dimension exceeds i64".to_string())
            })?;
            let k_expr = Expr::from_i64(signed_k);
            let c_k = Self::exact_mul(&Expr::from_i64(-1), &Self::exact_div(&trace, &k_expr)?);
            coeffs.push(c_k.clone());
            // M += c_k * I
            for i in 0..n {
                let idx = i * n + i;
                m.data[idx] = Self::exact_add(&m.data[idx], &c_k);
            }
        }
        Ok(coeffs)
    }

    /// Evaluates a polynomial $P(A) = \sum_{k=0}^d c_k A^k$ on this square matrix using Horner's method.
    pub fn eval_poly(&self, poly: &UnivariatePoly) -> Result<Matrix, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        poly.validate_shape()
            .map_err(|error| MatrixError::InvalidPolynomial(error.to_string()))?;
        let n = self.rows;
        if n == 0 {
            return Matrix::new(0, 0, Vec::new());
        }
        if poly.is_zero() {
            return Matrix::zeros(n, n);
        }
        let d = poly.coeffs.len() - 1;
        let matrix_multiply_ops = (n as u128)
            .checked_mul(n as u128)
            .and_then(|value| value.checked_mul(n as u128))
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| {
                MatrixError::ResourceLimit(
                    "matrix polynomial operation count overflowed".to_string(),
                )
            })?;
        let total_ops = matrix_multiply_ops
            .checked_add(n as u128)
            .and_then(|per_coefficient| per_coefficient.checked_mul(d as u128))
            .and_then(|horner_ops| horner_ops.checked_add(n as u128))
            .ok_or_else(|| {
                MatrixError::ResourceLimit(
                    "matrix polynomial operation count overflowed".to_string(),
                )
            })?;
        if total_ops > MAX_MATRIX_POLYNOMIAL_EVALUATION_OPS {
            return Err(MatrixError::ResourceLimit(format!(
                "matrix polynomial evaluation requires {total_ops} scalar operations, exceeding the limit of {MAX_MATRIX_POLYNOMIAL_EVALUATION_OPS}"
            )));
        }
        // Horner's method: start with c_d * I
        let mut res = Matrix::eye(n)?;
        let c_lead = from_rational(poly.coeffs[d].clone());
        for i in 0..n {
            res.data[i * n + i] = c_lead.clone();
        }
        for k in (0..d).rev() {
            res = res.matmul(self)?;
            let c_k = from_rational(poly.coeffs[k].clone());
            for i in 0..n {
                let idx = i * n + i;
                res.data[idx] = Self::exact_add(&res.data[idx], &c_k);
            }
        }
        Ok(res)
    }

    /// Computes the characteristic polynomial as a [`UnivariatePoly`] over $\mathbb{Q}[\lambda]$.
    pub fn char_poly_as_poly(&self, lambda_sym: &str) -> Result<UnivariatePoly, MatrixError> {
        let coeffs = self.char_poly()?;
        let mut rationals = Vec::with_capacity(coeffs.len());
        for c in coeffs.iter().rev() {
            match c {
                Expr::Integer(i) => rationals.push(BigRational::from_integer(i.clone())),
                Expr::Rational(r) => rationals.push(r.clone()),
                _ => return Err(MatrixError::SymbolicCharacteristicPolynomial),
            }
        }
        let gen_sym = Symbol::new(lambda_sym);
        Ok(UnivariatePoly::new(gen_sym, rationals))
    }

    /// Computes the characteristic polynomial and validates its certificate.
    pub fn char_poly_with_certificate(
        &self,
        lambda_sym: &str,
    ) -> Result<CharpolyCertificate, MatrixError> {
        let poly = self.char_poly_as_poly(lambda_sym)?;
        let cert = CharpolyCertificate { poly };
        verify_charpoly_certificate(self, &cert)?;
        Ok(cert)
    }

    /// Computes certified real eigenvalues using square-free decomposition and Sturm root isolation.
    ///
    /// Returns an [`EigenvalueCertificate`] containing the verified characteristic polynomial,
    /// certified real roots as [`AlgebraicNumber`]s, algebraic multiplicities, and root counts.
    pub fn eigenvalues_with_sturm_certificate(
        &self,
        lambda_sym: &str,
    ) -> Result<EigenvalueCertificate, MatrixError> {
        let charpoly = self.char_poly_as_poly(lambda_sym)?;
        let charpoly_cert = CharpolyCertificate {
            poly: charpoly.clone(),
        };
        verify_charpoly_certificate(self, &charpoly_cert)?;

        let sqf = square_free_decomposition(&charpoly)
            .map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;

        let mut all_eigenvalues: Vec<CertifiedEigenvalue> = Vec::new();
        let mut total_algebraic_multiplicity = 0;

        for factor in &sqf.factors {
            let deg = factor.poly.degree().unwrap_or(0);
            if deg == 0 {
                continue;
            }
            let factor_roots = isolate_real_roots_sturm(&factor.poly)?;
            for root in factor_roots {
                total_algebraic_multiplicity += factor.multiplicity;
                all_eigenvalues.push(CertifiedEigenvalue {
                    root,
                    multiplicity: factor.multiplicity,
                });
            }
        }

        // Pairwise refine any overlapping isolating balls until all balls are strictly disjoint
        for i in 0..all_eigenvalues.len() {
            for j in (i + 1)..all_eigenvalues.len() {
                const MAX_REFINE: usize = 100;
                let mut steps = 0;
                while !(all_eigenvalues[i].root.isolating_ball().upper()
                    < all_eigenvalues[j].root.isolating_ball().lower()
                    || all_eigenvalues[j].root.isolating_ball().upper()
                        < all_eigenvalues[i].root.isolating_ball().lower())
                {
                    all_eigenvalues[i].root.refine_step();
                    all_eigenvalues[j].root.refine_step();
                    steps += 1;
                    if steps > MAX_REFINE {
                        return Err(MatrixError::ResourceLimit(
                            "failed to separate eigenvalue isolating balls".to_string(),
                        ));
                    }
                }
            }
        }

        // Sort eigenvalues by lower bound of their now-disjoint isolating balls
        all_eigenvalues.sort_by(|a, b| {
            a.root
                .isolating_ball()
                .lower()
                .cmp(&b.root.isolating_ball().lower())
        });

        let total_real_roots = all_eigenvalues.len();
        let cert = EigenvalueCertificate {
            charpoly,
            eigenvalues: all_eigenvalues,
            total_real_roots,
            total_algebraic_multiplicity,
        };

        verify_eigenvalue_certificate(self, &cert)?;
        Ok(cert)
    }

    /// Eigenvalues as exact expressions when decidable.
    ///
    /// The degree-one/two lane normalizes exact rational and radical forms.
    /// Larger rational matrices use a reference-checked characteristic
    /// polynomial and complete factorization over Q, retaining algebraic
    /// multiplicities. If any factor's roots cannot all be expressed by the
    /// exact solver, the entire spectrum is refused. Characteristic-polynomial
    /// dimension and coefficient-growth limits apply.
    pub fn eigenvalues(&self) -> Result<Vec<Expr>, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        if self.rows == 0 {
            return Ok(Vec::new());
        }
        if self.rows > 2 {
            if self.rows > MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION {
                return Err(MatrixError::ResourceLimit(format!(
                    "characteristic polynomial supports dimensions up to {MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION}"
                )));
            }
            // Preflight the original entries before characteristic-polynomial
            // arithmetic. In particular, symbolic or undefined expressions
            // cannot disappear through cancellation and enter this exact lane.
            let mut input_bits = 0u64;
            for entry in &self.data {
                let bits = match entry {
                    Expr::Integer(value) => value.bits().max(1),
                    Expr::Rational(value) => value
                        .numer()
                        .bits()
                        .max(1)
                        .saturating_add(value.denom().bits()),
                    _ => return Err(MatrixError::SymbolicCharacteristicPolynomial),
                };
                input_bits = input_bits.saturating_add(bits);
                if input_bits > MAX_EXACT_DETERMINANT_COEFFICIENT_BITS {
                    return Err(MatrixError::ResourceLimit(
                        "exact eigenvalue input exceeds 65536 coefficient bits".into(),
                    ));
                }
            }
            let polynomial = self.char_poly_with_certificate("lambda")?.poly;
            let roots =
                fsym_solvers::univariate::poly_roots(&polynomial).map_err(|error| match error {
                    SolverError::UnsupportedDegree(degree) => {
                        MatrixError::EigenvaluesUnsupportedDegree(degree)
                    }
                    other => MatrixError::Solver(other.to_string()),
                })?;
            let mut spectrum = Vec::with_capacity(self.rows);
            for (root, multiplicity) in roots {
                if multiplicity == 0 || multiplicity > self.rows - spectrum.len() {
                    return Err(MatrixError::ArithmeticInvariantViolation(
                        "eigenvalue multiplicities exceed the characteristic degree",
                    ));
                }
                spectrum.extend(std::iter::repeat_n(root, multiplicity));
            }
            if spectrum.len() != self.rows {
                return Err(MatrixError::ArithmeticInvariantViolation(
                    "exact root solver returned an incomplete spectrum",
                ));
            }
            return Ok(fsym_solvers::univariate::sort_roots(spectrum));
        }
        let poly = self.char_poly_as_poly("lambda")?;
        match poly.degree() {
            None | Some(0) => Err(MatrixError::SingularMatrix),
            Some(d) if d > 2 => Err(MatrixError::EigenvaluesUnsupportedDegree(d)),
            Some(_) => {
                let roots = solve_poly(&poly).map_err(|err| match err {
                    SolverError::UnsupportedDegree(d) => {
                        MatrixError::EigenvaluesUnsupportedDegree(d)
                    }
                    other => MatrixError::Solver(other.to_string()),
                })?;
                let mut folded: Vec<Expr> = roots.iter().map(exact_fold).collect();
                // Rational roots already arrive in exact ascending order.
                // For this monic characteristic polynomial, the remaining
                // quadratic pair arrives as plus/minus; expose minus/plus.
                // The generator's exact branch contract is independent of
                // expression printing and binary64 approximations.
                if roots.len() == 2 && roots.iter().all(|root| numeric_value(root).is_none()) {
                    folded.reverse();
                }
                Ok(folded)
            }
        }
    }
    fn select_numeric_pivot(
        work: &[Expr],
        rows: usize,
        cols: usize,
        first_row: usize,
        col: usize,
    ) -> Result<Option<usize>, MatrixError> {
        let mut saw_symbolic_candidate = false;
        for row in first_row..rows {
            let entry = &work[row * cols + col];
            match Self::numeric(entry) {
                Some(value) if !value.is_zero() => return Ok(Some(row)),
                Some(_) => {}
                None if entry.is_zero() => {}
                None => saw_symbolic_candidate = true,
            }
        }
        if saw_symbolic_candidate {
            Err(MatrixError::SymbolicZeroUndetermined)
        } else {
            Ok(None)
        }
    }

    /// Computes the Reduced Row Echelon Form (RREF) and returns `(rref_matrix, pivot_columns)`.
    pub fn rref(&self) -> Result<(Matrix, Vec<usize>), MatrixError> {
        let mut meter = fsym_budget::Unbounded;
        if self
            .data
            .iter()
            .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
            && self.has_gaussian_rational_syntax_with_meter(&mut meter)?
        {
            return self.metered_gaussian_rref(&mut meter);
        }
        self.rref_with_meter(&mut meter)
    }

    fn rref_with_meter<M: fsym_budget::BudgetMeter>(
        &self,
        meter: &mut M,
    ) -> Result<(Matrix, Vec<usize>), MatrixError> {
        self.validate_shape()?;
        let operation_bound = (self.rows as u128)
            .checked_mul(self.cols as u128)
            .and_then(|value| value.checked_mul(self.cols as u128))
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| {
                MatrixError::ResourceLimit("RREF operation bound overflowed".to_string())
            })?;
        if operation_bound > MAX_RREF_OPS {
            return Err(MatrixError::ResourceLimit(format!(
                "RREF exceeds the operation limit of {MAX_RREF_OPS}"
            )));
        }
        meter
            .checkpoint()
            .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
        Self::charge_matrix_storage(meter, self.data.len())?;
        let mut work = self.data.clone();
        let (rows, cols) = (self.rows, self.cols);
        let at = |r: usize, c: usize| r * cols + c;
        let mut pivot_row = 0;
        let mut pivot_cols = Vec::new();

        for col in 0..cols {
            meter
                .checkpoint()
                .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
            if pivot_row >= rows {
                break;
            }
            let search_work = u64::try_from(rows - pivot_row).map_err(|_| {
                MatrixError::ResourceLimit("matrix row count exceeds u64".to_string())
            })?;
            if search_work != 0 {
                meter
                    .charge(fsym_budget::Dimension::ComputeSteps, search_work)
                    .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
            }
            let pivot = Self::select_numeric_pivot(&work, rows, cols, pivot_row, col)?;
            let Some(pivot) = pivot else {
                continue;
            };
            if pivot != pivot_row {
                let swap_work = u64::try_from(cols).map_err(|_| {
                    MatrixError::ResourceLimit("matrix column count exceeds u64".to_string())
                })?;
                if swap_work != 0 {
                    meter
                        .charge(fsym_budget::Dimension::ComputeSteps, swap_work)
                        .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
                }
                for c in 0..cols {
                    work.swap(at(pivot_row, c), at(pivot, c));
                }
            }
            // Scale pivot row so pivot element is 1
            let pivot_val = work[at(pivot_row, col)].clone();
            let row_work = u64::try_from(cols).map_err(|_| {
                MatrixError::ResourceLimit("matrix column count exceeds u64".to_string())
            })?;
            let elimination_work = row_work.checked_mul(2).ok_or_else(|| {
                MatrixError::ResourceLimit("RREF row operation count exceeds u64".to_string())
            })?;
            if row_work != 0 {
                meter
                    .charge(fsym_budget::Dimension::ComputeSteps, row_work)
                    .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
            }
            for c in 0..cols {
                work[at(pivot_row, c)] = Self::exact_div(&work[at(pivot_row, c)], &pivot_val)?;
            }

            // Eliminate all other rows in this column (both above and below)
            for r in 0..rows {
                if r == pivot_row || work[at(r, col)].is_zero() {
                    continue;
                }
                meter
                    .checkpoint()
                    .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
                if elimination_work != 0 {
                    meter
                        .charge(fsym_budget::Dimension::ComputeSteps, elimination_work)
                        .map_err(|error| MatrixError::ResourceLimit(error.to_string()))?;
                }
                let factor = work[at(r, col)].clone();
                for c in 0..cols {
                    let term = Self::exact_mul(&factor, &work[at(pivot_row, c)]);
                    work[at(r, c)] = Self::exact_sub(&work[at(r, c)], &term);
                }
            }

            pivot_cols.push(col);
            pivot_row += 1;
        }

        Ok((Matrix::new(rows, cols, work)?, pivot_cols))
    }

    /// Computes basis vectors spanning the nullspace (kernel) of this matrix: $A \cdot v = 0$.
    pub fn nullspace(&self) -> Result<Vec<Matrix>, MatrixError> {
        let mut meter = fsym_budget::Unbounded;
        if self
            .data
            .iter()
            .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
            && self.has_gaussian_rational_syntax_with_meter(&mut meter)?
        {
            return self.metered_gaussian_nullspace(&mut meter);
        }
        let (rref_mat, pivot_cols) = self.rref()?;
        let n_cols = self.cols;
        let pivot_set: std::collections::HashSet<usize> = pivot_cols.iter().cloned().collect();
        let free_cols: Vec<usize> = (0..n_cols).filter(|c| !pivot_set.contains(c)).collect();
        check_nullspace_basis_size(n_cols, free_cols.len())?;

        let mut basis = Vec::with_capacity(free_cols.len());
        for &free_col in &free_cols {
            let mut vec_data = vec![Expr::from_i64(0); n_cols];
            vec_data[free_col] = Expr::from_i64(1);
            for (pivot_row_idx, &pivot_col) in pivot_cols.iter().enumerate() {
                let entry = rref_mat.get(pivot_row_idx, free_col)?;
                let neg_entry = Self::exact_mul(&Expr::from_i64(-1), entry);
                vec_data[pivot_col] = neg_entry;
            }
            basis.push(Matrix::new(n_cols, 1, vec_data)?);
        }
        Ok(basis)
    }

    /// Computes the exact Jacobian matrix for a system of expressions: $J_{i, j} = \frac{\partial f_i}{\partial x_j}$.
    pub fn jacobian(exprs: &[Expr], vars: &[Symbol]) -> Result<Matrix, MatrixError> {
        let rows = exprs.len();
        let cols = vars.len();
        let mut data = Vec::with_capacity(Self::checked_element_count(rows, cols)?);
        for expr in exprs {
            for var in vars {
                let d = fsym_calculus::diff(expr, var);
                data.push(simplify(&d));
            }
        }
        Matrix::new(rows, cols, data)
    }

    /// Convert dense matrix to sparse matrix representation.
    pub fn to_sparse(&self) -> Result<SparseMatrix, MatrixError> {
        self.validate_shape()?;
        let mut entries = std::collections::BTreeMap::new();
        for r in 0..self.rows {
            for c in 0..self.cols {
                let elem = &self.data[r * self.cols + c];
                if !elem.is_zero() {
                    entries.insert((r, c), elem.clone());
                }
            }
        }
        SparseMatrix::new(self.rows, self.cols, entries)
    }

    /// Metered matrix multiplication with cancellation checkpoint and step charging.
    pub fn metered_matmul<M: fsym_budget::BudgetMeter>(
        &self,
        other: &Self,
        meter: &mut M,
    ) -> Result<Self, MatrixError> {
        self.matmul_with_meter(other, meter)
    }

    /// Metered RREF computation with cancellation checkpoint and step charging.
    pub fn metered_rref<M: fsym_budget::BudgetMeter>(
        &self,
        meter: &mut M,
    ) -> Result<(Self, Vec<usize>), MatrixError> {
        self.rref_with_meter(meter)
    }

    /// Exact-rational LU decomposition with partial row pivoting: $P \cdot A = L \cdot U$.
    pub fn lu(&self) -> Result<LuCertificate, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        let n = self.rows;
        let mut p_mat = Matrix::eye(n)?;
        let mut l_mat = Matrix::eye(n)?;
        let mut u_mat = self.clone();

        let at = |r: usize, c: usize| r * n + c;

        for k in 0..n {
            let pivot_row = Self::select_numeric_pivot(&u_mat.data, n, n, k, k)?;
            let Some(p_idx) = pivot_row else {
                continue;
            };
            if p_idx != k {
                for c in 0..n {
                    u_mat.data.swap(at(k, c), at(p_idx, c));
                    p_mat.data.swap(at(k, c), at(p_idx, c));
                }
                for c in 0..k {
                    l_mat.data.swap(at(k, c), at(p_idx, c));
                }
            }
            let pivot_val = u_mat.data[at(k, k)].clone();
            if pivot_val.is_zero() {
                continue;
            }
            for i in (k + 1)..n {
                let entry_i_k = u_mat.data[at(i, k)].clone();
                if entry_i_k.is_zero() {
                    continue;
                }
                let factor = Self::exact_div(&entry_i_k, &pivot_val)?;
                l_mat.data[at(i, k)] = factor.clone();
                for j in k..n {
                    let prod = Self::exact_mul(&factor, &u_mat.data[at(k, j)]);
                    u_mat.data[at(i, j)] = Self::exact_sub(&u_mat.data[at(i, j)], &prod);
                }
            }
        }

        let cert = LuCertificate {
            p: p_mat,
            l: l_mat,
            u: u_mat,
        };
        verify_lu_certificate(self, &cert)?;
        Ok(cert)
    }

    /// Solves an exact-rational, Gaussian-rational or bounded polynomial system
    /// $A \cdot X = B$ uniquely.
    ///
    /// Rectangular systems use independently checked complete affine outcomes
    /// for every right-hand side. That lane admits at most 128 equations,
    /// unknowns, and right-hand sides, with shared aggregate work/storage caps.
    /// Square systems retain the established row-reduction lane and its bounds.
    /// Polynomial right-hand sides over Q(i) use the bounded coefficient-wise
    /// reference checker, with at most 32 axes and eight typed coordinates.
    /// Square polynomial coefficient matrices use constant-unit full pivoting
    /// with a bounded adjugate fallback for nonzero constant determinants.
    /// An independent left-inverse and residual check accepts the solution;
    /// no parameter-dependent denominator is assumed nonzero.
    pub fn solve(&self, b: &Matrix) -> Result<Matrix, MatrixError> {
        self.validate_shape()?;
        b.validate_shape()?;
        if self
            .data
            .iter()
            .chain(&b.data)
            .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
        {
            if !self.has_gaussian_rational_syntax_with_meter(&mut fsym_budget::Unbounded)?
                && self.has_polynomial_rhs_syntax_with_meter(&mut fsym_budget::Unbounded)?
            {
                return self.metered_polynomial_unit_solve(b, &mut fsym_budget::Unbounded);
            }
            if !b.has_gaussian_rational_syntax_with_meter(&mut fsym_budget::Unbounded)?
                && b.has_polynomial_rhs_syntax_with_meter(&mut fsym_budget::Unbounded)?
                && self.has_gaussian_rational_syntax_with_meter(&mut fsym_budget::Unbounded)?
            {
                return self.metered_polynomial_solve(b, &mut fsym_budget::Unbounded);
            }
            return self.metered_gaussian_solve(b, &mut fsym_budget::Unbounded);
        }
        if self.rows != self.cols {
            return self.solve_rectangular_unique(b);
        }
        if self.rows != b.rows {
            return Err(MatrixError::ShapeMismatch(
                self.rows, self.cols, b.rows, b.cols,
            ));
        }
        let n = self.rows;
        let m = b.cols;
        // Build augmented matrix [A | B] of shape n x (n + m)
        let augmented_cols = n.checked_add(m).ok_or_else(|| {
            MatrixError::ResourceLimit("augmented matrix column count overflowed".to_string())
        })?;
        let augmented_entries = Self::checked_element_count(n, augmented_cols)?;
        let mut aug_data = Vec::with_capacity(augmented_entries);
        for r in 0..n {
            for c in 0..n {
                aug_data.push(self.get(r, c)?.clone());
            }
            for c in 0..m {
                aug_data.push(b.get(r, c)?.clone());
            }
        }
        let aug_mat = Matrix::new(n, augmented_cols, aug_data)?;
        let (rref_aug, pivot_cols) = aug_mat.rref()?;
        if pivot_cols.len() < n || pivot_cols.iter().any(|&c| c >= n) {
            return Err(MatrixError::SingularMatrix);
        }
        // Extract solution X of shape n x m from right columns
        let solution_entries = Self::checked_element_count(n, m)?;
        let mut x_data = Vec::with_capacity(solution_entries);
        for r in 0..n {
            for c in 0..m {
                x_data.push(rref_aug.get(r, n + c)?.clone());
            }
        }
        let sol = Matrix::new(n, m, x_data)?;
        let cert = LinearSystemCertificate {
            solution: sol.clone(),
        };
        verify_linear_system_certificate(self, b, &cert)?;
        Ok(sol)
    }

    /// Returns the unique exact least-squares solution for full column rank.
    /// Gaussian-rational inputs use the Hermitian normal equations and a
    /// bounded independently checked rank witness. Original nonliteral cells
    /// are admitted before any product can erase their domains.
    pub fn solve_least_squares(&self, b: &Matrix) -> Result<Matrix, MatrixError> {
        self.validate_shape()?;
        b.validate_shape()?;
        if self
            .data
            .iter()
            .chain(&b.data)
            .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
        {
            return self.metered_gaussian_solve_least_squares(b, &mut fsym_budget::Unbounded);
        }
        let at = self.transpose();
        let ata = at.matmul(self)?;
        let atb = at.matmul(b)?;
        ata.solve(&atb)
    }

    /// Exact-rational QR decomposition with orthogonal columns via Modified Gram-Schmidt: $A = Q \cdot R$.
    ///
    /// For an $m \times n$ matrix $A$ with linearly independent columns ($m \ge n$), computes:
    /// - $Q$ ($m \times n$) whose columns are mutually orthogonal: $Q^T \cdot Q = D$ (diagonal with non-zero entries).
    /// - $R$ ($n \times n$) which is unit upper-triangular with $R_{j, j} = 1$.
    pub fn qr(&self) -> Result<QrCertificate, MatrixError> {
        self.validate_certificate_domain()?;
        let (m, n) = (self.rows, self.cols);
        if m < n {
            return Err(MatrixError::ShapeMismatch(m, n, n, n));
        }

        // Initialize column vectors v_j from A
        let mut v = Vec::with_capacity(n);
        for c in 0..n {
            let mut col_vec = Vec::with_capacity(m);
            for r in 0..m {
                col_vec.push(self.get(r, c)?.clone());
            }
            v.push(col_vec);
        }

        let mut r_data = vec![Expr::from_i64(0); n * n];
        let at_r = |r: usize, c: usize| r * n + c;

        for j in 0..n {
            r_data[at_r(j, j)] = Expr::from_i64(1);
            // Compute norm squared <v_j, v_j>
            let mut norm_sq = Expr::from_i64(0);
            for val in &v[j] {
                let term = Self::exact_mul(val, val);
                norm_sq = Self::exact_add(&norm_sq, &term);
            }
            if norm_sq.is_zero() {
                return Err(MatrixError::SingularMatrix);
            }

            for k in (j + 1)..n {
                // Compute inner product <v_j, A_k>
                let mut dot = Expr::from_i64(0);
                for (i, v_j_i) in v[j].iter().enumerate() {
                    let a_i_k = self.get(i, k)?;
                    let term = Self::exact_mul(v_j_i, a_i_k);
                    dot = Self::exact_add(&dot, &term);
                }
                let proj = Self::exact_div(&dot, &norm_sq)?;
                r_data[at_r(j, k)] = proj.clone();

                // Subtract projection from v_k: v_k -= proj * v_j
                let (left, right) = v.split_at_mut(k);
                for (v_k_i, v_j_i) in right[0].iter_mut().zip(&left[j]) {
                    let sub_term = Self::exact_mul(&proj, v_j_i);
                    *v_k_i = Self::exact_sub(v_k_i, &sub_term);
                }
            }
        }

        // Build Q matrix from columns v_0 .. v_{n-1}
        let mut q_data = Vec::with_capacity(m * n);
        for r in 0..m {
            for col in &v {
                q_data.push(col[r].clone());
            }
        }

        let q_mat = Matrix::new(m, n, q_data)?;
        let r_mat = Matrix::new(n, n, r_data)?;
        let cert = QrCertificate { q: q_mat, r: r_mat };
        verify_qr_certificate(self, &cert)?;
        Ok(cert)
    }

    /// Exact-rational $LDL^T$ decomposition for symmetric matrix $A$: $A = L \cdot D \cdot L^T$.
    ///
    /// Computes unit lower-triangular $L$ and diagonal $D$.
    pub fn ldl(&self) -> Result<LdlCertificate, MatrixError> {
        self.validate_shape()?;
        if self.rows != self.cols {
            return Err(MatrixError::NotSquare(self.rows, self.cols));
        }
        let n = self.rows;
        // Check symmetry: A == A^T
        for i in 0..n {
            for j in (i + 1)..n {
                if self.get(i, j)? != self.get(j, i)? {
                    return Err(MatrixError::ResourceLimit(
                        "LDL decomposition requires a symmetric matrix".to_string(),
                    ));
                }
            }
        }

        let mut l_data = vec![Expr::from_i64(0); n * n];
        let mut d_data = vec![Expr::from_i64(0); n * n];
        let at = |r: usize, c: usize| r * n + c;

        for j in 0..n {
            l_data[at(j, j)] = Expr::from_i64(1);
            // D_jj = A_jj - sum_{k=0}^{j-1} L_jk^2 * D_kk
            let mut sum_d = Expr::from_i64(0);
            for k in 0..j {
                let l_j_k = &l_data[at(j, k)];
                let d_k_k = &d_data[at(k, k)];
                let l_sq = Self::exact_mul(l_j_k, l_j_k);
                let term = Self::exact_mul(&l_sq, d_k_k);
                sum_d = Self::exact_add(&sum_d, &term);
            }
            let a_j_j = self.get(j, j)?;
            let d_j_j = Self::exact_sub(a_j_j, &sum_d);
            if d_j_j.is_zero() {
                return Err(MatrixError::SingularMatrix);
            }
            d_data[at(j, j)] = d_j_j.clone();

            for i in (j + 1)..n {
                // L_ij = (1 / D_jj) * (A_ij - sum_{k=0}^{j-1} L_ik * L_jk * D_kk)
                let mut sum_l = Expr::from_i64(0);
                for k in 0..j {
                    let l_i_k = &l_data[at(i, k)];
                    let l_j_k = &l_data[at(j, k)];
                    let d_k_k = &d_data[at(k, k)];
                    let prod = Self::exact_mul(l_i_k, l_j_k);
                    let term = Self::exact_mul(&prod, d_k_k);
                    sum_l = Self::exact_add(&sum_l, &term);
                }
                let a_i_j = self.get(i, j)?;
                let num = Self::exact_sub(a_i_j, &sum_l);
                let l_i_j = Self::exact_div(&num, &d_j_j)?;
                l_data[at(i, j)] = l_i_j;
            }
        }

        let l_mat = Matrix::new(n, n, l_data)?;
        let d_mat = Matrix::new(n, n, d_data)?;
        let cert = LdlCertificate { l: l_mat, d: d_mat };
        verify_ldl_certificate(self, &cert)?;
        Ok(cert)
    }
}

/// Certificate candidate for an exact-rational linear system solution $A \cdot X = B$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearSystemCertificate {
    pub solution: Matrix,
}

/// Same-crate reference validator checking that exact-rational matrices satisfy $A \cdot X = B$.
pub fn verify_linear_system_certificate(
    a: &Matrix,
    b: &Matrix,
    cert: &LinearSystemCertificate,
) -> Result<(), MatrixError> {
    a.validate_certificate_domain()?;
    b.validate_certificate_domain()?;
    cert.solution.validate_certificate_domain()?;
    if a.cols != cert.solution.rows || a.rows != b.rows || cert.solution.cols != b.cols {
        return Err(MatrixError::ShapeMismatch(
            a.rows,
            a.cols,
            cert.solution.rows,
            cert.solution.cols,
        ));
    }
    let ax = a.matmul(&cert.solution)?;
    if ax != *b {
        return Err(MatrixError::ResourceLimit(
            "Linear system solution verification failed: A * X != B".to_string(),
        ));
    }
    Ok(())
}

/// Certificate candidate for an exact-rational QR decomposition: $A = Q \cdot R$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QrCertificate {
    pub q: Matrix,
    pub r: Matrix,
}

/// Same-crate reference validator checking exact-rational $A = Q \cdot R$, unit upper-triangular $R$, and diagonal $Q^T \cdot Q$.
pub fn verify_qr_certificate(matrix: &Matrix, cert: &QrCertificate) -> Result<(), MatrixError> {
    matrix.validate_certificate_domain()?;
    cert.q.validate_certificate_domain()?;
    cert.r.validate_certificate_domain()?;
    let (m, n) = (matrix.rows, matrix.cols);
    if cert.q.rows != m || cert.q.cols != n || cert.r.rows != n || cert.r.cols != n {
        return Err(MatrixError::ShapeMismatch(m, n, cert.q.rows, cert.q.cols));
    }
    // Check R is upper-triangular with unit diagonal
    for i in 0..n {
        for j in 0..n {
            let entry = cert.r.get(i, j)?;
            if i == j {
                if !entry.is_one() {
                    return Err(MatrixError::ResourceLimit(
                        "R diagonal entries must be 1 in unit upper-triangular QR".to_string(),
                    ));
                }
            } else if i > j && !entry.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "R lower triangular entries must be 0".to_string(),
                ));
            }
        }
    }
    // Check Q^T * Q is diagonal (columns of Q are mutually orthogonal)
    let qt = cert.q.transpose();
    let qt_q = qt.matmul(&cert.q)?;
    for i in 0..n {
        for j in 0..n {
            let entry = qt_q.get(i, j)?;
            if i != j && !entry.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "Q column vectors are not mutually orthogonal (Q^T * Q is not diagonal)"
                        .to_string(),
                ));
            }
            if i == j && entry.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "Q column vector norm is zero".to_string(),
                ));
            }
        }
    }
    // Check Q * R == A
    let qr = cert.q.matmul(&cert.r)?;
    if qr != *matrix {
        return Err(MatrixError::ResourceLimit(
            "QR factorization check failed: Q * R != A".to_string(),
        ));
    }
    Ok(())
}

/// Certificate candidate for an exact-rational $LDL^T$ decomposition: $A = L \cdot D \cdot L^T$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LdlCertificate {
    pub l: Matrix,
    pub d: Matrix,
}

/// Same-crate reference validator checking exact-rational $A = L \cdot D \cdot L^T$, unit lower-triangular $L$, and diagonal $D$.
pub fn verify_ldl_certificate(matrix: &Matrix, cert: &LdlCertificate) -> Result<(), MatrixError> {
    matrix.validate_certificate_domain()?;
    cert.l.validate_certificate_domain()?;
    cert.d.validate_certificate_domain()?;
    if matrix.rows != matrix.cols {
        return Err(MatrixError::NotSquare(matrix.rows, matrix.cols));
    }
    let n = matrix.rows;
    if cert.l.rows != n || cert.l.cols != n || cert.d.rows != n || cert.d.cols != n {
        return Err(MatrixError::ShapeMismatch(n, n, cert.l.rows, cert.l.cols));
    }
    // Check L is unit lower-triangular
    for i in 0..n {
        for j in 0..n {
            let entry = cert.l.get(i, j)?;
            if i == j {
                if !entry.is_one() {
                    return Err(MatrixError::ResourceLimit(
                        "L diagonal entries must be 1 in LDL decomposition".to_string(),
                    ));
                }
            } else if j > i && !entry.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "L upper-triangular entries must be 0".to_string(),
                ));
            }
        }
    }
    // Check D is diagonal
    for i in 0..n {
        for j in 0..n {
            if i != j && !cert.d.get(i, j)?.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "D off-diagonal entries must be 0".to_string(),
                ));
            }
        }
    }
    // Check L * D * L^T == A
    let ld = cert.l.matmul(&cert.d)?;
    let lt = cert.l.transpose();
    let ldlt = ld.matmul(&lt)?;
    if ldlt != *matrix {
        return Err(MatrixError::ResourceLimit(
            "LDL factorization check failed: L * D * L^T != A".to_string(),
        ));
    }
    Ok(())
}

/// Certificate candidate for an exact-rational matrix inverse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InverseCertificate {
    pub inverse: Matrix,
}

/// Same-crate reference validator checking an exact-rational inverse on both multiplication sides.
pub fn verify_inverse_certificate(
    matrix: &Matrix,
    cert: &InverseCertificate,
) -> Result<(), MatrixError> {
    matrix.validate_certificate_domain()?;
    cert.inverse.validate_certificate_domain()?;
    if matrix.rows != matrix.cols
        || cert.inverse.rows != cert.inverse.cols
        || matrix.rows != cert.inverse.rows
    {
        return Err(MatrixError::ShapeMismatch(
            matrix.rows,
            matrix.cols,
            cert.inverse.rows,
            cert.inverse.cols,
        ));
    }
    let n = matrix.rows;
    let eye = Matrix::eye(n)?;
    let prod1 = matrix.matmul(&cert.inverse)?;
    let prod2 = cert.inverse.matmul(matrix)?;
    if prod1 != eye || prod2 != eye {
        return Err(MatrixError::ResourceLimit(
            "Inverse certificate verification failed: A * A^-1 != I".to_string(),
        ));
    }
    Ok(())
}

/// Certificate candidate for an exact-rational matrix nullspace basis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NullspaceCertificate {
    pub basis: Vec<Matrix>,
}

#[derive(Serialize)]
struct NullspaceCertificateWireRef<'a> {
    basis: &'a [Matrix],
}

impl Serialize for NullspaceCertificate {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if self.basis.len() > MAX_NULLSPACE_BASIS_VECTORS {
            return Err(serde::ser::Error::custom(format!(
                "nullspace basis exceeds the vector limit of {MAX_NULLSPACE_BASIS_VECTORS}"
            )));
        }
        let aggregate_entries = self.basis.iter().try_fold(0usize, |entries, vector| {
            entries
                .checked_add(vector.data.len())
                .ok_or_else(|| serde::ser::Error::custom("nullspace basis entry count overflowed"))
        })?;
        if aggregate_entries > MAX_NULLSPACE_BASIS_ENTRIES {
            return Err(serde::ser::Error::custom(format!(
                "nullspace basis exceeds the aggregate entry limit of {MAX_NULLSPACE_BASIS_ENTRIES}"
            )));
        }
        NullspaceCertificateWireRef { basis: &self.basis }.serialize(serializer)
    }
}

struct BoundedMatrixVec(Vec<Matrix>);

impl<'de> Deserialize<'de> for BoundedMatrixVec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct BoundedMatrixVecVisitor;

        impl<'de> Visitor<'de> for BoundedMatrixVecVisitor {
            type Value = BoundedMatrixVec;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "a nullspace basis with at most {MAX_NULLSPACE_BASIS_VECTORS} vectors and {MAX_NULLSPACE_BASIS_ENTRIES} aggregate entries"
                )
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let hinted = sequence.size_hint().unwrap_or(0);
                if hinted > MAX_NULLSPACE_BASIS_VECTORS {
                    return Err(serde::de::Error::custom(format!(
                        "nullspace basis exceeds the vector limit of {MAX_NULLSPACE_BASIS_VECTORS}"
                    )));
                }
                let mut basis = Vec::with_capacity(hinted.min(MAX_NULLSPACE_BASIS_VECTORS));
                let mut aggregate_entries = 0usize;
                loop {
                    if basis.len() == MAX_NULLSPACE_BASIS_VECTORS {
                        if sequence.next_element::<IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "nullspace basis exceeds the vector limit of {MAX_NULLSPACE_BASIS_VECTORS}"
                            )));
                        }
                        break;
                    }
                    let Some(vector) = sequence.next_element::<Matrix>()? else {
                        break;
                    };
                    aggregate_entries = aggregate_entries
                        .checked_add(vector.data.len())
                        .ok_or_else(|| {
                            serde::de::Error::custom("nullspace basis entry count overflowed")
                        })?;
                    if aggregate_entries > MAX_NULLSPACE_BASIS_ENTRIES {
                        return Err(serde::de::Error::custom(format!(
                            "nullspace basis exceeds the aggregate entry limit of {MAX_NULLSPACE_BASIS_ENTRIES}"
                        )));
                    }
                    basis.push(vector);
                }
                Ok(BoundedMatrixVec(basis))
            }
        }

        deserializer.deserialize_seq(BoundedMatrixVecVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NullspaceCertificateWire {
    basis: BoundedMatrixVec,
}

impl<'de> Deserialize<'de> for NullspaceCertificate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = NullspaceCertificateWire::deserialize(deserializer)?;
        Ok(Self {
            basis: wire.basis.0,
        })
    }
}

/// Same-crate reference validator checking an exact-rational nullspace basis and rank-nullity.
pub fn verify_nullspace_certificate(
    matrix: &Matrix,
    cert: &NullspaceCertificate,
) -> Result<(), MatrixError> {
    matrix.validate_certificate_domain()?;
    let rank = matrix.rank()?;
    let expected_nullity = matrix.cols.saturating_sub(rank);
    check_nullspace_basis_size(matrix.cols, expected_nullity)?;
    if cert.basis.len() != expected_nullity {
        return Err(MatrixError::ResourceLimit(format!(
            "Nullspace certificate basis size {} does not match rank-nullity expected nullity {}",
            cert.basis.len(),
            expected_nullity
        )));
    }
    for (idx, v) in cert.basis.iter().enumerate() {
        v.validate_certificate_domain()?;
        if v.rows != matrix.cols || v.cols != 1 {
            return Err(MatrixError::ShapeMismatch(
                matrix.rows,
                matrix.cols,
                v.rows,
                v.cols,
            ));
        }
        let av = matrix.matmul(v)?;
        for r in 0..av.rows {
            if !av.get(r, 0)?.is_zero() {
                return Err(MatrixError::ResourceLimit(format!(
                    "Nullspace basis vector {idx} does not satisfy A * v = 0"
                )));
            }
        }
    }
    if !cert.basis.is_empty() {
        let mut stacked_data = Vec::with_capacity(matrix.cols * cert.basis.len());
        for r in 0..matrix.cols {
            for v in &cert.basis {
                stacked_data.push(v.get(r, 0)?.clone());
            }
        }
        let stacked = Matrix::new(matrix.cols, cert.basis.len(), stacked_data)?;
        if stacked.rank()? != cert.basis.len() {
            return Err(MatrixError::ResourceLimit(
                "Nullspace basis vectors are not linearly independent".to_string(),
            ));
        }
    }
    Ok(())
}

/// Certificate candidate for exact-rational LU with partial row pivoting: $P \cdot A = L \cdot U$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LuCertificate {
    pub p: Matrix,
    pub l: Matrix,
    pub u: Matrix,
}

/// Same-crate reference validator checking exact-rational $P \cdot A = L \cdot U$, a 0/1 permutation $P$, unit lower-triangular $L$, and upper-triangular $U$.
pub fn verify_lu_certificate(matrix: &Matrix, cert: &LuCertificate) -> Result<(), MatrixError> {
    matrix.validate_certificate_domain()?;
    cert.p.validate_certificate_domain()?;
    cert.l.validate_certificate_domain()?;
    cert.u.validate_certificate_domain()?;
    if matrix.rows != matrix.cols {
        return Err(MatrixError::NotSquare(matrix.rows, matrix.cols));
    }
    let n = matrix.rows;
    if cert.p.rows != n
        || cert.p.cols != n
        || cert.l.rows != n
        || cert.l.cols != n
        || cert.u.rows != n
        || cert.u.cols != n
    {
        return Err(MatrixError::ShapeMismatch(n, n, cert.p.rows, cert.p.cols));
    }
    let mut column_ones = vec![0usize; n];
    for row in 0..n {
        let mut row_ones = 0usize;
        for (column, column_count) in column_ones.iter_mut().enumerate() {
            let entry = cert.p.get(row, column)?;
            if entry.is_zero() {
                continue;
            }
            if entry.is_one() {
                row_ones += 1;
                *column_count += 1;
            } else {
                return Err(MatrixError::InvalidPermutationMatrix);
            }
        }
        if row_ones != 1 {
            return Err(MatrixError::InvalidPermutationMatrix);
        }
    }
    if column_ones.iter().any(|&ones| ones != 1) {
        return Err(MatrixError::InvalidPermutationMatrix);
    }

    for i in 0..n {
        for j in 0..n {
            let entry = cert.l.get(i, j)?;
            if i == j {
                if !entry.is_one() {
                    return Err(MatrixError::ResourceLimit(
                        "L diagonal entries must be 1".to_string(),
                    ));
                }
            } else if j > i && !entry.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "L upper triangular entries must be 0".to_string(),
                ));
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            if i > j && !cert.u.get(i, j)?.is_zero() {
                return Err(MatrixError::ResourceLimit(
                    "U lower triangular entries must be 0".to_string(),
                ));
            }
        }
    }
    let pa = cert.p.matmul(matrix)?;
    let lu = cert.l.matmul(&cert.u)?;
    if pa != lu {
        return Err(MatrixError::ResourceLimit(
            "LU factorization check failed: P * A != L * U".to_string(),
        ));
    }
    Ok(())
}

/// Computes `det(point * I - matrix)` through exact rational Gaussian elimination.
///
/// This deliberately does not call the Faddeev-LeVerrier characteristic-polynomial
/// generator. It is the bounded reference lane used by the certificate validator.
fn reference_shifted_determinant(
    matrix: &Matrix,
    point: &BigRational,
) -> Result<BigRational, MatrixError> {
    let n = matrix.rows;
    if n == 0 {
        return Ok(BigRational::one());
    }

    let entry_count = n.checked_mul(n).ok_or(MatrixError::ShapeOverflow(n, n))?;
    let mut work = Vec::new();
    work.try_reserve_exact(entry_count).map_err(|_| {
        MatrixError::ResourceLimit(format!(
            "reference determinant could not reserve {entry_count} rational entries"
        ))
    })?;
    for row in 0..n {
        for col in 0..n {
            let entry = Matrix::numeric(&matrix.data[row * n + col])
                .ok_or(MatrixError::UnsupportedCertificateDomain)?;
            work.push(if row == col {
                point.clone() - entry
            } else {
                -entry
            });
        }
    }

    let mut determinant = BigRational::one();
    for pivot_col in 0..n {
        let Some(pivot_row) = (pivot_col..n).find(|&row| !work[row * n + pivot_col].is_zero())
        else {
            return Ok(BigRational::zero());
        };

        if pivot_row != pivot_col {
            for col in 0..n {
                work.swap(pivot_row * n + col, pivot_col * n + col);
            }
            determinant = -determinant;
        }

        let pivot = work[pivot_col * n + pivot_col].clone();
        determinant *= pivot.clone();
        for row in (pivot_col + 1)..n {
            let row_offset = row * n;
            let leading = work[row_offset + pivot_col].clone();
            if leading.is_zero() {
                continue;
            }
            let factor = leading / pivot.clone();
            work[row_offset + pivot_col] = BigRational::zero();
            let pivot_offset = pivot_col * n;
            for col in (pivot_col + 1)..n {
                let correction = factor.clone() * work[pivot_offset + col].clone();
                work[row_offset + col] -= correction;
            }
        }
    }
    Ok(determinant)
}

/// Certificate candidate for an exact-rational matrix characteristic polynomial $P(\lambda) = \det(\lambda I - A)$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharpolyCertificate {
    pub poly: UnivariatePoly,
}

/// Same-crate reference validator checking an exact-rational characteristic polynomial.
///
/// Acceptance criteria:
/// 1. Matrix is square $n \times n$ with exact rational entries.
/// 2. Polynomial degree equals $n$ and is monic ($\text{LC}(P) = 1$).
/// 3. At each of `n + 1` distinct exact points, `P(t) = det(t I - A)` according
///    to a rational-elimination reference lane independent of the generator.
///
/// Since both sides have degree at most `n`, agreement at `n + 1` distinct
/// points establishes equality. Cayley-Hamilton plus trace/determinant anchors
/// is not sufficient for matrices whose minimal polynomial has degree below `n`.
pub fn verify_charpoly_certificate(
    matrix: &Matrix,
    cert: &CharpolyCertificate,
) -> Result<(), MatrixError> {
    matrix.validate_shape()?;
    if matrix.rows != matrix.cols {
        return Err(MatrixError::NotSquare(matrix.rows, matrix.cols));
    }
    let n = matrix.rows;
    if n > MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION {
        return Err(MatrixError::ResourceLimit(format!(
            "characteristic polynomial verification supports dimensions up to {MAX_CHARACTERISTIC_POLYNOMIAL_DIMENSION}"
        )));
    }
    if matrix
        .data
        .iter()
        .any(|entry| !matches!(entry, Expr::Integer(_) | Expr::Rational(_)))
    {
        return Err(MatrixError::UnsupportedCertificateDomain);
    }
    cert.poly
        .validate_shape()
        .map_err(|error| MatrixError::InvalidCertificate(error.to_string()))?;
    if cert.poly.degree() != Some(n) {
        return Err(MatrixError::InvalidCertificate(format!(
            "characteristic polynomial degree {:?} does not match matrix dimension {}",
            cert.poly.degree(),
            n
        )));
    }
    if !cert.poly.is_monic() {
        return Err(MatrixError::InvalidCertificate(
            "characteristic polynomial must be monic".to_string(),
        ));
    }

    let sample_count = n
        .checked_add(1)
        .ok_or_else(|| MatrixError::ResourceLimit("sample count overflowed".to_string()))?;
    for sample in 0..sample_count {
        let sample_i64 = i64::try_from(sample).map_err(|_| {
            MatrixError::ResourceLimit("sample point exceeds the supported i64 range".to_string())
        })?;
        let point = BigRational::from_integer(BigInt::from(sample_i64));
        let claimed = cert.poly.eval(&point);
        let expected = reference_shifted_determinant(matrix, &point)?;
        if claimed != expected {
            return Err(MatrixError::InvalidCertificate(format!(
                "characteristic polynomial mismatch at reference sample {sample}"
            )));
        }
    }
    Ok(())
}

/// Certified real eigenvalue paired with its algebraic multiplicity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertifiedEigenvalue {
    pub root: AlgebraicNumber,
    pub multiplicity: usize,
}

/// Certificate candidate for the exact real eigenvalues of a matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EigenvalueCertificate {
    pub charpoly: UnivariatePoly,
    pub eigenvalues: Vec<CertifiedEigenvalue>,
    pub total_real_roots: usize,
    pub total_algebraic_multiplicity: usize,
}

/// Computes a strict upper bound on the absolute value of all roots of a univariate polynomial.
pub fn cauchy_root_bound(coeffs: &[BigRational]) -> Result<BigRational, MatrixError> {
    if coeffs.is_empty() {
        return Err(MatrixError::InvalidCertificate(
            "empty polynomial coefficient vector".to_string(),
        ));
    }
    let lead = coeffs.last().unwrap();
    if lead.is_zero() {
        return Err(MatrixError::InvalidCertificate(
            "leading coefficient is zero".to_string(),
        ));
    }
    let deg = coeffs.len() - 1;
    if deg == 0 {
        return Ok(BigRational::one());
    }
    let abs_lead = lead.abs();
    let mut max_ratio = BigRational::zero();
    for coeff in &coeffs[..deg] {
        let ratio = coeff.abs() / &abs_lead;
        if ratio > max_ratio {
            max_ratio = ratio;
        }
    }
    Ok(BigRational::one() + max_ratio)
}

/// Isolates all distinct real roots of a square-free univariate polynomial using Sturm bisection.
pub fn isolate_real_roots_sturm(
    poly: &UnivariatePoly,
) -> Result<Vec<AlgebraicNumber>, MatrixError> {
    poly.validate_shape()
        .map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;
    if matches!(poly.degree(), None | Some(0)) {
        return Ok(Vec::new());
    }
    let bound = cauchy_root_bound(&poly.coeffs)?;
    let upper_bound = bound + BigRational::one();
    let lower_bound = -upper_bound.clone();

    let seq = sturm_sequence(&poly.coeffs);
    let total_roots = count_real_roots_in_interval(&seq, &lower_bound, &upper_bound);
    if total_roots == 0 {
        return Ok(Vec::new());
    }

    let mut queue = std::collections::VecDeque::new();
    queue.push_back((lower_bound, upper_bound));

    let two = BigRational::from_integer(BigInt::from(2));
    let four = BigRational::from_integer(BigInt::from(4));
    let mut isolated: Vec<(BigRational, BigRational)> = Vec::with_capacity(total_roots);

    const MAX_BISECTIONS: usize = 10_000;
    let mut bisections = 0;

    while let Some((u, v)) = queue.pop_front() {
        bisections += 1;
        if bisections > MAX_BISECTIONS {
            return Err(MatrixError::ResourceLimit(
                "root isolation bisection limit exceeded".to_string(),
            ));
        }

        let count = count_real_roots_in_interval(&seq, &u, &v);
        if count == 0 {
            continue;
        }
        if count == 1 {
            isolated.push((u, v));
            continue;
        }

        // count > 1: find split point m in (u, v) where P(m) != 0
        let mut m = (&u + &v) / &two;
        let mut shift = (&v - &u) / &four;
        let mut attempts = 0;
        while AlgebraicNumber::eval_poly_at(&seq[0], &m).is_zero() {
            m = &m + &shift;
            shift = &shift / &two;
            attempts += 1;
            if attempts > 20 {
                return Err(MatrixError::ResourceLimit(
                    "failed to find non-root split point in interval".to_string(),
                ));
            }
        }

        queue.push_back((u, m.clone()));
        queue.push_back((m, v));
    }

    isolated.sort_by(|a, b| a.0.cmp(&b.0));

    let mut roots = Vec::with_capacity(isolated.len());
    let quarter = BigRational::new(BigInt::from(1), BigInt::from(4));
    for (u, v) in isolated {
        let mid = (&u + &v) / &two;
        let rad = (&v - &u) / &two;
        let ball =
            RealBall::new(mid, rad).map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;
        let mut alg = AlgebraicNumber::new(poly.coeffs.clone(), ball)
            .map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;
        let mut refine_limit = 0;
        while alg.isolating_ball().radius() > &quarter && refine_limit < 50 {
            alg.refine_step();
            refine_limit += 1;
        }
        roots.push(alg);
    }

    Ok(roots)
}

/// Independent reference verifier checking an exact-rational matrix eigenvalue certificate.
///
/// Acceptance criteria:
/// 1. Matrix is square with exact rational entries.
/// 2. `cert.charpoly` is a valid, independently verified characteristic polynomial of `matrix`.
/// 3. Square-free decomposition of `cert.charpoly` produces factors $(f_k, m_k)$.
/// 4. Every certified eigenvalue corresponds to a verified square-free factor $f_k$ with
///    matching algebraic multiplicity $m_k$.
/// 5. Every eigenvalue root is an exact [`AlgebraicNumber`] whose isolating ball contains
///    exactly 1 real root of its defining polynomial.
/// 6. All eigenvalue isolating balls are strictly separated and ordered in ascending real order:
///    `balls[i].upper() < balls[i+1].lower()`.
/// 7. Total real roots and total algebraic multiplicity match the independent Sturm count
///    over the full real line.
pub fn verify_eigenvalue_certificate(
    matrix: &Matrix,
    cert: &EigenvalueCertificate,
) -> Result<(), MatrixError> {
    // 1. Validate characteristic polynomial against the matrix
    let charpoly_cert = CharpolyCertificate {
        poly: cert.charpoly.clone(),
    };
    verify_charpoly_certificate(matrix, &charpoly_cert)?;

    // 2. Square-free decomposition of charpoly
    let sqf = square_free_decomposition(&cert.charpoly)
        .map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;

    // 3. Independent Sturm real-root accounting across all factors
    let mut total_expected_distinct_real_roots = 0;
    let mut total_expected_algebraic_multiplicity = 0;

    for factor in &sqf.factors {
        let deg = factor.poly.degree().unwrap_or(0);
        if deg == 0 {
            continue;
        }
        let bound = cauchy_root_bound(&factor.poly.coeffs)?;
        let upper = bound + BigRational::one();
        let lower = -upper.clone();
        let seq = sturm_sequence(&factor.poly.coeffs);
        let factor_real_roots = count_real_roots_in_interval(&seq, &lower, &upper);
        total_expected_distinct_real_roots += factor_real_roots;
        total_expected_algebraic_multiplicity += factor_real_roots * factor.multiplicity;
    }

    if cert.total_real_roots != total_expected_distinct_real_roots {
        return Err(MatrixError::InvalidCertificate(format!(
            "total_real_roots {} does not match reference Sturm count {}",
            cert.total_real_roots, total_expected_distinct_real_roots
        )));
    }
    if cert.eigenvalues.len() != total_expected_distinct_real_roots {
        return Err(MatrixError::InvalidCertificate(format!(
            "number of certified eigenvalues {} does not match reference Sturm count {}",
            cert.eigenvalues.len(),
            total_expected_distinct_real_roots
        )));
    }
    if cert.total_algebraic_multiplicity != total_expected_algebraic_multiplicity {
        return Err(MatrixError::InvalidCertificate(format!(
            "total_algebraic_multiplicity {} does not match reference multiplicity sum {}",
            cert.total_algebraic_multiplicity, total_expected_algebraic_multiplicity
        )));
    }

    let mut actual_multiplicity_sum = 0;
    for (i, ev) in cert.eigenvalues.iter().enumerate() {
        if ev.multiplicity == 0 {
            return Err(MatrixError::InvalidCertificate(
                "eigenvalue multiplicity must be positive".to_string(),
            ));
        }
        actual_multiplicity_sum += ev.multiplicity;

        // Verify defining polynomial divides charpoly
        let def_coeffs = ev.root.defining_poly_coeffs();
        let def_poly = UnivariatePoly::new(cert.charpoly.gen_sym.clone(), def_coeffs.to_vec());
        let (_, rem) = cert
            .charpoly
            .div_rem(&def_poly)
            .map_err(|e| MatrixError::InvalidCertificate(e.to_string()))?;
        if !rem.is_zero() {
            return Err(MatrixError::InvalidCertificate(
                "eigenvalue defining polynomial does not divide characteristic polynomial"
                    .to_string(),
            ));
        }

        // Verify root isolation in ball
        let ball = ev.root.isolating_ball();
        let seq = sturm_sequence(def_coeffs);
        let count = count_real_roots_in_interval(&seq, &ball.lower(), &ball.upper());
        if count != 1 {
            return Err(MatrixError::InvalidCertificate(format!(
                "eigenvalue isolating ball does not contain exactly 1 root (contains {count})"
            )));
        }

        // Verify matching square-free factor and multiplicity
        let mut matched = false;
        for factor in &sqf.factors {
            if factor.poly.coeffs == def_coeffs {
                if factor.multiplicity != ev.multiplicity {
                    return Err(MatrixError::InvalidCertificate(format!(
                        "eigenvalue multiplicity {} does not match factor multiplicity {}",
                        ev.multiplicity, factor.multiplicity
                    )));
                }
                matched = true;
                break;
            }
        }
        if !matched {
            return Err(MatrixError::InvalidCertificate(
                "eigenvalue defining polynomial does not match any square-free factor".to_string(),
            ));
        }

        // Verify strictly ascending and non-overlapping balls
        if i + 1 < cert.eigenvalues.len() {
            let next_ev = &cert.eigenvalues[i + 1];
            if ev.root.isolating_ball().upper() >= next_ev.root.isolating_ball().lower() {
                return Err(MatrixError::InvalidCertificate(
                    "eigenvalue isolating balls must be strictly separated and sorted in ascending order"
                        .to_string(),
                ));
            }
        }
    }

    if actual_multiplicity_sum != cert.total_algebraic_multiplicity {
        return Err(MatrixError::InvalidCertificate(
            "sum of eigenvalue multiplicities does not match total_algebraic_multiplicity"
                .to_string(),
        ));
    }

    Ok(())
}

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Matrix({}x{}):", self.rows, self.cols)?;
        for r in 0..self.rows {
            write!(f, "  [")?;
            for c in 0..self.cols {
                write!(f, " {}", self.data[r * self.cols + c])?;
                if c + 1 < self.cols {
                    write!(f, ",")?;
                }
            }
            writeln!(f, " ]")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_det_2x2() {
        // [ [a, b], [c, d] ] => ad - bc
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let c = Expr::symbol("c");
        let d = Expr::symbol("d");
        let m = Matrix::new(2, 2, vec![a.clone(), b.clone(), c.clone(), d.clone()]).unwrap();
        let det = m.det().unwrap();
        assert_eq!(
            simplify(&det),
            Expr::Add(vec![
                Expr::Mul(vec![a, d]),
                Expr::Mul(vec![Expr::from_i64(-1), b, c]),
            ])
        );
    }

    #[test]
    fn test_matrix_eye_matmul() {
        let eye = Matrix::eye(3).unwrap();
        let m = Matrix::new(
            3,
            3,
            vec![
                Expr::from_i64(1),
                Expr::from_i64(2),
                Expr::from_i64(3),
                Expr::from_i64(4),
                Expr::from_i64(5),
                Expr::from_i64(6),
                Expr::from_i64(7),
                Expr::from_i64(8),
                Expr::from_i64(9),
            ],
        )
        .unwrap();
        let res = m.matmul(&eye).unwrap();
        assert_eq!(res.data, m.data);
    }

    fn num(n: i64) -> Expr {
        Expr::from_i64(n)
    }

    #[test]
    fn exact_fold_handles_typed_nonnegative_rational_powers() {
        let rational_power = Expr::Pow(
            std::sync::Arc::new(Expr::Rational(BigRational::new(
                BigInt::from(2),
                BigInt::from(3),
            ))),
            std::sync::Arc::new(Expr::Integer(BigInt::from(3))),
        );
        assert_eq!(
            exact_fold(&rational_power),
            Expr::Rational(BigRational::new(BigInt::from(8), BigInt::from(27)))
        );

        let zero_to_zero = Expr::Pow(
            std::sync::Arc::new(Expr::Rational(BigRational::zero())),
            std::sync::Arc::new(Expr::Integer(BigInt::zero())),
        );
        assert_eq!(exact_fold(&zero_to_zero), Expr::Integer(BigInt::one()));

        let reciprocal = Expr::Pow(
            std::sync::Arc::new(Expr::Rational(BigRational::new(
                BigInt::from(2),
                BigInt::from(3),
            ))),
            std::sync::Arc::new(Expr::Integer(BigInt::from(-1))),
        );
        assert_eq!(
            exact_fold(&reciprocal),
            Expr::Rational(BigRational::new(BigInt::from(3), BigInt::from(2)))
        );

        let zero_reciprocal = Expr::Pow(
            std::sync::Arc::new(Expr::Rational(BigRational::zero())),
            std::sync::Arc::new(Expr::Integer(BigInt::from(-1))),
        );
        let folded = std::panic::catch_unwind(|| exact_fold(&zero_reciprocal));
        assert!(folded.is_ok(), "exact folding zero reciprocal unwound");
        if let Ok(folded) = folded {
            assert_eq!(
                folded,
                Expr::Pow(
                    std::sync::Arc::new(Expr::Integer(BigInt::zero())),
                    std::sync::Arc::new(Expr::Integer(BigInt::from(-1))),
                )
            );
        }
    }

    #[test]
    fn numeric_inverse_times_original_is_identity() {
        // [[2, 0], [0, 4]]^-1 = [[1/2, 0], [0, 1/4]]
        let m = Matrix::new(2, 2, vec![num(2), num(0), num(0), num(4)]).unwrap();
        let inv = m.inverse().unwrap();
        assert_eq!(
            inv.get(0, 0).unwrap(),
            &Expr::Rational(BigRational::new(1.into(), 2.into()))
        );
        assert_eq!(
            inv.get(1, 1).unwrap(),
            &Expr::Rational(BigRational::new(1.into(), 4.into()))
        );
        assert_eq!(inv.get(0, 1).unwrap(), &num(0));

        let product = inv.matmul(&m).unwrap();
        assert_eq!(*product.get(0, 0).unwrap(), num(1));
        assert_eq!(*product.get(1, 1).unwrap(), num(1));
        assert_eq!(*product.get(0, 1).unwrap(), num(0));
        assert_eq!(*product.get(1, 0).unwrap(), num(0));
    }

    #[test]
    fn singular_numeric_matrix_is_refused() {
        let m = Matrix::new(2, 2, vec![num(1), num(2), num(2), num(4)]).unwrap();
        assert_eq!(m.inverse().unwrap_err(), MatrixError::SingularMatrix);
    }

    #[test]
    fn non_square_inverse_and_charpoly_refused() {
        let m = Matrix::new(2, 3, vec![num(1), num(2), num(3), num(4), num(5), num(6)]).unwrap();
        assert_eq!(m.inverse().unwrap_err(), MatrixError::NotSquare(2, 3));
        assert_eq!(m.char_poly().unwrap_err(), MatrixError::NotSquare(2, 3));
    }

    #[test]
    fn rank_matches_independent_row_count() {
        assert_eq!(Matrix::eye(4).unwrap().rank().unwrap(), 4);
        assert_eq!(Matrix::zeros(2, 3).unwrap().rank().unwrap(), 0);

        // Third row = row1 + row2 => rank 2.
        let m = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(3),
                num(4),
                num(5),
                num(6),
                num(5),
                num(7),
                num(9),
            ],
        )
        .unwrap();
        assert_eq!(m.rank().unwrap(), 2);
    }

    #[test]
    fn char_poly_of_diagonal_factors_exactly() {
        // det(lambda*I - diag(2, 3)) = (lambda - 2)(lambda - 3)
        //   = lambda^2 - 5*lambda + 6
        let m = Matrix::new(2, 2, vec![num(2), num(0), num(0), num(3)]).unwrap();
        let coeffs = m.char_poly().unwrap();
        let as_i64 = |e: &Expr| match e {
            Expr::Integer(i) => i64::try_from(i.clone()).ok(),
            _ => None,
        };
        let values: Vec<i64> = coeffs
            .iter()
            .map(|c| as_i64(c).expect("integer coeff"))
            .collect();
        assert_eq!(values, vec![1, -5, 6]);
    }

    #[test]
    fn eigenvalues_of_diagonal_matrix_are_exact() {
        let m = Matrix::new(2, 2, vec![num(2), num(0), num(0), num(3)]).unwrap();
        let mut eig = m.eigenvalues().unwrap();
        eig.sort_by_key(|e| match e {
            Expr::Integer(i) => i64::try_from(i.clone()).unwrap_or(i128::MAX as i64),
            _ => i64::MIN,
        });
        assert_eq!(eig, vec![num(2), num(3)]);
    }

    #[test]
    fn eigenvalues_of_rotation_are_symbolic_roots() {
        // [[0, 1], [-1, 0]] has char poly lambda^2 + 1 => roots ±sqrt(-1).
        let m = Matrix::new(2, 2, vec![num(0), num(1), num(-1), num(0)]).unwrap();
        let eig = m.eigenvalues().unwrap();
        assert_eq!(eig.len(), 2);
        for root in &eig {
            assert!(
                matches!(root, Expr::Mul(parts) if parts.len() == 2),
                "expected two-factor quadratic-formula expression, got {root:?}"
            );
        }
    }

    #[test]
    fn eigenvalues_beyond_quadratic_degree_keep_multiplicity() {
        let m = Matrix::eye(3).unwrap();
        assert_eq!(m.eigenvalues().unwrap(), vec![num(1); 3]);
    }

    #[test]
    fn symbolic_characteristic_polynomial_refuses_eigenvalues() {
        let m = Matrix::new(
            2,
            2,
            vec![Expr::symbol("a"), num(0), num(0), Expr::symbol("d")],
        )
        .unwrap();
        assert_eq!(
            m.eigenvalues().unwrap_err(),
            MatrixError::SymbolicCharacteristicPolynomial
        );
        // The polynomial itself remains available symbolically.
        let coeffs = m.char_poly().unwrap();
        assert_eq!(coeffs.len(), 3);
    }

    #[test]
    fn test_rref_and_nullspace_computation() {
        // A = [ [1, 2, 1],
        //       [2, 4, 2],
        //       [3, 6, 4] ]
        let m = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(1),
                num(2),
                num(4),
                num(2),
                num(3),
                num(6),
                num(4),
            ],
        )
        .unwrap();

        let (rref_mat, pivots) = m.rref().unwrap();
        assert_eq!(pivots, vec![0, 2]); // Pivots at col 0 and col 2
        // RREF should be:
        // [ [1, 2, 0],
        //   [0, 0, 1],
        //   [0, 0, 0] ]
        assert_eq!(rref_mat.get(0, 0).unwrap(), &num(1));
        assert_eq!(rref_mat.get(0, 1).unwrap(), &num(2));
        assert_eq!(rref_mat.get(0, 2).unwrap(), &num(0));
        assert_eq!(rref_mat.get(1, 1).unwrap(), &num(0));
        assert_eq!(rref_mat.get(1, 2).unwrap(), &num(1));

        let ns = m.nullspace().unwrap();
        assert_eq!(ns.len(), 1); // 1 free variable (col 1)
        // Nullspace vector: [-2, 1, 0]^T
        let v = &ns[0];
        assert_eq!(v.get(0, 0).unwrap(), &num(-2));
        assert_eq!(v.get(1, 0).unwrap(), &num(1));
        assert_eq!(v.get(2, 0).unwrap(), &num(0));

        // Check A * v = 0
        let av = m.matmul(v).unwrap();
        for r in 0..3 {
            assert!(av.get(r, 0).unwrap().is_zero());
        }
    }

    #[test]
    fn test_jacobian_computation() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let vars = vec![x.clone(), y.clone()];

        // f1 = x^2 * y
        // f2 = x + 3*y
        let f1 = Expr::Mul(vec![
            Expr::Pow(
                std::sync::Arc::new(Expr::Sym(x.clone())),
                std::sync::Arc::new(Expr::from_i64(2)),
            ),
            Expr::Sym(y.clone()),
        ]);
        let f2 = Expr::Add(vec![
            Expr::Sym(x.clone()),
            Expr::Mul(vec![Expr::from_i64(3), Expr::Sym(y.clone())]),
        ]);

        let j = Matrix::jacobian(&[f1, f2], &vars).unwrap();
        assert_eq!(j.rows, 2);
        assert_eq!(j.cols, 2);

        // J[0, 0] = 2*x*y
        // J[0, 1] = x^2
        // J[1, 0] = 1
        // J[1, 1] = 3
        assert_eq!(j.get(1, 0).unwrap(), &num(1));
        assert_eq!(j.get(1, 1).unwrap(), &num(3));
    }

    #[test]
    fn test_sparse_dense_roundtrip_and_matmul() {
        let m = Matrix::new(
            3,
            3,
            vec![
                num(0),
                num(2),
                num(0),
                num(0),
                num(0),
                num(3),
                num(4),
                num(0),
                num(0),
            ],
        )
        .unwrap();

        let s = m.to_sparse().unwrap();
        assert_eq!(s.nnz(), 3);
        assert_eq!(s.entries().len(), 3);
        let m_roundtrip = s.to_dense().unwrap();
        assert_eq!(m, m_roundtrip);

        let s_eye = SparseMatrix::eye(3).unwrap();
        let s_prod = s.matmul(&s_eye).unwrap();
        assert_eq!(s_prod.to_dense().unwrap(), m);

        // Transpose
        let s_t = s.transpose().unwrap();
        assert_eq!(s_t.to_dense().unwrap(), m.transpose());

        // Trace
        assert_eq!(s.trace().unwrap(), num(0));
        assert_eq!(s_eye.trace().unwrap(), num(3));

        // Subtraction: s - s = 0
        let s_sub_self = s.sub(&s).unwrap();
        assert_eq!(s_sub_self.nnz(), 0);
        assert_eq!(s_sub_self.to_dense().unwrap(), Matrix::zeros(3, 3).unwrap());

        // Scalar multiplication
        let s_scaled = s.scalar_mul(&num(5)).unwrap();
        assert_eq!(s_scaled.to_dense().unwrap(), m.scalar_mul(&num(5)).unwrap());
        let s_zeroed = s.scalar_mul(&num(0)).unwrap();
        assert_eq!(s_zeroed.nnz(), 0);
    }

    #[test]
    fn sparse_trace_scales_with_stored_entries_instead_of_declared_dimensions() {
        let huge_empty = SparseMatrix::zeros(usize::MAX, usize::MAX);
        assert_eq!(huge_empty.trace().unwrap(), num(0));

        let mut far_diagonal = std::collections::BTreeMap::new();
        far_diagonal.insert((usize::MAX - 1, usize::MAX - 1), num(7));
        let huge_sparse = SparseMatrix::new(usize::MAX, usize::MAX, far_diagonal).unwrap();
        assert_eq!(huge_sparse.trace().unwrap(), num(7));

        let huge_rectangular = SparseMatrix::zeros(usize::MAX, usize::MAX - 1);
        assert_eq!(
            huge_rectangular.trace(),
            Err(MatrixError::NotSquare(usize::MAX, usize::MAX - 1))
        );
    }

    #[test]
    fn sparse_operations_preserve_partial_entries_and_preflight_fill() {
        let infinity = Expr::Const(fsym_core::Constant::Infinity);
        let mut partial_entries = std::collections::BTreeMap::new();
        partial_entries.insert((0, 0), infinity.clone());
        let sparse_partial = SparseMatrix::new(2, 2, partial_entries).unwrap();

        let sparse_zeroed = sparse_partial.scalar_mul(&num(0)).unwrap();
        let dense_partial =
            Matrix::new(2, 2, vec![infinity.clone(), num(0), num(0), num(0)]).unwrap();
        let dense_zeroed = dense_partial.scalar_mul(&num(0)).unwrap();
        assert_eq!(
            sparse_zeroed.get(0, 0).unwrap(),
            dense_zeroed.get(0, 0).unwrap().clone()
        );
        assert_eq!(sparse_zeroed.nnz(), 1);

        let mut finite_entries = std::collections::BTreeMap::new();
        finite_entries.insert((0, 0), num(1));
        let sparse_finite = SparseMatrix::new(2, 2, finite_entries).unwrap();
        assert_eq!(
            sparse_finite.scalar_mul(&infinity),
            Err(MatrixError::SparseImplicitZeroIndeterminate)
        );

        let mut full_entries = std::collections::BTreeMap::new();
        full_entries.insert((0, 0), num(1));
        let full_sparse = SparseMatrix::new(1, 1, full_entries).unwrap();
        assert_eq!(
            full_sparse
                .scalar_mul(&infinity)
                .unwrap()
                .get(0, 0)
                .unwrap(),
            infinity
        );

        let mut capped_entries = std::collections::BTreeMap::new();
        for col in 0..MAX_MATRIX_ENTRIES {
            capped_entries.insert((0, col), num(1));
        }
        let capped = SparseMatrix::new(1, MAX_MATRIX_ENTRIES + 1, capped_entries).unwrap();
        let mut disjoint_entry = std::collections::BTreeMap::new();
        disjoint_entry.insert((0, MAX_MATRIX_ENTRIES), num(1));
        let disjoint = SparseMatrix::new(1, MAX_MATRIX_ENTRIES + 1, disjoint_entry).unwrap();
        assert_eq!(
            capped.add(&disjoint),
            Err(MatrixError::EntryLimitExceeded(MAX_MATRIX_ENTRIES + 1))
        );
        assert_eq!(
            capped.sub(&disjoint),
            Err(MatrixError::EntryLimitExceeded(MAX_MATRIX_ENTRIES + 1))
        );
    }

    #[test]
    fn matrix_construction_and_wire_decode_reject_invalid_shapes() {
        assert_eq!(
            Matrix::new(usize::MAX, 2, Vec::new()).unwrap_err(),
            MatrixError::ShapeOverflow(usize::MAX, 2)
        );
        assert!(matches!(
            Matrix::new(MAX_MATRIX_ENTRIES + 1, 1, Vec::new()),
            Err(MatrixError::EntryLimitExceeded(_))
        ));

        let valid = Matrix::new(1, 1, vec![num(1)]).unwrap();
        let mut wire = serde_json::to_value(valid).unwrap();
        wire["rows"] = serde_json::json!(2);
        wire["cols"] = serde_json::json!(2);
        assert!(serde_json::from_value::<Matrix>(wire).is_err());
    }

    #[test]
    fn empty_and_scalar_matrix_algebra_is_exact() {
        let empty = Matrix::new(0, 0, Vec::new()).unwrap();
        assert_eq!(empty.det().unwrap(), num(1));
        assert_eq!(empty.inverse().unwrap(), empty);
        assert!(empty.eigenvalues().unwrap().is_empty());

        let scalar = Matrix::new(1, 1, vec![num(4)]).unwrap();
        assert_eq!(
            scalar.inverse().unwrap().get(0, 0).unwrap(),
            &Expr::Rational(BigRational::new(1.into(), 4.into()))
        );
    }

    #[test]
    fn bareiss_matches_independent_rational_elimination() {
        // The reference computes det(t I - A) using ordinary rational
        // elimination, independently of row clearing and Bareiss updates.
        for n in 0..=7usize {
            for seed in 0..6usize {
                let data = (0..n * n)
                    .map(|index| {
                        let numerator =
                            ((index * 17 + seed * 11 + index / n * seed) % 19) as i64 - 9;
                        let denominator = (index + seed) % 5 + 1;
                        from_rational(BigRational::new(
                            numerator.into(),
                            BigInt::from(denominator as u64),
                        ))
                    })
                    .collect();
                let matrix = Matrix::new(n, n, data).unwrap();
                let mut reference =
                    reference_shifted_determinant(&matrix, &BigRational::zero()).unwrap();
                if !n.is_multiple_of(2) {
                    reference = -reference;
                }
                assert_eq!(
                    matrix.det().unwrap(),
                    from_rational(reference),
                    "dimension {n}, seed {seed}"
                );
            }
        }
    }

    fn scaled_identity_plus_ones(n: usize) -> Matrix {
        // A = D (I + 11^T), D_ii = 1/(i+1). This is dense, with the
        // exact determinant (n+1)/n! by the matrix determinant lemma.
        Matrix::new(
            n,
            n,
            (0..n * n)
                .map(|index| {
                    from_rational(BigRational::new(
                        BigInt::from(if index / n == index % n { 2 } else { 1 }),
                        BigInt::from((index / n + 1) as u64),
                    ))
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn exact_determinants_cross_old_laplace_cap_with_pivots_and_singularities() {
        for n in [9, 12, 16] {
            let matrix = scaled_identity_plus_ones(n);
            let factorial = (1..=n).fold(BigInt::one(), |acc, i| acc * BigInt::from(i as u64));
            let expected = BigRational::new(BigInt::from((n + 1) as u64), factorial);
            assert_eq!(matrix.det().unwrap(), from_rational(expected.clone()));

            let mut swapped = matrix.clone();
            for col in 0..n {
                swapped.data.swap(col, (n - 1) * n + col);
            }
            assert_eq!(swapped.det().unwrap(), from_rational(-expected));

            let mut singular = matrix;
            for col in 0..n {
                singular.data[(n - 1) * n + col] = singular.data[col].clone();
            }
            assert_eq!(singular.det().unwrap(), num(0));
        }

        // Every stage of this cyclic permutation requires a nontrivial
        // pivot search, not merely a first-row swap.
        let n = 10;
        let permutation = Matrix::new(
            n,
            n,
            (0..n * n)
                .map(|index| num(i64::from(index % n == (index / n + 1) % n)))
                .collect(),
        )
        .unwrap();
        assert_eq!(permutation.det().unwrap(), num(-1));
        assert_eq!(Matrix::zeros(10, 10).unwrap().det().unwrap(), num(0));
    }

    #[test]
    fn rational_inverse_uses_row_reduction_above_eight_dimensions() {
        let n = 12;
        let matrix = scaled_identity_plus_ones(n);
        let inverse = matrix.inverse().unwrap();
        // A^-1 = (I - 11^T/(n+1)) D^-1, independently specified.
        for row in 0..n {
            for col in 0..n {
                let numerator = if row == col { n as i64 } else { -1 } * (col + 1) as i64;
                let expected = from_rational(BigRational::new(
                    numerator.into(),
                    BigInt::from((n + 1) as u64),
                ));
                assert_eq!(inverse.get(row, col).unwrap(), &expected);
            }
        }
        let mut certificate = InverseCertificate { inverse };
        assert!(verify_inverse_certificate(&matrix, &certificate).is_ok());
        certificate.inverse.data[n + 3] = num(0);
        assert!(verify_inverse_certificate(&matrix, &certificate).is_err());
        assert_eq!(
            Matrix::zeros(n, n).unwrap().inverse(),
            Err(MatrixError::SingularMatrix)
        );
    }

    #[derive(Default)]
    struct DeterminantMeter {
        charges: [u64; fsym_budget::DIMENSION_COUNT],
        checkpoints: usize,
        cancel_at: Option<usize>,
    }

    impl fsym_budget::BudgetMeter for DeterminantMeter {
        fn charge(
            &mut self,
            dimension: fsym_budget::Dimension,
            amount: u64,
        ) -> Result<(), fsym_budget::MeterError> {
            assert_ne!(amount, 0);
            self.charges[dimension.index()] += amount;
            Ok(())
        }

        fn charge_batch(
            &mut self,
            charges: &[(fsym_budget::Dimension, u64)],
        ) -> Result<(), fsym_budget::MeterError> {
            for &(dimension, amount) in charges {
                self.charge(dimension, amount)?;
            }
            Ok(())
        }

        fn checkpoint(&mut self) -> Result<(), fsym_budget::MeterError> {
            self.checkpoints += 1;
            if self.cancel_at == Some(self.checkpoints) {
                Err(fsym_budget::MeterError::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn determinant_budget_and_cancellation_never_publish_a_partial_value() {
        // A pivoted leading block and a coupled scalar block exercise both
        // elimination and final multiplication at every cancellation point.
        let matrix = Matrix::new(3, 3, [0, 2, 7, 3, 4, 5, 0, 0, 2].map(num).to_vec()).unwrap();
        let original = matrix.clone();
        let mut counted = DeterminantMeter::default();
        assert_eq!(matrix.metered_det(&mut counted).unwrap(), num(-12));
        let limits = fsym_budget::BudgetLimits {
            dimensions: counted.charges,
            verifier_pool: 7,
        };
        let mut exact = fsym_budget::Budget::new(limits);
        assert_eq!(matrix.metered_det(&mut exact).unwrap(), num(-12));
        for dimension in fsym_budget::Dimension::ALL {
            if counted.charges[dimension.index()] == 0 {
                continue;
            }
            let mut short = limits;
            short.dimensions[dimension.index()] -= 1;
            assert!(matches!(
                matrix.metered_det(&mut fsym_budget::Budget::new(short)),
                Err(MatrixError::ResourceLimit(_))
            ));
        }
        // Exercise every safe point, including the final publication check.
        for cancel_at in 1..=counted.checkpoints {
            let mut cancelled = DeterminantMeter {
                cancel_at: Some(cancel_at),
                ..Default::default()
            };
            assert_eq!(
                matrix.metered_det(&mut cancelled),
                Err(MatrixError::Cancelled),
                "checkpoint {cancel_at}"
            );
        }
        assert_eq!(matrix, original);
    }

    #[test]
    fn determinant_preflights_resource_bounds_and_preserves_symbolic_lane() {
        // A cycle through all 136 axes prevents every block triangular cut.
        let mut too_large = Matrix::eye(136).unwrap();
        for row in 0..135 {
            too_large.data[row * 136 + row + 1] = num(1);
        }
        too_large.data[135 * 136] = num(1);
        assert!(matches!(
            too_large.det(),
            Err(MatrixError::ResourceLimit(_))
        ));
        let huge = BigInt::one() << (MAX_EXACT_DETERMINANT_COEFFICIENT_BITS as u32);
        let scalar = Matrix::new(1, 1, vec![Expr::Integer(huge)]).unwrap();
        assert!(matches!(scalar.det(), Err(MatrixError::ResourceLimit(_))));

        let symbolic = Matrix::new(2, 2, vec![Expr::symbol("x"), num(1), num(1), num(0)]).unwrap();
        assert_eq!(symbolic.det().unwrap(), num(-1));
        assert_eq!(
            symbolic.metered_det(&mut fsym_budget::Unbounded),
            Err(MatrixError::UnsupportedDeterminantDomain)
        );
        let mut symbolic_large = Matrix::eye(9).unwrap();
        symbolic_large.data[0] = Expr::symbol("x");
        assert_eq!(symbolic_large.det().unwrap(), Expr::symbol("x"));
        symbolic_large.data[8] = Expr::symbol("x");
        assert_eq!(symbolic_large.det().unwrap(), Expr::symbol("x"));
        symbolic_large.data[72] = Expr::symbol("x");
        // The exact univariate interpolation lane admits this nontriangular
        // source: its nontrivial principal block is [[x,x],[x,1]].
        let x = Symbol::new("x");
        let poly = UnivariatePoly::from_expr(&symbolic_large.det().unwrap(), &x).unwrap();
        assert_eq!(
            poly,
            UnivariatePoly::new(
                x,
                [0, 1, -1]
                    .map(|k| BigRational::from_integer(k.into()))
                    .into()
            )
        );
        symbolic_large.data[72] = Expr::symbol("y");
        // The multivariate polynomial lane now admits [[x,x],[y,1]] too.
        let expected = Expr::symbol("x") - Expr::symbol("x") * Expr::symbol("y");
        assert_eq!(
            simplify(&symbolic_large.det().unwrap()),
            simplify(&expected)
        );
    }

    #[test]
    fn dense_banded_determinant_crosses_bareiss_cap_with_checked_sparse_lu() {
        let n = 136usize;
        let mut matrix = Matrix::zeros(n, n).unwrap();
        // A=L*U, both unit triangular with two adjacent bands of ones.
        // L[1,0]=0 makes the later row exchange require a genuine LU pivot.
        for r in 0..n {
            for c in r.saturating_sub(2)..(r + 3).min(n) {
                let count = (r.max(c).saturating_sub(2)..=r.min(c))
                    .filter(|&k| (r, k) != (1, 0))
                    .count();
                matrix.data[r * n + c] = if r == 0 {
                    Expr::rational(-(count as i64), 2).unwrap()
                } else {
                    num(count as i64)
                };
            }
        }
        for c in 0..n {
            matrix.data.swap(c, n + c);
        }
        let mut measured = DeterminantMeter::default();
        let half = Expr::rational(1, 2).unwrap();
        assert_eq!(matrix.metered_det(&mut measured).unwrap(), half);
        assert_eq!(matrix.transpose().det().unwrap(), half);
        let mut limits = fsym_budget::BudgetLimits {
            dimensions: measured.charges,
            verifier_pool: 0,
        };
        limits.dimensions[fsym_budget::Dimension::ComputeSteps.index()] -= 1;
        assert!(matches!(
            matrix.metered_det(&mut fsym_budget::Budget::new(limits)),
            Err(MatrixError::ResourceLimit(_))
        ));
        let mut cancelled = DeterminantMeter {
            cancel_at: Some(measured.checkpoints),
            ..Default::default()
        };
        assert_eq!(
            matrix.metered_det(&mut cancelled),
            Err(MatrixError::Cancelled)
        );

        for c in 0..n {
            matrix.data[(n - 1) * n + c] = matrix.data[(n - 2) * n + c].clone();
        }
        assert_eq!(matrix.det().unwrap(), num(0));
    }

    #[test]
    fn determinant_large_block_triangular_rational_sources() {
        let n = 140;
        let mut source = Matrix::eye(n).unwrap();
        // The leading block needs a row swap and has determinant -3/2.
        source.data[0] = num(0);
        source.data[1] = Expr::Rational(BigRational::new(3.into(), 4.into()));
        source.data[n] = num(2);
        // The trailing block has determinant -5. A nonzero entry couples the
        // two blocks across the upper triangle without changing their product.
        source.data[(n - 2) * n + n - 1] = num(2);
        source.data[(n - 1) * n + n - 2] = num(3);
        source.data[n - 1] = num(11);
        let expected = Expr::Rational(BigRational::new(15.into(), 2.into()));
        assert_eq!(source.det().unwrap(), expected);
        assert_eq!(source.transpose().det().unwrap(), expected);
        source.data[n] = num(0);
        assert_eq!(source.det().unwrap(), num(0));
        // A singular leading block cannot bypass admission of a later entry.
        source.data[n - 1] = Expr::symbol("not_rational");
        assert_eq!(
            source.metered_det(&mut fsym_budget::Unbounded),
            Err(MatrixError::UnsupportedDeterminantDomain)
        );
    }

    #[test]
    fn determinant_block_cuts_match_all_binary_three_by_three_sources() {
        for mask in 0_i64..512 {
            let a: [i64; 9] = std::array::from_fn(|i| (mask >> i) & 1);
            // Full Leibniz expansion is independent of block detection and pivots.
            let expected = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
                + a[2] * (a[3] * a[7] - a[4] * a[6]);
            let matrix = Matrix::new(3, 3, a.into_iter().map(num).collect()).unwrap();
            assert_eq!(matrix.det().unwrap(), num(expected), "mask {mask}");
        }
    }

    #[test]
    fn symbolic_zero_decisions_are_refused() {
        let symbolic = Matrix::new(1, 1, vec![Expr::symbol("x")]).unwrap();
        assert_eq!(
            symbolic.inverse().unwrap_err(),
            MatrixError::SymbolicZeroUndetermined
        );
        assert_eq!(
            symbolic.rank().unwrap_err(),
            MatrixError::SymbolicZeroUndetermined
        );
        assert_eq!(
            symbolic.rref().unwrap_err(),
            MatrixError::SymbolicZeroUndetermined
        );
    }

    #[test]
    fn sparse_wire_rejects_out_of_bounds_entries() {
        let mut entries = std::collections::BTreeMap::new();
        entries.insert((0, 0), num(1));
        let sparse = SparseMatrix::new(1, 1, entries).unwrap();
        let mut wire = serde_json::to_value(sparse).unwrap();
        wire["entries"][0]["row"] = serde_json::json!(1);
        assert!(serde_json::from_value::<SparseMatrix>(wire).is_err());
    }

    #[test]
    fn test_lu_decomposition_and_verification() {
        // A = [[2, 4], [1, 7]]
        let a = Matrix::new(2, 2, vec![num(2), num(4), num(1), num(7)]).unwrap();
        let lu_cert = a.lu().unwrap();
        assert!(verify_lu_certificate(&a, &lu_cert).is_ok());

        // A = [[0, 3], [2, 1]] (requires row swap pivot)
        let a_swap = Matrix::new(2, 2, vec![num(0), num(3), num(2), num(1)]).unwrap();
        let lu_swap = a_swap.lu().unwrap();
        assert!(verify_lu_certificate(&a_swap, &lu_swap).is_ok());

        // 3x3 matrix
        let a_3x3 = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(3),
                num(2),
                num(5),
                num(7),
                num(3),
                num(1),
                num(2),
            ],
        )
        .unwrap();
        let lu_3x3 = a_3x3.lu().unwrap();
        assert!(verify_lu_certificate(&a_3x3, &lu_3x3).is_ok());
    }

    #[test]
    fn test_inverse_certificate_and_verification() {
        let m = Matrix::new(2, 2, vec![num(4), num(7), num(2), num(6)]).unwrap();
        let inv = m.inverse().unwrap();
        let cert = InverseCertificate { inverse: inv };
        assert!(verify_inverse_certificate(&m, &cert).is_ok());
    }

    #[test]
    fn test_nullspace_certificate_and_verification() {
        let m = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(1),
                num(2),
                num(4),
                num(2),
                num(3),
                num(6),
                num(4),
            ],
        )
        .unwrap();
        let basis = m.nullspace().unwrap();
        let cert = NullspaceCertificate { basis };
        assert!(verify_nullspace_certificate(&m, &cert).is_ok());
    }

    #[test]
    fn test_mutant_tampered_certificates_rejected() {
        let a = Matrix::new(2, 2, vec![num(2), num(4), num(1), num(7)]).unwrap();
        let mut lu_cert = a.lu().unwrap();

        // 1. Tamper L entry
        lu_cert.l.data[1] = num(99);
        assert!(verify_lu_certificate(&a, &lu_cert).is_err());

        // 2. Tamper U entry
        let mut lu_cert2 = a.lu().unwrap();
        lu_cert2.u.data[3] = num(99);
        assert!(verify_lu_certificate(&a, &lu_cert2).is_err());

        // 3. Tamper inverse
        let inv = a.inverse().unwrap();
        let mut inv_cert = InverseCertificate { inverse: inv };
        inv_cert.inverse.data[0] = num(99);
        assert!(verify_inverse_certificate(&a, &inv_cert).is_err());

        // 4. Tamper nullspace vector
        let m = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(1),
                num(2),
                num(4),
                num(2),
                num(3),
                num(6),
                num(4),
            ],
        )
        .unwrap();
        let mut basis = m.nullspace().unwrap();
        basis[0].data[0] = num(99);
        let ns_cert = NullspaceCertificate { basis };
        assert!(verify_nullspace_certificate(&m, &ns_cert).is_err());
    }

    #[test]
    fn zero_dimension_metered_operations_do_not_issue_zero_charges() {
        let empty = Matrix::new(0, 0, Vec::new()).unwrap();
        let mut budget = fsym_budget::Budget::new(fsym_budget::BudgetLimits::uniform(1, 0));
        assert_eq!(empty.metered_matmul(&empty, &mut budget).unwrap(), empty);
        let (reduced, pivots) = empty.metered_rref(&mut budget).unwrap();
        assert_eq!(reduced, empty);
        assert!(pivots.is_empty());
    }

    #[test]
    fn test_exact_linear_system_solve_and_verification() {
        // [ [2, 1], [5, 7] ] * [x, y]^T = [11, 28]^T => x = 7, y = -3 (2*7 - 3 = 11, 5*7 - 21 = 14 != 28 -> let's compute exact: 2*x + y = 11, 5*x + 7*y = 28 -> det = 14-5=9. x = (77-28)/9 = 49/9, y = (56-55)/9 = 1/9)
        let a = Matrix::new(2, 2, vec![num(2), num(1), num(5), num(7)]).unwrap();
        let b = Matrix::new(2, 1, vec![num(11), num(28)]).unwrap();
        let x = a.solve(&b).unwrap();
        assert_eq!(
            *x.get(0, 0).unwrap(),
            Expr::Rational(BigRational::new(49.into(), 9.into()))
        );
        assert_eq!(
            *x.get(1, 0).unwrap(),
            Expr::Rational(BigRational::new(1.into(), 9.into()))
        );
        assert_eq!(a.matmul(&x).unwrap(), b);

        // Singular matrix fails
        let sing = Matrix::new(2, 2, vec![num(1), num(2), num(2), num(4)]).unwrap();
        assert_eq!(sing.solve(&b).unwrap_err(), MatrixError::SingularMatrix);
    }

    #[test]
    fn test_exact_least_squares_solve() {
        // Overdetermined system: A is 3x2, b is 3x1
        // A = [ [1, 1], [1, 2], [1, 3] ], b = [ [1], [2], [2] ]
        let a = Matrix::new(3, 2, vec![num(1), num(1), num(1), num(2), num(1), num(3)]).unwrap();
        let b = Matrix::new(3, 1, vec![num(1), num(2), num(2)]).unwrap();
        let x = a.solve_least_squares(&b).unwrap();
        // A^T A = [ [3, 6], [6, 14] ], A^T b = [ [5], [11] ]
        // det = 42 - 36 = 6.
        // x_0 = (70 - 66)/6 = 4/6 = 2/3, x_1 = (33 - 30)/6 = 3/6 = 1/2.
        assert_eq!(
            *x.get(0, 0).unwrap(),
            Expr::Rational(BigRational::new(2.into(), 3.into()))
        );
        assert_eq!(
            *x.get(1, 0).unwrap(),
            Expr::Rational(BigRational::new(1.into(), 2.into()))
        );
    }

    #[test]
    fn test_exact_qr_decomposition_and_verification() {
        let a = Matrix::new(3, 2, vec![num(1), num(2), num(0), num(1), num(1), num(0)]).unwrap();
        let qr_cert = a.qr().unwrap();
        verify_qr_certificate(&a, &qr_cert).unwrap();

        // Mutants:
        // 1. Tamper Q entry
        let mut tampered_q = qr_cert.clone();
        tampered_q.q.data[0] = num(99);
        assert!(verify_qr_certificate(&a, &tampered_q).is_err());

        // 2. Tamper R entry
        let mut tampered_r = qr_cert;
        tampered_r.r.data[0] = num(2); // must be 1 on unit diagonal
        assert!(verify_qr_certificate(&a, &tampered_r).is_err());
    }

    #[test]
    fn test_exact_ldl_decomposition_and_verification() {
        // Symmetric positive definite matrix:
        // [ [4, 12, -16], [12, 37, -43], [-16, -43, 98] ]
        let a = Matrix::new(
            3,
            3,
            vec![
                num(4),
                num(12),
                num(-16),
                num(12),
                num(37),
                num(-43),
                num(-16),
                num(-43),
                num(98),
            ],
        )
        .unwrap();
        let ldl_cert = a.ldl().unwrap();
        verify_ldl_certificate(&a, &ldl_cert).unwrap();

        // D should have diagonal [4, 1, 9]
        assert_eq!(*ldl_cert.d.get(0, 0).unwrap(), num(4));
        assert_eq!(*ldl_cert.d.get(1, 1).unwrap(), num(1));
        assert_eq!(*ldl_cert.d.get(2, 2).unwrap(), num(9));

        // Mutants:
        // 1. Tamper L
        let mut tampered_l = ldl_cert.clone();
        tampered_l.l.data[1] = num(99);
        assert!(verify_ldl_certificate(&a, &tampered_l).is_err());

        // 2. Tamper D off-diagonal
        let mut tampered_d = ldl_cert;
        tampered_d.d.data[1] = num(1);
        assert!(verify_ldl_certificate(&a, &tampered_d).is_err());
    }

    #[test]
    fn zero_area_shapes_still_bound_each_dimension() {
        let oversized = MAX_MATRIX_DIMENSION + 1;

        assert_eq!(
            Matrix::new(0, oversized, Vec::new()),
            Err(MatrixError::DimensionLimitExceeded(0, oversized))
        );
        assert_eq!(
            Matrix::new(oversized, 0, Vec::new()),
            Err(MatrixError::DimensionLimitExceeded(oversized, 0))
        );
    }

    #[test]
    fn nullspace_refuses_quadratic_output_amplification() {
        let matrix = Matrix::zeros(0, MAX_NULLSPACE_BASIS_VECTORS + 1).unwrap();
        assert!(matches!(
            matrix.nullspace(),
            Err(MatrixError::ResourceLimit(message))
                if message.contains("nullspace basis exceeds")
        ));
    }

    #[test]
    fn nullspace_certificate_wire_bounds_vector_count() {
        let empty = Matrix::zeros(0, 0).unwrap();
        let encoded_empty = serde_json::to_value(empty).unwrap();
        let wire = serde_json::to_vec(&serde_json::json!({
            "basis": vec![encoded_empty; MAX_NULLSPACE_BASIS_VECTORS + 1],
        }))
        .unwrap();

        assert!(serde_json::from_slice::<NullspaceCertificate>(&wire).is_err());
    }

    #[test]
    fn nullspace_certificate_wire_refuses_invalid_export() {
        let certificate = NullspaceCertificate {
            basis: vec![Matrix::zeros(0, 0).unwrap(); MAX_NULLSPACE_BASIS_VECTORS + 1],
        };

        assert!(serde_json::to_vec(&certificate).is_err());
    }

    #[test]
    fn qr_refuses_symbolic_nonzero_assumptions() {
        let x = Expr::symbol("x");
        let matrix = Matrix::new(1, 1, vec![x.clone()]).unwrap();
        assert_eq!(matrix.qr(), Err(MatrixError::UnsupportedCertificateDomain));

        let forged = QrCertificate {
            q: Matrix::new(1, 1, vec![x]).unwrap(),
            r: Matrix::eye(1).unwrap(),
        };
        assert_eq!(
            verify_qr_certificate(&matrix, &forged),
            Err(MatrixError::UnsupportedCertificateDomain)
        );
    }

    #[test]
    fn lu_verifier_rejects_orthogonal_non_permutation_matrix() {
        let rat = |numerator: i64, denominator: i64| {
            Expr::Rational(BigRational::new(numerator.into(), denominator.into()))
        };
        let matrix = Matrix::eye(2).unwrap();
        let p = Matrix::new(2, 2, vec![rat(3, 5), rat(4, 5), rat(-4, 5), rat(3, 5)]).unwrap();
        let l = Matrix::new(2, 2, vec![num(1), num(0), rat(-4, 3), num(1)]).unwrap();
        let u = Matrix::new(2, 2, vec![rat(3, 5), rat(4, 5), num(0), rat(5, 3)]).unwrap();

        // This certificate satisfies the old verifier's orthogonality and decomposition
        // checks, but P is a rotation rather than a row permutation.
        assert_eq!(p.matmul(&p.transpose()).unwrap(), matrix);
        assert_eq!(l.matmul(&u).unwrap(), p);
        let forged = LuCertificate { p, l, u };
        assert_eq!(
            verify_lu_certificate(&matrix, &forged),
            Err(MatrixError::InvalidPermutationMatrix)
        );
    }

    #[test]
    fn charpoly_certificate_verifies_reference_evaluations() {
        let matrix = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();

        let cert = matrix.char_poly_with_certificate("lambda").unwrap();
        assert_eq!(cert.poly.degree(), Some(2));
        assert!(cert.poly.is_monic());
        assert_eq!(cert.poly.coeffs[2], BigRational::one());
        assert_eq!(cert.poly.coeffs[1], BigRational::from_integer((-5).into())); // -trace
        assert_eq!(cert.poly.coeffs[0], BigRational::from_integer((-2).into())); // det = 1*4 - 2*3 = -2

        assert!(verify_charpoly_certificate(&matrix, &cert).is_ok());

        // 3x3 matrix test
        let m3 = Matrix::new(
            3,
            3,
            vec![
                num(2),
                num(-1),
                num(0),
                num(-1),
                num(2),
                num(-1),
                num(0),
                num(-1),
                num(2),
            ],
        )
        .unwrap();
        let cert3 = m3.char_poly_with_certificate("lambda").unwrap();
        assert_eq!(cert3.poly.degree(), Some(3));
        assert!(verify_charpoly_certificate(&m3, &cert3).is_ok());

        // 1x1 matrix test
        let m1 = Matrix::new(1, 1, vec![num(7)]).unwrap();
        let cert1 = m1.char_poly_with_certificate("lambda").unwrap();
        assert_eq!(cert1.poly.degree(), Some(1));
        assert!(verify_charpoly_certificate(&m1, &cert1).is_ok());

        // 0x0 matrix test
        let m0 = Matrix::zeros(0, 0).unwrap();
        let cert0 = m0.char_poly_with_certificate("lambda").unwrap();
        assert_eq!(cert0.poly.degree(), Some(0));
        assert!(verify_charpoly_certificate(&m0, &cert0).is_ok());

        // Hand-planted repeated-eigenvalue case, independent of the generator:
        // det(lambda I - I_4) = (lambda - 1)^4.
        let identity4 = Matrix::eye(4).unwrap();
        let planted_identity4 = CharpolyCertificate {
            poly: UnivariatePoly::new(
                Symbol::new("lambda"),
                vec![
                    BigRational::one(),
                    BigRational::from_integer((-4).into()),
                    BigRational::from_integer(6.into()),
                    BigRational::from_integer((-4).into()),
                    BigRational::one(),
                ],
            ),
        };
        assert!(verify_charpoly_certificate(&identity4, &planted_identity4).is_ok());

        // The reference lane is not restricted by the Laplace determinant's 8x8 cap.
        let m9 = Matrix::zeros(9, 9).unwrap();
        let cert9 = m9.char_poly_with_certificate("lambda").unwrap();
        assert_eq!(cert9.poly.degree(), Some(9));
        assert!(verify_charpoly_certificate(&m9, &cert9).is_ok());
    }

    #[test]
    fn charpoly_verifier_rejects_mutants() {
        let matrix = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();
        let valid_cert = matrix.char_poly_with_certificate("lambda").unwrap();

        // Mutant 1: Non-monic leading coefficient
        let mut bad_coeffs = valid_cert.poly.coeffs.clone();
        bad_coeffs[2] = BigRational::from_integer(2.into());
        let bad_cert1 = CharpolyCertificate {
            poly: UnivariatePoly::new(Symbol::new("lambda"), bad_coeffs),
        };
        assert!(verify_charpoly_certificate(&matrix, &bad_cert1).is_err());

        // Mutant 2: Wrong degree
        let mut bad_coeffs2 = valid_cert.poly.coeffs.clone();
        bad_coeffs2.push(BigRational::one());
        let bad_cert2 = CharpolyCertificate {
            poly: UnivariatePoly::new(Symbol::new("lambda"), bad_coeffs2),
        };
        assert!(verify_charpoly_certificate(&matrix, &bad_cert2).is_err());

        // Mutant 3: Wrong trace / subleading coefficient
        let mut bad_coeffs3 = valid_cert.poly.coeffs.clone();
        bad_coeffs3[1] = BigRational::zero();
        let bad_cert3 = CharpolyCertificate {
            poly: UnivariatePoly::new(Symbol::new("lambda"), bad_coeffs3),
        };
        assert!(verify_charpoly_certificate(&matrix, &bad_cert3).is_err());

        // Mutant 4: Wrong constant term
        let mut bad_coeffs4 = valid_cert.poly.coeffs.clone();
        bad_coeffs4[0] = BigRational::zero();
        let bad_cert4 = CharpolyCertificate {
            poly: UnivariatePoly::new(Symbol::new("lambda"), bad_coeffs4),
        };
        assert!(verify_charpoly_certificate(&matrix, &bad_cert4).is_err());

        // Mutant 5: Cayley-Hamilton failure (e.g. wrong intermediate coefficient on 3x3)
        let m3 = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(0),
                num(0),
                num(0),
                num(2),
                num(0),
                num(0),
                num(0),
                num(3),
            ],
        )
        .unwrap();
        let cert3 = m3.char_poly_with_certificate("lambda").unwrap();
        // trace = 6, det = 6. True poly: lambda^3 - 6 lambda^2 + 11 lambda - 6
        // If we tamper the middle coefficient (11 -> 10), trace and det still match,
        // but Cayley-Hamilton fails!
        let mut tampered_coeffs = cert3.poly.coeffs.clone();
        tampered_coeffs[1] = BigRational::from_integer(10.into());
        let bad_cert5 = CharpolyCertificate {
            poly: UnivariatePoly::new(Symbol::new("lambda"), tampered_coeffs),
        };
        assert!(verify_charpoly_certificate(&m3, &bad_cert5).is_err());

        // Cayley-Hamilton, trace, and determinant anchors do not characterize the
        // characteristic polynomial when the minimal polynomial has lower degree.
        // For the zero matrix, lambda^3 + lambda satisfies every old check.
        let zero3 = Matrix::zeros(3, 3).unwrap();
        let old_verifier_bypass = CharpolyCertificate {
            poly: UnivariatePoly::new(
                Symbol::new("lambda"),
                vec![
                    BigRational::zero(),
                    BigRational::one(),
                    BigRational::zero(),
                    BigRational::one(),
                ],
            ),
        };
        assert!(verify_charpoly_certificate(&zero3, &old_verifier_bypass).is_err());
    }

    #[test]
    fn matrix_polynomial_evaluation_preflights_shape_and_aggregate_work() {
        let malformed = UnivariatePoly {
            gen_sym: Symbol::new("lambda"),
            coeffs: Vec::new(),
        };
        let scalar = Matrix::new(1, 1, vec![num(1)]).unwrap();
        assert!(matches!(
            scalar.eval_poly(&malformed),
            Err(MatrixError::InvalidPolynomial(_))
        ));

        let large_matrix = Matrix::zeros(100, 100).unwrap();
        let high_degree =
            UnivariatePoly::monomial(Symbol::new("lambda"), BigRational::one(), 1_000).unwrap();
        assert!(matches!(
            large_matrix.eval_poly(&high_degree),
            Err(MatrixError::ResourceLimit(_))
        ));
    }

    #[test]
    fn test_matrix_diag_and_shape_predicates() {
        let diag_mat = Matrix::diag(vec![num(1), num(2), num(3)]).unwrap();
        assert_eq!(diag_mat.rows(), 3);
        assert_eq!(diag_mat.cols(), 3);
        assert!(diag_mat.is_diagonal());
        assert!(diag_mat.is_symmetric());
        assert!(diag_mat.is_upper_triangular());
        assert!(diag_mat.is_lower_triangular());

        let sym_mat = Matrix::new(2, 2, vec![num(1), num(4), num(4), num(5)]).unwrap();
        assert!(sym_mat.is_symmetric());
        assert!(!sym_mat.is_diagonal());
        assert!(!sym_mat.is_upper_triangular());
        assert!(!sym_mat.is_lower_triangular());

        let upper = Matrix::new(2, 2, vec![num(1), num(2), num(0), num(3)]).unwrap();
        assert!(upper.is_upper_triangular());
        assert!(!upper.is_lower_triangular());
        assert!(!upper.is_diagonal());
        assert!(!upper.is_symmetric());

        let lower = Matrix::new(2, 2, vec![num(1), num(0), num(2), num(3)]).unwrap();
        assert!(lower.is_lower_triangular());
        assert!(!lower.is_upper_triangular());
        assert!(!lower.is_diagonal());
        assert!(!lower.is_symmetric());
    }

    #[test]
    fn test_matrix_add_sub_scalar_mul_and_hadamard() {
        let a = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();
        let b = Matrix::new(2, 2, vec![num(5), num(6), num(7), num(8)]).unwrap();

        // Addition: A + B
        let a_plus_b = a.add(&b).unwrap();
        assert_eq!(a_plus_b.data(), &[num(6), num(8), num(10), num(12)]);

        // Subtraction: B - A
        let b_minus_a = b.sub(&a).unwrap();
        assert_eq!(b_minus_a.data(), &[num(4), num(4), num(4), num(4)]);

        // Scalar multiplication: 3 * A
        let three = num(3);
        let scalar_a = a.scalar_mul(&three).unwrap();
        assert_eq!(scalar_a.data(), &[num(3), num(6), num(9), num(12)]);

        // Hadamard elementwise product: A .* B
        let had = a.hadamard(&b).unwrap();
        assert_eq!(had.data(), &[num(5), num(12), num(21), num(32)]);

        // Shape mismatch rejection
        let c = Matrix::new(2, 3, vec![num(1); 6]).unwrap();
        assert!(matches!(a.add(&c), Err(MatrixError::ShapeMismatch(..))));
        assert!(matches!(a.sub(&c), Err(MatrixError::ShapeMismatch(..))));
        assert!(matches!(
            a.hadamard(&c),
            Err(MatrixError::ShapeMismatch(..))
        ));
    }

    #[test]
    fn test_matrix_trace() {
        let a = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();
        assert_eq!(a.trace().unwrap(), num(5));

        let empty = Matrix::new(0, 0, vec![]).unwrap();
        assert_eq!(empty.trace().unwrap(), num(0));

        let rect = Matrix::new(2, 3, vec![num(1); 6]).unwrap();
        assert_eq!(rect.trace(), Err(MatrixError::NotSquare(2, 3)));
    }

    #[test]
    fn test_matrix_cofactor_adjugate_pow_and_frobenius_norm() {
        // 2x2 matrix A = [[1, 2], [3, 4]]
        // det(A) = 1*4 - 2*3 = -2
        // C(0,0) = 4, C(0,1) = -3, C(1,0) = -2, C(1,1) = 1
        // adj(A) = [[4, -2], [-3, 1]]
        let a = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();
        assert_eq!(a.cofactor(0, 0).unwrap(), num(4));
        assert_eq!(a.cofactor(0, 1).unwrap(), num(-3));
        assert_eq!(a.cofactor(1, 0).unwrap(), num(-2));
        assert_eq!(a.cofactor(1, 1).unwrap(), num(1));

        let adj = a.adjugate().unwrap();
        assert_eq!(adj.data(), &[num(4), num(-2), num(-3), num(1)]);

        // A * adj(A) = det(A) * I = -2 * I
        let prod = a.matmul(&adj).unwrap();
        assert_eq!(prod.data(), &[num(-2), num(0), num(0), num(-2)]);

        // Matrix powers
        let a_pow_0 = a.pow(0).unwrap();
        assert_eq!(a_pow_0, Matrix::eye(2).unwrap());

        let a_pow_1 = a.pow(1).unwrap();
        assert_eq!(a_pow_1, a);

        let a_pow_2 = a.pow(2).unwrap();
        let a_sq = a.matmul(&a).unwrap();
        assert_eq!(a_pow_2, a_sq);

        let a_pow_3 = a.pow(3).unwrap();
        let a_cube = a_sq.matmul(&a).unwrap();
        assert_eq!(a_pow_3, a_cube);

        // Frobenius norm squared: 1^2 + 2^2 + 3^2 + 4^2 = 1 + 4 + 9 + 16 = 30
        let fnorm2 = a.frobenius_norm_squared().unwrap();
        assert_eq!(fnorm2, num(30));

        // Rectangular matrix power rejection
        let rect = Matrix::new(2, 3, vec![num(1); 6]).unwrap();
        assert!(matches!(rect.pow(2), Err(MatrixError::NotSquare(..))));
        assert!(matches!(rect.adjugate(), Err(MatrixError::NotSquare(..))));
    }

    #[test]
    fn test_matrix_kron_and_skew_symmetric() {
        // Skew-symmetric: [[0, 2], [-2, 0]]
        let skew = Matrix::new(2, 2, vec![num(0), num(2), num(-2), num(0)]).unwrap();
        assert!(skew.is_skew_symmetric());
        assert!(!skew.is_symmetric());

        let not_skew = Matrix::new(2, 2, vec![num(0), num(2), num(2), num(0)]).unwrap();
        assert!(!not_skew.is_skew_symmetric());
        assert!(not_skew.is_symmetric());

        // Kronecker product: I_2 (x) [[1, 2], [3, 4]]
        // = [[1, 2, 0, 0], [3, 4, 0, 0], [0, 0, 1, 2], [0, 0, 3, 4]]
        let eye2 = Matrix::eye(2).unwrap();
        let a = Matrix::new(2, 2, vec![num(1), num(2), num(3), num(4)]).unwrap();
        let kron_prod = eye2.kron(&a).unwrap();
        assert_eq!(kron_prod.rows(), 4);
        assert_eq!(kron_prod.cols(), 4);
        assert_eq!(
            kron_prod.data(),
            &[
                num(1),
                num(2),
                num(0),
                num(0),
                num(3),
                num(4),
                num(0),
                num(0),
                num(0),
                num(0),
                num(1),
                num(2),
                num(0),
                num(0),
                num(3),
                num(4),
            ]
        );
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_2x2_diagonal() {
        let m = Matrix::new(2, 2, vec![num(2), num(0), num(0), num(5)]).unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 2);
        assert_eq!(cert.total_algebraic_multiplicity, 2);
        assert_eq!(cert.eigenvalues.len(), 2);
        assert_eq!(cert.eigenvalues[0].multiplicity, 1);
        assert_eq!(cert.eigenvalues[1].multiplicity, 1);

        let two = BigRational::from_integer(BigInt::from(2));
        let five = BigRational::from_integer(BigInt::from(5));
        assert!(cert.eigenvalues[0].root.isolating_ball().lower() <= two);
        assert!(two <= cert.eigenvalues[0].root.isolating_ball().upper());
        assert!(cert.eigenvalues[1].root.isolating_ball().lower() <= five);
        assert!(five <= cert.eigenvalues[1].root.isolating_ball().upper());
        verify_eigenvalue_certificate(&m, &cert).unwrap();

        // Serde wire round-trip
        let json = serde_json::to_string(&cert).unwrap();
        let deser: EigenvalueCertificate = serde_json::from_str(&json).unwrap();
        assert_eq!(cert, deser);
        verify_eigenvalue_certificate(&m, &deser).unwrap();
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_2x2_repeated() {
        let m = Matrix::new(2, 2, vec![num(3), num(0), num(0), num(3)]).unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 1);
        assert_eq!(cert.total_algebraic_multiplicity, 2);
        assert_eq!(cert.eigenvalues.len(), 1);
        assert_eq!(cert.eigenvalues[0].multiplicity, 2);

        let three = BigRational::from_integer(BigInt::from(3));
        assert!(cert.eigenvalues[0].root.isolating_ball().lower() <= three);
        assert!(three <= cert.eigenvalues[0].root.isolating_ball().upper());
        verify_eigenvalue_certificate(&m, &cert).unwrap();
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_2x2_rotation_no_real_roots() {
        let m = Matrix::new(2, 2, vec![num(0), num(-1), num(1), num(0)]).unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 0);
        assert_eq!(cert.total_algebraic_multiplicity, 0);
        assert!(cert.eigenvalues.is_empty());
        verify_eigenvalue_certificate(&m, &cert).unwrap();
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_3x3_distinct() {
        let m = Matrix::new(
            3,
            3,
            vec![
                num(1),
                num(2),
                num(0),
                num(0),
                num(2),
                num(1),
                num(0),
                num(0),
                num(3),
            ],
        )
        .unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 3);
        assert_eq!(cert.total_algebraic_multiplicity, 3);
        assert_eq!(cert.eigenvalues.len(), 3);
        for ev in &cert.eigenvalues {
            assert_eq!(ev.multiplicity, 1);
        }

        let one = BigRational::from_integer(BigInt::from(1));
        let two = BigRational::from_integer(BigInt::from(2));
        let three = BigRational::from_integer(BigInt::from(3));
        assert!(cert.eigenvalues[0].root.isolating_ball().lower() <= one);
        assert!(one <= cert.eigenvalues[0].root.isolating_ball().upper());
        assert!(cert.eigenvalues[1].root.isolating_ball().lower() <= two);
        assert!(two <= cert.eigenvalues[1].root.isolating_ball().upper());
        assert!(cert.eigenvalues[2].root.isolating_ball().lower() <= three);
        assert!(three <= cert.eigenvalues[2].root.isolating_ball().upper());
        verify_eigenvalue_certificate(&m, &cert).unwrap();
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_3x3_companion_cubic() {
        let m = Matrix::new(
            3,
            3,
            vec![
                num(0),
                num(0),
                num(2),
                num(1),
                num(0),
                num(0),
                num(0),
                num(1),
                num(0),
            ],
        )
        .unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 1);
        assert_eq!(cert.total_algebraic_multiplicity, 1);
        assert_eq!(cert.eigenvalues.len(), 1);
        assert_eq!(cert.eigenvalues[0].multiplicity, 1);

        let ball = cert.eigenvalues[0].root.isolating_ball();
        assert!(ball.lower() >= BigRational::one());
        assert!(ball.upper() <= BigRational::from_integer(BigInt::from(2)));
        verify_eigenvalue_certificate(&m, &cert).unwrap();
    }

    #[test]
    fn test_eigenvalues_with_sturm_certificate_4x4_repeated() {
        let m = Matrix::diag(vec![num(1), num(1), num(4), num(4)]).unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();
        assert_eq!(cert.total_real_roots, 2);
        assert_eq!(cert.total_algebraic_multiplicity, 4);
        assert_eq!(cert.eigenvalues.len(), 2);
        assert_eq!(cert.eigenvalues[0].multiplicity, 2);
        assert_eq!(cert.eigenvalues[1].multiplicity, 2);
        verify_eigenvalue_certificate(&m, &cert).unwrap();
    }

    #[test]
    fn test_eigenvalues_sturm_certificate_adversarial_tampering() {
        let m = Matrix::new(2, 2, vec![num(2), num(0), num(0), num(5)]).unwrap();
        let cert = m.eigenvalues_with_sturm_certificate("lambda").unwrap();

        // 1. Mutated charpoly
        let mut bad_charpoly = cert.clone();
        bad_charpoly.charpoly.coeffs[0] += BigRational::one();
        assert!(verify_eigenvalue_certificate(&m, &bad_charpoly).is_err());

        // 2. Inflated multiplicity
        let mut bad_mult = cert.clone();
        bad_mult.eigenvalues[0].multiplicity = 2;
        bad_mult.total_algebraic_multiplicity = 3;
        assert!(verify_eigenvalue_certificate(&m, &bad_mult).is_err());

        // 3. Forged total_real_roots
        let mut bad_roots_count = cert.clone();
        bad_roots_count.total_real_roots = 3;
        assert!(verify_eigenvalue_certificate(&m, &bad_roots_count).is_err());

        // 4. Forged total_algebraic_multiplicity
        let mut bad_total_mult = cert.clone();
        bad_total_mult.total_algebraic_multiplicity = 5;
        assert!(verify_eigenvalue_certificate(&m, &bad_total_mult).is_err());

        // 5. Omitted eigenvalue (dropped root)
        let mut dropped_ev = cert.clone();
        dropped_ev.eigenvalues.pop();
        assert!(verify_eigenvalue_certificate(&m, &dropped_ev).is_err());

        // 6. Duplicate eigenvalue
        let mut dup_ev = cert.clone();
        dup_ev.eigenvalues.push(dup_ev.eigenvalues[0].clone());
        assert!(verify_eigenvalue_certificate(&m, &dup_ev).is_err());

        // 7. Swapped eigenvalue order (violates ascending order)
        let mut swapped_ev = cert.clone();
        swapped_ev.eigenvalues.swap(0, 1);
        assert!(verify_eigenvalue_certificate(&m, &swapped_ev).is_err());

        // 8. Zero multiplicity
        let mut zero_mult = cert.clone();
        zero_mult.eigenvalues[0].multiplicity = 0;
        assert!(verify_eigenvalue_certificate(&m, &zero_mult).is_err());

        // 9. Non-square matrix
        let non_square = Matrix::new(2, 3, vec![num(1); 6]).unwrap();
        assert!(matches!(
            verify_eigenvalue_certificate(&non_square, &cert),
            Err(MatrixError::NotSquare(2, 3))
        ));

        // 10. Symbolic entries
        let sym_matrix =
            Matrix::new(2, 2, vec![num(2), Expr::symbol("x"), num(0), num(5)]).unwrap();
        assert!(matches!(
            verify_eigenvalue_certificate(&sym_matrix, &cert),
            Err(MatrixError::UnsupportedCertificateDomain)
        ));
    }
}
