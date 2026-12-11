//! Bounded polynomial integer powers with an independent reference replay.
//!
//! Generation uses right-to-left binary exponentiation and scatter products.
//! Acceptance re-reads the original source, checks negative-power inverse
//! witnesses in both orders, and replays the exponent from left to right with
//! coefficient-dot products. Every phase shares the same cumulative Work.

use super::unit_pivot::{self, Expected, identity, matrix_product, reference_product};
use super::{
    BigRational, BudgetMeter, MAX_DEGREE, MAX_TERMS, MAX_TOTAL_TERMS, Matrix, MatrixError,
    Polynomial, PolynomialMatrix, Result, Work, copy_symbols, limit, same_coefficient, total_terms,
    zero,
};
use num_traits::Zero;
use std::collections::BTreeSet;

struct PowerCandidate {
    inverse: Option<Matrix>,
    power: Matrix,
}

fn invalid(message: &str) -> MatrixError {
    MatrixError::InvalidCertificate(format!("polynomial integer power: {message}"))
}

/// Compute each requested coefficient independently by complementary-power
/// lookup. This reference implementation must not call scatter multiplication
/// or the generator's exponentiation loop.
fn dot_product(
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
        return Err(invalid("reference product has incompatible matrices"));
    }
    let mut entries = work.vector(left.rows * right.cols)?;
    let mut count = 0usize;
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
                            let exponent = lp.checked_add(rp).ok_or_else(|| {
                                limit("polynomial power reference exponent overflow")
                            })?;
                            degree = degree
                                .checked_add(exponent)
                                .filter(|degree| *degree <= MAX_DEGREE)
                                .ok_or_else(|| {
                                    limit("polynomial power reference total degree exceeds 64")
                                })?;
                            key.push(exponent);
                        }
                        work.tick(
                            (u64::from(powers.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1),
                        )?;
                        if !powers.contains(&key) {
                            if powers.len() == MAX_TOTAL_TERMS {
                                return Err(limit(
                                    "polynomial power reference coefficient universe",
                                ));
                            }
                            work.storage(64)?;
                            powers.insert(key);
                        }
                    }
                }
            }
            let mut entry = Polynomial::new();
            for key in powers {
                work.storage(128)?;
                let mut coefficient = (BigRational::zero(), BigRational::zero());
                for inner in 0..left.cols {
                    work.tick(1)?;
                    for (p, value) in left.get(row, inner) {
                        work.tick(key.len() as u64 + 1)?;
                        if p.iter().zip(&key).any(|(power, total)| power > total) {
                            continue;
                        }
                        let mut complement = work.vector(key.len())?;
                        complement.extend(key.iter().zip(p).map(|(total, power)| total - power));
                        let other = right.get(inner, column);
                        work.tick(
                            (u64::from(other.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1),
                        )?;
                        if let Some(value_right) = other.get(&complement) {
                            let term = work.multiply(value, value_right)?;
                            coefficient = work.add(&coefficient, &term)?;
                        }
                    }
                }
                if !zero(&coefficient) {
                    if entry.len() == MAX_TERMS {
                        return Err(limit("polynomial power reference exceeds 256 cell terms"));
                    }
                    work.tick(
                        (u64::from(entry.len().max(1).ilog2()) + 2) * (key.len() as u64 + 1),
                    )?;
                    work.storage(192)?;
                    entry.insert(key, coefficient);
                }
            }
            total_terms(&mut count, entry.len())?;
            entries.push(entry);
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

fn same_matrix(
    left: &PolynomialMatrix,
    right: &PolynomialMatrix,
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
    if left.rows != right.rows || left.cols != right.cols || left.generators != right.generators {
        return Ok(false);
    }
    for (a, b) in left.entries.iter().zip(&right.entries) {
        work.tick(1)?;
        if a.len() != b.len() {
            return Ok(false);
        }
        for ((p, coefficient), (q, other)) in a.iter().zip(b) {
            work.tick(p.len() as u64 + 1)?;
            if p != q || !same_coefficient(coefficient, other, work)? {
                return Ok(false);
            }
        }
    }
    work.tick(1)?;
    Ok(true)
}

fn generate(
    matrix: &Matrix,
    exponent: i64,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<PowerCandidate> {
    // Original-source interpretation also applies to exponents zero and one.
    let original = PolynomialMatrix::read(matrix, work)?;
    if original.rows != original.cols {
        return Err(MatrixError::NotSquare(original.rows, original.cols));
    }
    let mut result = identity(&original, work)?;
    let (mut factor, inverse) = if exponent < 0 {
        let rhs = unit_pivot::identity_rhs(matrix, work)?;
        let candidate = unit_pivot::generate(matrix, &rhs, work)?;
        let inverse = candidate.left_inverse;
        let factor = PolynomialMatrix::read_in_ring(&inverse, &original.generators, work)?;
        (factor, Some(inverse))
    } else {
        (original, None)
    };
    let mut remaining = exponent.unsigned_abs();
    while remaining != 0 {
        work.tick(1)?;
        if remaining & 1 != 0 {
            result = matrix_product(&result, &factor, work)?;
        }
        remaining >>= 1;
        if remaining != 0 {
            factor = matrix_product(&factor, &factor, work)?;
        }
    }
    let power = result.into_matrix(work)?;
    work.tick(1)?;
    Ok(PowerCandidate { inverse, power })
}

fn verify_power(
    matrix: &Matrix,
    exponent: i64,
    candidate: &PowerCandidate,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    let original = PolynomialMatrix::read(matrix, work)?;
    let proposed = PolynomialMatrix::read_in_ring(&candidate.power, &original.generators, work)?;
    if original.rows != original.cols
        || proposed.rows != original.rows
        || proposed.cols != original.cols
    {
        return Err(invalid("source or proposed power has the wrong shape"));
    }
    let mut expected = identity(&original, work)?;
    let base = if exponent < 0 {
        let inverse = candidate
            .inverse
            .as_ref()
            .ok_or_else(|| invalid("negative power has no inverse witness"))?;
        let inverse = PolynomialMatrix::read_in_ring(inverse, &original.generators, work)?;
        if inverse.rows != original.rows || inverse.cols != original.cols {
            return Err(invalid("inverse witness has the wrong shape"));
        }
        if !reference_product(&original, &inverse, Expected::Identity, work)?
            || !reference_product(&inverse, &original, Expected::Identity, work)?
        {
            return Err(invalid("inverse witness fails an original-source identity"));
        }
        inverse
    } else {
        if candidate.inverse.is_some() {
            return Err(invalid(
                "nonnegative power has an unexpected inverse witness",
            ));
        }
        original
    };
    let magnitude = exponent.unsigned_abs();
    for bit in (0..u64::BITS - magnitude.leading_zeros()).rev() {
        work.tick(1)?;
        expected = dot_product(&expected, &expected, work)?;
        if magnitude & (1u64 << bit) != 0 {
            expected = dot_product(&expected, &base, work)?;
        }
    }
    if !same_matrix(&expected, &proposed, work)? {
        return Err(invalid(
            "proposed power differs from original-source replay",
        ));
    }
    work.tick(1)
}

impl Matrix {
    /// Checked integer powers over Q(i)[x_1, ..., x_k].
    ///
    /// Nonnegative exponents admit every supported polynomial matrix, including
    /// singular matrices. Negative exponents require a polynomial inverse with
    /// constant nonzero determinant. Every original expression is interpreted
    /// even for exponent zero or one; no symbolic denominator is assumed safe.
    /// An independent coefficient-dot replay checks the proposed power and,
    /// for negative exponents, both inverse identities against the source.
    ///
    /// Source admission, inverse generation, both exponentiation passes and
    /// publication share one 20M-step/256MiB ledger and the caller's meter.
    /// Existing bounds remain: axes 32, eight typed coordinates, degree 64,
    /// 256 terms per cell, 16384 terms per matrix, 4096-bit input/output
    /// rational components and 8192-bit intermediate components. The full
    /// i64 exponent range is admitted subject to these bounds. This is an
    /// in-process exact reference check, not a portable proof certificate.
    pub fn metered_polynomial_power(
        &self,
        exponent: i64,
        meter: &mut impl BudgetMeter,
    ) -> Result<Self> {
        let mut work = Work::new(meter);
        let candidate = generate(self, exponent, &mut work)?;
        verify_power(self, exponent, &candidate, &mut work)?;
        work.tick(1)?;
        Ok(candidate.power)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_budget::Unbounded;
    use fsym_core::{Expr, Symbol, SymbolIdentity};
    use std::sync::Arc;

    fn source() -> Matrix {
        let x = Expr::symbol("x");
        Matrix::new(
            2,
            2,
            vec![
                Expr::Add(vec![Expr::from_i64(1), x.clone()]),
                Expr::Mul(vec![Expr::from_i64(-1), x.clone()]),
                x.clone(),
                Expr::Add(vec![
                    Expr::from_i64(1),
                    Expr::Mul(vec![Expr::from_i64(-1), x]),
                ]),
            ],
        )
        .unwrap()
    }

    fn assert_invalid(matrix: &Matrix, exponent: i64, candidate: &PowerCandidate) {
        assert!(matches!(
            verify_power(matrix, exponent, candidate, &mut Work::new(&mut Unbounded)),
            Err(MatrixError::InvalidCertificate(_)),
        ));
    }

    #[test]
    fn independent_replay_rejects_each_changed_coefficient_and_extra_monomial() {
        let matrix = source();
        for exponent in [-3, 0, 1, 5] {
            for index in 0..4 {
                let mut candidate =
                    generate(&matrix, exponent, &mut Work::new(&mut Unbounded)).unwrap();
                candidate.power.data[index] =
                    Expr::Add(vec![candidate.power.data[index].clone(), Expr::from_i64(1)]);
                assert_invalid(&matrix, exponent, &candidate);
            }
            let mut candidate =
                generate(&matrix, exponent, &mut Work::new(&mut Unbounded)).unwrap();
            candidate.power.data[0] = Expr::Add(vec![
                candidate.power.data[0].clone(),
                Expr::Pow(Arc::new(Expr::symbol("x")), Arc::new(Expr::from_i64(3))),
            ]);
            assert_invalid(&matrix, exponent, &candidate);
        }
    }

    #[test]
    fn proposed_power_and_inverse_shapes_presence_and_values_are_untrusted() {
        let matrix = source();
        let mut candidate = generate(&matrix, 3, &mut Work::new(&mut Unbounded)).unwrap();
        candidate.power = Matrix::eye(1).unwrap();
        assert_invalid(&matrix, 3, &candidate);

        let mut candidate = generate(&matrix, -2, &mut Work::new(&mut Unbounded)).unwrap();
        candidate.inverse = Some(Matrix::eye(1).unwrap());
        assert_invalid(&matrix, -2, &candidate);
        candidate.inverse = Some(Matrix::eye(2).unwrap());
        assert_invalid(&matrix, -2, &candidate);
        candidate.inverse = None;
        assert_invalid(&matrix, -2, &candidate);

        let mut candidate = generate(&matrix, 0, &mut Work::new(&mut Unbounded)).unwrap();
        candidate.inverse = Some(Matrix::eye(2).unwrap());
        assert_invalid(&matrix, 0, &candidate);

        for index in 0..4 {
            let mut candidate = generate(&matrix, -2, &mut Work::new(&mut Unbounded)).unwrap();
            let inverse = candidate.inverse.as_mut().unwrap();
            inverse.data[index] = Expr::Add(vec![inverse.data[index].clone(), Expr::symbol("x")]);
            assert_invalid(&matrix, -2, &candidate);
        }
    }

    #[test]
    fn reference_reinterprets_originals_and_both_untrusted_witness_sources() {
        let matrix = source();
        let pole = Expr::Mul(vec![
            Expr::from_i64(0),
            Expr::Pow(Arc::new(Expr::from_i64(0)), Arc::new(Expr::from_i64(-1))),
        ]);
        for exponent in [-2, 0, 1, 3] {
            let mut candidate =
                generate(&matrix, exponent, &mut Work::new(&mut Unbounded)).unwrap();
            let mut changed_source = matrix.clone();
            changed_source.data[0] =
                Expr::Add(vec![changed_source.data[0].clone(), Expr::symbol("x")]);
            if exponent != 0 {
                assert_invalid(&changed_source, exponent, &candidate);
            }
            changed_source.data[0] = pole.clone();
            assert_eq!(
                verify_power(
                    &changed_source,
                    exponent,
                    &candidate,
                    &mut Work::new(&mut Unbounded)
                ),
                Err(MatrixError::DivisionByZero),
            );
            candidate.power.data[0] = pole.clone();
            assert_eq!(
                verify_power(
                    &matrix,
                    exponent,
                    &candidate,
                    &mut Work::new(&mut Unbounded)
                ),
                Err(MatrixError::DivisionByZero),
            );
        }
        let mut candidate = generate(&matrix, -2, &mut Work::new(&mut Unbounded)).unwrap();
        candidate.inverse.as_mut().unwrap().data[0] = pole;
        assert_eq!(
            verify_power(&matrix, -2, &candidate, &mut Work::new(&mut Unbounded)),
            Err(MatrixError::DivisionByZero),
        );
    }

    #[test]
    fn same_spelling_cannot_forge_a_new_typed_coordinate() {
        let matrix = source();
        let forged = Expr::Sym(Symbol::with_identity(
            "x",
            SymbolIdentity::from_assumptions_digest([7; 32]),
        ));
        for change_inverse in [false, true] {
            let mut candidate = generate(&matrix, -1, &mut Work::new(&mut Unbounded)).unwrap();
            let witness = if change_inverse {
                candidate.inverse.as_mut().unwrap()
            } else {
                &mut candidate.power
            };
            witness.data[1] = forged.clone();
            assert_invalid(&matrix, -1, &candidate);
        }
    }

    #[test]
    fn malformed_original_storage_does_not_take_the_zero_power_shortcut() {
        let malformed = Matrix {
            rows: 1,
            cols: 1,
            data: Vec::new(),
        };
        assert!(matches!(
            malformed.metered_polynomial_power(0, &mut Unbounded),
            Err(MatrixError::InvalidStorageLength(..)),
        ));
    }
}
