//! Determinants over Q[x] by band recurrences or exact interpolation. The verifier evaluates
//! the original entries and checks pivoted rational LU at enough distinct
//! points to prove the entire polynomial identity, including a zero result.

use crate::structured::Work;
use crate::{Matrix, MatrixError, SparseMatrix, from_rational, numeric_value};
use fsym_budget::{BudgetMeter, Dimension, Unbounded};
use fsym_core::{BigRational, Expr, Symbol};
use fsym_polys::UnivariatePoly as Poly;

const MAX_AXIS: usize = 1024;
const MAX_DEGREE: usize = 64;
const MAX_SOURCE_HEIGHT: u64 = 4096;
const MAX_NODES: usize = 8192;
const MAX_SAMPLE_ROWS: usize = 8192;

// Bound the combined proposal and all reference LU samples.
const MAX_WORK: u64 = 25_000_000;

fn steps(meter: &mut impl BudgetMeter, amount: usize) -> Result<(), MatrixError> {
    meter.checkpoint().map_err(crate::determinant_meter_error)?;
    meter
        .charge(Dimension::ComputeSteps, amount.max(1) as u64)
        .map_err(crate::determinant_meter_error)
}
fn storage(meter: &mut impl BudgetMeter, bytes: usize) -> Result<(), MatrixError> {
    meter.checkpoint().map_err(crate::determinant_meter_error)?;
    meter
        .charge_batch(&[
            (Dimension::AllocationCount, 1),
            (Dimension::MemoryBytes, bytes.max(1) as u64),
        ])
        .map_err(crate::determinant_meter_error)
}

fn limit() -> MatrixError {
    MatrixError::ResourceLimit("polynomial determinant source or work bound".into())
}

fn poly_error(error: fsym_polys::PolyError) -> MatrixError {
    MatrixError::InvalidPolynomial(error.to_string())
}

// h bounds both the common denominator and the sum of absolute integer
// coefficients after clearing that denominator by 2^h. Addition needs one
// extra bit; multiplication adds heights. Bound syntax *before* expansion.
#[derive(Clone, Copy, Default)]
struct Size {
    degree: usize,
    height: u64,
}

struct Source<'a> {
    symbol: Option<&'a Symbol>,
    nodes: usize,
}

impl<'a> Source<'a> {
    fn inspect(
        &mut self,
        expr: &'a Expr,
        depth: usize,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<Size>, MatrixError> {
        steps(meter, 1)?;
        self.nodes += 1;
        if self.nodes > MAX_NODES || depth > 32 {
            return Err(limit());
        }
        let size = match expr {
            Expr::Integer(n) => Size {
                degree: 0,
                height: n.bits(),
            },
            Expr::Rational(r) => Size {
                degree: 0,
                height: r.numer().bits().max(r.denom().bits()),
            },
            Expr::Sym(s) => {
                if s.name.len() > 1024 {
                    return Err(limit());
                }
                if self.symbol.is_some_and(|previous| previous != s) {
                    return Ok(None);
                }
                self.symbol = Some(s);
                Size {
                    degree: 1,
                    height: 0,
                }
            }
            Expr::Add(children) | Expr::Mul(children) => {
                let add = matches!(expr, Expr::Add(_));
                let mut total = Size::default();
                for child in children {
                    let Some(next) = self.inspect(child, depth + 1, meter)? else {
                        return Ok(None);
                    };
                    total.degree = if add {
                        total.degree.max(next.degree)
                    } else {
                        total.degree + next.degree
                    };
                    total.height += next.height + u64::from(add);
                    if total.degree > MAX_DEGREE || total.height > MAX_SOURCE_HEIGHT {
                        return Err(limit());
                    }
                }
                total
            }
            Expr::Pow(base, exponent) => {
                let Expr::Integer(n) = exponent.as_ref() else {
                    return Ok(None);
                };
                // Only positive powers are polynomial on the entire source domain.
                let Ok(power) = usize::try_from(n) else {
                    return Ok(None);
                };
                if power == 0 {
                    return Ok(None);
                }
                if power > MAX_DEGREE {
                    return Err(limit());
                }
                let Some(base) = self.inspect(base, depth + 1, meter)? else {
                    return Ok(None);
                };
                Size {
                    degree: base.degree * power,
                    height: base.height * power as u64,
                }
            }
            _ => return Ok(None),
        };
        if size.degree > MAX_DEGREE || size.height > MAX_SOURCE_HEIGHT {
            return Err(limit());
        }
        Ok(Some(size))
    }
}

// Evaluate the admitted source tree directly. This reference path never
// lowers inputs using the producer's polynomial expansion or its row indexing.
fn evaluate(
    expr: &Expr,
    point: &BigRational,
    meter: &mut impl BudgetMeter,
) -> Result<BigRational, MatrixError> {
    steps(meter, 1)?;
    use num_traits::{One, Zero};
    match expr {
        Expr::Integer(n) => Ok(BigRational::from_integer(n.clone())),
        Expr::Rational(r) => Ok(r.clone()),
        Expr::Sym(_) => Ok(point.clone()),
        Expr::Add(children) => children.iter().try_fold(BigRational::zero(), |v, e| {
            Ok(v + evaluate(e, point, meter)?)
        }),
        Expr::Mul(children) => children.iter().try_fold(BigRational::one(), |v, e| {
            Ok(v * evaluate(e, point, meter)?)
        }),
        Expr::Pow(base, exp) => {
            if let Expr::Integer(n) = exp.as_ref()
                && let Some(k) = n.to_i64()
                && (1..=MAX_DEGREE as i64).contains(&k)
            {
                return evaluate(base, point, meter)?
                    .pow(k as i32)
                    .map_err(|_| limit());
            }
            Err(MatrixError::InvalidCertificate(
                "nonpolynomial source power".into(),
            ))
        }
        _ => Err(MatrixError::InvalidCertificate(
            "nonpolynomial source cell".into(),
        )),
    }
}

fn multiply(a: &Poly, b: &Poly, meter: &mut impl BudgetMeter) -> Result<Poly, MatrixError> {
    steps(meter, a.coeffs.len() * b.coeffs.len())?;
    storage(
        meter,
        (a.coeffs.len() + b.coeffs.len()) * std::mem::size_of::<BigRational>(),
    )?;
    a.mul(b).map_err(poly_error)
}

// A determinant monomial uses at most one cell on either axis. Start by
// paying the largest degree in every column. Paying a whole row instead can
// lower each column whose unique maximum is in that row to its runner-up.
// Those column savings are disjoint between rows, so all profitable rows
// can be selected together. Swapping axes gives another valid bound.
#[derive(Clone, Copy, Default)]
struct DegreePeak {
    degree: usize,
    runner_up: usize,
    owner: usize,
}

impl DegreePeak {
    fn record(&mut self, degree: usize, owner: usize) {
        if degree > self.degree {
            self.runner_up = self.degree;
            self.degree = degree;
            self.owner = owner;
        } else {
            // A tied maximum has no savings when just one axis is removed.
            self.runner_up = self.runner_up.max(degree);
        }
    }
}

fn degree_cover(rows: &[DegreePeak], columns: &[DegreePeak], savings: &mut [usize]) -> usize {
    savings.fill(0);
    let mut bound = 0;
    for column in columns {
        bound += column.degree;
        savings[column.owner] += column.degree - column.runner_up;
    }
    for (row, &saved) in rows.iter().zip(savings.iter()) {
        bound -= saved.saturating_sub(row.degree);
    }
    bound
}

struct PolynomialMatrix<'a> {
    n: usize,
    symbol: &'a Symbol,
    degree_bound: usize,
    entries: Vec<(usize, usize, &'a Expr, Poly)>,
    upper: bool,
    lower: bool,
}

#[derive(Clone, Copy)]
enum Structure {
    Tridiagonal,
    Hessenberg,
    General,
}

impl<'a> PolynomialMatrix<'a> {
    fn read(
        n: usize,
        entries: impl Iterator<Item = (usize, usize, &'a Expr)>,
        structure: Structure,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<Self>, MatrixError> {
        if n > MAX_AXIS {
            return Err(limit());
        }
        let mut source = Source {
            symbol: None,
            nodes: 0,
        };
        storage(meter, n * std::mem::size_of::<DegreePeak>())?;
        let mut rows = vec![DegreePeak::default(); n];
        storage(meter, n * std::mem::size_of::<DegreePeak>())?;
        let mut columns = vec![DegreePeak::default(); n];
        let mut height = 0;
        let mut originals = Vec::new();
        let (mut upper, mut lower) = (true, true);
        for (r, c, entry) in entries {
            steps(meter, 1)?;
            if entry.is_zero() {
                continue;
            }
            upper &= r <= c + 1;
            lower &= c <= r + 1;
            let admitted = match structure {
                Structure::Tridiagonal => upper && lower,
                Structure::Hessenberg => upper || lower,
                Structure::General => true,
            };
            if !admitted {
                return Ok(None);
            }
            let prior_nodes = source.nodes;
            let Some(size) = source.inspect(entry, 0, meter)? else {
                return Ok(None);
            };
            rows[r].record(size.degree, c);
            columns[c].record(size.degree, r);
            height += size.height;
            if height > MAX_SOURCE_HEIGHT {
                return Err(limit());
            }
            // Bound every expansion in from_expr before entering that bounded call.
            let nodes = source.nodes - prior_nodes;
            let terms = size.degree + 1;
            steps(
                meter,
                nodes * terms * terms * (1 + size.height.div_ceil(64) as usize),
            )?;
            storage(
                meter,
                nodes * terms * (96 + 2 * size.height.div_ceil(8) as usize),
            )?;
            originals.push((r, c, entry));
        }
        let Some(symbol) = source.symbol else {
            return Ok(None);
        };
        steps(meter, 6 * n)?;
        storage(meter, n * std::mem::size_of::<usize>())?;
        let mut savings = vec![0; n];
        let row_cover = degree_cover(&rows, &columns, &mut savings);
        let degree_bound = row_cover.min(degree_cover(&columns, &rows, &mut savings));
        if degree_bound > MAX_DEGREE || n * (degree_bound + 1) > MAX_SAMPLE_ROWS {
            return Err(limit());
        }
        let entries = originals
            .into_iter()
            .map(|(r, c, e)| Ok((r, c, e, Poly::from_expr(e, symbol).map_err(poly_error)?)))
            .collect::<Result<_, MatrixError>>()?;
        Ok(Some(Self {
            n,
            symbol,
            degree_bound,
            entries,
            upper,
            lower,
        }))
    }

    fn continuant(&self, meter: &mut impl BudgetMeter) -> Result<Poly, MatrixError> {
        storage(meter, self.n * std::mem::size_of::<[&Poly; 3]>())?;
        let zero = Poly::zero(self.symbol.clone());
        let mut rows = vec![[&zero; 3]; self.n];
        for (r, c, _, p) in &self.entries {
            rows[*r][c + 1 - r] = p;
        }
        let mut prior = zero.clone();
        let mut current = Poly::one(self.symbol.clone());
        for (r, &[lower, diagonal, _]) in rows.iter().enumerate() {
            let mut next = multiply(diagonal, &current, meter)?;
            if r != 0 && !lower.is_zero() && !rows[r - 1][2].is_zero() {
                let pair = multiply(lower, rows[r - 1][2], meter)?;
                next = next
                    .sub(&multiply(&pair, &prior, meter)?)
                    .map_err(poly_error)?;
            }
            prior = current;
            current = next;
        }
        Ok(current)
    }

    // Expand the final column of each leading principal minor D[k+1].
    // Removing row i and column k leaves D[i] times the subdiagonal
    // product over i..k. The cofactor sign is (-1)^(k-i). This works
    // across zero pivots and singular leading principal blocks.
    fn principal_minors(&self, meter: &mut impl BudgetMeter) -> Result<Poly, MatrixError> {
        if self.upper && self.lower {
            return self.continuant(meter);
        }
        storage(meter, self.n * 160 + self.entries.len() * 48)?;
        let mut columns = vec![Vec::new(); self.n];
        let mut subdiagonal = vec![None; self.n];
        for (row, col, _, p) in &self.entries {
            steps(meter, 1)?;
            // The lower Hessenberg case uses the transpose for generation.
            // Specialization checks always use the original coordinates.
            let (i, j) = if self.upper {
                (*row, *col)
            } else {
                (*col, *row)
            };
            if i > j {
                subdiagonal[j] = Some(p);
            } else {
                columns[j].push((i, p));
            }
        }
        let one = Poly::one(self.symbol.clone());
        let mut minors = Vec::with_capacity(self.n + 1);
        minors.push(one.clone());
        for (j, column) in columns.iter_mut().enumerate() {
            steps(
                meter,
                1 + column.len() * (1 + column.len()).ilog2() as usize,
            )?;
            column.sort_unstable_by_key(|&(i, _)| i);
            let mut last = j;
            let mut product = one.clone();
            let mut minor = Poly::zero(self.symbol.clone());
            'cofactors: for &(i, entry) in column.iter().rev() {
                while last > i {
                    last -= 1;
                    // A missing or zero link also eliminates all earlier cofactors.
                    let Some(link) = subdiagonal[last] else {
                        break 'cofactors;
                    };
                    if link.is_zero() {
                        break 'cofactors;
                    }
                    product = multiply(&product, link, meter)?;
                }
                let coefficient = multiply(entry, &product, meter)?;
                let term = multiply(&coefficient, &minors[i], meter)?;
                let length = term.coeffs.len().max(minor.coeffs.len());
                steps(meter, length)?;
                storage(meter, length * std::mem::size_of::<BigRational>())?;
                minor = if (j - i).is_multiple_of(2) {
                    minor.add(&term)
                } else {
                    minor.sub(&term)
                }
                .map_err(poly_error)?;
            }
            minors.push(minor);
        }
        minors
            .pop()
            .ok_or(MatrixError::ArithmeticInvariantViolation(
                "missing constant minor",
            ))
    }

    fn validate_candidate(
        &self,
        candidate: &Poly,
        meter: &mut impl BudgetMeter,
    ) -> Result<(), MatrixError> {
        steps(meter, self.degree_bound + 1)?;
        if candidate.coeffs.len() > self.degree_bound + 1
            || &candidate.gen_sym != self.symbol
            || candidate.validate_shape().is_err()
            || candidate.coeffs.iter().any(|c| {
                c.numer().bits().max(c.denom().bits()) > MAX_SOURCE_HEIGHT + 2 * MAX_AXIS as u64
            })
        {
            return Err(MatrixError::InvalidCertificate(
                "polynomial determinant generator or degree".into(),
            ));
        }
        Ok(())
    }

    fn samples(
        &self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Vec<(BigRational, BigRational)>, MatrixError> {
        storage(
            meter,
            (self.degree_bound + 1) * 2 * std::mem::size_of::<BigRational>(),
        )?;
        let mut samples = Vec::with_capacity(self.degree_bound + 1);
        for i in 0..=self.degree_bound {
            let point =
                BigRational::from_integer((i as i64 - (self.degree_bound / 2) as i64).into());
            storage(meter, self.entries.len() * 128)?;
            let evaluated = self
                .entries
                .iter()
                .map(|(r, c, e, _)| Ok(((*r, *c), from_rational(evaluate(e, &point, meter)?))))
                .collect::<Result<_, MatrixError>>()?;
            let matrix = SparseMatrix::new(self.n, self.n, evaluated)?;
            let reference = matrix.metered_rational_det(meter)?;
            let determinant =
                numeric_value(&reference).ok_or(MatrixError::ArithmeticInvariantViolation(
                    "polynomial determinant specialization was not rational",
                ))?;
            samples.push((point, determinant));
        }
        Ok(samples)
    }

    // Consecutive integer abscissae make the denominator in column k of
    // the Newton divided-difference table exactly k, even at singular samples.
    fn interpolate(
        &self,
        samples: &[(BigRational, BigRational)],
        meter: &mut impl BudgetMeter,
    ) -> Result<Poly, MatrixError> {
        storage(meter, samples.len() * std::mem::size_of::<BigRational>())?;
        let mut differences: Vec<_> = samples.iter().map(|(_, value)| value.clone()).collect();
        for k in 1..differences.len() {
            steps(meter, 2 * (differences.len() - k))?;
            let divisor = BigRational::from_integer((k as u64).into());
            for i in (k..differences.len()).rev() {
                differences[i] = (&differences[i] - &differences[i - 1]) / &divisor;
            }
        }
        // Convert the Newton basis to monomials by nested multiplication.
        use num_traits::One;
        let mut result = Poly::new(
            self.symbol.clone(),
            vec![differences[self.degree_bound].clone()],
        );
        for i in (0..self.degree_bound).rev() {
            let factor = Poly::new(
                self.symbol.clone(),
                vec![-&samples[i].0, BigRational::one()],
            );
            result = multiply(&result, &factor, meter)?
                .add(&Poly::new(
                    self.symbol.clone(),
                    vec![differences[i].clone()],
                ))
                .map_err(poly_error)?;
        }
        Ok(result)
    }

    fn check_samples(
        &self,
        candidate: &Poly,
        samples: &[(BigRational, BigRational)],
        meter: &mut impl BudgetMeter,
    ) -> Result<(), MatrixError> {
        for (point, determinant) in samples {
            steps(meter, 1 + 2 * candidate.coeffs.len())?;
            if candidate.eval(point) != *determinant {
                return Err(MatrixError::InvalidCertificate(
                    "polynomial determinant specialization".into(),
                ));
            }
        }
        Ok(())
    }
}

fn checked<'a>(
    n: usize,
    entries: impl Iterator<Item = (usize, usize, &'a Expr)>,
    structure: Structure,
    caller: &mut impl BudgetMeter,
) -> Result<Option<Expr>, MatrixError> {
    let mut meter = Work::with_step_limit(caller, MAX_WORK);
    steps(&mut meter, 1)?;
    let Some(source) = PolynomialMatrix::read(n, entries, structure, &mut meter)? else {
        return Ok(None);
    };
    let samples = source.samples(&mut meter)?;
    let candidate = if source.upper || source.lower {
        source.principal_minors(&mut meter)?
    } else {
        source.interpolate(&samples, &mut meter)?
    };
    // Each sample has its own checked LU. Agreement at d+1 distinct points
    // proves the candidate for every value of the original generator.
    source.validate_candidate(&candidate, &mut meter)?;
    source.check_samples(&candidate, &samples, &mut meter)?;
    storage(&mut meter, candidate.coeffs.len() * 128)?;
    let mut output = candidate.to_expr();
    // Dense polynomial coefficients are stored by degree. Public Add equality
    // and hashing require the scalar expression's canonical argument order.
    if let Expr::Add(terms) = &mut output {
        steps(&mut meter, terms.len() * terms.len().ilog2() as usize)?;
        fsym_core::canonicalize_add_args(terms);
    }
    steps(&mut meter, 1)?;
    Ok(Some(output))
}

impl Matrix {
    pub(crate) fn univariate_polynomial_det(&self) -> Result<Option<Expr>, MatrixError> {
        let n = self.rows;
        checked(
            n,
            self.data.iter().enumerate().map(|(i, e)| (i / n, i % n, e)),
            Structure::General,
            &mut Unbounded,
        )
    }
}

impl SparseMatrix {
    /// A checked determinant over Q[x] for a square tridiagonal source.
    /// Unsupported structure or scalar syntax returns None. Resource failures
    /// are terminal. Only stored coordinates are inspected or materialized.
    pub fn tridiagonal_polynomial_det(&self) -> Result<Option<Expr>, MatrixError> {
        self.polynomial_det(Structure::Tridiagonal, &mut Unbounded)
    }

    /// Checked polynomial determinant for either upper or lower Hessenberg structure.
    pub fn hessenberg_polynomial_det(&self) -> Result<Option<Expr>, MatrixError> {
        self.polynomial_det(Structure::Hessenberg, &mut Unbounded)
    }

    /// Checked determinant of a matrix over Q[x] on any sparsity pattern.
    pub fn univariate_polynomial_det(&self) -> Result<Option<Expr>, MatrixError> {
        self.metered_univariate_polynomial_det(&mut Unbounded)
    }

    pub(crate) fn metered_univariate_polynomial_det(
        &self,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<Expr>, MatrixError> {
        self.polynomial_det(Structure::General, meter)
    }

    fn polynomial_det(
        &self,
        structure: Structure,
        meter: &mut impl BudgetMeter,
    ) -> Result<Option<Expr>, MatrixError> {
        meter.checkpoint().map_err(crate::determinant_meter_error)?;
        if self.rows() != self.cols() {
            return Err(MatrixError::NotSquare(self.rows(), self.cols()));
        }
        checked(
            self.rows(),
            self.entries().iter().map(|(&(r, c), e)| (r, c, e)),
            structure,
            meter,
        )
    }

    /// Verify an untrusted determinant polynomial against the original sparse
    /// matrix, independently of the division-free continuant producer.
    pub fn verify_tridiagonal_polynomial_determinant(
        &self,
        candidate: &Poly,
    ) -> Result<(), MatrixError> {
        self.verify_polynomial_det(candidate, Structure::Tridiagonal)
    }

    /// Check the claimed polynomial against the original Hessenberg source at
    /// more distinct rational points than its determinant's degree bound.
    pub fn verify_hessenberg_polynomial_determinant(
        &self,
        candidate: &Poly,
    ) -> Result<(), MatrixError> {
        self.verify_polynomial_det(candidate, Structure::Hessenberg)
    }

    /// Check an independently supplied candidate against the original univariate matrix.
    pub fn verify_univariate_polynomial_determinant(
        &self,
        candidate: &Poly,
    ) -> Result<(), MatrixError> {
        self.verify_polynomial_det(candidate, Structure::General)
    }

    fn verify_polynomial_det(
        &self,
        candidate: &Poly,
        structure: Structure,
    ) -> Result<(), MatrixError> {
        if self.rows() != self.cols() {
            return Err(MatrixError::NotSquare(self.rows(), self.cols()));
        }
        let mut caller = Unbounded;
        let mut meter = Work::with_step_limit(&mut caller, MAX_WORK);
        let band = PolynomialMatrix::read(
            self.rows(),
            self.entries().iter().map(|(&(r, c), e)| (r, c, e)),
            structure,
            &mut meter,
        )?
        .ok_or_else(|| {
            MatrixError::InvalidCertificate(
                "expected the requested univariate polynomial matrix structure".into(),
            )
        })?;
        band.validate_candidate(candidate, &mut meter)?;
        let samples = band.samples(&mut meter)?;
        band.check_samples(candidate, &samples, &mut meter)
    }
}

#[cfg(test)]
mod degree_tests {
    use super::*;

    #[test]
    fn mixed_covers_bound_every_leibniz_term_in_three_dimensions() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for pattern in 0..3usize.pow(9) {
            let mut code = pattern;
            let degrees: [[usize; 3]; 3] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    let digit = code % 3;
                    code /= 3;
                    digit
                })
            });
            let mut rows = [DegreePeak::default(); 3];
            let mut columns = rows;
            for (r, row) in degrees.iter().enumerate() {
                for (c, &degree) in row.iter().enumerate() {
                    rows[r].record(degree, c);
                    columns[c].record(degree, r);
                }
            }
            let mut savings = [0; 3];
            let row_cover = degree_cover(&rows, &columns, &mut savings);
            let bound = row_cover.min(degree_cover(&columns, &rows, &mut savings));
            for [i, j, k] in permutations {
                assert!(bound >= degrees[0][i] + degrees[1][j] + degrees[2][k]);
            }
        }
    }
}
