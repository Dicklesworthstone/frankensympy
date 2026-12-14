//! # fsym-solvers
//!
//! Bounded algebraic, polynomial-system, and selected ODE solving routines.
//!
//! This crate does not yet provide the full SymPy `solveset` or `dsolve` surfaces.

pub mod algebraic_expression;
pub mod complex_root_disk_decimals;
pub mod complex_root_isolation;
pub mod complex_roots;
pub mod exact_ode;
pub mod inequality;
pub mod lambert;
pub mod localized_components;
pub mod ode;
pub mod pde;
pub mod pell;
pub mod polynomial_components;
pub mod polynomial_graph;
pub mod polysys;
pub mod rational_graph;
pub mod real_equation;
pub mod real_polysys;
pub mod real_rational;
pub mod real_rur;
pub mod system;
pub mod univariate;

pub use exact_ode::{exact_ode_potential, verify_exact_ode_potential};
pub use ode::*;
pub use real_equation::{
    MAX_REAL_CONSTRAINTS, MAX_REAL_FORMULA_DEPTH, MAX_REAL_FORMULA_FANOUT, MAX_REAL_FORMULA_NODES,
    RealConstraint, RealEquationError, RealFormula, RealRelation, VerifiedRealConstraints,
    VerifiedRealEquation, VerifiedRealInequality, metered_solve_real_constraints,
    metered_solve_real_equation, metered_solve_real_inequality, solve_real_constraints,
    solve_real_equation, solve_real_inequality,
};
pub use system::*;

use fsym_core::{BigRational, Expr, Symbol};
use fsym_polys::UnivariatePoly;
use num_traits::identities::{One, Zero};
use std::ops::{Add, Mul};
use std::sync::Arc;
use thiserror::Error;

const MAX_VERIFIER_INPUT_NODES: usize = 256;
const MAX_VERIFIER_INPUT_DEPTH: usize = 64;
const MAX_VERIFIER_INPUT_FANOUT: usize = 64;
const MAX_VERIFIER_INPUT_NUMERIC_LIMBS: u64 = 4_096;
pub(crate) const MAX_VERIFIER_INPUT_TEXT_BYTES: usize = 16_384;

/// Iterative trust-boundary preflight used before recursive differentiation,
/// substitution, expansion, or simplification in public residual verifiers.
pub(crate) fn verifier_inputs_within_bounds<'a>(
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> bool {
    let mut stack = Vec::new();
    for expression in expressions {
        if stack.len() == MAX_VERIFIER_INPUT_NODES {
            return false;
        }
        stack.push((expression, 0usize));
    }

    let mut visited = 0usize;
    let mut numeric_limbs = 0u64;
    let mut text_bytes = 0usize;
    while let Some((expression, depth)) = stack.pop() {
        if depth > MAX_VERIFIER_INPUT_DEPTH || visited == MAX_VERIFIER_INPUT_NODES {
            return false;
        }
        visited += 1;
        let (expression_numeric_limbs, expression_text_bytes) = match expression {
            Expr::Sym(symbol) => (0, symbol.name.len()),
            Expr::Integer(value) => (value.limb_count(), 0),
            Expr::Rational(value) => (
                match value
                    .numer()
                    .limb_count()
                    .checked_add(value.denom().limb_count())
                {
                    Some(limbs) => limbs,
                    None => return false,
                },
                0,
            ),
            Expr::Function(name, _) => (0, name.len()),
            Expr::Add(_) | Expr::Mul(_) | Expr::Pow(_, _) | Expr::Const(_) => (0, 0),
        };
        numeric_limbs = match numeric_limbs.checked_add(expression_numeric_limbs) {
            Some(limbs) if limbs <= MAX_VERIFIER_INPUT_NUMERIC_LIMBS => limbs,
            _ => return false,
        };
        text_bytes = match text_bytes.checked_add(expression_text_bytes) {
            Some(bytes) if bytes <= MAX_VERIFIER_INPUT_TEXT_BYTES => bytes,
            _ => return false,
        };
        let children: &[Expr] = match expression {
            Expr::Add(terms) | Expr::Mul(terms) | Expr::Function(_, terms) => terms,
            Expr::Pow(base, exponent) => {
                if stack.len() > MAX_VERIFIER_INPUT_NODES.saturating_sub(2) {
                    return false;
                }
                stack.push((exponent, depth + 1));
                stack.push((base, depth + 1));
                continue;
            }
            Expr::Sym(_) | Expr::Integer(_) | Expr::Rational(_) | Expr::Const(_) => continue,
        };
        if children.len() > MAX_VERIFIER_INPUT_FANOUT
            || stack.len() > MAX_VERIFIER_INPUT_NODES.saturating_sub(children.len())
        {
            return false;
        }
        stack.extend(children.iter().map(|child| (child, depth + 1)));
    }
    true
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SolverError {
    #[error("No solution found for equation")]
    NoSolution,
    #[error("Infinite solutions for underdetermined system")]
    InfiniteSolutions,
    #[error("Non-linear equation degree {0} not supported by exact solver")]
    UnsupportedDegree(usize),
    #[error("Expression is non-linear in the target variable")]
    NonLinear,
    #[error("Invalid polynomial system: {0}")]
    InvalidSystem(String),
    #[error("The available exact solver cannot establish a complete solution set: {0}")]
    IncompleteSolutionSet(String),
}

/// Solve a univariate polynomial equation `poly(x) = 0`.
pub fn solve_poly(poly: &UnivariatePoly) -> Result<Vec<Expr>, SolverError> {
    poly.validate_shape()
        .map_err(|error| SolverError::InvalidSystem(error.to_string()))?;
    if poly.is_zero() {
        return Err(SolverError::InfiniteSolutions);
    }
    match poly.degree() {
        None => Err(SolverError::InfiniteSolutions),
        Some(0) => Err(SolverError::NoSolution), // c = 0 with c != 0
        Some(1) => {
            // c0 + c1 * x = 0 => x = -c0 / c1
            let [c0, c1] = poly.coeffs.as_slice() else {
                return Err(SolverError::InvalidSystem(
                    "degree-one polynomial does not have exactly two coefficients".to_string(),
                ));
            };
            let root = -c0 / c1;
            let expr = if root.is_integer() {
                Expr::Integer(root.to_integer())
            } else {
                Expr::Rational(root)
            };
            Ok(vec![expr])
        }
        Some(2) => {
            // Quadratic equation: c0 + c1*x + c2*x^2 = 0
            // x = (-c1 ± sqrt(c1^2 - 4*c0*c2)) / (2*c2)
            let [c0, c1, c2] = poly.coeffs.as_slice() else {
                return Err(SolverError::InvalidSystem(
                    "degree-two polynomial does not have exactly three coefficients".to_string(),
                ));
            };
            let disc = c1 * c1 - BigRational::from_integer(4.into()) * c0 * c2;
            let two_a_rat = c2 * BigRational::from_integer(2.into());
            if let Some(sqrt_disc_rat) = disc.exact_sqrt() {
                let r1_rat = (-c1 + &sqrt_disc_rat) / &two_a_rat;
                let r2_rat = (-c1 - sqrt_disc_rat) / two_a_rat;
                // Pinned oracle behavior: exact rational roots enumerate in
                // ascending order (upstream all_roots), so the +/- pair is
                // ordered by value, not by the sign of the discriminant
                // square (fra-g4w repeated-rational-roots slice).
                let ascending = r1_rat <= r2_rat;
                let e1 = if r1_rat.is_integer() {
                    Expr::Integer(r1_rat.to_integer())
                } else {
                    Expr::Rational(r1_rat)
                };
                let e2 = if r2_rat.is_integer() {
                    Expr::Integer(r2_rat.to_integer())
                } else {
                    Expr::Rational(r2_rat)
                };
                if ascending {
                    return Ok(vec![e1, e2]);
                }
                return Ok(vec![e2, e1]);
            }
            if disc > BigRational::zero() {
                return Ok(normalized_real_quadratic_pair(-c1, &two_a_rat, &disc));
            }
            let neg_b = Expr::Rational(-c1.clone());
            let two_a = Expr::Rational(two_a_rat);
            let disc_expr = Expr::Rational(disc);
            let sqrt_disc = Expr::Pow(
                std::sync::Arc::new(disc_expr),
                std::sync::Arc::new(Expr::Rational(BigRational::new(1.into(), 2.into()))),
            );
            let r1 = Expr::Mul(vec![
                Expr::Add(vec![neg_b.clone(), sqrt_disc.clone()]),
                Expr::Pow(
                    std::sync::Arc::new(two_a.clone()),
                    std::sync::Arc::new(Expr::from_i64(-1)),
                ),
            ]);
            let r2 = Expr::Mul(vec![
                Expr::Add(vec![neg_b, Expr::Mul(vec![Expr::from_i64(-1), sqrt_disc])]),
                Expr::Pow(
                    std::sync::Arc::new(two_a),
                    std::sync::Arc::new(Expr::from_i64(-1)),
                ),
            ]);
            Ok(vec![r1, r2])
        }
        Some(d) => {
            if let Ok(factorization) = fsym_polys::bounded_rational_root_decomposition(poly)
                && (factorization.factors.len() > 1
                    || factorization
                        .factors
                        .iter()
                        .any(|f| f.poly.degree().unwrap_or(0) < d))
            {
                let mut all_roots = Vec::new();
                for factor in &factorization.factors {
                    let factor_roots = solve_poly(&factor.poly)?;
                    for r in factor_roots {
                        if !all_roots.contains(&r) {
                            all_roots.push(r);
                        }
                    }
                }
                if !all_roots.is_empty() {
                    return Ok(all_roots);
                }
            }
            Err(SolverError::UnsupportedDegree(d))
        }
    }
}

/// Fold the rational center and the bounded square-factor normalization before
/// publishing an irrational quadratic pair. Leaving `(30 + sqrt(884))/2`
/// unevaluated here leaks an avoidable nested radical into Gram spectra.
/// Callers establish a positive discriminant and a nonzero denominator. The
/// existing small-divisor bound in `sqrt_rational` limits factor extraction;
/// an unfactored remainder remains an exact radical.
fn normalized_real_quadratic_pair(
    neg_b: BigRational,
    two_a: &BigRational,
    discriminant: &BigRational,
) -> Vec<Expr> {
    let center = fsym_core::elementary::rational_expr(neg_b / two_a);
    let offset = fsym_core::elementary::rational_expr(two_a.recip())
        * fsym_core::elementary::sqrt_rational(discriminant);
    vec![center.clone() + offset.clone(), center - offset]
}

/// Interpret `expr` as a polynomial of degree <= 1 in `var`, returning `(a, b)`
/// with `expr = a*var + b`. Numeric leaves are folded eagerly so common cases
fn as_rational(e: &Expr) -> Option<BigRational> {
    match e {
        Expr::Integer(n) => Some(BigRational::from_integer(n.clone())),
        Expr::Rational(r) => Some(r.clone()),
        _ => None,
    }
}

fn fold_expr(e: Expr) -> Expr {
    if let Some(r) = as_rational(&e) {
        if r.is_integer() {
            return Expr::Integer(r.to_integer());
        }
        return Expr::Rational(r);
    }
    e
}

/// Add two expressions, folding numeric pairs and dropping zero identities.
fn add_expr(x: Expr, y: Expr) -> Expr {
    match (as_rational(&x), as_rational(&y)) {
        (Some(a), Some(b)) => fold_expr(Expr::Rational(a + b)),
        (Some(a), None) => {
            if a.is_zero() {
                fold_expr(y)
            } else {
                x.add(y)
            }
        }
        (None, Some(b)) => {
            if b.is_zero() {
                fold_expr(x)
            } else {
                x.add(y)
            }
        }
        (None, None) => x.add(y),
    }
}

/// Multiply two expressions, folding numeric pairs and absorbing zero/one identities.
fn mul_expr(x: Expr, y: Expr) -> Expr {
    match (as_rational(&x), as_rational(&y)) {
        (Some(a), Some(b)) => fold_expr(Expr::Rational(a * b)),
        (Some(a), None) => {
            if a.is_zero() {
                Expr::from_i64(0)
            } else if a.is_one() {
                fold_expr(y)
            } else {
                x.mul(y)
            }
        }
        (None, Some(b)) => {
            if b.is_zero() {
                Expr::from_i64(0)
            } else if b.is_one() {
                fold_expr(x)
            } else {
                x.mul(y)
            }
        }
        (None, None) => x.mul(y),
    }
}

/// Interpret `expr` as a polynomial of degree <= 1 in `var`, returning `(a, b)`
/// with `expr = a*var + b`. Numeric leaves are folded eagerly so common cases
/// stay canonical.
fn linear_coeffs(expr: &Expr, var: &Symbol) -> Result<(Expr, Expr), SolverError> {
    let contains_var = |e: &Expr| e.free_symbols().iter().any(|s| s == var);

    match expr {
        Expr::Integer(_) | Expr::Rational(_) | Expr::Const(_) => {
            Ok((Expr::from_i64(0), expr.clone()))
        }
        Expr::Sym(s) if s == var => Ok((Expr::from_i64(1), Expr::from_i64(0))),
        Expr::Sym(_) => Ok((Expr::from_i64(0), expr.clone())),
        Expr::Add(terms) => {
            let mut acc = (Expr::from_i64(0), Expr::from_i64(0));
            for t in terms {
                let (a, b) = linear_coeffs(t, var)?;
                acc.0 = add_expr(acc.0, a);
                acc.1 = add_expr(acc.1, b);
            }
            Ok(acc)
        }
        Expr::Mul(factors) => {
            // At most one factor may contain `var`; the rest form a constant multiplier.
            let mut var_part: Option<(Expr, Expr)> = None;
            let mut constants: Vec<Expr> = Vec::new();
            for f in factors {
                if !contains_var(f) {
                    constants.push(f.clone());
                    continue;
                }
                if var_part.is_some() {
                    return Err(SolverError::NonLinear);
                }
                var_part = Some(linear_coeffs(f, var)?);
            }
            let k = constants
                .into_iter()
                .reduce(mul_expr)
                .unwrap_or_else(|| Expr::from_i64(1));
            match var_part {
                None => Ok((Expr::from_i64(0), expr.clone())),
                Some((a, b)) => Ok((mul_expr(k.clone(), a), mul_expr(k, b))),
            }
        }
        Expr::Pow(base, exp) => {
            // Both operands must be considered before treating a power as a
            // coefficient: a constant base does not make 2**var constant.
            if contains_var(exp) {
                return Err(SolverError::NonLinear);
            }
            if contains_var(base) {
                // Linear only through an exponent-1 passthrough: (expr)^1.
                if exp.as_ref() == &Expr::from_i64(1) {
                    return linear_coeffs(base, var);
                }
                return Err(SolverError::NonLinear);
            }
            Ok((Expr::from_i64(0), expr.clone()))
        }
        Expr::Function(_, args) => {
            if args.iter().any(contains_var) {
                return Err(SolverError::NonLinear);
            }
            Ok((Expr::from_i64(0), expr.clone()))
        }
    }
}

/// Interpret `expr` as a polynomial of degree <= 2 in `var`, returning `(a, b, c)`
/// with `expr = a*var^2 + b*var + c`. Numeric leaves are folded eagerly.
pub fn quadratic_coeffs(expr: &Expr, var: &Symbol) -> Result<(Expr, Expr, Expr), SolverError> {
    let contains_var = |e: &Expr| e.free_symbols().iter().any(|s| s == var);

    match expr {
        Expr::Integer(_) | Expr::Rational(_) | Expr::Const(_) => {
            Ok((Expr::from_i64(0), Expr::from_i64(0), expr.clone()))
        }
        Expr::Sym(s) if s == var => Ok((Expr::from_i64(0), Expr::from_i64(1), Expr::from_i64(0))),
        Expr::Sym(_) => Ok((Expr::from_i64(0), Expr::from_i64(0), expr.clone())),
        Expr::Add(terms) => {
            let mut acc = (Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
            for t in terms {
                let (a, b, c) = quadratic_coeffs(t, var)?;
                acc.0 = add_expr(acc.0, a);
                acc.1 = add_expr(acc.1, b);
                acc.2 = add_expr(acc.2, c);
            }
            Ok(acc)
        }
        Expr::Mul(factors) => {
            let mut var_factors = Vec::new();
            let mut constants = Vec::new();
            for f in factors {
                if contains_var(f) {
                    var_factors.push(f);
                } else {
                    constants.push(f.clone());
                }
            }
            let k = constants
                .into_iter()
                .reduce(mul_expr)
                .unwrap_or_else(|| Expr::from_i64(1));

            match var_factors.len() {
                0 => Ok((Expr::from_i64(0), Expr::from_i64(0), expr.clone())),
                1 => {
                    let (a, b, c) = quadratic_coeffs(var_factors[0], var)?;
                    Ok((
                        mul_expr(k.clone(), a),
                        mul_expr(k.clone(), b),
                        mul_expr(k, c),
                    ))
                }
                2 => {
                    let (a1, b1, c1) = quadratic_coeffs(var_factors[0], var)?;
                    let (a2, b2, c2) = quadratic_coeffs(var_factors[1], var)?;
                    if !a1.is_zero() || !a2.is_zero() {
                        return Err(SolverError::NonLinear);
                    }
                    let res_a = mul_expr(b1.clone(), b2.clone());
                    let res_b = add_expr(mul_expr(b1, c2.clone()), mul_expr(b2, c1.clone()));
                    let res_c = mul_expr(c1, c2);
                    Ok((
                        mul_expr(k.clone(), res_a),
                        mul_expr(k.clone(), res_b),
                        mul_expr(k, res_c),
                    ))
                }
                _ => Err(SolverError::NonLinear),
            }
        }
        Expr::Pow(base, exp) => {
            // A target-dependent exponent is not a polynomial coefficient,
            // including when its base is independent of the target variable.
            if contains_var(exp) {
                return Err(SolverError::NonLinear);
            }
            if contains_var(base) {
                let (a, b, c) = quadratic_coeffs(base, var)?;
                if exp.as_ref() == &Expr::from_i64(1) {
                    Ok((a, b, c))
                } else if exp.as_ref() == &Expr::from_i64(2) {
                    if !a.is_zero() {
                        return Err(SolverError::NonLinear);
                    }
                    let res_a = mul_expr(b.clone(), b.clone());
                    let res_b = mul_expr(Expr::from_i64(2), mul_expr(b, c.clone()));
                    let res_c = mul_expr(c.clone(), c);
                    Ok((res_a, res_b, res_c))
                } else if exp.as_ref() == &Expr::from_i64(0) {
                    Ok((Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(1)))
                } else {
                    Err(SolverError::NonLinear)
                }
            } else {
                Ok((Expr::from_i64(0), Expr::from_i64(0), expr.clone()))
            }
        }
        Expr::Function(_, args) => {
            if args.iter().any(contains_var) {
                Err(SolverError::NonLinear)
            } else {
                Ok((Expr::from_i64(0), Expr::from_i64(0), expr.clone()))
            }
        }
    }
}

/// Solve `expr = 0` for `var`, where `expr` must be linear (`a*var + b`) in `var`.
///
/// Returns `x = -b/a`: folded to an exact `Integer`/`Rational` when both
/// coefficients are numeric, otherwise left structural (`(-1) * b * a^-1`).
pub fn solve_linear(expr: &Expr, var: &Symbol) -> Result<Expr, SolverError> {
    let free = expr.free_symbols();
    if !free.contains(var) {
        if expr.is_zero() {
            return Err(SolverError::InfiniteSolutions);
        } else {
            return Err(SolverError::NoSolution);
        }
    }
    let (a, b) = linear_coeffs(expr, var)?;
    if a.is_zero() {
        return if b.is_zero() {
            Err(SolverError::InfiniteSolutions)
        } else {
            Err(SolverError::NoSolution)
        };
    }
    // Zero constant term: root is exactly 0 regardless of the coefficient's shape.
    if b.is_zero() {
        return Ok(Expr::from_i64(0));
    }
    if let (Some(ra), Some(rb)) = (as_rational(&a), as_rational(&b)) {
        let root = -rb / ra;
        return Ok(if root.is_integer() {
            Expr::Integer(root.to_integer())
        } else {
            Expr::Rational(root)
        });
    }
    Ok(Expr::Mul(vec![
        Expr::from_i64(-1),
        b,
        a.pow(Expr::from_i64(-1)),
    ]))
}

/// Solve `expr = 0` for `var`, where `expr` is at most quadratic (`a*var^2 + b*var + c`) in `var`.
pub fn solve_quadratic(expr: &Expr, var: &Symbol) -> Result<Vec<Expr>, SolverError> {
    let free = expr.free_symbols();
    if !free.contains(var) {
        if expr.is_zero() {
            return Err(SolverError::InfiniteSolutions);
        } else {
            return Err(SolverError::NoSolution);
        }
    }
    let (a, b, c) = quadratic_coeffs(expr, var)?;
    if a.is_zero() {
        let root = solve_linear(expr, var)?;
        return Ok(vec![root]);
    }
    if let (Some(ra), Some(rb), Some(rc)) = (as_rational(&a), as_rational(&b), as_rational(&c)) {
        let disc = &rb * &rb - BigRational::from_integer(4.into()) * &ra * &rc;
        let two_a = &ra * BigRational::from_integer(2.into());
        if let Some(sqrt_disc) = disc.exact_sqrt() {
            let r1 = (-&rb + &sqrt_disc) / &two_a;
            let r2 = (-&rb - &sqrt_disc) / &two_a;
            let ascending = r1 <= r2;
            let e1 = if r1.is_integer() {
                Expr::Integer(r1.to_integer())
            } else {
                Expr::Rational(r1)
            };
            let e2 = if r2.is_integer() {
                Expr::Integer(r2.to_integer())
            } else {
                Expr::Rational(r2)
            };
            if e1 == e2 {
                return Ok(vec![e1]);
            }
            // Pinned oracle behavior: exact rational roots enumerate in
            // ascending order (upstream all_roots), ordered by value rather
            // than by the sign of the discriminant square (fra-g4w
            // repeated-rational-roots slice).
            if ascending {
                return Ok(vec![e1, e2]);
            }
            return Ok(vec![e2, e1]);
        }
        if disc > BigRational::zero() {
            return Ok(normalized_real_quadratic_pair(-rb, &two_a, &disc));
        }
        let neg_b = Expr::Rational(-rb);
        let disc_expr = Expr::Rational(disc);
        let two_a_expr = Expr::Rational(two_a);
        let sqrt_disc = Expr::Pow(
            Arc::new(disc_expr),
            Arc::new(Expr::Rational(BigRational::new(1.into(), 2.into()))),
        );
        let r1 = Expr::Mul(vec![
            Expr::Add(vec![neg_b.clone(), sqrt_disc.clone()]),
            Expr::Pow(Arc::new(two_a_expr.clone()), Arc::new(Expr::from_i64(-1))),
        ]);
        let r2 = Expr::Mul(vec![
            Expr::Add(vec![neg_b, Expr::Mul(vec![Expr::from_i64(-1), sqrt_disc])]),
            Expr::Pow(Arc::new(two_a_expr), Arc::new(Expr::from_i64(-1))),
        ]);
        return Ok(vec![r1, r2]);
    }

    let neg_b = mul_expr(Expr::from_i64(-1), b.clone());
    let two_a = mul_expr(Expr::from_i64(2), a.clone());
    let b_sq = mul_expr(b.clone(), b);
    let four_ac = mul_expr(Expr::from_i64(4), mul_expr(a, c));
    let disc = add_expr(b_sq, mul_expr(Expr::from_i64(-1), four_ac));
    let sqrt_disc = Expr::Pow(
        Arc::new(disc),
        Arc::new(Expr::Rational(BigRational::new(1.into(), 2.into()))),
    );
    let r1 = Expr::Mul(vec![
        Expr::Add(vec![neg_b.clone(), sqrt_disc.clone()]),
        Expr::Pow(Arc::new(two_a.clone()), Arc::new(Expr::from_i64(-1))),
    ]);
    let r2 = Expr::Mul(vec![
        Expr::Add(vec![neg_b, Expr::Mul(vec![Expr::from_i64(-1), sqrt_disc])]),
        Expr::Pow(Arc::new(two_a), Arc::new(Expr::from_i64(-1))),
    ]);
    Ok(vec![r1, r2])
}
/// Generic univariate solver for `expr = 0` with respect to `var`.
///
/// Dispatches in order:
/// 1. linear lane (`a*var + b = 0`);
/// 2. quadratic lane (`a*var^2 + b*var + c = 0`, exact or symbolic radical);
/// 3. higher-degree polynomial lane via bounded rational-root factorization,
///    which only succeeds when the polynomial factors into components whose
///    rational roots are recoverable. The lane is non-completeness-honest:
///    irreducible factors (e.g. `x^2 + x + 1`) intentionally remain unsolved
///    and surface as [`SolverError::UnsupportedDegree`].
///
/// `NonLinear` is reserved for expressions the polynomial encoder cannot
/// admit (transcendental functions, non-integer powers, unbounded shape).
pub fn solve(expr: &Expr, var: &Symbol) -> Result<Vec<Expr>, SolverError> {
    match univariate::solve_univariate(expr, var) {
        Ok(roots) => return Ok(roots),
        Err(SolverError::InfiniteSolutions) => return Err(SolverError::InfiniteSolutions),
        Err(error @ (SolverError::IncompleteSolutionSet(_) | SolverError::InvalidSystem(_))) => {
            return Err(error);
        }
        Err(_) => {}
    }
    match solve_linear(expr, var) {
        Ok(root) => Ok(vec![root]),
        Err(SolverError::NonLinear) => match solve_quadratic(expr, var) {
            Ok(roots) => Ok(roots),
            Err(SolverError::NonLinear) => solve_higher_degree(expr, var),
            Err(e) => Err(e),
        },
        Err(e) => Err(e),
    }
}

/// Try the bounded-rational-root factorization lane for a univariate
/// polynomial that the linear/quadratic lanes have rejected. Fails closed
/// with [`SolverError::UnsupportedDegree`] when the polynomial either does
/// not encode as a univariate polynomial, or factors into components whose
/// rational roots cannot be recovered.
fn solve_higher_degree(expr: &Expr, var: &Symbol) -> Result<Vec<Expr>, SolverError> {
    let poly = UnivariatePoly::from_expr(expr, var).map_err(|error| {
        // Non-polynomial expressions (transcendental, non-integer powers,
        // mixed generators) deliberately stay in the explicit `NonLinear`
        // contract lane rather than masquerading as degree failure.
        match error {
            fsym_polys::PolyError::NonPolynomialExpression(_) => SolverError::NonLinear,
            other => SolverError::InvalidSystem(other.to_string()),
        }
    })?;
    solve_poly(&poly)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_core::{BigInt, Constant};

    #[test]
    fn test_solve_linear_poly() {
        let x = Symbol::new("x");
        // 2x - 6 = 0 => x = 3
        let p = UnivariatePoly::new(
            x,
            vec![
                BigRational::from_integer(BigInt::from(-6)),
                BigRational::from_integer(BigInt::from(2)),
            ],
        );
        let roots = solve_poly(&p).unwrap();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0], Expr::from_i64(3));
    }

    #[test]
    fn solve_poly_rejects_malformed_dense_representations() {
        let x = Symbol::new("x");
        let empty = UnivariatePoly {
            gen_sym: x.clone(),
            coeffs: Vec::new(),
        };
        assert!(matches!(
            solve_poly(&empty),
            Err(SolverError::InvalidSystem(_))
        ));

        let trailing_zero = UnivariatePoly {
            gen_sym: x,
            coeffs: vec![BigRational::one(), BigRational::zero()],
        };
        assert!(matches!(
            solve_poly(&trailing_zero),
            Err(SolverError::InvalidSystem(_))
        ));
    }

    #[test]
    fn test_solve_linear_numeric() {
        let x = Symbol::new("x");
        // 3*x - 12 = 0 => x = 4
        let e = Expr::Add(vec![
            Expr::Mul(vec![Expr::from_i64(3), Expr::Sym(x.clone())]),
            Expr::from_i64(-12),
        ]);
        assert_eq!(solve_linear(&e, &x).unwrap(), Expr::from_i64(4));
    }

    #[test]
    fn test_solve_linear_rational_coefficient() {
        let x = Symbol::new("x");
        // x/2 + 1/2 = 0 => x = -1
        let half_x = Expr::Mul(vec![
            Expr::Rational(BigRational::new(BigInt::from(1), BigInt::from(2))),
            Expr::Sym(x.clone()),
        ]);
        let e = Expr::Add(vec![
            half_x,
            Expr::Rational(BigRational::new(BigInt::from(1), BigInt::from(2))),
        ]);
        assert_eq!(solve_linear(&e, &x).unwrap(), Expr::from_i64(-1));
    }

    #[test]
    fn test_solve_linear_symbolic_constant() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        // 2*x + y = 0 => x = -y * 2^-1 (structural)
        let e = Expr::Add(vec![
            Expr::Mul(vec![Expr::from_i64(2), Expr::Sym(x.clone())]),
            Expr::Sym(y.clone()),
        ]);
        assert_eq!(
            solve_linear(&e, &x).unwrap(),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                Expr::Sym(y),
                Expr::Pow(
                    std::sync::Arc::new(Expr::from_i64(2)),
                    std::sync::Arc::new(Expr::from_i64(-1))
                ),
            ])
        );
    }

    #[test]
    fn test_solve_linear_rejects_nonlinear() {
        let x = Symbol::new("x");
        // x^2 - 1: quadratic in the linear solver
        let e = Expr::Add(vec![
            Expr::Pow(
                std::sync::Arc::new(Expr::Sym(x.clone())),
                std::sync::Arc::new(Expr::from_i64(2)),
            ),
            Expr::from_i64(-1),
        ]);
        assert_eq!(solve_linear(&e, &x), Err(SolverError::NonLinear));
        // sin(x): transcendental, not linear
        let s = Expr::Function("sin".to_string(), vec![Expr::Sym(x.clone())]);
        assert_eq!(solve_linear(&s, &x), Err(SolverError::NonLinear));
        // x*y: linear in x with symbolic coefficient y (sympy: solve(x*y, x) == [0])
        let y2 = Symbol::new("y");
        let p = Expr::Mul(vec![Expr::Sym(x.clone()), Expr::Sym(y2)]);
        assert_eq!(solve_linear(&p, &x), Ok(Expr::from_i64(0)));
    }

    #[test]
    fn test_dsolve_linear_first_order_and_verification() {
        // y'(x) + 2*y(x) = 4
        // P(x) = 2, Q(x) = 4
        // Solution: y(x) = 2 + C1 * exp(-2*x)
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let p_expr = Expr::from_i64(2);
        let q_expr = Expr::from_i64(4);

        let sol = dsolve_linear_first_order(&p_expr, &q_expr, &x, &c1).unwrap();
        // Check ODE satisfaction: y' + 2*y - 4 = 0
        let dy = fsym_calculus::diff(&sol, &x);
        let ode_eval = Expr::Add(vec![
            dy,
            Expr::Mul(vec![Expr::from_i64(2), sol]),
            Expr::from_i64(-4),
        ]);
        let mut map = std::collections::HashMap::new();
        map.insert(x.clone(), Expr::from_i64(1));
        map.insert(c1.clone(), Expr::from_i64(3));
        let num_val = ode_eval.subs(&map).evalf().unwrap();
        assert!(num_val.abs() < 1e-10, "ODE residual must be zero");

        // exp(x**2) has no elementary antiderivative: the coefficient
        // integration itself refuses.
        let unsupported = Expr::Function(
            "exp".to_string(),
            vec![Expr::Pow(
                std::sync::Arc::new(Expr::Sym(x.clone())),
                std::sync::Arc::new(Expr::from_i64(2)),
            )],
        );
        assert!(matches!(
            dsolve_linear_first_order(&unsupported, &q_expr, &x, &c1),
            Err(SolverError::IncompleteSolutionSet(message))
                if message.contains("coefficient")
        ));
    }

    #[test]
    fn test_dsolve_const_coeff_second_order_and_verification() {
        // y'' - 5*y' + 6*y = 0
        // Characteristic roots: r1 = 2, r2 = 3
        // y(x) = C1 * exp(2*x) + C2 * exp(3*x)
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");

        let sol = dsolve_const_coeff_second_order(1, -5, 6, &x, &c1, &c2).unwrap();
        assert!(verify_const_coeff_second_order_solution(&sol, 1, -5, 6, &x));

        // Harmonic oscillator: y'' + 4*y = 0
        // y(x) = C1 * cos(2*x) + C2 * sin(2*x)
        let sol_osc = dsolve_const_coeff_second_order(1, 0, 4, &x, &c1, &c2).unwrap();
        assert!(verify_const_coeff_second_order_solution(
            &sol_osc, 1, 0, 4, &x
        ));
    }

    #[test]
    fn ode_solver_and_residual_checker_refuse_overflows_and_false_positives() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");

        assert!(matches!(
            dsolve_const_coeff_second_order(0, 1, 1, &x, &c1, &c2),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(dsolve_const_coeff_second_order(i64::MIN, 0, 0, &x, &c1, &c2).is_ok());
        assert!(dsolve_const_coeff_second_order(1, i64::MIN, 0, &x, &c1, &c2).is_ok());
        let large_frequency =
            dsolve_const_coeff_second_order(1, 0, i64::MAX, &x, &c1, &c2).unwrap();
        assert!(verify_const_coeff_second_order_solution(
            &large_frequency,
            1,
            0,
            i64::MAX,
            &x
        ));

        // The old sampled fallback substituted x=1 and accepted this nonzero
        // residual for the equation y=0.
        let sampled_false_positive = Expr::Add(vec![Expr::Sym(x.clone()), Expr::from_i64(-1)]);
        assert!(!verify_const_coeff_second_order_solution(
            &sampled_false_positive,
            0,
            0,
            1,
            &x,
        ));

        let left = Expr::Add(
            (0..65)
                .map(|index| Expr::symbol(format!("u{index}")))
                .collect(),
        );
        let right = Expr::Add(
            (0..65)
                .map(|index| Expr::symbol(format!("v{index}")))
                .collect(),
        );
        let oversized_residual = Expr::Mul(vec![left, right]);
        assert!(!verify_const_coeff_second_order_solution(
            &oversized_residual,
            0,
            0,
            1,
            &x,
        ));
    }

    #[test]
    fn generated_constant_coefficient_families_are_exactly_verifiable() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");

        for (a, b, c) in [
            (1, -5, 6),
            (1, -2, 1),
            (1, 0, 4),
            (-1, 0, -4),
            (i64::MIN, 0, 0),
            (1, i64::MIN, 0),
            (1, 0, -2),
            (1, 0, 2),
            (2, -3, -1),
            (1, 2, 3),
        ] {
            let solution = dsolve_const_coeff_second_order(a, b, c, &x, &c1, &c2)
                .expect("the exact characteristic family must be supported");
            assert!(
                verify_const_coeff_second_order_solution(&solution, a, b, c, &x),
                "the solver must not publish a family its verifier rejects for ({a}, {b}, {c})"
            );
        }

        let forced = dsolve_const_coeff_second_order_nonhomogeneous(
            1,
            0,
            2,
            &Expr::from_i64(1),
            &x,
            &c1,
            &c2,
        )
        .unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &forced,
            1,
            0,
            2,
            &Expr::from_i64(1),
            &x
        ));
    }

    #[test]
    fn polynomial_solver_degenerate_outcomes_and_distinct_roots() {
        use fsym_polys::multivariate::MultivariatePoly;
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let generators = vec![x.clone(), y.clone()];
        assert_eq!(
            solve_2var_poly_system(&[], &x, &y),
            Err(SolverError::InfiniteSolutions)
        );
        assert!(matches!(
            solve_2var_poly_system(&[], &x, &x),
            Err(SolverError::InvalidSystem(_))
        ));
        assert_eq!(
            solve_2var_poly_system(&[MultivariatePoly::zero(generators.clone())], &x, &y),
            Err(SolverError::InfiniteSolutions)
        );
        assert_eq!(
            solve_2var_poly_system(&[MultivariatePoly::one(generators.clone())], &x, &y),
            Err(SolverError::NoSolution)
        );
        let polynomial = |terms: Vec<(Vec<u32>, i64)>| {
            MultivariatePoly::new(
                generators.clone(),
                terms
                    .into_iter()
                    .map(|(powers, coefficient)| {
                        (powers, BigRational::from_integer(coefficient.into()))
                    })
                    .collect(),
            )
            .unwrap()
        };
        assert_eq!(
            solve_2var_poly_system(
                &[
                    polynomial(vec![(vec![1, 0], 1)]),
                    polynomial(vec![(vec![1, 0], 1), (vec![0, 0], -1)])
                ],
                &x,
                &y
            ),
            Err(SolverError::NoSolution)
        );
        let solutions = solve_2var_poly_system(
            &[
                polynomial(vec![(vec![1, 0], 1), (vec![0, 1], -1)]),
                polynomial(vec![(vec![0, 2], 1), (vec![0, 1], -2), (vec![0, 0], 1)]),
            ],
            &x,
            &y,
        )
        .unwrap();
        assert_eq!(solutions.len(), 1);
        assert_eq!(solutions[0].get(&x), Some(&Expr::from_i64(1)));
        assert_eq!(solutions[0].get(&y), Some(&Expr::from_i64(1)));
    }

    #[test]
    fn test_solve_2var_poly_system() {
        // System:
        // x + y - 5 = 0
        // x - y - 1 = 0
        // Solution: x = 3, y = 2
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let gens = vec![x.clone(), y.clone()];

        let mut t1 = std::collections::BTreeMap::new();
        t1.insert(vec![1, 0], BigRational::one());
        t1.insert(vec![0, 1], BigRational::one());
        t1.insert(vec![0, 0], BigRational::from_integer((-5).into()));
        let p1 = fsym_polys::multivariate::MultivariatePoly::new(gens.clone(), t1).unwrap();

        let mut t2 = std::collections::BTreeMap::new();
        t2.insert(vec![1, 0], BigRational::one());
        t2.insert(vec![0, 1], BigRational::from_integer((-1).into()));
        t2.insert(vec![0, 0], BigRational::from_integer((-1).into()));
        let p2 = fsym_polys::multivariate::MultivariatePoly::new(gens.clone(), t2).unwrap();

        let sols = solve_2var_poly_system(&[p1, p2], &x, &y).unwrap();
        assert_eq!(sols.len(), 1);
        let sol = &sols[0];
        assert_eq!(sol.get(&x).unwrap(), &Expr::from_i64(3));
        assert_eq!(sol.get(&y).unwrap(), &Expr::from_i64(2));
    }

    #[test]
    fn two_variable_solver_refuses_wrong_ring_shape_and_order() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");

        let one_variable = fsym_polys::multivariate::MultivariatePoly::one(vec![x.clone()]);
        assert!(matches!(
            solve_2var_poly_system(&[one_variable], &x, &y),
            Err(SolverError::InvalidSystem(_))
        ));

        let reversed = fsym_polys::multivariate::MultivariatePoly::one(vec![y.clone(), x.clone()]);
        assert!(matches!(
            solve_2var_poly_system(&[reversed], &x, &y),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(matches!(
            solve_2var_poly_system(
                &[fsym_polys::multivariate::MultivariatePoly::one(vec![
                    x.clone(),
                    y.clone(),
                ])],
                &x,
                &x,
            ),
            Err(SolverError::InvalidSystem(_))
        ));
    }

    #[test]
    fn two_variable_solver_enumerates_all_nonlinear_fibers() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let vars = [x.clone(), y.clone()];
        // Above y=0 the x*y constraint vanishes. Both x=-1 and x=0
        // survive there, while y=1 and y=2 each admit only x=0.
        let sources = ["x*y", "x**2+x", "y*(y-1)*(y-2)"].map(|src| fsym_core::parse(src).unwrap());
        let polys = sources
            .iter()
            .map(|e| fsym_polys::MultivariatePoly::from_expr(e, &vars).unwrap())
            .collect::<Vec<_>>();
        let solutions = solve_2var_poly_system(&polys, &x, &y).unwrap();
        assert_eq!(solutions.len(), 4);
        for (a, b) in [(-1, 0), (0, 0), (0, 1), (0, 2)] {
            assert!(
                solutions.iter().any(|point| {
                    point[&x] == Expr::from_i64(a) && point[&y] == Expr::from_i64(b)
                })
            );
        }
        assert!(
            solutions
                .iter()
                .all(|point| verify_poly_system_solution(&sources, point))
        );
    }

    #[test]
    fn two_variable_solver_does_not_publish_partial_or_parametric_fibers() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let vars = [x.clone(), y.clone()];
        let sparse = |src| {
            fsym_polys::MultivariatePoly::from_expr(&fsym_core::parse(src).unwrap(), &vars).unwrap()
        };
        assert_eq!(
            solve_2var_poly_system(&[sparse("x*y"), sparse("y*(y-1)")], &x, &y),
            Err(SolverError::InfiniteSolutions)
        );
        // The rational branch y=0 is easy, but the other fiber contains
        // roots of an irreducible quintic outside the radical solver.
        let incomplete = [sparse("x-y"), sparse("y*(y**5-y-1)")];
        assert!(matches!(
            solve_2var_poly_system(&incomplete, &x, &y),
            Err(SolverError::IncompleteSolutionSet(_) | SolverError::UnsupportedDegree(_))
        ));
    }

    #[test]
    fn two_variable_solver_preflights_elimination_degree_before_allocation() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let generators = vec![x.clone(), y.clone()];

        let mut x_terms = std::collections::BTreeMap::new();
        x_terms.insert(vec![1, 0], BigRational::one());
        let x_equation =
            fsym_polys::multivariate::MultivariatePoly::new(generators.clone(), x_terms).unwrap();

        let mut huge_y_terms = std::collections::BTreeMap::new();
        huge_y_terms.insert(vec![0, u32::MAX], BigRational::one());
        let huge_y_equation =
            fsym_polys::multivariate::MultivariatePoly::new(generators, huge_y_terms).unwrap();

        assert_eq!(
            solve_2var_poly_system(&[x_equation, huge_y_equation], &x, &y),
            Err(SolverError::UnsupportedDegree(u32::MAX as usize))
        );
    }

    #[test]
    fn two_variable_solver_rejects_noncanonical_zero_coefficients() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let mut terms = std::collections::BTreeMap::new();
        terms.insert(vec![1, 0], BigRational::zero());
        let malformed = fsym_polys::multivariate::MultivariatePoly {
            generators: vec![x.clone(), y.clone()],
            terms,
        };

        assert!(matches!(
            solve_2var_poly_system(&[malformed], &x, &y),
            Err(SolverError::InvalidSystem(_))
        ));
    }

    #[test]
    fn test_solve_higher_degree_poly_via_factorization() {
        let x = Symbol::new("x");

        // x^3 - 6x^2 + 11x - 6 = (x - 1)(x - 2)(x - 3) = 0
        let p_cubic = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(BigInt::from(-6)),
                BigRational::from_integer(BigInt::from(11)),
                BigRational::from_integer(BigInt::from(-6)),
                BigRational::one(),
            ],
        );

        let roots = solve_poly(&p_cubic).unwrap();
        assert_eq!(roots.len(), 3);
        assert!(roots.contains(&Expr::Integer(BigInt::from(1))));
        assert!(roots.contains(&Expr::Integer(BigInt::from(2))));
        assert!(roots.contains(&Expr::Integer(BigInt::from(3))));
    }

    #[test]
    fn test_first_order_ode_solving_and_verification() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");

        // y'(x) = x * y(x) -> y(x) = C1 * exp(x^2 / 2)
        let f_x = Expr::Sym(x.clone());
        let sol = dsolve_separable_linear(&f_x, &x, &c1).unwrap();
        assert!(matches!(sol, Expr::Mul(_)));

        // y'(x) + y(x) = 1 -> y(x) = 1 + C1 * exp(-x)
        let p = Expr::from_i64(1);
        let q = Expr::from_i64(1);
        let lin_sol = dsolve_linear_first_order(&p, &q, &x, &c1).unwrap();
        assert!(verify_first_order_linear_solution(&lin_sol, &p, &q, &x));
    }

    #[test]
    fn ode_constants_and_residual_verifiers_fail_closed() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");
        let zero = Expr::from_i64(0);

        assert!(matches!(
            dsolve_linear_first_order(&zero, &zero, &x, &x),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(matches!(
            dsolve_linear_first_order(&Expr::Sym(c1.clone()), &zero, &x, &c1),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(matches!(
            dsolve_separable_linear(&zero, &x, &x),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(matches!(
            dsolve_const_coeff_second_order(1, 0, 1, &x, &c1, &c1),
            Err(SolverError::InvalidSystem(_))
        ));
        assert!(matches!(
            dsolve_const_coeff_second_order_nonhomogeneous(
                1,
                0,
                1,
                &Expr::Sym(c2.clone()),
                &x,
                &c1,
                &c2,
            ),
            Err(SolverError::InvalidSystem(_))
        ));
        let oversized_constant = Symbol::new("C".repeat(MAX_VERIFIER_INPUT_TEXT_BYTES + 1));
        assert!(matches!(
            dsolve_const_coeff_second_order(1, 0, 1, &x, &oversized_constant, &c2),
            Err(SolverError::InvalidSystem(_))
        ));

        let infinity = Expr::Const(fsym_core::Constant::Infinity);
        assert!(!verify_first_order_linear_solution(
            &Expr::from_i64(1),
            &infinity,
            &infinity,
            &x,
        ));
        assert!(!verify_linear_first_order_solution(
            &Expr::from_i64(1),
            &infinity,
            &infinity,
            &x,
        ));

        let reciprocal = Expr::Sym(x.clone()).pow(Expr::from_i64(-1));
        assert!(!verify_linear_first_order_solution(
            &Expr::from_i64(1),
            &reciprocal,
            &reciprocal,
            &x,
        ));

        let unknown = Expr::Function("f".to_string(), vec![Expr::Sym(x.clone())]);
        let derivative_sentinel = Expr::Function(
            "diff".to_string(),
            vec![unknown.clone(), Expr::Sym(x.clone())],
        );
        assert!(!verify_linear_first_order_solution(
            &unknown,
            &zero,
            &derivative_sentinel,
            &x,
        ));
        assert!(!verify_const_coeff_second_order_nonhomogeneous_solution(
            &unknown,
            0,
            1,
            0,
            &derivative_sentinel,
            &x,
        ));
        assert!(!verify_const_coeff_second_order_nonhomogeneous_solution(
            &infinity, 0, 0, 1, &infinity, &x,
        ));
    }

    #[test]
    fn residual_verifiers_fail_closed_on_oversized_candidates() {
        let x = Symbol::new("x");
        let mut too_deep = Expr::from_i64(1);
        for _ in 0..=(MAX_VERIFIER_INPUT_DEPTH + 2) {
            too_deep = Expr::Add(vec![too_deep]);
        }

        assert!(!verify_first_order_linear_solution(
            &Expr::from_i64(0),
            &Expr::from_i64(1),
            &too_deep,
            &x,
        ));
        assert!(!verify_poly_system_solution(
            &[too_deep.clone()],
            &std::collections::HashMap::new(),
        ));
        assert!(!verify_const_coeff_second_order_solution(
            &too_deep, 1, 0, 0, &x,
        ));

        let oversized_integer = Expr::Integer(
            BigInt::from(1)
                << u32::try_from(MAX_VERIFIER_INPUT_NUMERIC_LIMBS * 64)
                    .expect("the verifier limb limit fits the bigint shift API"),
        );
        assert!(!verify_linear_first_order_solution(
            &Expr::from_i64(0),
            &Expr::from_i64(0),
            &oversized_integer,
            &x,
        ));

        let oversized_symbol =
            Expr::Sym(Symbol::new("x".repeat(MAX_VERIFIER_INPUT_TEXT_BYTES + 1)));
        assert!(!verify_const_coeff_second_order_solution(
            &oversized_symbol,
            1,
            0,
            0,
            &x,
        ));
    }

    #[test]
    fn test_nonhomogeneous_second_order_ode_solving_and_verification() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");

        // 1. Constant forcing: y'' - 3*y' + 2*y = 4
        let f_const = Expr::from_i64(4);
        let sol_const =
            dsolve_const_coeff_second_order_nonhomogeneous(1, -3, 2, &f_const, &x, &c1, &c2)
                .unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &sol_const, 1, -3, 2, &f_const, &x
        ));

        // 2. Exponential forcing: y'' - y = exp(2*x)
        let f_exp = Expr::Function(
            "exp".into(),
            vec![Expr::Mul(vec![Expr::from_i64(2), Expr::Sym(x.clone())])],
        );
        let sol_exp =
            dsolve_const_coeff_second_order_nonhomogeneous(1, 0, -1, &f_exp, &x, &c1, &c2).unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &sol_exp, 1, 0, -1, &f_exp, &x
        ));

        // 3. Trigonometric forcing: y'' + 4*y = cos(x)
        let f_cos = Expr::Function("cos".into(), vec![Expr::Sym(x.clone())]);
        let sol_cos =
            dsolve_const_coeff_second_order_nonhomogeneous(1, 0, 4, &f_cos, &x, &c1, &c2).unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &sol_cos, 1, 0, 4, &f_cos, &x
        ));

        // 4. Resonant trigonometric forcing: y'' + y = cos(x)
        let f_res_cos = Expr::Function("cos".into(), vec![Expr::Sym(x.clone())]);
        let sol_res_cos =
            dsolve_const_coeff_second_order_nonhomogeneous(1, 0, 1, &f_res_cos, &x, &c1, &c2)
                .unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &sol_res_cos,
            1,
            0,
            1,
            &f_res_cos,
            &x
        ));

        // 5. Resonant exponential forcing: y'' - y = exp(x)
        let f_res_exp = Expr::Function("exp".into(), vec![Expr::Sym(x.clone())]);
        let sol_res_exp =
            dsolve_const_coeff_second_order_nonhomogeneous(1, 0, -1, &f_res_exp, &x, &c1, &c2)
                .unwrap();
        assert!(verify_const_coeff_second_order_nonhomogeneous_solution(
            &sol_res_exp,
            1,
            0,
            -1,
            &f_res_exp,
            &x
        ));
    }

    #[test]
    fn test_solve_poly_quadratic_exact_and_symbolic() {
        let x = Symbol::new("x");

        // 1. Exact integer roots: x^2 - 5x + 6 = (x - 2)(x - 3) = 0
        let p1 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(6.into()),
                BigRational::from_integer((-5).into()),
                BigRational::one(),
            ],
        );
        let roots1 = solve_poly(&p1).unwrap();
        // Pinned oracle order: ascending exact roots (solve(x^2-5x+6) == [2, 3]).
        assert_eq!(roots1, vec![Expr::from_i64(2), Expr::from_i64(3)]);

        // 2. Exact rational roots: 4x^2 - 1 = (2x - 1)(2x + 1) = 0 -> x = ±1/2
        let p2 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer((-1).into()),
                BigRational::zero(),
                BigRational::from_integer(4.into()),
            ],
        );
        let roots2 = solve_poly(&p2).unwrap();
        // Pinned oracle order: solve(4x^2-1) == [-1/2, 1/2].
        assert_eq!(
            roots2,
            vec![
                Expr::Rational(BigRational::new((-1).into(), 2.into())),
                Expr::Rational(BigRational::new(1.into(), 2.into())),
            ]
        );

        // 3. Repeated root (discriminant = 0): x^2 - 4x + 4 = (x - 2)^2 = 0
        let p3 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer(4.into()),
                BigRational::from_integer((-4).into()),
                BigRational::one(),
            ],
        );
        let roots3 = solve_poly(&p3).unwrap();
        assert_eq!(roots3, vec![Expr::from_i64(2), Expr::from_i64(2)]);

        // 4. Non-perfect square discriminant (symbolic radical): x^2 - 2 = 0 -> x = ±sqrt(2)
        let p4 = UnivariatePoly::new(
            x.clone(),
            vec![
                BigRational::from_integer((-2).into()),
                BigRational::zero(),
                BigRational::one(),
            ],
        );
        let roots4 = solve_poly(&p4).unwrap();
        let sqrt_two = Expr::Pow(
            Arc::new(Expr::from_i64(2)),
            Arc::new(Expr::rational(1, 2).unwrap()),
        );
        assert_eq!(roots4, vec![sqrt_two.clone(), -sqrt_two]);
    }

    #[test]
    fn test_solve_quadratic_and_solve_dispatch() {
        let x = Symbol::new("x");
        // (x - 3)*(x + 2) = x^2 - x - 6 = 0
        let eq_quad = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(2))),
            Expr::Mul(vec![Expr::from_i64(-1), Expr::Sym(x.clone())]),
            Expr::from_i64(-6),
        ]);

        let roots = solve_quadratic(&eq_quad, &x).unwrap();
        // Pinned oracle order: solve(x^2-x-6) == [-2, 3].
        assert_eq!(roots, vec![Expr::from_i64(-2), Expr::from_i64(3)]);

        // Test generic solve dispatch on quadratic
        let solve_roots = solve(&eq_quad, &x).unwrap();
        assert_eq!(solve_roots, vec![Expr::from_i64(-2), Expr::from_i64(3)]);

        // Test generic solve dispatch on linear: 5x - 15 = 0
        let eq_lin = Expr::Add(vec![
            Expr::Mul(vec![Expr::from_i64(5), Expr::Sym(x.clone())]),
            Expr::from_i64(-15),
        ]);
        let solve_lin_roots = solve(&eq_lin, &x).unwrap();
        assert_eq!(solve_lin_roots, vec![Expr::from_i64(3)]);

        // Test repeated root: (x - 4)^2 = x^2 - 8x + 16 = 0 -> [4]
        let eq_repeated = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(2))),
            Expr::Mul(vec![Expr::from_i64(-8), Expr::Sym(x.clone())]),
            Expr::from_i64(16),
        ]);
        let rep_roots = solve(&eq_repeated, &x).unwrap();
        assert_eq!(rep_roots, vec![Expr::from_i64(4)]);
        // Transcendental equations solve by inversion with upstream's
        // principal solution list: solve(sin(x), x) = [0, pi].
        let s = Expr::Function("sin".into(), vec![Expr::Sym(x.clone())]);
        assert_eq!(
            solve(&s, &x),
            Ok(vec![Expr::from_i64(0), Expr::Const(Constant::Pi)])
        );
        // No inverse is known for an undefined function: typed refusal.
        let opaque = Expr::Function("f".into(), vec![Expr::Sym(x.clone())]);
        assert!(solve(&opaque, &x).is_err());

        // Test bounded higher-degree dispatch: x^3 - 1 factors as
        // (x - 1)(x^2 + x + 1); the rational linear factor is recovered by
        // bounded rational-root search and the remaining quadratic
        // (discriminant -3 < 0) is solved via the existing symbolic
        // quadratic lane, yielding 3 roots (1 real, 2 complex).
        let eq_cubic = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(3))),
            Expr::from_i64(-1),
        ]);
        let cubic_roots = solve(&eq_cubic, &x).unwrap();
        assert_eq!(cubic_roots.len(), 3);
        // The unique real root of x^3 - 1 is exactly 1.
        assert!(cubic_roots.contains(&Expr::from_i64(1)));

        // Test the higher-degree path solves a fully reducible cubic:
        // x^3 - 6x^2 + 11x - 6 = (x - 1)(x - 2)(x - 3) -> {1, 2, 3}.
        let eq_cubic_factorable = Expr::Add(vec![
            Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(3))),
            Expr::Mul(vec![
                Expr::from_i64(-6),
                Expr::Pow(Arc::new(Expr::Sym(x.clone())), Arc::new(Expr::from_i64(2))),
            ]),
            Expr::Mul(vec![Expr::from_i64(11), Expr::Sym(x.clone())]),
            Expr::from_i64(-6),
        ]);
        let factorable_roots = solve(&eq_cubic_factorable, &x).unwrap();
        assert!(
            factorable_roots
                .iter()
                .all(|root| matches!(root, Expr::Integer(value) if value.to_i64().is_some())),
            "fully factorable cubic must return only small integer roots"
        );
        let root_ints: Vec<i64> = factorable_roots
            .iter()
            .filter_map(|root| match root {
                Expr::Integer(value) => value.to_i64(),
                _ => None,
            })
            .collect();
        let mut sorted = root_ints.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![1, 2, 3]);
    }

    #[test]
    fn test_verify_linear_first_order_solution() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");

        // dy/dx + 2*y = 4
        // P(x) = 2, Q(x) = 4
        // Solution: y(x) = 2 + C1 * exp(-2*x)
        let p = Expr::from_i64(2);
        let q = Expr::from_i64(4);
        let sol = dsolve_linear_first_order(&p, &q, &x, &c1).unwrap();
        assert!(verify_linear_first_order_solution(&sol, &p, &q, &x));

        // Mutant / incorrect solution: y(x) = 3 + C1 * exp(-2*x)
        let bad_sol = Expr::Add(vec![
            Expr::from_i64(3),
            Expr::Mul(vec![
                Expr::Sym(c1.clone()),
                Expr::Function(
                    "exp".into(),
                    vec![Expr::Mul(vec![Expr::from_i64(-2), Expr::Sym(x.clone())])],
                ),
            ]),
        ]);
        assert!(!verify_linear_first_order_solution(&bad_sol, &p, &q, &x));
    }

    #[test]
    fn test_dsolve_cauchy_euler_and_verification() {
        let x = Symbol::new("x");
        let c1 = Symbol::new("C1");
        let c2 = Symbol::new("C2");

        // x^2 * y'' - 2*x * y' + 2*y = 0
        // a = 1, b = -2, c = 2
        // Char eq: m^2 + (-2 - 1)*m + 2 = m^2 - 3m + 2 = (m - 1)(m - 2) = 0
        // m1 = 2, m2 = 1 => y(x) = C1 * x^2 + C2 * x
        let sol = dsolve_cauchy_euler(1, -2, 2, &x, &c1, &c2).unwrap();
        assert!(verify_cauchy_euler_solution(&sol, 1, -2, 2, &x));

        // Repeated root: x^2 * y'' + x * y' = 0
        // a = 1, b = 1, c = 0
        // Char eq: m^2 + (1 - 1)*m + 0 = m^2 = 0 => m = 0
        // y(x) = C1 + C2 * ln(x)
        let sol_rep = dsolve_cauchy_euler(1, 1, 0, &x, &c1, &c2).unwrap();
        assert!(verify_cauchy_euler_solution(&sol_rep, 1, 1, 0, &x));

        // Invalid: leading coefficient a = 0
        assert!(matches!(
            dsolve_cauchy_euler(0, 1, 1, &x, &c1, &c2),
            Err(SolverError::InvalidSystem(_))
        ));

        // Mutant solution verification check
        let bad_sol = Expr::Add(vec![Expr::Sym(c1), Expr::Sym(x.clone())]);
        assert!(!verify_cauchy_euler_solution(&bad_sol, 1, -2, 2, &x));
    }
}
