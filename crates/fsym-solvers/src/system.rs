//! Polynomial system solvers and solution certificate verification (WS19).

#![forbid(unsafe_code)]

use crate::SolverError;
use crate::polysys::{MAX_EQUATIONS, finite_tuples, lift_checked_polynomial, system_budget};
use fsym_core::{Expr, Symbol};
use fsym_polys::{
    MAX_BOUNDED_MONOMIAL_DEGREE, MultivariatePoly, TermOrder, checked_groebner_basis,
};
use fsym_simplify::try_simplify;
use num_traits::Zero;
use std::collections::HashMap;

/// Complete finite complex solutions of a bounded sparse polynomial system over Q.
/// Coordinates follow the caller's typed generator order. The legacy contract
/// represents the empty variety as `NoSolution` and positive dimension as
/// `InfiniteSolutions`; undecidable fibers refuse the entire result.
pub fn solve_2var_poly_system(
    eqs: &[MultivariatePoly],
    x: &Symbol,
    y: &Symbol,
) -> Result<Vec<HashMap<Symbol, Expr>>, SolverError> {
    if x == y || eqs.len() > MAX_EQUATIONS {
        return Err(SolverError::InvalidSystem(
            "two distinct solver variables and at most 64 equations are required".into(),
        ));
    }
    let vars = [x.clone(), y.clone()];
    for equation in eqs {
        if equation.generators() != vars.as_slice() {
            return Err(SolverError::InvalidSystem(
                "equation generators must equal the ordered solver variables".into(),
            ));
        }
        for (exponents, coefficient) in equation.terms() {
            if exponents.len() != 2 || coefficient.is_zero() {
                return Err(SolverError::InvalidSystem(
                    "invalid bivariate monomial width or zero coefficient".into(),
                ));
            }
            let degree = u64::from(exponents[0]) + u64::from(exponents[1]);
            if degree > MAX_BOUNDED_MONOMIAL_DEGREE {
                return Err(SolverError::UnsupportedDegree(
                    usize::try_from(degree).unwrap_or(usize::MAX),
                ));
            }
        }
    }
    if eqs.iter().all(MultivariatePoly::is_zero) {
        return Err(SolverError::InfiniteSolutions);
    }
    let mut generator = system_budget();
    let mut verifier = system_budget();
    let checked = checked_groebner_basis(eqs, TermOrder::Lex, &mut generator, &mut verifier)
        .map_err(|err| SolverError::IncompleteSolutionSet(err.to_string()))?;
    let originals = eqs
        .iter()
        .map(|p| lift_checked_polynomial(p, &mut generator))
        .collect::<Result<Vec<_>, _>>()?;
    let tuples = finite_tuples(&checked, &originals, &vars, &mut generator, &mut verifier)?;
    if tuples.is_empty() {
        return Err(SolverError::NoSolution);
    }
    Ok(tuples
        .into_iter()
        .map(|row| vars.iter().cloned().zip(row).collect())
        .collect())
}

/// Independent verifier checking that candidate solution satisfies all equations in the polynomial system.
pub fn verify_poly_system_solution(eqs: &[Expr], solution: &HashMap<Symbol, Expr>) -> bool {
    if !crate::verifier_inputs_within_bounds(eqs.iter().chain(solution.values())) {
        return false;
    }
    for eq in eqs {
        let evaluated = eq.subs(solution);
        if !try_simplify(&evaluated).is_ok_and(|simplified| simplified.is_zero()) {
            return false;
        }
    }
    true
}
