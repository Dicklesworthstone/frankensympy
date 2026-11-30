//! Specialize the checked positive-axis Mellin transform to the ordinary
//! improper integral. Absolute convergence is exactly strip membership here:
//! each nonzero admitted kernel has constant sign throughout (0, infinity).

use super::{func, number, pow, q, rq};
use crate::forward_mellin::{MellinKernel, generate_mellin_candidate, verify_mellin_candidate};
use crate::rational_mellin::MellinStripBound;
use fsym_budget::Unbounded;
use fsym_core::{BigRational, Constant, Expr, Symbol};
use num_traits::{One, Signed};

pub(super) fn positive_half_line(f: &Expr, x: &Symbol, s: &Symbol, reversed: bool) -> Option<Expr> {
    let candidate = generate_mellin_candidate(f, x, s, &mut Unbounded).ok()?;
    verify_mellin_candidate(f, x, s, &candidate, &mut Unbounded).ok()?;
    let point = BigRational::one();
    let above = match &candidate.strip.lower {
        MellinStripBound::NegativeInfinity => true,
        MellinStripBound::Finite(lower) => lower < &point,
        MellinStripBound::PositiveInfinity => false,
    };
    let below = match &candidate.strip.upper {
        MellinStripBound::PositiveInfinity => true,
        MellinStripBound::Finite(upper) => &point < upper,
        MellinStripBound::NegativeInfinity => false,
    };
    if above && below {
        let value = at_one(&candidate.transform, s)?;
        return Some(if reversed { -value } else { value });
    }
    let coefficient = match &candidate.kernel {
        MellinKernel::Gamma { coefficient, .. } | MellinKernel::Beta { coefficient, .. } => {
            coefficient
        }
        MellinKernel::Zero => return None, // the checked zero transform has an unbounded strip
    };
    Some(Expr::Const(if coefficient.is_negative() ^ reversed {
        Constant::NegativeInfinity
    } else {
        Constant::Infinity
    }))
}

// The verified formula has only rational affine arguments, positive scalar
// powers and gamma factors. Specialize its own tree, without another formula
// generator or evaluating a huge rational power during substitution.
fn at_one(term: &Expr, s: &Symbol) -> Option<Expr> {
    match term {
        Expr::Integer(_) | Expr::Rational(_) => Some(term.clone()),
        Expr::Sym(symbol) if symbol == s => Some(Expr::from_i64(1)),
        Expr::Add(terms) => terms
            .iter()
            .try_fold(Expr::from_i64(0), |a, b| Some(a + at_one(b, s)?)),
        Expr::Mul(terms) => terms
            .iter()
            .try_fold(Expr::from_i64(1), |a, b| Some(a * at_one(b, s)?)),
        Expr::Pow(base, exponent) => {
            let base = at_one(base, s)?;
            let exponent = at_one(exponent, s)?;
            if exponent.is_zero() || base.is_one() {
                return Some(Expr::from_i64(1));
            }
            if exponent.is_one() {
                return Some(base);
            }
            let power = number(&exponent)?;
            if power.numer().bits() <= 6
                && power.denom().bits() <= 6
                && number(&base)
                    .is_some_and(|value| value.numer().bits().max(value.denom().bits()) <= 32)
            {
                Some(pow(base, exponent))
            } else {
                Some(base.pow(exponent))
            }
        }
        Expr::Function(name, args) if name == "gamma" && args.len() == 1 => {
            let arg = at_one(&args[0], s)?;
            let value = number(&arg)?;
            if !value.is_positive() {
                return None;
            }
            // Γ(1) = 1, Γ(1/2) = sqrt(pi), Γ(z+1) = z Γ(z).
            // Leave large or non-half-integral exact gamma values symbolic.
            let twice = value * BigRational::from(2);
            if twice.is_integer()
                && let Some(n @ 1..=64) = twice.numer().to_i64()
            {
                let first = if n % 2 == 0 { 2 } else { 1 };
                let seed = if first == 2 {
                    Expr::from_i64(1)
                } else {
                    pow(Expr::Const(Constant::Pi), q(1, 2))
                };
                let factor = (first..n).step_by(2).fold(BigRational::one(), |acc, j| {
                    acc * BigRational::from(j) / BigRational::from(2)
                });
                return Some(rq(factor) * seed);
            }
            Some(func("gamma", arg))
        }
        _ => None,
    }
}
