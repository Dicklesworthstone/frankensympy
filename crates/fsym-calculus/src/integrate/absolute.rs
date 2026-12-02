//! Exact finite real integrals of P(x) |Q(x)| for rational polynomials,
//! using verified polynomial factors and exact sign changes on the real interval.

use super::{
    MAX_WEIGHT_BITS, MAX_WEIGHT_DEGREE, number, open_root_count, polynomial_shape, pow, q, rq,
};
use fsym_core::{BigRational, Expr, Symbol};
use fsym_polys::{UnivariatePoly, bounded_rational_root_decomposition};
use num_traits::{Signed, Zero};
use std::cmp::Ordering;

/// Compare the nonnegative square root of radius_sq to a rational without
/// approximating the radical. Called only for strictly positive radius_sq.
fn compare_radius(radius_sq: &BigRational, value: &BigRational) -> Ordering {
    if value.is_negative() {
        Ordering::Greater
    } else {
        radius_sq.cmp(&(value * value))
    }
}

fn factors(source: &Expr) -> &[Expr] {
    match source {
        Expr::Mul(children) => children.as_slice(),
        other => std::slice::from_ref(other),
    }
}

fn modulus_argument(source: &Expr) -> Option<&Expr> {
    match source {
        Expr::Function(name, args) if name == "Abs" && args.len() == 1 => args.first(),
        _ => None,
    }
}

pub(super) fn definite(f: &Expr, x: &Symbol, a: &Expr, b: &Expr) -> Option<Expr> {
    let terms = match f {
        Expr::Add(children) => children.as_slice(),
        other => std::slice::from_ref(other),
    };
    if terms.len() > 64
        || !terms
            .iter()
            .flat_map(factors)
            .any(|factor| modulus_argument(factor).is_some())
    {
        return None;
    }
    let (a, b) = (number(a)?, number(b)?);
    if [&a, &b]
        .iter()
        .any(|r| r.numer().bits().max(r.denom().bits()) > MAX_WEIGHT_BITS)
    {
        return None;
    }
    let reverse = b < a;
    let (lo, hi) = if reverse { (b, a) } else { (a, b) };
    let mut nodes = 256;
    let mut total = Expr::from_i64(0);
    for term in terms {
        total = total + integral_term(term, x, &lo, &hi, &mut nodes)?;
    }
    Some(if reverse { -total } else { total })
}

fn integral_term(
    f: &Expr,
    x: &Symbol,
    lo: &BigRational,
    hi: &BigRational,
    nodes: &mut usize,
) -> Option<Expr> {
    let mut weight = UnivariatePoly::one(x.clone());
    let mut modulus = UnivariatePoly::one(x.clone());
    let mut bits = 0;
    let mut degree = 0;
    for factor in factors(f) {
        let (source, product) = if let Some(argument) = modulus_argument(factor) {
            (argument, &mut modulus)
        } else {
            (factor, &mut weight)
        };
        let (d, h) = polynomial_shape(source, x, MAX_WEIGHT_DEGREE, nodes, 0)?;
        degree += d;
        bits += h;
        if degree > MAX_WEIGHT_DEGREE || bits > MAX_WEIGHT_BITS {
            return None;
        }
        *product = product
            .mul(&UnivariatePoly::from_expr(source, x).ok()?)
            .ok()?;
    }

    let signed = weight.mul(&modulus).ok()?;
    let primitive = signed.integrate(BigRational::zero()).ok()?;
    if primitive.derivative() != signed {
        return None;
    }
    if modulus.degree().unwrap_or(0) <= 2 {
        return integrate_sign(&primitive, &modulus, lo, hi);
    }
    if lo == hi {
        return Some(Expr::from_i64(0));
    }
    let decomposition = bounded_rational_root_decomposition(&modulus).ok()?;
    let mut cuts = vec![lo.clone(), hi.clone()];
    let mut sign_factors = Vec::new();
    let mut quadratic = None;
    for term in &decomposition.factors {
        // Even powers only vanish at isolated points, so they never flip
        // the sign. Their full contribution is already in the primitive.
        if term.multiplicity.is_multiple_of(2) {
            continue;
        }
        let factor = &term.poly;
        if let [constant, slope] = factor.coeffs.as_slice() {
            let root = -constant / slope;
            if lo < &root && &root < hi {
                cuts.push(root);
            }
        } else {
            // This verified square-free factor can still be composite.
            // Certify that it has no interior root before using a sample
            // to determine its sign throughout the interval.
            let seq = fsym_core::algebraic::sturm_sequence(&factor.coeffs);
            if open_root_count(factor, &seq, lo, hi) != 0 {
                if factor.degree() != Some(2) || quadratic.is_some() {
                    return None;
                }
                quadratic = Some(factor);
                continue;
            }
        }
        sign_factors.push(factor);
    }
    cuts.sort_unstable();
    cuts.dedup();
    let mut total = Expr::from_i64(0);
    for pair in cuts.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let mid = (a + b) / BigRational::from(2);
        let mut negative = decomposition.scale.is_negative();
        for factor in &sign_factors {
            let sample = factor.eval(&mid);
            if sample.is_zero() {
                return None;
            }
            negative ^= sample.is_negative();
        }
        let value = if let Some(q) = quadratic {
            integrate_sign(&primitive, q, a, b)?
        } else {
            rq(primitive.eval(b) - primitive.eval(a))
        };
        total = if negative {
            total - value
        } else {
            total + value
        };
    }
    Some(total)
}

/// Integrate F'(x) sign(Q(x)) for a degree-at-most-two sign factor.
fn integrate_sign(
    primitive: &UnivariatePoly,
    modulus: &UnivariatePoly,
    lo: &BigRational,
    hi: &BigRational,
) -> Option<Expr> {
    let left = primitive.eval(lo);
    let right = primitive.eval(hi);
    let full = &right - &left;
    let correction = match modulus.coeffs.as_slice() {
        [_] => Expr::from_i64(0),
        [constant, slope] => {
            // For a positive leading coefficient the negative interval is
            // (-infinity, root). A negative coefficient swaps both signs.
            let root = -constant / slope;
            rq(primitive.eval((&root).clamp(lo, hi)) - left)
        }
        [constant, linear, leading] => {
            let center = -linear / (BigRational::from(2) * leading);
            let radius_sq = &center * &center - constant / leading;
            if !radius_sq.is_positive() {
                Expr::from_i64(0)
            } else {
                // Only the interval between the two roots inverts the outer
                // sign. F mod Q is linear and agrees with F at either root,
                // so even high-degree weights give a single quadratic radical.
                let (_, remainder) = primitive.div_rem(modulus).ok()?;
                let center_value = remainder.eval(&center);
                let slope = remainder.coeffs.get(1).cloned().unwrap_or_default();
                let radial = rq(slope) * pow(rq(radius_sq.clone()), q(1, 2));
                let at_clipped_root = |upper: bool| {
                    let compare = |end: &BigRational| {
                        if upper {
                            compare_radius(&radius_sq, &(end - &center))
                        } else {
                            compare_radius(&radius_sq, &(&center - end)).reverse()
                        }
                    };
                    if !compare(lo).is_gt() {
                        rq(left.clone())
                    } else if !compare(hi).is_lt() {
                        rq(right.clone())
                    } else if upper {
                        rq(center_value.clone()) + radial.clone()
                    } else {
                        rq(center_value.clone()) - radial.clone()
                    }
                };
                at_clipped_root(true) - at_clipped_root(false)
            }
        }
        _ => return None,
    };
    let result = rq(full) - Expr::from_i64(2) * correction;
    Some(if modulus.leading_coeff().is_negative() {
        -result
    } else {
        result
    })
}
