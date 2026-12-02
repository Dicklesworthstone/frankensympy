//! Exact reduction of P(x) exp(q(x)) for rational P and a real quadratic q.

use super::{
    MAX_WEIGHT_BITS, MAX_WEIGHT_DEGREE, func, number, polynomial_shape, pow, q, recip, rq,
};
use fsym_core::{BigRational, Constant, Expr, Symbol};
use fsym_polys::UnivariatePoly;
use num_traits::{Signed, Zero};

pub(super) struct Primitive {
    exponent: UnivariatePoly,
    polynomial: UnivariatePoly,
    residual: BigRational,
}

impl Primitive {
    pub(super) fn from_source(source: &Expr, x: &Symbol) -> Option<Self> {
        let factors = if let Expr::Mul(factors) = source {
            factors.as_slice()
        } else {
            std::slice::from_ref(source)
        };
        if factors.len() > 256 {
            return None;
        }
        let mut exponent = None;
        for (i, factor) in factors.iter().enumerate() {
            if let Expr::Function(name, args) = factor
                && name == "exp"
                && args.len() == 1
                && exponent.replace((i, &args[0])).is_some()
            {
                return None;
            }
        }
        let (exponential, argument) = exponent?;
        let mut nodes = 256;
        polynomial_shape(argument, x, 2, &mut nodes, 0)?;
        let exponent = UnivariatePoly::from_expr(argument, x).ok()?;
        if exponent.degree() != Some(2) {
            return None;
        }
        let mut weight = UnivariatePoly::one(x.clone());
        let (mut degree, mut bits) = (0usize, 0u64);
        for (i, factor) in factors.iter().enumerate() {
            if i == exponential {
                continue;
            }
            let (d, b) = polynomial_shape(factor, x, MAX_WEIGHT_DEGREE, &mut nodes, 0)?;
            degree += d;
            bits += b;
            if degree > MAX_WEIGHT_DEGREE || bits > MAX_WEIGHT_BITS {
                return None;
            }
            weight = weight
                .mul(&UnivariatePoly::from_expr(factor, x).ok()?)
                .ok()?;
        }

        // Solve P = H' + q' H + c by degree descent. q' has degree one
        // with a proven nonzero leading coefficient, so H and c are unique.
        let slope = exponent.derivative();
        let mut rest = weight.coeffs.clone();
        let mut h = vec![BigRational::zero(); rest.len().saturating_sub(1)];
        for k in (1..rest.len()).rev() {
            let coefficient = &rest[k] / &slope.coeffs[1];
            rest[k - 1] -= &coefficient * &slope.coeffs[0];
            if k > 1 {
                rest[k - 2] -= &coefficient * BigRational::from((k - 1) as i64);
            }
            h[k - 1] = coefficient;
        }
        let polynomial = UnivariatePoly::new(x.clone(), h);
        let constant = UnivariatePoly::new(x.clone(), vec![rest[0].clone()]);
        // Reconstruct the complete input polynomial by ordinary polynomial
        // arithmetic. No numerical derivative or sample is used for admission.
        if polynomial
            .derivative()
            .add(&slope.mul(&polynomial).ok()?)
            .ok()?
            .add(&constant)
            .ok()?
            != weight
        {
            return None;
        }
        Some(Self {
            exponent,
            polynomial,
            residual: rest[0].clone(),
        })
    }

    fn error_function(&self) -> &'static str {
        if self.exponent.coeffs[2].is_negative() {
            "erf"
        } else {
            "erfi"
        }
    }

    fn error_parameters(&self) -> (Expr, BigRational, Expr) {
        // q(x) = height + a*(x-center)^2. Both real branches use sqrt(|a|).
        let a = &self.exponent.coeffs[2];
        let center = -&self.exponent.coeffs[1] / (a * BigRational::from(2));
        let height = self.exponent.eval(&center);
        let root = pow(rq(a.abs()), q(1, 2));
        let scale = rq(self.residual.clone())
            * func("exp", rq(height))
            * pow(Expr::Const(Constant::Pi), q(1, 2))
            * q(1, 2)
            * recip(root.clone());
        (scale, center, root)
    }

    pub(super) fn expression(&self) -> Expr {
        let head = self.polynomial.to_expr() * func("exp", self.exponent.to_expr());
        if self.residual.is_zero() {
            return head;
        }
        let (scale, center, root) = self.error_parameters();
        let x = Expr::Sym(self.exponent.gen_sym.clone());
        head + scale * func(self.error_function(), root * (x - rq(center)))
    }

    fn endpoint(&self, point: &Expr) -> Option<Expr> {
        if matches!(
            point,
            Expr::Const(Constant::Infinity | Constant::NegativeInfinity)
        ) {
            let negative_end = matches!(point, Expr::Const(Constant::NegativeInfinity));
            if self.exponent.coeffs[2].is_positive() {
                // H(x) exp(q(x)) dominates the erfi tail whenever H != 0:
                // erfi(z) ~ exp(z^2)/(sqrt(pi)*z) on the real axis.
                let negative = if let Some(degree) = self.polynomial.degree() {
                    self.polynomial.leading_coeff().is_negative()
                        ^ (negative_end && degree % 2 == 1)
                } else if self.residual.is_zero() {
                    return Some(Expr::from_i64(0));
                } else {
                    self.residual.is_negative() ^ negative_end
                };
                return Some(Expr::Const(if negative {
                    Constant::NegativeInfinity
                } else {
                    Constant::Infinity
                }));
            }
            // Every polynomial times this decaying Gaussian tends to zero
            // at either end. The real erf limits are +1 and -1 respectively.
            if self.residual.is_zero() {
                return Some(Expr::from_i64(0));
            }
            let (half_mass, _, _) = self.error_parameters();
            return Some(if matches!(point, Expr::Const(Constant::Infinity)) {
                half_mass
            } else {
                -half_mass
            });
        }
        let value = number(point)?;
        if value.numer().bits().max(value.denom().bits()) > MAX_WEIGHT_BITS {
            return None;
        }
        let head = rq(self.polynomial.eval(&value)) * func("exp", rq(self.exponent.eval(&value)));
        if self.residual.is_zero() {
            return Some(head);
        }
        let (scale, center, root) = self.error_parameters();
        let displacement = value - center;
        // Both erf and erfi are odd. Orient exact endpoints explicitly so
        // the two halves of a symmetric interval combine algebraically.
        let tail = scale * func(self.error_function(), root * rq(displacement.abs()));
        Some(if displacement.is_negative() {
            head - tail
        } else {
            head + tail
        })
    }

    pub(super) fn supports_endpoint(point: &Expr) -> bool {
        match point {
            Expr::Integer(n) => n.bits() <= MAX_WEIGHT_BITS,
            Expr::Rational(r) => r.numer().bits().max(r.denom().bits()) <= MAX_WEIGHT_BITS,
            Expr::Const(Constant::Infinity | Constant::NegativeInfinity) => true,
            _ => false,
        }
    }

    pub(super) fn definite(&self, lower: &Expr, upper: &Expr) -> Option<Expr> {
        use Constant::{Infinity, NegativeInfinity};
        let hi = self.endpoint(upper)?;
        let lo = self.endpoint(lower)?;
        match (&hi, &lo) {
            // Oppositely divergent tails cannot be combined by subtracting
            // equal infinities (or by taking a symmetric principal value).
            (Expr::Const(Infinity), Expr::Const(Infinity))
            | (Expr::Const(NegativeInfinity), Expr::Const(NegativeInfinity)) => None,
            (Expr::Const(Infinity), _) | (_, Expr::Const(NegativeInfinity)) => {
                Some(Expr::Const(Infinity))
            }
            (Expr::Const(NegativeInfinity), _) | (_, Expr::Const(Infinity)) => {
                Some(Expr::Const(NegativeInfinity))
            }
            _ => Some(hi - lo),
        }
    }
}
