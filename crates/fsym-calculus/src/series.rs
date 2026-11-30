//! Generalized power series in one variable `t -> 0+`.
//!
//! A [`Series`] is a finite sum `sum c_k t^k` over exact rational exponents
//! (Laurent and Puiseux terms) plus an optional order term `O(t^order)`; the
//! coefficients are expressions free of `t`. `log(t)` never becomes a power
//! of `t`: it is carried inside coefficients as the placeholder symbol
//! with a fresh name based on [`LOG_T`], which callers replace with the
//! meaning of `log(t)` in their context (for Gruntz limits, an expression
//! in the limit variable). User symbols never serve as placeholders.
//!
//! Expansion is computed to a requested absolute order. Operations that
//! need more precision from their operands (products with negative
//! valuations, reciprocals, logarithms) re-expand the operand at a raised
//! order, so every term reported below the result order is exact.
//!
//! Supported: `+`, `*`, powers with `t`-free exponents (integer, rational
//! or symbolic when the base has valuation 0), `exp`, `log`, `Abs`, the
//! circular/hyperbolic families and their inverses at finite points via
//! exact Taylor coefficients, Laurent expansions at finite poles of reciprocal
//! circular/hyperbolic functions, real one-sided square-root branch points of
//! `asin`/`acos` at +/-1 and `acosh` at +1, logarithmic branch points of
//! `atanh`/`acoth` at +/-1, the principal Lambert W germ at zero, and
//! `atan`/`acot` at infinite arguments.
//! Anything else is refused with a typed error rather than approximated.

#![forbid(unsafe_code)]

use fsym_core::elementary::{eval_function, eval_pow, rational_expr};
use fsym_core::{BigInt, BigRational, Constant, Expr, Symbol};
use num_traits::{Signed, Zero};
use std::collections::{BTreeMap, HashMap, HashSet};
use thiserror::Error;

mod branch;
mod inverse;
mod modulus;
pub(crate) use branch::avoids_principal_cut;
pub(crate) use inverse::{
    continuous_at as inverse_is_continuous, finite_limit as finite_inverse_limit,
    validate_inputs as validate_inverse_inputs,
};
pub(crate) use modulus::{validate_inputs as validate_modulus_inputs, validate_lambert_inputs};

/// Preferred name of the fresh placeholder for `log(t)` in coefficients.
pub const LOG_T: &str = "_fsym_log_t";

/// Hard limits on expansion work.
const MAX_TERMS: usize = 64;
const MAX_DEPTH: usize = 64;
const MAX_NODES: usize = 8_192;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SeriesError {
    #[error("series expansion not supported: {0}")]
    Unsupported(String),
    #[error("essential singularity in series expansion: {0}")]
    Essential(String),
    #[error("series precision exhausted")]
    Precision,
}

type SResult<T> = Result<T, SeriesError>;

/// Truncated generalized power series.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    /// Exponent -> nonzero coefficient.
    pub terms: BTreeMap<BigRational, Expr>,
    /// Absolute order of the error term; `None` when the series is exact.
    pub order: Option<BigRational>,
}

fn q(n: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}

fn min_order(a: &Option<BigRational>, b: &Option<BigRational>) -> Option<BigRational> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (Some(x), Some(y)) => Some(if x < y { x.clone() } else { y.clone() }),
    }
}

fn add_order(a: &Option<BigRational>, d: &BigRational) -> Option<BigRational> {
    a.as_ref().map(|x| x.clone() + d.clone())
}

/// Canonical form used for coefficient zero detection.
pub fn normalize(e: &Expr) -> Expr {
    fsym_simplify::expand(e)
}

impl Series {
    pub fn zero_exact() -> Self {
        Series {
            terms: BTreeMap::new(),
            order: None,
        }
    }

    pub fn constant(c: Expr) -> Self {
        let mut terms = BTreeMap::new();
        if !c.is_zero() {
            terms.insert(BigRational::zero(), c);
        }
        Series { terms, order: None }
    }

    pub fn monomial(c: Expr, k: BigRational) -> Self {
        let mut terms = BTreeMap::new();
        if !c.is_zero() {
            terms.insert(k, c);
        }
        Series { terms, order: None }
    }

    /// Lowest exponent with a nonzero coefficient.
    pub fn valuation(&self) -> Option<BigRational> {
        self.terms.keys().next().cloned()
    }

    /// Valuation, or the order when no term is known.
    fn val_or_order(&self) -> Option<BigRational> {
        self.valuation().or_else(|| self.order.clone())
    }

    pub fn lead(&self) -> Option<(BigRational, Expr)> {
        self.terms
            .iter()
            .next()
            .map(|(k, c)| (k.clone(), c.clone()))
    }

    fn truncate(mut self, order: &BigRational) -> Self {
        if self.order.is_none() && self.terms.keys().all(|k| k < order) {
            // Nothing dropped: an exact series stays exact.
            return self;
        }
        self.terms.retain(|k, _| k < order);
        self.order = min_order(&self.order, &Some(order.clone()));
        self
    }

    fn insert_sum(terms: &mut BTreeMap<BigRational, Expr>, k: BigRational, c: Expr) {
        let entry = terms.remove(&k);
        let total = match entry {
            Some(prev) => normalize(&(prev + c)),
            None => c,
        };
        if !total.is_zero() {
            terms.insert(k, total);
        }
    }

    pub fn add(&self, other: &Series) -> Series {
        let order = min_order(&self.order, &other.order);
        let mut terms = BTreeMap::new();
        for (k, c) in self.terms.iter().chain(other.terms.iter()) {
            if order.as_ref().is_none_or(|o| k < o) {
                Series::insert_sum(&mut terms, k.clone(), c.clone());
            }
        }
        Series { terms, order }
    }

    pub fn scale(&self, c: &Expr) -> Series {
        if c.is_zero() {
            return Series::zero_exact();
        }
        let mut terms = BTreeMap::new();
        for (k, v) in &self.terms {
            let p = normalize(&(v.clone() * c.clone()));
            if !p.is_zero() {
                terms.insert(k.clone(), p);
            }
        }
        Series {
            terms,
            order: self.order.clone(),
        }
    }

    pub fn shift(&self, d: &BigRational) -> Series {
        Series {
            terms: self
                .terms
                .iter()
                .map(|(k, c)| (k.clone() + d.clone(), c.clone()))
                .collect(),
            order: add_order(&self.order, d),
        }
    }

    pub fn mul(&self, other: &Series) -> Series {
        let va = self.val_or_order();
        let vb = other.val_or_order();
        let o1 = match (&self.order, &vb) {
            (Some(oa), Some(vb)) => Some(oa.clone() + vb.clone()),
            _ => None,
        };
        let o2 = match (&other.order, &va) {
            (Some(ob), Some(va)) => Some(ob.clone() + va.clone()),
            _ => None,
        };
        let order = min_order(&o1, &o2);
        let mut acc: BTreeMap<BigRational, Vec<Expr>> = BTreeMap::new();
        for (ka, ca) in &self.terms {
            for (kb, cb) in &other.terms {
                let k = ka.clone() + kb.clone();
                if order.as_ref().is_none_or(|o| &k < o) {
                    acc.entry(k).or_default().push(ca.clone() * cb.clone());
                }
            }
        }
        let mut terms = BTreeMap::new();
        for (k, parts) in acc {
            let total = normalize(&parts.into_iter().fold(Expr::from_i64(0), |a, b| a + b));
            if !total.is_zero() {
                terms.insert(k, total);
            }
        }
        Series { terms, order }
    }

    /// `sum_{k} coeff(k) * u^k` for a series `u` with positive valuation,
    /// computed to absolute order `target`.
    fn compose(u: &Series, coeff: impl Fn(usize) -> Expr, target: &BigRational) -> SResult<Series> {
        let mut result = Series::constant(coeff(0));
        if u.terms.is_empty() && u.order.is_none() {
            return Ok(result);
        }
        let Some(v) = u.valuation() else {
            // u = O(t^order): only the constant term is known.
            let order = min_order(&u.order, &Some(target.clone())).expect("bounded by target");
            result.terms.retain(|k, _| *k < order);
            result.order = Some(order);
            return Ok(result);
        };
        if !v.is_positive() {
            return Err(SeriesError::Unsupported(
                "composition needs positive valuation".into(),
            ));
        }
        let mut power = Series::constant(Expr::from_i64(1));
        let mut k = 0usize;
        loop {
            k += 1;
            if k > MAX_TERMS {
                break;
            }
            let lowest = v.clone() * q(k as i64);
            if &lowest >= target {
                break;
            }
            power = power.mul(u).truncate(target);
            let c = coeff(k);
            if !c.is_zero() {
                result = result.add(&power.scale(&c));
            }
        }
        // Remaining tail starts at k*v >= target (an infinite series is
        // never exact, whatever the operands were).
        let tail = v * q(k as i64);
        let order = min_order(
            &min_order(&result.order, &Some(tail)),
            &Some(target.clone()),
        );
        let order = min_order(&order, &u.order).expect("bounded by target");
        result.terms.retain(|k, _| *k < order);
        result.order = Some(order);
        Ok(result)
    }
}

/// Expansion context.
struct Ctx<'a> {
    t: &'a Symbol,
    log_symbol: Symbol,
    log_t: Expr,
    depth: usize,
}

/// Deterministic temporary that cannot capture any source symbol. Reserve
/// printed names as well as typed identities because assumption lookup has
/// a plain-name fallback. This also preflights the source before recursive
/// symbol collection, substitution, or expansion.
pub(crate) fn fresh_symbol(
    stem: &str,
    expressions: &[&Expr],
    symbols: &[&Symbol],
) -> SResult<Symbol> {
    let mut names: HashSet<&str> = symbols.iter().map(|s| s.name.as_str()).collect();
    let mut pending: Vec<_> = expressions.iter().map(|e| (*e, 0usize)).collect();
    let mut visited = 0usize;
    while let Some((e, depth)) = pending.pop() {
        visited += 1;
        if depth > MAX_DEPTH || visited > MAX_NODES {
            return Err(SeriesError::Unsupported(
                "expression exceeds series traversal limits".into(),
            ));
        }
        match e {
            Expr::Sym(s) => {
                names.insert(s.name.as_str());
            }
            Expr::Add(args) | Expr::Mul(args) | Expr::Function(_, args) => {
                if args.len() > MAX_NODES.saturating_sub(visited + pending.len()) {
                    return Err(SeriesError::Unsupported(
                        "expression exceeds series traversal limits".into(),
                    ));
                }
                pending.extend(args.iter().map(|arg| (arg, depth + 1)));
            }
            Expr::Pow(base, exponent) => {
                if visited + pending.len() + 2 > MAX_NODES {
                    return Err(SeriesError::Unsupported(
                        "expression exceeds series traversal limits".into(),
                    ));
                }
                pending.push((base, depth + 1));
                pending.push((exponent, depth + 1));
            }
            _ => {}
        }
    }
    let mut candidate = stem.to_string();
    let mut suffix = 0usize;
    // A name absent from the expression may still have caller-supplied
    // assumptions. Internal coordinates must not inherit those facts.
    while names.contains(candidate.as_str()) || fsym_core::assume::facts_of(&candidate).is_some() {
        suffix += 1;
        candidate = format!("{stem}_{suffix}");
    }
    Ok(Symbol::new(candidate))
}

fn is_free_of(e: &Expr, t: &Symbol) -> bool {
    !e.free_symbols().iter().any(|s| s == t)
}

fn number(e: &Expr) -> Option<BigRational> {
    match e {
        Expr::Integer(n) => Some(BigRational::from_integer(n.clone())),
        Expr::Rational(r) => Some(r.clone()),
        _ => None,
    }
}

fn factorial(k: usize) -> BigInt {
    let mut f = BigInt::from(1);
    for i in 2..=k {
        f *= BigInt::from(i as i64);
    }
    f
}

fn rat_expr(n: BigInt, d: BigInt) -> Expr {
    rational_expr(BigRational::new(n, d))
}

/// Generalized binomial coefficient `binom(a, k)` for an expression `a`.
fn binomial_coeff(a: &Expr, k: usize) -> Expr {
    let mut num = Expr::from_i64(1);
    for i in 0..k {
        num = num * (a.clone() - Expr::from_i64(i as i64));
    }
    normalize(&(num * rat_expr(BigInt::from(1), factorial(k))))
}

fn func(name: &str, arg: Expr) -> Expr {
    eval_function(name, std::slice::from_ref(&arg))
        .unwrap_or_else(|| Expr::Function(name.to_string(), vec![arg]))
}

fn has_undefined(e: &Expr) -> bool {
    match e {
        Expr::Const(Constant::ComplexInfinity | Constant::NaN) => true,
        Expr::Add(xs) | Expr::Mul(xs) | Expr::Function(_, xs) => xs.iter().any(has_undefined),
        Expr::Pow(b, x) => has_undefined(b) || has_undefined(x),
        _ => false,
    }
}

/// Taylor coefficient `f^(k)(a0) / k!` for a named analytic function.
fn taylor_coefficients(name: &str, a0: &Expr, n: usize) -> SResult<Vec<Expr>> {
    let z = fresh_symbol("_fsym_series_z", &[a0], &[])?;
    let mut f = Expr::Function(name.to_string(), vec![Expr::Sym(z.clone())]);
    let mut out = Vec::with_capacity(n + 1);
    let map = |e: &Expr| e.subs(&HashMap::from([(z.clone(), a0.clone())]));
    for k in 0..=n {
        let value = map(&f);
        if has_undefined(&value) {
            return Err(SeriesError::Unsupported(format!(
                "{name} is not analytic at {a0}"
            )));
        }
        out.push(normalize(
            &(value * rat_expr(BigInt::from(1), factorial(k))),
        ));
        if k < n {
            f = fsym_simplify::simplify(&crate::diff(&f, &z));
            if crate::carries_diff_sentinel_pub(&f) {
                return Err(SeriesError::Unsupported(format!("derivative of {name}")));
            }
        }
    }
    Ok(out)
}

fn expand_at(e: &Expr, target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    if ctx.depth > MAX_DEPTH {
        return Err(SeriesError::Unsupported("expression too deep".into()));
    }
    ctx.depth += 1;
    let r = expand_inner(e, target, ctx);
    ctx.depth -= 1;
    r
}

fn expand_inner(e: &Expr, target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    if is_free_of(e, ctx.t) {
        if has_undefined(e) {
            return Err(SeriesError::Unsupported(format!("undefined constant {e}")));
        }
        return Ok(Series::constant(e.clone()));
    }
    match e {
        Expr::Sym(_) => Ok(Series::monomial(Expr::from_i64(1), q(1)).truncate(target)),
        Expr::Add(terms) => {
            let mut acc = Series::zero_exact();
            for term in terms {
                acc = acc.add(&expand_at(term, target, ctx)?);
            }
            Ok(acc.truncate(target))
        }
        Expr::Mul(factors) => expand_mul(factors, target, ctx),
        Expr::Pow(base, exp) => {
            if is_free_of(exp, ctx.t) {
                expand_pow(base, exp, target, ctx)
            } else {
                // b**e = exp(e*log(b))
                let rewritten = func(
                    "exp",
                    (**exp).clone() * Expr::Function("log".into(), vec![(**base).clone()]),
                );
                expand_at(&rewritten, target, ctx)
            }
        }
        Expr::Function(name, args) if name == "LambertW" => match args.as_slice() {
            [arg] => expand_function(name, arg, target, ctx),
            [arg, Expr::Integer(branch)] if branch.is_zero() => {
                expand_function(name, arg, target, ctx)
            }
            _ => Err(SeriesError::Unsupported(
                "Lambert W series requires the principal literal branch".into(),
            )),
        },
        Expr::Function(name, args) if args.len() == 1 => {
            expand_function(name, &args[0], target, ctx)
        }
        other => Err(SeriesError::Unsupported(format!("{other}"))),
    }
}

fn expand_mul(factors: &[Expr], target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    // First pass at the requested order to learn valuations.
    let mut parts: Vec<Series> = Vec::with_capacity(factors.len());
    for f in factors {
        parts.push(expand_at(f, target, ctx)?);
    }
    let vals: Vec<Option<BigRational>> = parts.iter().map(|s| s.val_or_order()).collect();
    if vals.iter().any(|v| v.is_none()) {
        // An exact zero factor.
        if parts
            .iter()
            .any(|s| s.terms.is_empty() && s.order.is_none())
        {
            return Ok(Series::zero_exact());
        }
    }
    // Re-expand factors whose companions have negative total valuation.
    for i in 0..parts.len() {
        let others: BigRational = vals
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, v)| v.clone().unwrap_or_else(BigRational::zero))
            .fold(BigRational::zero(), |a, b| a + b);
        if others.is_negative() && parts[i].order.is_some() {
            let raised = target.clone() - others;
            parts[i] = expand_at(&factors[i], &raised, ctx)?;
        }
    }
    let mut acc = Series::constant(Expr::from_i64(1));
    for p in &parts {
        acc = acc.mul(p);
    }
    Ok(acc.truncate(target))
}

/// Split `s = c0 * t^v * (1 + u)` with `val(u) > 0`.
fn split_lead(s: &Series) -> SResult<(BigRational, Expr, Series)> {
    let Some((v, c0)) = s.lead() else {
        return Err(SeriesError::Precision);
    };
    if crate::gruntz::is_zero_coefficient(&c0) != Some(false) {
        return Err(SeriesError::Unsupported(
            "leading series coefficient is not proved nonzero".into(),
        ));
    }
    let inv = func_pow(&c0, &Expr::from_i64(-1));
    let mut u = Series {
        terms: BTreeMap::new(),
        order: s.order.clone().map(|o| o - v.clone()),
    };
    for (k, c) in s.terms.iter().skip(1) {
        let coeff = normalize(&(c.clone() * inv.clone()));
        if !coeff.is_zero() {
            u.terms.insert(k.clone() - v.clone(), coeff);
        }
    }
    Ok((v, c0, u))
}

fn func_pow(b: &Expr, e: &Expr) -> Expr {
    eval_pow(b.clone(), e.clone())
}

fn expand_pow(base: &Expr, exp: &Expr, target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    let a_num = number(exp);
    let mut b = expand_at(base, target, ctx)?;
    // Positive integer powers require multiplication, not division by a
    // leading coefficient. Their coefficients may vanish at valid parameter
    // values, so retain that polynomial behavior without a nonzero premise.
    if let Some(a) = &a_num
        && a.is_integer()
        && a.is_positive()
        && a.to_integer() <= BigInt::from(32)
    {
        let Some(v) = b.val_or_order() else {
            return Ok(Series::zero_exact());
        };
        let k = a.to_integer().to_i64().ok_or(SeriesError::Precision)?;
        // v is only a lower bound when a coefficient may vanish or all
        // known terms were truncated. It still conservatively bounds the
        // precision needed before all remaining factors are multiplied.
        let need = target.clone() - q(k - 1) * v.clone();
        if b.order.as_ref().is_some_and(|order| order < &need) {
            b = expand_at(base, &need, ctx)?;
        }
        let mut acc = Series::constant(Expr::from_i64(1));
        for step in 1..=k {
            let stage_target = target.clone() - q(k - step) * v.clone();
            acc = acc.mul(&b).truncate(&stage_target);
        }
        return Ok(acc);
    }
    if b.terms.is_empty() {
        b = retry_until_term(base, target, ctx)?;
    }
    let v = b.valuation().ok_or(SeriesError::Precision)?;
    let scaled_v = match &a_num {
        Some(a) => v.clone() * a.clone(),
        None if v.is_zero() => BigRational::zero(),
        None => {
            return Err(SeriesError::Unsupported(format!(
                "power t**({exp}) with symbolic exponent"
            )));
        }
    };
    // Need relative precision (target - scaled_v) from b: raise its order.
    let need = target.clone() - scaled_v.clone() + v.clone();
    if b.order.as_ref().is_some_and(|o| o < &need) {
        b = expand_at(base, &need, ctx)?;
    }
    let (v, c0, u) = split_lead(&b)?;
    let rel_target = target.clone() - scaled_v.clone();
    let correction =
        if fsym_core::assume::is_integer(exp) || (u.terms.is_empty() && u.order.is_none()) {
            Expr::from_i64(0)
        } else {
            branch::logarithm_correction(base, &c0, ctx.t)?
        };
    let lead = if correction.is_zero() {
        func_pow(&c0, exp)
    } else {
        // The source approaches a negative real leading value from below.
        // Use its positive magnitude and the limiting argument -pi directly,
        // so arbitrary rational powers retain their own principal phase.
        let argument = Expr::Const(Constant::I) * Expr::Const(Constant::Pi) + correction;
        func_pow(&(-c0.clone()), exp) * func("exp", exp.clone() * argument)
    };
    let body = Series::compose(&u, |k| binomial_coeff(exp, k), &rel_target)?;
    let _ = v;
    Ok(body.scale(&lead).shift(&scaled_v).truncate(target))
}

fn retry_until_term(e: &Expr, target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    let mut t = target.clone();
    for _ in 0..6 {
        // Raw nested powers can have a high valuation, e.g. the x**50
        // inside 1/(x**50). Increase precision geometrically while keeping
        // the same bounded number of attempts and the series term cap.
        t = (t.clone() + q(4)).max(t * q(2) + q(1));
        let s = expand_at(e, &t, ctx)?;
        if !s.terms.is_empty() {
            return Ok(s);
        }
        if s.order.is_none() {
            return Ok(s);
        }
    }
    Err(SeriesError::Precision)
}

/// Splits `a0 = alpha*LOG_T + beta` when linear in the placeholder.
fn split_log_linear(a0: &Expr, lt: &Symbol) -> Option<(BigRational, Expr)> {
    // Affinity is a structural algebraic fact. Values at finitely many
    // points cannot establish it: L*(L-1)*(L-2) agrees with zero at all
    // three points used by the former recognizer.
    fn affine(e: &Expr, lt: &Symbol, depth: usize) -> Option<(Expr, Expr)> {
        if depth > MAX_DEPTH {
            return None;
        }
        if is_free_of(e, lt) {
            return Some((Expr::from_i64(0), e.clone()));
        }
        match e {
            Expr::Sym(s) if s == lt => Some((Expr::from_i64(1), Expr::from_i64(0))),
            Expr::Add(terms) => {
                let mut alpha = Expr::from_i64(0);
                let mut beta = Expr::from_i64(0);
                for term in terms {
                    let (a, b) = affine(term, lt, depth + 1)?;
                    alpha = normalize(&(alpha + a));
                    beta = normalize(&(beta + b));
                }
                Some((alpha, beta))
            }
            Expr::Mul(factors) => {
                let mut alpha = Expr::from_i64(0);
                let mut beta = Expr::from_i64(1);
                for factor in factors {
                    let (a, b) = affine(factor, lt, depth + 1)?;
                    // Do not discard a quadratic (or higher) coefficient.
                    // Unsupported cancellations remain a typed refusal.
                    if !alpha.is_zero() && !a.is_zero() {
                        return None;
                    }
                    alpha = normalize(&(alpha * b.clone() + a * beta.clone()));
                    beta = normalize(&(beta * b));
                }
                Some((alpha, beta))
            }
            Expr::Pow(base, exponent) if exponent.as_ref() == &Expr::from_i64(1) => {
                affine(base, lt, depth + 1)
            }
            _ => None,
        }
    }
    let (alpha, beta) = affine(a0, lt, 0)?;
    number(&alpha).map(|a| (a, beta))
}

fn meromorphic_parts(name: &str) -> Option<(Option<&'static str>, &'static str)> {
    Some(match name {
        "tan" => (Some("sin"), "cos"),
        "cot" => (Some("cos"), "sin"),
        "sec" => (None, "cos"),
        "csc" => (None, "sin"),
        "tanh" => (Some("sinh"), "cosh"),
        "coth" => (Some("cosh"), "sinh"),
        "sech" => (None, "cosh"),
        "csch" => (None, "sinh"),
        _ => return None,
    })
}

/// A bounded zero test used only to classify a possible meromorphic pole.
/// Normalization may cancel partial children, so this never authorizes a
/// quotient without validating its complete original argument. False includes
/// an unknown center; it is not a nonzero or continuity certificate. The limit
/// caller also uses this to avoid substituting an unevaluated tan(pi/2).
fn meromorphic_center_is_pole(name: &str, center: &Expr) -> SResult<bool> {
    let Some((_, denominator)) = meromorphic_parts(name) else {
        return Ok(false);
    };
    branch::preflight(center)?;
    let mut meter = fsym_budget::Budget::new(fsym_budget::BudgetLimits::uniform(65_536, 0));
    let center =
        fsym_simplify::simplify_with(center, &mut meter).map_err(|_| SeriesError::Precision)?;
    let center =
        fsym_simplify::expand_with(&center, &mut meter).map_err(|_| SeriesError::Precision)?;
    let center =
        fsym_simplify::simplify_with(&center, &mut meter).map_err(|_| SeriesError::Precision)?;
    if has_undefined(&center) {
        return Err(SeriesError::Unsupported(
            "undefined meromorphic function center".into(),
        ));
    }
    let denominator = func(denominator, center);
    fsym_simplify::simplify_with(&denominator, &mut meter)
        .map(|value| value.is_zero())
        .map_err(|_| SeriesError::Precision)
}

/// Bound the complete substituted center before allocating or normalizing it.
pub(crate) fn meromorphic_pole_at(
    name: &str,
    argument: &Expr,
    variable: &Symbol,
    point: &Expr,
) -> SResult<bool> {
    let center = modulus::checked_substitute_source(argument, variable, point)?;
    meromorphic_center_is_pole(name, &center)
}

/// Expand a meromorphic quotient at an actual denominator zero. At regular
/// centers the original analytic lane keeps its established function forms.
/// Raw constructors preserve every original argument until domain admission;
/// the reciprocal lane proves its leading denominator coefficient nonzero
/// and raises operand precision to account for the pole order.
fn meromorphic_pole(
    name: &str,
    arg: &Expr,
    argument: &Series,
    target: &BigRational,
    ctx: &mut Ctx,
) -> SResult<Option<Series>> {
    let Some((numerator, denominator)) = meromorphic_parts(name) else {
        return Ok(None);
    };
    branch::preflight(arg)?;
    let center = argument
        .terms
        .get(&BigRational::zero())
        .cloned()
        .unwrap_or_else(|| Expr::from_i64(0));
    if !meromorphic_center_is_pole(name, &center)? {
        return Ok(None);
    }

    // A known pole does not justify erasing an undefined child of the source
    // argument: cot(t + 0/a) still needs a != 0. The local coordinate tends
    // to zero from above; no additional fact is assigned to a user parameter.
    // This bounded source check also refuses an identically undefined nested
    // function, even when a held zero product hides it beyond the chosen order.
    fsym_core::assume::with_symbol_facts(
        HashMap::from([(
            ctx.t.clone(),
            fsym_core::assume::Facts::from_names(&["positive"]),
        )]),
        || {
            let mut checks = 0;
            modulus::validate_source(arg, ctx.t, &mut checks)
        },
    )?;

    // Only the admitted source may now shed a held zero product such as
    // 0/a. The argument used for expansion remains exactly equal on the
    // original domain established above; no premise is inferred from it.
    let mut meter = fsym_budget::Budget::new(fsym_budget::BudgetLimits::uniform(65_536, 0));
    let arg = fsym_simplify::expand_with(arg, &mut meter).map_err(|_| SeriesError::Precision)?;
    let arg = fsym_simplify::simplify_with(&arg, &mut meter).map_err(|_| SeriesError::Precision)?;
    let divisor = Expr::Function(denominator.into(), vec![arg.clone()]);
    let reciprocal = Expr::Pow(
        std::sync::Arc::new(divisor),
        std::sync::Arc::new(Expr::from_i64(-1)),
    );
    let quotient = match numerator {
        Some(numerator) => Expr::Mul(vec![
            Expr::Function(numerator.into(), vec![arg.clone()]),
            reciprocal,
        ]),
        None => reciprocal,
    };
    expand_at(&quotient, target, ctx).map(Some)
}

fn expand_function(name: &str, arg: &Expr, target: &BigRational, ctx: &mut Ctx) -> SResult<Series> {
    match name {
        "LambertW" => {
            branch::preflight(arg)?;
            // This lane composes an ordinary Taylor germ with algebraic
            // local powers. Inspect the complete original source so a late
            // logarithmic factor, nested branch, or variable exponent cannot
            // disappear before admission at a low requested order.
            let mut pending = vec![arg];
            while let Some(node) = pending.pop() {
                match node {
                    Expr::Function(name, _)
                        if name == "LambertW"
                            || (matches!(name.as_str(), "log" | "ln" | "atanh" | "acoth")
                                && !is_free_of(node, ctx.t)) =>
                    {
                        return Err(SeriesError::Unsupported(
                            "Lambert W argument needs an algebraic local power series".into(),
                        ));
                    }
                    Expr::Pow(base, exponent) => {
                        if !is_free_of(exponent, ctx.t) {
                            return Err(SeriesError::Unsupported(
                                "Lambert W argument has a variable exponent".into(),
                            ));
                        }
                        pending.push(base);
                        pending.push(exponent);
                    }
                    Expr::Add(args) | Expr::Mul(args) | Expr::Function(_, args) => {
                        pending.extend(args);
                    }
                    _ => {}
                }
            }
            fsym_core::assume::with_symbol_facts(
                HashMap::from([(
                    ctx.t.clone(),
                    fsym_core::assume::Facts::from_names(&["positive"]),
                )]),
                || {
                    let mut checks = 0;
                    modulus::validate_source(arg, ctx.t, &mut checks)
                },
            )?;
            // With every original partial operation admitted, held zero
            // coefficients such as 0/a (with a proved nonzero) may now be
            // removed. They must not masquerade as a nonzero constant term.
            let mut meter = fsym_budget::Budget::new(fsym_budget::BudgetLimits::uniform(65_536, 0));
            let arg =
                fsym_simplify::expand_with(arg, &mut meter).map_err(|_| SeriesError::Precision)?;
            let arg = fsym_simplify::simplify_with(&arg, &mut meter)
                .map_err(|_| SeriesError::Precision)?;
            // Probe at positive order even for a request below order zero:
            // truncation must not hide a nonzero or singular argument center.
            let probe = if target > &q(1) { target.clone() } else { q(1) };
            let mut argument = expand_at(&arg, &probe, ctx)?;
            if argument.terms.is_empty() && argument.order.is_some() {
                // Establish a positive leading power or an exact zero;
                // absence of a term in a truncated map is insufficient.
                argument = retry_until_term(&arg, &probe, ctx)?;
            }
            if argument.terms.iter().any(|(power, coefficient)| {
                !power.is_positive() || !is_free_of(coefficient, &ctx.log_symbol)
            }) || argument
                .order
                .as_ref()
                .is_some_and(|order| !order.is_positive())
            {
                return Err(SeriesError::Unsupported(
                    "principal Lambert W series requires an argument tending to zero".into(),
                ));
            }
            // Lagrange inversion of w*exp(w)=z gives
            // [z^k] W0(z)=(-k)^(k-1)/k!. Composition requests at most
            // MAX_TERMS=64 coefficients, with bounded integer heights.
            Series::compose(
                &argument,
                |k| {
                    if k == 0 {
                        Expr::from_i64(0)
                    } else {
                        rat_expr(BigInt::from(-(k as i64)).pow((k - 1) as u32), factorial(k))
                    }
                },
                target,
            )
        }
        "exp" => {
            let a = expand_at(arg, target, ctx)?;
            if a.valuation().is_some_and(|v| v.is_negative()) {
                return Err(SeriesError::Essential(format!("exp({arg})")));
            }
            let a0 = a
                .terms
                .get(&BigRational::zero())
                .cloned()
                .unwrap_or(Expr::from_i64(0));
            let mut u = a.clone();
            u.terms.remove(&BigRational::zero());
            let (alpha, beta) = split_log_linear(&a0, &ctx.log_symbol)
                .ok_or_else(|| SeriesError::Unsupported(format!("exp of log term in {arg}")))?;
            let rel = target.clone() - alpha.clone();
            let u = if rel > *target && a.order.is_some() {
                let mut again = expand_at(arg, &rel, ctx)?;
                again.terms.remove(&BigRational::zero());
                again
            } else {
                u
            };
            let body = Series::compose(&u, |k| rat_expr(BigInt::from(1), factorial(k)), &rel)?;
            Ok(body
                .scale(&func("exp", beta))
                .shift(&alpha)
                .truncate(target))
        }
        "log" | "ln" => {
            let mut b = expand_at(arg, target, ctx)?;
            if b.terms.is_empty() {
                b = retry_until_term(arg, target, ctx)?;
            }
            let v = b.valuation().ok_or(SeriesError::Precision)?;
            let need = target.clone() + v.clone();
            if b.order.as_ref().is_some_and(|o| o < &need) {
                b = expand_at(arg, &need, ctx)?;
            }
            let (v, c0, u) = split_lead(&b)?;
            let body = Series::compose(
                &u,
                |k| {
                    if k == 0 {
                        Expr::from_i64(0)
                    } else {
                        let sign = if k % 2 == 1 { 1 } else { -1 };
                        rat_expr(BigInt::from(sign), BigInt::from(k as i64))
                    }
                },
                target,
            )?;
            let correction = if u.terms.is_empty() && u.order.is_none() {
                Expr::from_i64(0)
            } else {
                branch::logarithm_correction(arg, &c0, ctx.t)?
            };
            let constant = func("log", c0) + correction + rational_expr(v) * ctx.log_t.clone();
            Ok(body
                .add(&Series::constant(normalize(&constant)))
                .truncate(target))
        }
        "Abs" => {
            if let Some(squared) = branch::modulus_squared_if_complex(arg, ctx.t)? {
                if squared.is_zero() {
                    return Ok(Series::zero_exact());
                }
                let mut norm = expand_at(&squared, target, ctx)?;
                if norm.terms.is_empty() {
                    norm = retry_until_term(&squared, target, ctx)?;
                }
                let Some((_, leading)) = norm.lead() else {
                    return Err(SeriesError::Precision);
                };
                // A symbolic leading norm can vanish for allowed parameter
                // values. Do not divide by it or select a square-root branch
                // until its strict positivity has been established.
                if crate::gruntz::constant_sign(&leading) != Some(1) {
                    return Err(SeriesError::Unsupported(
                        "cannot establish a positive leading squared modulus".into(),
                    ));
                }
                return expand_pow(&squared, &rational_expr(q(1) / q(2)), target, ctx);
            }
            // Sign of the leading coefficient controls Abs only after exact
            // conjugation establishes reality of the complete source, not
            // merely of the terms retained at the requested order.
            let mut b = expand_at(arg, target, ctx)?;
            if b.terms.is_empty() {
                if b.order.is_none() {
                    return Ok(Series::zero_exact());
                }
                b = retry_until_term(arg, target, ctx)?;
            }
            let Some((_, c0)) = b.lead() else {
                return Err(SeriesError::Precision);
            };
            match crate::gruntz::constant_sign(&c0) {
                Some(1) => Ok(b.truncate(target)),
                Some(-1) => Ok(b.scale(&Expr::from_i64(-1)).truncate(target)),
                _ => Err(SeriesError::Unsupported(format!("sign of {c0}"))),
            }
        }
        "atan" | "acot" => {
            let a = expand_at(arg, target, ctx)?;
            if a.valuation().is_some_and(|v| v.is_negative()) {
                // atan(a) = sign(a)*pi/2 - atan(1/a)
                let (_, c0, _) = split_lead(&a)?;
                let s = crate::gruntz::constant_sign(&c0)
                    .ok_or_else(|| SeriesError::Unsupported(format!("sign of {c0}")))?;
                let half_pi = Expr::Rational(BigRational::new(BigInt::from(s), BigInt::from(2)))
                    * Expr::Const(Constant::Pi);
                let recip = func_pow(arg, &Expr::from_i64(-1));
                let inner = expand_function("atan", &recip, target, ctx)?;
                return Ok(if name == "atan" {
                    Series::constant(half_pi).add(&inner.scale(&Expr::from_i64(-1)))
                } else {
                    inner
                }
                .truncate(target));
            }
            analytic(name, arg, a, target, ctx.t, &ctx.log_symbol)
        }
        "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "sinh" | "cosh" | "tanh" | "coth"
        | "sech" | "csch" | "asin" | "acos" | "asinh" | "acosh" | "atanh" | "acoth" | "erf"
        | "erfc" | "gamma" | "sinc" => {
            // Pole and branch classification need the actual constant term,
            // even when the requested Laurent truncation is zero or negative.
            // At order zero, truncating pi/2 + t would misclassify sec(pi/2+t)
            // as regular at zero and silently discard its t^-1 coefficient.
            let argument_order = target.clone().max(q(1));
            let a = expand_at(arg, &argument_order, ctx)?;
            if a.valuation().is_some_and(|v| v.is_negative()) {
                return Err(SeriesError::Essential(format!("{name}({arg})")));
            }
            if let Some(expanded) = meromorphic_pole(name, arg, &a, target, ctx)? {
                return Ok(expanded);
            }
            if matches!(name, "atanh" | "acoth")
                && let Some(center) = a.terms.get(&BigRational::zero())
                && let Some(rewritten) =
                    inverse::logarithmic_endpoint_rewrite(name, arg, center, ctx.t)?
            {
                return expand_at(&rewritten, target, ctx);
            }
            if matches!(name, "asin" | "acos" | "acosh")
                && let Some(center) = a.terms.get(&BigRational::zero())
                && let Some(rewritten) = inverse::endpoint_rewrite(name, arg, center, ctx.t)?
            {
                return expand_at(&rewritten, target, ctx);
            }
            analytic(name, arg, a, target, ctx.t, &ctx.log_symbol)
        }
        _ => Err(SeriesError::Unsupported(format!("{name}({arg})"))),
    }
}

fn analytic(
    name: &str,
    arg: &Expr,
    a: Series,
    target: &BigRational,
    variable: &Symbol,
    log_symbol: &Symbol,
) -> SResult<Series> {
    let a0 = a
        .terms
        .get(&BigRational::zero())
        .cloned()
        .unwrap_or(Expr::from_i64(0));
    if !is_free_of(&a0, log_symbol) {
        return Err(SeriesError::Unsupported(format!(
            "{name} of log term in {arg}"
        )));
    }
    let (multiplier, offset) = inverse::continuation(name, arg, &a0, variable)?;
    let mut u = a;
    u.terms.remove(&BigRational::zero());
    let n = match u.valuation() {
        Some(v) if v.is_positive() => {
            let mut n = 0usize;
            while v.clone() * q(n as i64) < *target && n < MAX_TERMS {
                n += 1;
            }
            n
        }
        _ => 0,
    };
    let mut coeffs = taylor_coefficients(name, &a0, n)?;
    if name == "acoth" && a0.is_zero() {
        coeffs[0] =
            rational_expr(q(1) / q(2)) * Expr::Const(Constant::I) * Expr::Const(Constant::Pi);
    }
    let mut result = Series::compose(
        &u,
        |k| coeffs.get(k).cloned().unwrap_or(Expr::from_i64(0)),
        target,
    )?;
    if multiplier != 1 {
        result = result.scale(&Expr::from_i64(i64::from(multiplier)));
    }
    if !offset.is_zero() {
        result = result.add(&Series::constant(offset));
    }
    Ok(result.truncate(target))
}

/// Expand `e` in `t -> 0+` to absolute order `target`; `log(t)` in the
/// coefficients is replaced by `log_t`.
pub fn series_in(
    e: &Expr,
    t: &Symbol,
    target: &BigRational,
    log_t: &Expr,
) -> Result<Series, SeriesError> {
    modulus::validate_inputs(e, t, &Expr::from_i64(0), crate::gruntz::Direction::Plus)?;
    validate_lambert_inputs(e, t, &Expr::from_i64(0), crate::gruntz::Direction::Plus)?;
    let log_symbol = fresh_symbol(LOG_T, &[e, log_t], &[t])?;
    let mut ctx = Ctx {
        t,
        log_symbol: log_symbol.clone(),
        log_t: Expr::Sym(log_symbol.clone()),
        depth: 0,
    };
    let s = expand_at(e, target, &mut ctx)?;
    Ok(substitute_log(s, &log_symbol, log_t))
}

fn substitute_log(s: Series, log_symbol: &Symbol, log_t: &Expr) -> Series {
    let map = HashMap::from([(log_symbol.clone(), log_t.clone())]);
    let mut terms = BTreeMap::new();
    for (k, c) in s.terms {
        let v = normalize(&c.subs(&map));
        if !v.is_zero() {
            terms.insert(k, v);
        }
    }
    Series {
        terms,
        order: s.order,
    }
}

/// Leading term `c * t^k` of `e` as `t -> 0+`, with `log(t)` replaced by
/// `log_t` in `c`. Coefficients whose zero-ness cannot be decided refuse.
pub fn leading_term(
    e: &Expr,
    t: &Symbol,
    log_t: &Expr,
) -> Result<(Expr, BigRational), SeriesError> {
    modulus::validate_inputs(e, t, &Expr::from_i64(0), crate::gruntz::Direction::Plus)?;
    validate_lambert_inputs(e, t, &Expr::from_i64(0), crate::gruntz::Direction::Plus)?;
    let lt = fresh_symbol(LOG_T, &[e, log_t], &[t])?;
    let mut target = q(1);
    for _ in 0..8 {
        let mut ctx = Ctx {
            t,
            log_symbol: lt.clone(),
            log_t: Expr::Sym(lt.clone()),
            depth: 0,
        };
        match expand_at(e, &target, &mut ctx) {
            Ok(s) => {
                for (k, c) in &s.terms {
                    let value = normalize(&c.subs(&HashMap::from([(lt.clone(), log_t.clone())])));
                    match crate::gruntz::is_zero_coefficient(&value) {
                        Some(true) => continue,
                        Some(false) => return Ok((value, k.clone())),
                        None => {
                            return Err(SeriesError::Unsupported(format!(
                                "cannot decide whether {value} is zero"
                            )));
                        }
                    }
                }
                if s.order.is_none() {
                    // Exactly zero.
                    return Ok((Expr::from_i64(0), BigRational::zero()));
                }
            }
            Err(SeriesError::Precision) => {}
            Err(other) => return Err(other),
        }
        target = target * q(2) + q(1);
    }
    Err(SeriesError::Precision)
}

/// Series of `e` in `t -> 0+` with at least `n` exponents of precision
/// beyond the valuation, as `(series, order)`.
pub fn series_terms(e: &Expr, t: &Symbol, n: i64, log_t: &Expr) -> Result<Series, SeriesError> {
    let target = q(n);
    let s = series_in(e, t, &target, log_t)?;
    Ok(s)
}
