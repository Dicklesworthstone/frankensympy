//! Exact fundamental units for the two unit-norm Pell equations.
//!
//! Generation uses the usual square-root continued-fraction recurrence.
//! Acceptance does not trust its states: a separate checker establishes each
//! digit through exact convergent inequalities and establishes the first
//! period closure through two quadratic-surd coefficient identities. It then
//! checks the first unit-norm convergents. For an odd period it replays the
//! period, rather than using the generator's squaring formula, to obtain +1.
//!
//! The classical Pell continued-fraction theorem makes these the least
//! positive solutions of x^2-D*y^2=+/-1. An even complete period proves the
//! negative equation insoluble. Powers of the positive unit, with a negative
//! seed when present, describe all integer solutions up to simultaneous sign.
//! This is a bounded immutable in-process receipt, not a portable proof-kernel
//! certificate or a solver for general right-hand sides.

#![forbid(unsafe_code)]

use fsym_budget::{BudgetError, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{BigInt, arith};
use std::mem::size_of;
use thiserror::Error;

pub const MAX_PELL_RADICAND_BITS: u64 = 4096;
pub const MAX_PELL_PERIOD: usize = 4096;
pub const MAX_PELL_SOLUTION_BITS: u64 = 16_384;
const MAX_INTERMEDIATE_BITS: u64 = 2 * MAX_PELL_SOLUTION_BITS + MAX_PELL_RADICAND_BITS + 4;
const MAX_COMPUTE: u64 = 100_000_000;
const MAX_MEMORY: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PellError {
    #[error("invalid Pell input: {0}")]
    InvalidInput(&'static str),
    #[error("Pell resource limit exceeded: {0}")]
    ResourceLimit(&'static str),
    #[error("invalid Pell certificate: {0}")]
    InvalidCertificate(&'static str),
    #[error("Pell computation stopped: {0}")]
    Meter(#[from] MeterError),
}

type Result<T> = std::result::Result<T, PellError>;

/// An untrusted exact pair. Accepted fundamental pairs have x>0 and y>0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PellPoint {
    pub x: BigInt,
    pub y: BigInt,
}

/// A bounded proposal; the period excludes the initial integer part a_0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PellCertificate {
    pub radicand: BigInt,
    pub integer_part: BigInt,
    pub period: Vec<BigInt>,
    pub positive: PellPoint,
    pub negative: Option<PellPoint>,
}

/// Source-bound fundamental solutions accepted by independent period replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedPellFundamentals {
    certificate: PellCertificate,
}

impl VerifiedPellFundamentals {
    pub fn radicand(&self) -> &BigInt {
        &self.certificate.radicand
    }
    pub fn positive(&self) -> &PellPoint {
        &self.certificate.positive
    }
    /// None proves that x^2-D*y^2=-1 has no integer solutions.
    pub fn negative(&self) -> Option<&PellPoint> {
        self.certificate.negative.as_ref()
    }
    pub fn period(&self) -> &[BigInt] {
        &self.certificate.period
    }
    pub fn certificate(&self) -> &PellCertificate {
        &self.certificate
    }
}

struct Work<'a, M> {
    meter: &'a mut M,
    compute: u64,
    memory: u64,
}

impl<'a, M: BudgetMeter> Work<'a, M> {
    fn new(meter: &'a mut M) -> Self {
        Self {
            meter,
            compute: 0,
            memory: 0,
        }
    }
    fn tick(&mut self) -> Result<()> {
        self.checkpoint()?;
        self.charge(Dimension::ComputeSteps, 1)?;
        Ok(())
    }
    fn allocate(&mut self, bytes: usize) -> Result<()> {
        self.checkpoint()?;
        self.charge_batch(&[
            (Dimension::MemoryBytes, bytes.max(1) as u64),
            (Dimension::AllocationCount, 1),
        ])?;
        Ok(())
    }
    fn copy(&mut self, value: &BigInt) -> Result<BigInt> {
        self.tick()?;
        if value.bits() > MAX_INTERMEDIATE_BITS {
            return Err(PellError::ResourceLimit("integer height"));
        }
        self.allocate(size_of::<BigInt>() + value.bits().div_ceil(8) as usize)?;
        Ok(value.clone())
    }
    fn add(&mut self, left: &BigInt, right: &BigInt) -> Result<BigInt> {
        let negative = -self.copy(right)?;
        self.subtract(left, &negative)
    }
    fn subtract(&mut self, left: &BigInt, right: &BigInt) -> Result<BigInt> {
        if left.bits().max(right.bits()) + 1 > MAX_INTERMEDIATE_BITS {
            return Err(PellError::ResourceLimit("integer addition height"));
        }
        Ok(arith::metered_subtract(left, right, self)?)
    }
    fn multiply(&mut self, left: &BigInt, right: &BigInt) -> Result<BigInt> {
        if left.bits().saturating_add(right.bits()) > MAX_INTERMEDIATE_BITS {
            return Err(PellError::ResourceLimit("integer product height"));
        }
        Ok(arith::metered_mul(left, right, self)?)
    }
    fn norm(&mut self, d: &BigInt, p: &BigInt, q: &BigInt) -> Result<BigInt> {
        let pp = self.multiply(p, p)?;
        let qq = self.multiply(q, q)?;
        let dqq = self.multiply(d, &qq)?;
        self.subtract(&pp, &dqq)
    }
    fn point(&mut self, p: &BigInt, q: &BigInt) -> Result<PellPoint> {
        admit_point(p, q)?;
        Ok(PellPoint {
            x: self.copy(p)?,
            y: self.copy(q)?,
        })
    }
}

impl<M: BudgetMeter> BudgetMeter for Work<'_, M> {
    fn checkpoint(&mut self) -> std::result::Result<(), MeterError> {
        self.meter.checkpoint()
    }
    fn charge(&mut self, dimension: Dimension, amount: u64) -> std::result::Result<(), MeterError> {
        self.charge_batch(&[(dimension, amount)])
    }
    fn charge_batch(
        &mut self,
        charges: &[(Dimension, u64)],
    ) -> std::result::Result<(), MeterError> {
        let mut compute = self.compute;
        let mut memory = self.memory;
        for &(dimension, amount) in charges {
            let (counter, cap) = match dimension {
                Dimension::ComputeSteps => (&mut compute, MAX_COMPUTE),
                Dimension::MemoryBytes => (&mut memory, MAX_MEMORY),
                _ => continue,
            };
            let remaining = cap.saturating_sub(*counter);
            if amount > remaining {
                return Err(MeterError::Budget(BudgetError::Exhausted {
                    dimension,
                    requested: amount,
                    remaining,
                }));
            }
            *counter += amount;
        }
        self.meter.charge_batch(charges)?;
        self.compute = compute;
        self.memory = memory;
        Ok(())
    }
}

fn admit_radicand(d: &BigInt) -> Result<()> {
    if d.bits() > MAX_PELL_RADICAND_BITS {
        return Err(PellError::ResourceLimit("radicand exceeds 4096 bits"));
    }
    if !d.is_positive() {
        return Err(PellError::InvalidInput(
            "a positive nonsquare integer is required",
        ));
    }
    Ok(())
}

fn admit_point(p: &BigInt, q: &BigInt) -> Result<()> {
    if p.bits().max(q.bits()) > MAX_PELL_SOLUTION_BITS {
        return Err(PellError::ResourceLimit(
            "fundamental solution exceeds 16384 bits",
        ));
    }
    if !p.is_positive() || !q.is_positive() {
        return Err(PellError::InvalidCertificate(
            "fundamental coordinates must be positive",
        ));
    }
    Ok(())
}

fn propose(d: &BigInt, meter: &mut impl BudgetMeter) -> Result<PellCertificate> {
    let mut work = Work::new(meter);
    work.tick()?;
    admit_radicand(d)?;
    let a0 = arith::metered_sqrt_floor(d, &mut work)?
        .ok_or(PellError::InvalidInput("negative radicand"))?;
    if work.multiply(&a0, &a0)? == *d {
        return Err(PellError::InvalidInput("the radicand is a perfect square"));
    }
    let mut m = BigInt::zero();
    let mut denominator = BigInt::one();
    let mut digit = work.copy(&a0)?;
    let (mut previous_p, mut p) = (BigInt::one(), work.copy(&a0)?);
    let (mut previous_q, mut q) = (BigInt::zero(), BigInt::one());
    let mut period = Vec::new();
    loop {
        work.tick()?;
        if period.len() == MAX_PELL_PERIOD {
            return Err(PellError::ResourceLimit(
                "continued-fraction period exceeds 4096 digits",
            ));
        }
        let product = work.multiply(&denominator, &digit)?;
        m = work.subtract(&product, &m)?;
        let square = work.multiply(&m, &m)?;
        let remainder = work.subtract(d, &square)?;
        denominator = arith::metered_exact_div(&remainder, &denominator, &mut work)?
            .filter(|value| value.is_positive())
            .ok_or(PellError::InvalidCertificate(
                "invalid generated complete quotient",
            ))?;
        let numerator = work.add(&a0, &m)?;
        digit = arith::metered_div_rem(&numerator, &denominator, &mut work)?
            .ok_or(PellError::InvalidCertificate(
                "zero generated complete denominator",
            ))?
            .0;
        work.allocate(size_of::<BigInt>())?;
        period
            .try_reserve_exact(1)
            .map_err(|_| PellError::ResourceLimit("period allocation"))?;
        period.push(work.copy(&digit)?);
        if m == a0 && denominator.is_one() {
            break;
        }
        let product_p = work.multiply(&digit, &p)?;
        let product_q = work.multiply(&digit, &q)?;
        let next_p = work.add(&product_p, &previous_p)?;
        let next_q = work.add(&product_q, &previous_q)?;
        admit_point(&next_p, &next_q)?;
        (previous_p, p) = (p, next_p);
        (previous_q, q) = (q, next_q);
    }
    let seed = work.point(&p, &q)?;
    let (positive, negative) = if period.len().is_multiple_of(2) {
        (seed, None)
    } else {
        let pp = work.multiply(&p, &p)?;
        let qq = work.multiply(&q, &q)?;
        let dqq = work.multiply(d, &qq)?;
        let pq = work.multiply(&p, &q)?;
        let positive_p = work.add(&pp, &dqq)?;
        let positive_q = work.add(&pq, &pq)?;
        (work.point(&positive_p, &positive_q)?, Some(seed))
    };
    let result = PellCertificate {
        radicand: work.copy(d)?,
        integer_part: a0,
        period,
        positive,
        negative,
    };
    work.tick()?;
    Ok(result)
}

/// Independent convergent-based checking, without the generator's (m,d,a) recurrence.
///
/// For previous convergents r/s and p/q, the complete quotient is
/// (r-s*sqrt(D))/(q*sqrt(D)-p). A proposed digit a is its floor precisely
/// when the norms of (a*p+r,a*q+s) and ((a+1)*p+r,(a+1)*q+s) have the
/// respective opposite/same signs as p^2-D*q^2. All coordinates are positive.
struct Convergents {
    previous_p: BigInt,
    previous_q: BigInt,
    p: BigInt,
    q: BigInt,
    norm: BigInt,
    index: usize,
    positive: Option<(usize, PellPoint)>,
    negative: Option<(usize, PellPoint)>,
}

impl Convergents {
    fn capture(&mut self, work: &mut Work<'_, impl BudgetMeter>) -> Result<()> {
        work.tick()?;
        if self.norm.is_one() && self.positive.is_none() {
            self.positive = Some((self.index, work.point(&self.p, &self.q)?));
        }
        if self.norm == -BigInt::one() && self.negative.is_none() {
            self.negative = Some((self.index, work.point(&self.p, &self.q)?));
        }
        Ok(())
    }
    fn step(
        &mut self,
        d: &BigInt,
        digit: &BigInt,
        work: &mut Work<'_, impl BudgetMeter>,
    ) -> Result<()> {
        let product_p = work.multiply(digit, &self.p)?;
        let product_q = work.multiply(digit, &self.q)?;
        let next_p = work.add(&product_p, &self.previous_p)?;
        let next_q = work.add(&product_q, &self.previous_q)?;
        admit_point(&next_p, &next_q)?;
        let norm = work.norm(d, &next_p, &next_q)?;
        let upper_p = work.add(&next_p, &self.p)?;
        let upper_q = work.add(&next_q, &self.q)?;
        let upper_norm = work.norm(d, &upper_p, &upper_q)?;
        if norm.is_zero()
            || upper_norm.is_zero()
            || norm.is_positive() == self.norm.is_positive()
            || upper_norm.is_positive() != self.norm.is_positive()
        {
            return Err(PellError::InvalidCertificate(
                "a period digit is not the exact continued-fraction floor",
            ));
        }
        self.previous_p = std::mem::replace(&mut self.p, next_p);
        self.previous_q = std::mem::replace(&mut self.q, next_q);
        self.norm = norm;
        self.index += 1;
        self.capture(work)
    }
    fn closes(
        &self,
        d: &BigInt,
        a0: &BigInt,
        work: &mut Work<'_, impl BudgetMeter>,
    ) -> Result<bool> {
        // Equality of the complete quotient with sqrt(D)+a0 is equivalent
        // to these rational and irrational coefficient identities.
        let dq = work.multiply(d, &self.q)?;
        let a0p = work.multiply(a0, &self.p)?;
        let rational = work.subtract(&dq, &a0p)?;
        let a0q = work.multiply(a0, &self.q)?;
        let irrational = work.add(&a0q, &self.previous_q)?;
        work.tick()?;
        Ok(rational == self.previous_p && irrational == self.p)
    }
}

/// Verify a complete period and both fundamental norms against caller-owned D.
pub fn verify_pell_fundamentals(
    d: &BigInt,
    certificate: &PellCertificate,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedPellFundamentals> {
    let mut work = Work::new(verifier);
    work.tick()?;
    admit_radicand(d)?;
    if certificate.period.is_empty() || certificate.period.len() > MAX_PELL_PERIOD {
        return Err(PellError::ResourceLimit(
            "period must contain 1 through 4096 digits",
        ));
    }
    if certificate.radicand.bits() > MAX_PELL_RADICAND_BITS
        || certificate.integer_part.bits() > MAX_PELL_RADICAND_BITS
    {
        return Err(PellError::ResourceLimit(
            "certificate radicand or integer-part height",
        ));
    }
    if certificate.radicand != *d || !certificate.integer_part.is_positive() {
        return Err(PellError::InvalidCertificate(
            "original radicand or integer part differs",
        ));
    }
    admit_point(&certificate.positive.x, &certificate.positive.y)?;
    if let Some(point) = &certificate.negative {
        admit_point(&point.x, &point.y)?;
    }
    for digit in &certificate.period {
        work.tick()?;
        if digit.bits() > MAX_PELL_RADICAND_BITS {
            return Err(PellError::ResourceLimit("period digit height"));
        }
        if !digit.is_positive() {
            return Err(PellError::InvalidCertificate(
                "period digits must be positive",
            ));
        }
    }
    let a0 = &certificate.integer_part;
    let lower_square = work.multiply(a0, a0)?;
    let upper = work.add(a0, &BigInt::one())?;
    let upper_square = work.multiply(&upper, &upper)?;
    if lower_square == *d {
        return Err(PellError::InvalidInput("the radicand is a perfect square"));
    }
    if lower_square > *d || upper_square <= *d {
        return Err(PellError::InvalidCertificate("incorrect floor square root"));
    }
    let norm = work.subtract(&lower_square, d)?;
    let mut convergents = Convergents {
        previous_p: BigInt::one(),
        previous_q: BigInt::zero(),
        p: work.copy(a0)?,
        q: BigInt::one(),
        norm,
        index: 0,
        positive: None,
        negative: None,
    };
    convergents.capture(&mut work)?;
    let length = certificate.period.len();
    for (index, digit) in certificate.period.iter().enumerate() {
        let last = index + 1 == length;
        if convergents.closes(d, a0, &mut work)? != last {
            return Err(PellError::InvalidCertificate(
                "period is incomplete or not minimal",
            ));
        }
        if last {
            if *digit != work.add(a0, a0)? {
                return Err(PellError::InvalidCertificate(
                    "incorrect closing period digit",
                ));
            }
        } else {
            convergents.step(d, digit, &mut work)?;
        }
    }
    let odd = !length.is_multiple_of(2);
    if odd {
        // The generator squares the negative unit. This checker instead
        // continues the independently admitted period to convergent 2L-1.
        for digit in certificate.period[length - 1..]
            .iter()
            .chain(certificate.period[..length - 1].iter())
        {
            convergents.step(d, digit, &mut work)?;
        }
    }
    let positive_index = if odd { 2 * length - 1 } else { length - 1 };
    match &convergents.positive {
        Some((index, point)) if *index == positive_index && *point == certificate.positive => {}
        _ => {
            return Err(PellError::InvalidCertificate(
                "positive solution is not the fundamental unit",
            ));
        }
    }
    match (&convergents.negative, &certificate.negative) {
        (Some((index, point)), Some(proposed))
            if odd && *index == length - 1 && point == proposed => {}
        (None, None) if !odd => {}
        _ => {
            return Err(PellError::InvalidCertificate(
                "negative solution or insolubility claim is incorrect",
            ));
        }
    }
    work.allocate(length * size_of::<BigInt>())?;
    let mut period = Vec::new();
    period
        .try_reserve_exact(length)
        .map_err(|_| PellError::ResourceLimit("accepted period allocation"))?;
    for digit in &certificate.period {
        period.push(work.copy(digit)?);
    }
    let positive = work.point(&certificate.positive.x, &certificate.positive.y)?;
    let negative = certificate
        .negative
        .as_ref()
        .map(|point| work.point(&point.x, &point.y))
        .transpose()?;
    let accepted = VerifiedPellFundamentals {
        certificate: PellCertificate {
            radicand: work.copy(d)?,
            integer_part: work.copy(a0)?,
            period,
            positive,
            negative,
        },
    };
    work.tick()?;
    Ok(accepted)
}

/// Generate with ordinary resources, then independently check with a separate meter.
pub fn metered_pell_fundamentals(
    d: &BigInt,
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedPellFundamentals> {
    let certificate = propose(d, generator)?;
    let accepted = verify_pell_fundamentals(d, &certificate, verifier)?;
    generator.checkpoint()?;
    verifier.checkpoint()?;
    Ok(accepted)
}

pub fn pell_fundamentals(d: &BigInt) -> Result<VerifiedPellFundamentals> {
    metered_pell_fundamentals(d, &mut Unbounded, &mut Unbounded)
}
