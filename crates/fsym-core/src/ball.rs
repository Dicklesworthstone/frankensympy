//! Certified real ball arithmetic (WS11).
//!
//! A real ball $\mathcal{B}(m, r) = [m - r, m + r]$ represents a certified enclosure
//! of a real number with rational midpoint $m \in \mathbb{Q}$ and non-negative rational radius $r \in \mathbb{Q}_{\ge 0}$.

#![forbid(unsafe_code)]

mod atan2;
mod complex;
mod error_functions;
mod inverse_circular;
mod inverse_hyperbolic;
mod lambert;
mod nth_root;
mod reciprocal_inverse;
mod sinc;

pub use lambert::LambertWError;
pub use nth_root::NthRootError;

use crate::arith::RationalArithmeticError;
use crate::{BigInt, BigRational};
use fsym_budget::BudgetMeter;
use num_traits::{One, Signed, Zero};
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BallError {
    #[error("Division by ball containing zero: {0}")]
    DivisionByZero(String),
    #[error("Negative radius is invalid: {0}")]
    NegativeRadius(String),
    #[error("Indeterminate integer power: {0}")]
    IndeterminatePower(String),
    #[error("Square root is not real over the complete ball: {0}")]
    NonRealSquareRoot(String),
    #[error(
        "{operation} requires an estimated {required_bits} numeric work bits, exceeding the supported limit of {limit_bits}"
    )]
    ResourceLimitExceeded {
        operation: &'static str,
        required_bits: u64,
        limit_bits: u64,
    },
    #[error(
        "{0} lies outside the declared certified-ball envelope (argument magnitude, \
         result representability, or requested precision bound exceeded)"
    )]
    ArgumentOutsideDeclaredEnvelope(String),
    #[error("Canonical RealBall encoding failed: {0}")]
    CanonicalEncoding(String),
}

/// Maximum estimated numeric width admitted by a single power or root operation.
///
/// This matches 16,384 64-bit charging limbs. It is a fixed fail-closed guard for this
/// convenience API, not a substitute for the metered evaluator required by WS03/WS11.
pub const MAX_REAL_BALL_WORK_BITS: u64 = 16_384 * 64;

/// Certified real ball $\mathcal{B}(m, r) = [m - r, m + r]$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct RealBall {
    midpoint: BigRational,
    radius: BigRational,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RealBallWire {
    midpoint: BigRational,
    radius: BigRational,
}

impl<'de> Deserialize<'de> for RealBall {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = RealBallWire::deserialize(deserializer)?;
        Self::new(wire.midpoint, wire.radius).map_err(serde::de::Error::custom)
    }
}

impl RealBall {
    /// Constructs a certified ball with given midpoint and non-negative radius.
    pub fn new(midpoint: BigRational, radius: BigRational) -> Result<Self, BallError> {
        if radius < BigRational::zero() {
            return Err(BallError::NegativeRadius(radius.to_string()));
        }
        Ok(Self { midpoint, radius })
    }

    /// Construct an exact point ball with zero radius: $\mathcal{B}(q, 0) = [q, q]$.
    pub fn exact(q: BigRational) -> Self {
        Self {
            midpoint: q,
            radius: BigRational::zero(),
        }
    }

    /// Construct an exact integer ball: $\mathcal{B}(n, 0)$.
    pub fn from_i64(n: i64) -> Self {
        Self::exact(BigRational::from_integer(BigInt::from(n)))
    }

    /// Lower bound $m - r$.
    pub fn lower(&self) -> BigRational {
        &self.midpoint - &self.radius
    }

    /// Upper bound $m + r$.
    pub fn upper(&self) -> BigRational {
        &self.midpoint + &self.radius
    }

    /// Converts the complete rational ball to outward-rounded binary64 endpoints.
    ///
    /// The lower endpoint is rounded toward negative infinity and the upper endpoint toward
    /// positive infinity. Endpoints may be infinite when the exact finite ball exceeds binary64's
    /// range. Exact zero is positive zero; a negative nonzero endpoint that rounds upward to zero
    /// retains negative zero. A point ball may therefore export a nonzero-width float interval.
    ///
    /// Exact endpoint formation and both directed conversions share the caller's cumulative
    /// meter. Midpoint and radius are never independently approximated. Cancellation, exhausted
    /// resources and arithmetic failures propagate without publishing either endpoint; `None`
    /// preserves a rational conversion's internal representation refusal. Interval and
    /// representation-refusal returns pass a final cancellation checkpoint.
    ///
    /// This is an enclosure of the ball's values only. It does not expand a certified input
    /// domain or a root-uniqueness region, nor does it establish how this ball was obtained.
    pub fn metered_to_f64_bounds<M: BudgetMeter>(
        &self,
        meter: &mut M,
    ) -> Result<Option<(f64, f64)>, RationalArithmeticError> {
        self.metered_float_bounds(meter, BigRational::metered_to_f64_bounds)
    }

    /// Enclose the entire ball in binary32. The exact rational endpoints
    /// are formed first and rounded outward in the target format, including
    /// signed underflow and infinite bounds. Both endpoint operations use
    /// the same ledger and cancellation barrier as [`Self::metered_to_f64_bounds`].
    pub fn metered_to_f32_bounds<M: BudgetMeter>(
        &self,
        meter: &mut M,
    ) -> Result<Option<(f32, f32)>, RationalArithmeticError> {
        self.metered_float_bounds(meter, BigRational::metered_to_f32_bounds)
    }

    fn metered_float_bounds<M: BudgetMeter, F>(
        &self,
        meter: &mut M,
        convert: impl Fn(&BigRational, &mut M) -> Result<Option<(F, F)>, fsym_budget::MeterError>,
    ) -> Result<Option<(F, F)>, RationalArithmeticError> {
        meter.checkpoint()?;
        let lower = self.midpoint.metered_sub(&self.radius, meter)?;
        let upper = self.midpoint.metered_add(&self.radius, meter)?;
        let Some((lower, _)) = convert(&lower, meter)? else {
            meter.checkpoint()?;
            return Ok(None);
        };
        let Some((_, upper)) = convert(&upper, meter)? else {
            meter.checkpoint()?;
            return Ok(None);
        };
        meter.checkpoint()?;
        Ok(Some((lower, upper)))
    }

    /// Midpoint $m$.
    pub fn midpoint(&self) -> &BigRational {
        &self.midpoint
    }

    /// Radius $r$.
    pub fn radius(&self) -> &BigRational {
        &self.radius
    }

    /// Width / diameter $2r$.
    pub fn width(&self) -> BigRational {
        self.diameter()
    }

    /// Checks if this ball is completely disjoint from another ball.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.upper() < other.lower() || other.upper() < self.lower()
    }

    /// Diameter $2r$.
    pub fn diameter(&self) -> BigRational {
        &self.radius * BigRational::from_integer(BigInt::from(2))
    }

    /// Check if point $x \in \mathcal{B}(m, r)$.
    pub fn contains(&self, x: &BigRational) -> bool {
        x >= &self.lower() && x <= &self.upper()
    }

    /// Check if another ball is entirely contained within this ball: $B_2 \subseteq B_1$.
    pub fn contains_ball(&self, other: &Self) -> bool {
        other.lower() >= self.lower() && other.upper() <= self.upper()
    }

    /// Check if 0 is contained within the ball ($0 \in [m - r, m + r]$).
    pub fn contains_zero(&self) -> bool {
        let magnitude = self.midpoint.abs();
        magnitude <= self.radius
    }

    /// Strictly positive: lower bound > 0.
    pub fn is_positive(&self) -> bool {
        self.lower() > BigRational::zero()
    }

    /// Strictly negative: upper bound < 0.
    pub fn is_negative(&self) -> bool {
        self.upper() < BigRational::zero()
    }

    /// Certified ball addition: $[m_1 - r_1, m_1 + r_1] + [m_2 - r_2, m_2 + r_2] = [m_1 + m_2, r_1 + r_2]$.
    pub fn add(&self, other: &Self) -> Self {
        Self {
            midpoint: &self.midpoint + &other.midpoint,
            radius: &self.radius + &other.radius,
        }
    }

    /// Certified ball subtraction.
    pub fn sub(&self, other: &Self) -> Self {
        Self {
            midpoint: &self.midpoint - &other.midpoint,
            radius: &self.radius + &other.radius,
        }
    }

    /// Certified ball negation.
    pub fn neg(&self) -> Self {
        Self {
            midpoint: -&self.midpoint,
            radius: self.radius.clone(),
        }
    }

    /// Certified ball multiplication:
    /// $\mathcal{B}(m_1, r_1) \cdot \mathcal{B}(m_2, r_2) = \mathcal{B}(m_1 m_2, |m_1| r_2 + |m_2| r_1 + r_1 r_2)$.
    pub fn mul(&self, other: &Self) -> Self {
        let new_midpoint = &self.midpoint * &other.midpoint;
        let abs_m1 = self.midpoint.abs();
        let abs_m2 = other.midpoint.abs();

        let new_radius =
            (&abs_m1 * &other.radius) + (&abs_m2 * &self.radius) + (&self.radius * &other.radius);

        Self {
            midpoint: new_midpoint,
            radius: new_radius,
        }
    }

    /// Certified ball inversion: $1 / \mathcal{B}(m, r)$ when $0 \notin \mathcal{B}(m, r)$.
    pub fn inv(&self) -> Result<Self, BallError> {
        if self.contains_zero() {
            return Err(BallError::DivisionByZero(self.to_string()));
        }
        let low = self.lower();
        let high = self.upper();

        let inv_low = BigRational::one() / &high;
        let inv_high = BigRational::one() / &low;

        let mid = (&inv_low + &inv_high) / BigRational::from_integer(BigInt::from(2));
        let rad = (&inv_high - &inv_low) / BigRational::from_integer(BigInt::from(2));

        Ok(Self {
            midpoint: mid,
            radius: rad.abs(),
        })
    }

    /// Certified ball division: $\mathcal{B}_1 / \mathcal{B}_2$.
    pub fn div(&self, other: &Self) -> Result<Self, BallError> {
        let inv_other = other.inv()?;
        Ok(self.mul(&inv_other))
    }

    /// Intersect two balls: returns tightest enclosing ball of the intersection if non-empty.
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let low = self.lower().max(other.lower());
        let high = self.upper().min(other.upper());

        if low > high {
            None
        } else {
            let mid = (&low + &high) / BigRational::from_integer(BigInt::from(2));
            let rad = (&high - &low) / BigRational::from_integer(BigInt::from(2));
            Some(Self {
                midpoint: mid,
                radius: rad,
            })
        }
    }

    /// Certified absolute value $|\mathcal{B}|$.
    pub fn abs(&self) -> Self {
        let low = self.lower();
        let high = self.upper();
        if low >= BigRational::zero() {
            self.clone()
        } else if high <= BigRational::zero() {
            self.neg()
        } else {
            let max_val = (-low).max(high);
            let two = BigRational::from_integer(BigInt::from(2));
            let half = &max_val / &two;
            Self {
                midpoint: half.clone(),
                radius: half,
            }
        }
    }

    /// Certified integer power $\mathcal{B}^k$.
    pub fn pow(&self, exp: i32) -> Result<Self, BallError> {
        if exp == 0 {
            if self.contains_zero() {
                return Err(BallError::IndeterminatePower(
                    "zero exponent requires a base ball that excludes zero".to_string(),
                ));
            }
            return Ok(Self::from_i64(1));
        }
        if exp == 1 {
            return Ok(self.clone());
        }

        let magnitude = exp.unsigned_abs();
        if exp < 0 {
            ensure_endpoint_construction_fits(self, "RealBall negative integer power")?;
            return self.inv()?.pow_nonnegative(magnitude);
        }
        self.pow_nonnegative(magnitude)
    }

    fn pow_nonnegative(&self, exp: u32) -> Result<Self, BallError> {
        debug_assert!(exp > 0);
        let k = usize::try_from(exp).map_err(|_| BallError::ResourceLimitExceeded {
            operation: "RealBall integer power",
            required_bits: u64::MAX,
            limit_bits: MAX_REAL_BALL_WORK_BITS,
        })?;
        ensure_endpoint_construction_fits(self, "RealBall integer power")?;
        let low = self.lower();
        let high = self.upper();
        checked_work_bits(
            "RealBall integer power",
            [
                rational_power_bit_bound(&low, exp),
                rational_power_bit_bound(&high, exp),
            ],
        )?;
        let two = BigRational::from_integer(BigInt::from(2));

        if k % 2 == 1 || low >= BigRational::zero() {
            let low_k = rational_pow(&low, k);
            let high_k = rational_pow(&high, k);
            let mid = (&low_k + &high_k) / &two;
            let rad = (&high_k - &low_k) / &two;
            Ok(Self {
                midpoint: mid,
                radius: rad,
            })
        } else if high <= BigRational::zero() {
            let low_k = rational_pow(&high, k);
            let high_k = rational_pow(&low, k);
            let mid = (&low_k + &high_k) / &two;
            let rad = (&high_k - &low_k) / &two;
            Ok(Self {
                midpoint: mid,
                radius: rad,
            })
        } else {
            let max_val = (-&low).max(high);
            let high_k = rational_pow(&max_val, k);
            let half = &high_k / &two;
            Ok(Self {
                midpoint: half.clone(),
                radius: half,
            })
        }
    }

    /// Certified square root $\sqrt{\mathcal{B}}$ with specified precision bits.
    pub fn sqrt(&self, precision_bits: u32) -> Result<Self, BallError> {
        ensure_endpoint_construction_fits(self, "RealBall square root")?;
        let low = self.lower();
        let high = self.upper();
        if low < BigRational::zero() {
            return Err(BallError::NonRealSquareRoot(format!(
                "cannot compute an unconditional real square root of ball {self}"
            )));
        }
        if high.is_zero() {
            return Ok(Self::from_i64(0));
        }

        let l = rational_sqrt_bound(&low, precision_bits, false)?;
        let u = rational_sqrt_bound(&high, precision_bits, true)?;
        checked_work_bits(
            "RealBall square-root enclosure",
            [l.height().max_bits(), u.height().max_bits()],
        )?;
        let two = BigRational::from_integer(BigInt::from(2));
        let mid = (&l + &u) / &two;
        let rad = (&u - &l) / &two;
        Ok(Self {
            midpoint: mid,
            radius: rad,
        })
    }

    /// Computes the bounded canonical BLAKE3 content digest of this certified ball.
    pub fn digest(&self) -> Result<[u8; 32], BallError> {
        let midpoint = crate::canonical::canonical_rational_bytes(&self.midpoint)
            .map_err(|error| BallError::CanonicalEncoding(error.to_string()))?;
        let radius = crate::canonical::canonical_rational_bytes(&self.radius)
            .map_err(|error| BallError::CanonicalEncoding(error.to_string()))?;
        let midpoint_len = u64::try_from(midpoint.len()).map_err(|_| {
            BallError::CanonicalEncoding("midpoint length exceeds u64 framing".to_string())
        })?;
        let radius_len = u64::try_from(radius.len()).map_err(|_| {
            BallError::CanonicalEncoding("radius length exceeds u64 framing".to_string())
        })?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fsym.real_ball.v2\0");
        hasher.update(&midpoint_len.to_le_bytes());
        hasher.update(&midpoint);
        hasher.update(&radius_len.to_le_bytes());
        hasher.update(&radius);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Declared envelope for the certified transcendental subset.
    pub const MAX_TRANSCENDENTAL_PRECISION_DIGITS: u32 = 2_000;
    /// sin/cos range reduction refuses argument magnitudes beyond 10^1000:
    /// the integer k = round(x/pi) and the matching pi enclosure stay inside
    /// the declared work-bit budget at the maximum supported precision.
    pub const MAX_REDUCTION_DECIMAL_MAGNITUDE: u32 = 1_000;
    /// exp refuses arguments beyond 10^4: the enclosure midpoint of e^x
    /// would need more than ~4350 decimal digits and is not representable
    /// inside the declared envelope.
    pub const MAX_EXP_DECIMAL_MAGNITUDE: u32 = 4;

    fn decimal_magnitude_bound(&self) -> u32 {
        let upper_abs = if self.lower().abs() > self.upper().abs() {
            self.lower().abs()
        } else {
            self.upper().abs()
        };
        // Magnitude of the VALUE, not of the rational's exact height: use
        // the integer part's bit width so high-precision (large-denominator)
        // balls of modest size are not misread as huge magnitudes.
        if upper_abs < BigRational::one() {
            return 0;
        }
        let int_part = upper_abs.numer() / upper_abs.denom();
        ((int_part.bits().saturating_mul(30_103) / 100_000) as u32).saturating_add(1)
    }

    fn precision_target(precision_digits: u32) -> Result<BigRational, BallError> {
        if precision_digits == 0 || precision_digits > Self::MAX_TRANSCENDENTAL_PRECISION_DIGITS {
            return Err(BallError::ArgumentOutsideDeclaredEnvelope(format!(
                "requested precision {precision_digits} digits (supported: 1..={})",
                Self::MAX_TRANSCENDENTAL_PRECISION_DIGITS
            )));
        }
        Ok(ten_pow_rational(precision_digits + 2))
    }

    /// Certified enclosure of pi via the Machin identity
    /// pi = 16*atan(1/5) - 4*atan(1/239) with exact rational partial sums
    /// and Leibniz tail bounds. The radius is <= 10^-(precision_digits + 1)
    /// by construction.
    pub fn pi(precision_digits: u32) -> Result<Self, BallError> {
        Self::precision_target(precision_digits)?;
        // Each tail is <= 10^-(digits+3); scaling by 16 and 4 keeps the
        // combined radius <= 20 * 10^-(digits+3) <= 10^-(digits+1) for
        // digits >= 1.
        let digits = precision_digits + 2;
        let atan5 = arctan_inverse_enclosure(5, digits)?;
        let atan239 = arctan_inverse_enclosure(239, digits)?;
        let sixteen = BigRational::from_integer(BigInt::from(16));
        let four = BigRational::from_integer(BigInt::from(4));
        let mid = atan5.midpoint() * &sixteen - atan239.midpoint() * &four;
        let rad = atan5.radius() * &sixteen + atan239.radius() * &four;
        let ball = Self::new(mid, rad)?;
        checked_work_bits(
            "RealBall pi enclosure",
            [
                ball.midpoint.height().max_bits(),
                ball.radius.height().max_bits(),
            ],
        )?;
        Ok(ball)
    }

    /// Certified enclosure of sin(x) over the declared envelope: exact
    /// range reduction by k*pi, Taylor polynomial of degree 2m+1 evaluated
    /// with outward-rounded rational intervals, and the Lagrange tail bound
    /// |R| <= u^(2m+2)/(2m+2)!. Wide reduced intervals use the global [-1,1]
    /// range instead of requesting an unbounded Taylor degree.
    pub fn sin(&self, precision_digits: u32) -> Result<Self, BallError> {
        let target = Self::precision_target(precision_digits)?;
        let magnitude = self.decimal_magnitude_bound();
        if magnitude > Self::MAX_REDUCTION_DECIMAL_MAGNITUDE {
            return Err(BallError::ArgumentOutsideDeclaredEnvelope(format!(
                "sin argument magnitude 10^{magnitude} exceeds the declared \
                 range-reduction bound of 10^{}",
                Self::MAX_REDUCTION_DECIMAL_MAGNITUDE
            )));
        }
        if self.upper().is_zero() && self.lower().is_zero() {
            return Ok(Self::from_i64(0));
        }
        let (reduced, parity) = self.reduce_mod_pi(precision_digits)?;
        let grid = precision_digits + 12;
        let reduced = round_outward_onto_grid(reduced, grid)?;
        let u = upper_abs_rational(&reduced);
        if u > BigRational::from_integer(BigInt::from(2)) {
            return Self::new(BigRational::zero(), BigRational::one());
        }
        let bound = if u.is_zero() {
            0
        } else if u <= BigRational::one() {
            1
        } else {
            2
        };
        // Degree schedule: u <= 2 in this admitted Taylor lane, so degree 2m+1 with
        // u^(2m+2)/(2m+2)! <= target needs m ~ digits; double until met.
        let mut m = (precision_digits + 8) as usize;
        let tail = loop {
            let tail = taylor_tail_with_integer_bound(bound, 2 * m + 2)?;
            if tail <= target {
                break tail;
            }
            m *= 2;
            if m > (4 * Self::MAX_TRANSCENDENTAL_PRECISION_DIGITS as usize).pow(2) {
                return Err(BallError::ResourceLimitExceeded {
                    operation: "RealBall sin enclosure",
                    required_bits: u64::MAX,
                    limit_bits: MAX_REAL_BALL_WORK_BITS,
                });
            }
        };
        let series = sin_series_interval(&reduced, m, grid)?;
        let ball = round_outward_onto_grid(
            Self::new(series.midpoint().clone(), series.radius() + tail)?,
            grid,
        )?;
        checked_work_bits(
            "RealBall sin enclosure",
            [
                ball.midpoint.height().max_bits(),
                ball.radius.height().max_bits(),
            ],
        )?;
        if parity == 1 {
            Ok(ball.neg())
        } else {
            Ok(ball)
        }
    }

    /// Certified enclosure of cos(x): same reduction and tail discipline as
    /// sin, with the even Taylor polynomial of degree 2m and Lagrange bound
    /// |R| <= u^(2m+1)/(2m+1)!.
    pub fn cos(&self, precision_digits: u32) -> Result<Self, BallError> {
        let target = Self::precision_target(precision_digits)?;
        let magnitude = self.decimal_magnitude_bound();
        if magnitude > Self::MAX_REDUCTION_DECIMAL_MAGNITUDE {
            return Err(BallError::ArgumentOutsideDeclaredEnvelope(format!(
                "cos argument magnitude 10^{magnitude} exceeds the declared \
                 range-reduction bound of 10^{}",
                Self::MAX_REDUCTION_DECIMAL_MAGNITUDE
            )));
        }
        let (reduced, parity) = self.reduce_mod_pi(precision_digits)?;
        let grid = precision_digits + 12;
        let reduced = round_outward_onto_grid(reduced, grid)?;
        let u = upper_abs_rational(&reduced);
        if u > BigRational::from_integer(BigInt::from(2)) {
            return Self::new(BigRational::zero(), BigRational::one());
        }
        let bound = if u.is_zero() {
            0
        } else if u <= BigRational::one() {
            1
        } else {
            2
        };
        let mut m = (precision_digits + 8) as usize;
        let tail = loop {
            let tail = taylor_tail_with_integer_bound(bound, 2 * m + 1)?;
            if tail <= target {
                break tail;
            }
            m *= 2;
            if m > (4 * Self::MAX_TRANSCENDENTAL_PRECISION_DIGITS as usize).pow(2) {
                return Err(BallError::ResourceLimitExceeded {
                    operation: "RealBall cos enclosure",
                    required_bits: u64::MAX,
                    limit_bits: MAX_REAL_BALL_WORK_BITS,
                });
            }
        };
        let series = cos_series_interval(&reduced, m, grid)?;
        let ball = round_outward_onto_grid(
            Self::new(series.midpoint().clone(), series.radius() + tail)?,
            grid,
        )?;
        checked_work_bits(
            "RealBall cos enclosure",
            [
                ball.midpoint.height().max_bits(),
                ball.radius.height().max_bits(),
            ],
        )?;
        if parity == 1 {
            Ok(ball.neg())
        } else {
            Ok(ball)
        }
    }

    /// Certified enclosure of exp(x): the argument is halved until the
    /// remainder has magnitude <= 1/2 (tail <= 2*u^(n+1)/(n+1)! since
    /// e^(1/2) < 2), evaluated with outward-rounded intervals, then squared
    /// back with outward rounding at every step. Arguments beyond
    /// 10^MAX_EXP_DECIMAL_MAGNITUDE refuse:
    /// the enclosure midpoint itself would not be representable.
    pub fn exp(&self, precision_digits: u32) -> Result<Self, BallError> {
        Self::precision_target(precision_digits)?;
        let magnitude = self.decimal_magnitude_bound();
        if magnitude > Self::MAX_EXP_DECIMAL_MAGNITUDE {
            return Err(BallError::ArgumentOutsideDeclaredEnvelope(format!(
                "exp argument magnitude 10^{magnitude} exceeds the declared \
                 representable-enclosure bound of 10^{} (the enclosure of \
                 e^x itself would need more than 4350 decimal digits)",
                Self::MAX_EXP_DECIMAL_MAGNITUDE
            )));
        }
        if self.upper().is_zero() && self.lower().is_zero() {
            return Ok(Self::from_i64(1));
        }
        let u = upper_abs_rational(self);
        let two = BigRational::from_integer(BigInt::from(2));
        let threshold = BigRational::new(BigInt::one(), BigInt::from(2));
        let mut s: u32 = 0;
        let mut t = u.clone();
        while t > threshold {
            t /= &two;
            s += 1;
        }
        // Extra guard digits: each squaring roughly quadruples the absolute
        // radius relative to the midpoint scale.
        let series_digits = precision_digits + 3 + 2 * s;
        // If the upper argument is positive, exp(x) < 10^ceil(x). Preserve
        // enough decimal places to absorb that possible absolute-error
        // amplification. This is only a working-precision choice: the final
        // enclosure-radius check below remains the acceptance condition.
        let positive_upper = self.upper().max(BigRational::zero());
        let positive_ceiling = -bigdiv_floor(&(-positive_upper.numer()), positive_upper.denom());
        let magnitude_guard = positive_ceiling
            .to_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(transcendental_arithmetic_overflow)?;
        // The Taylor remainder is amplified by the same squarings as grid
        // roundoff. Guarding only the grid leaves a correct but excessively
        // wide enclosure for exp(400), exp(1024), and other positive tails.
        let guarded_series_digits = series_digits + magnitude_guard;
        let grid = guarded_series_digits + 12;
        let two_pow_s = two
            .pow(s as i32)
            .map_err(|_| transcendental_arithmetic_overflow())?;
        let scaled =
            round_outward_onto_grid(self.div(&Self::new(two_pow_s, BigRational::zero())?)?, grid)?;
        let mut value = exp_series_interval(&scaled, guarded_series_digits, grid)?;
        for _ in 0..s {
            value = round_outward_onto_grid(value.mul(&value), grid)?;
        }
        if value.radius() > &ten_pow_rational(precision_digits) {
            return Err(BallError::ResourceLimitExceeded {
                operation: "RealBall exp enclosure",
                required_bits: u64::MAX,
                limit_bits: MAX_REAL_BALL_WORK_BITS,
            });
        }
        checked_work_bits(
            "RealBall exp enclosure",
            [
                value.midpoint.height().max_bits(),
                value.radius.height().max_bits(),
            ],
        )?;
        Ok(value)
    }

    /// Exact range reduction: computes k = round(x/pi) on midpoints, then
    /// the certified interval x - k*pi with pi enclosed to enough digits
    /// that |k| * radius(pi) stays below the precision floor. Returns the
    /// reduced ball and the parity of k (sin(x) and cos(x) pick up the sign
    /// (-1)^k).
    fn reduce_mod_pi(&self, precision_digits: u32) -> Result<(Self, u32), BallError> {
        let extra_digits = self.decimal_magnitude_bound();
        let pi = Self::pi(precision_digits + extra_digits + 4)?;
        let xm = self.midpoint();
        let pm = pi.midpoint();
        let num = xm.numer() * pm.denom();
        let den = xm.denom() * pm.numer();
        let k = bigdiv_floor(&(&num * 2 + &den), &(&den * 2));
        let pi_lo = pi.lower();
        let pi_hi = pi.upper();
        let kp_lo = scale_rational_by_bigint(&pi_lo, &k);
        let kp_hi = scale_rational_by_bigint(&pi_hi, &k);
        let (kp_lo, kp_hi) = if k.is_negative() {
            (kp_hi, kp_lo)
        } else {
            (kp_lo, kp_hi)
        };
        let lo = self.lower() - &kp_hi;
        let hi = self.upper() - &kp_lo;
        let two = BigRational::from_integer(BigInt::from(2));
        let mid = (&lo + &hi) / &two;
        let rad = (&hi - &lo) / &two;
        let reduced = Self::new(mid, rad)?;
        let mut parity_rem = &k % 2;
        if parity_rem.is_negative() {
            parity_rem += 2;
        }
        let parity = if parity_rem.is_zero() { 0u32 } else { 1u32 };
        Ok((reduced, parity))
    }
}

fn checked_work_bits(
    operation: &'static str,
    terms: impl IntoIterator<Item = u64>,
) -> Result<u64, BallError> {
    let required_bits = terms
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .unwrap_or(u64::MAX);
    if required_bits > MAX_REAL_BALL_WORK_BITS {
        return Err(BallError::ResourceLimitExceeded {
            operation,
            required_bits,
            limit_bits: MAX_REAL_BALL_WORK_BITS,
        });
    }
    Ok(required_bits)
}

fn integer_power_bit_bound(value: &BigInt, exp: u32) -> u64 {
    let bits = value.bits();
    if bits <= 1 {
        bits
    } else {
        bits.saturating_mul(u64::from(exp))
    }
}

fn rational_power_bit_bound(value: &BigRational, exp: u32) -> u64 {
    integer_power_bit_bound(value.numer(), exp).max(integer_power_bit_bound(value.denom(), exp))
}

fn ensure_endpoint_construction_fits(
    ball: &RealBall,
    operation: &'static str,
) -> Result<(), BallError> {
    checked_work_bits(
        operation,
        [
            ball.midpoint.height().max_bits(),
            ball.radius.height().max_bits(),
        ],
    )
    .map(|_| ())
}

fn rational_sqrt_bound(
    value: &BigRational,
    precision_bits: u32,
    is_upper: bool,
) -> Result<BigRational, BallError> {
    if value.is_zero() {
        return Ok(BigRational::zero());
    }

    let shift = u64::from(precision_bits);
    let doubled_shift = shift.saturating_mul(2);
    checked_work_bits(
        "RealBall square root",
        [value.numer().bits(), value.denom().bits(), doubled_shift],
    )?;
    checked_work_bits(
        "RealBall square-root denominator",
        [value.denom().bits(), shift],
    )?;

    let doubled_shift = precision_bits
        .checked_mul(2)
        .ok_or(BallError::ResourceLimitExceeded {
            operation: "RealBall square root",
            required_bits: u64::MAX,
            limit_bits: MAX_REAL_BALL_WORK_BITS,
        })?;
    let p = value.numer();
    let q = value.denom();
    let p_scaled = p * (BigInt::one() << doubled_shift);
    let num_prod = &p_scaled * q;
    let s_floor = num_prod.sqrt().ok_or_else(|| {
        BallError::NonRealSquareRoot(
            "internal square-root radicand unexpectedly became negative".to_string(),
        )
    })?;
    let s = if is_upper && &s_floor * &s_floor != num_prod {
        &s_floor + BigInt::one()
    } else {
        s_floor
    };
    let denom_scaled = q * (BigInt::one() << precision_bits);
    Ok(BigRational::new(s, denom_scaled))
}

fn rational_pow(r: &BigRational, mut exp: usize) -> BigRational {
    if exp == 0 {
        return BigRational::one();
    }
    let mut base = r.clone();
    let mut acc = BigRational::one();
    while exp > 0 {
        if exp % 2 == 1 {
            acc *= &base;
        }
        exp /= 2;
        if exp > 0 {
            base = &base * &base;
        }
    }
    acc
}

impl fmt::Display for RealBall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} ± {}]", self.midpoint, self.radius)
    }
}

/// Canonical typed refusal for checked-rational overflow inside the
/// transcendental enclosure helpers.
fn transcendental_arithmetic_overflow() -> BallError {
    BallError::ResourceLimitExceeded {
        operation: "RealBall transcendental enclosure",
        required_bits: u64::MAX,
        limit_bits: MAX_REAL_BALL_WORK_BITS,
    }
}

/// 10^-n as an exact rational (n = 0 gives 1).
fn ten_pow_rational(n: u32) -> BigRational {
    let ten = BigInt::from(10);
    let denom = ten.pow(n);
    BigRational::new(BigInt::one(), denom)
}

/// n! for modest n (series degree schedules).
fn factorial(n: usize) -> BigInt {
    let mut acc = BigInt::one();
    for k in 2..=n {
        acc *= BigInt::from(k as u64);
    }
    acc
}

/// Floor division for signed BigInts (no num-integer dependency).
fn bigdiv_floor(a: &BigInt, b: &BigInt) -> BigInt {
    let q = a / b;
    let r = a % b;
    if !r.is_zero() && r.is_negative() != b.is_negative() {
        q - 1
    } else {
        q
    }
}

/// |lower| if it exceeds |upper|, else |upper|: an upper bound of |x| over
/// the whole ball.
fn upper_abs_rational(ball: &RealBall) -> BigRational {
    let lo = ball.lower().abs();
    let hi = ball.upper().abs();
    if lo > hi { lo } else { hi }
}

fn scale_rational_by_bigint(q: &BigRational, k: &BigInt) -> BigRational {
    BigRational::new(q.numer() * k, q.denom().clone())
}

/// Certified enclosure of atan(1/t) for integer t >= 2: exact alternating
/// rational partial sums; the Leibniz tail is bounded by the first omitted
/// term, which is <= 10^-(digits+2) by the stop condition.
fn arctan_inverse_enclosure(t: u64, digits: u32) -> Result<RealBall, BallError> {
    let target = ten_pow_rational(digits + 2);
    let t_big = BigInt::from(t);
    let t_sq = &t_big * &t_big;
    let mut t_pow = t_big.clone(); // t^(2j+1)
    let mut sum = BigRational::zero();
    let mut j: u64 = 0;
    loop {
        let denom = BigInt::from(2 * j + 1) * &t_pow;
        let term = BigRational::new(BigInt::one(), denom.clone());
        if term <= target {
            break;
        }
        if j.is_multiple_of(2) {
            sum += term;
        } else {
            sum -= term;
        }
        t_pow *= &t_sq;
        j += 1;
        if j > 100_000_000 {
            return Err(BallError::ResourceLimitExceeded {
                operation: "RealBall pi enclosure",
                required_bits: u64::MAX,
                limit_bits: MAX_REAL_BALL_WORK_BITS,
            });
        }
    }
    let tail = BigRational::new(BigInt::one(), BigInt::from(2 * j + 1) * &t_pow);
    let ball = RealBall::new(sum, tail)?;
    checked_work_bits(
        "RealBall pi arctan series",
        [
            ball.midpoint.height().max_bits(),
            ball.radius.height().max_bits(),
        ],
    )?;
    Ok(ball)
}

/// A rational Lagrange-tail bound with an integer magnitude bound. The caller
/// admits only bounds <= 2. Preflight both numerator and factorial before any
/// potentially large allocation.
fn taylor_tail_with_integer_bound(bound: u32, power: usize) -> Result<BigRational, BallError> {
    let exponent = u32::try_from(power).map_err(|_| transcendental_arithmetic_overflow())?;
    let factorial_bits =
        (power as u64).saturating_mul(u64::from(usize::BITS - power.leading_zeros()));
    checked_work_bits(
        "RealBall Taylor tail",
        [u64::from(exponent).saturating_mul(2), factorial_bits],
    )?;
    Ok(BigRational::new(
        BigInt::from(bound).pow(exponent),
        factorial(power),
    ))
}

/// Enclose the odd Taylor polynomial of degree 2m+1 with exact coefficients.
/// Outward rounding after each recurrence and sum retains all error while
/// preventing coefficient denominators from growing with the series degree.
fn sin_series_interval(r: &RealBall, m: usize, grid: u32) -> Result<RealBall, BallError> {
    let mut term = r.clone();
    let mut acc = term.clone();
    let r2 = round_outward_onto_grid(r.mul(r), grid)?;
    for j in 1..=m {
        let denominator = BigInt::from(2 * j as u64) * BigInt::from(2 * j as u64 + 1);
        let coefficient = RealBall::exact(BigRational::new(BigInt::one(), denominator));
        term = round_outward_onto_grid(term.mul(&r2).mul(&coefficient), grid)?;
        acc = round_outward_onto_grid(
            if j % 2 == 0 {
                acc.add(&term)
            } else {
                acc.sub(&term)
            },
            grid,
        )?;
    }
    Ok(acc)
}

/// The even Taylor polynomial uses the same enclosing recurrence as sine.
fn cos_series_interval(r: &RealBall, m: usize, grid: u32) -> Result<RealBall, BallError> {
    let mut acc = RealBall::from_i64(1);
    let mut term = RealBall::from_i64(1);
    let r2 = round_outward_onto_grid(r.mul(r), grid)?;
    for j in 1..=m {
        let denominator = BigInt::from(2 * j as u64 - 1) * BigInt::from(2 * j as u64);
        let coefficient = RealBall::exact(BigRational::new(BigInt::one(), denominator));
        term = round_outward_onto_grid(term.mul(&r2).mul(&coefficient), grid)?;
        acc = round_outward_onto_grid(
            if j % 2 == 1 {
                acc.sub(&term)
            } else {
                acc.add(&term)
            },
            grid,
        )?;
    }
    Ok(acc)
}

/// Interval evaluation of exp's Taylor polynomial to the smallest
/// degree whose Lagrange tail (factor e^u <= 2 for u <= 1/2) is within the
/// target radius; returns the enclosure already carrying the tail bound.
fn exp_series_interval(x: &RealBall, digits: u32, grid: u32) -> Result<RealBall, BallError> {
    let target = ten_pow_rational(digits + 2);
    if upper_abs_rational(x) > BigRational::new(BigInt::one(), BigInt::from(2)) {
        return Err(BallError::ArgumentOutsideDeclaredEnvelope(
            "exp series argument must have absolute value at most one half".into(),
        ));
    }
    let mut n = (digits + 8) as usize;
    let tail = loop {
        // For |x|<=1/2, exp(|x|)<2, so the Lagrange remainder
        // 2*|x|^(n+1)/(n+1)! is at most 1/(2^n*(n+1)!).
        let factorial_bound = taylor_tail_with_integer_bound(1, n + 1)?;
        let shift = u32::try_from(n).map_err(|_| transcendental_arithmetic_overflow())?;
        let tail = factorial_bound / BigRational::from_integer(BigInt::one() << shift);
        if tail <= target {
            break tail;
        }
        n *= 2;
        if n > 4_000_000 {
            return Err(BallError::ResourceLimitExceeded {
                operation: "RealBall exp enclosure",
                required_bits: u64::MAX,
                limit_bits: MAX_REAL_BALL_WORK_BITS,
            });
        }
    };
    let mut acc = RealBall::from_i64(1);
    let mut term = RealBall::from_i64(1);
    for j in 1..=n {
        let coefficient = RealBall::exact(BigRational::new(BigInt::one(), BigInt::from(j as u64)));
        term = round_outward_onto_grid(term.mul(x).mul(&coefficient), grid)?;
        acc = round_outward_onto_grid(acc.add(&term), grid)?;
    }
    round_outward_onto_grid(
        RealBall::new(acc.midpoint().clone(), acc.radius() + tail)?,
        grid,
    )
}

/// Round the complete enclosure outward to a decimal endpoint grid. Both
/// midpoint and radius denominators become divisors of 2*10^digits. Unlike
/// rounding only the midpoint, this bounds the radius's denominator as well.
/// Exact floor(lower*scale) and ceil(upper*scale) ensure no value is lost.
fn round_outward_onto_grid(ball: RealBall, digits: u32) -> Result<RealBall, BallError> {
    checked_work_bits(
        "RealBall outward grid rounding",
        [
            ball.midpoint.height().max_bits(),
            ball.radius.height().max_bits(),
            u64::from(digits).saturating_mul(4).saturating_add(2),
        ],
    )?;
    let scale = BigInt::from(10).pow(digits);
    let lower = ball.lower();
    let upper = ball.upper();
    let lower_units = bigdiv_floor(&(lower.numer() * &scale), lower.denom());
    let upper_units = -bigdiv_floor(&(-upper.numer() * &scale), upper.denom());
    let denominator = scale * 2;
    RealBall::new(
        BigRational::new(&lower_units + &upper_units, denominator.clone()),
        BigRational::new(upper_units - lower_units, denominator),
    )
}

// ---------------------------------------------------------------------------
// Logarithm and arctangent enclosures (monotone; rational-point series with
// explicit tail bounds, midpoints rounded onto a decimal grid with the
// rounding error added to the radius).
// ---------------------------------------------------------------------------

/// Rounds the midpoint to the 10^-(digits) grid, widening the radius by the
/// rounding error so the enclosure stays valid while operands stay small.
fn round_onto_grid(ball: RealBall, digits: u32) -> RealBall {
    let scale = BigInt::from(10).pow(digits);
    let m = ball.midpoint().clone() * BigRational::from_integer(scale.clone());
    let rounded = bigdiv_floor(&(m.numer() * 2 + m.denom()), &(m.denom() * 2));
    let new_mid = BigRational::new(rounded, scale);
    let err = (ball.midpoint().clone() - new_mid.clone()).abs();
    RealBall {
        midpoint: new_mid,
        radius: ball.radius().clone() + err,
    }
}

/// Enclosure of atanh(z) for exact rational |z| <= 1/2.
fn atanh_rational(z: &BigRational, digits: u32) -> Result<RealBall, BallError> {
    if z.abs() > BigRational::new(BigInt::one(), BigInt::from(2)) {
        return Err(BallError::ArgumentOutsideDeclaredEnvelope(
            "atanh series argument must have absolute value at most one half".into(),
        ));
    }
    let target = ten_pow_rational(digits + 4);
    let z2 = z.clone() * z.clone();
    let mut pow = z.clone();
    let mut sum = BigRational::zero();
    let grid = digits + 12;
    let rounded_power_error = series_power_rounding_bound(grid + 4);
    let mut power_error = BigRational::zero();
    let mut sum_error = BigRational::zero();
    let mut n: i64 = 0;
    loop {
        let denominator = BigRational::from_integer(BigInt::from(2 * n + 1));
        let term = &pow / &denominator;
        let term_error = &power_error / &denominator;
        let term_bound = term.abs() + &term_error;
        if term_bound <= target {
            // The exact omitted term, including power-rounding error, is at
            // most term_bound. Later denominators only increase, so the full
            // tail is <= term_bound/(1-z^2) <= 2*term_bound.
            let tail = term_bound * BigRational::from_integer(BigInt::from(2));
            let ball = RealBall {
                midpoint: sum,
                radius: sum_error + tail,
            };
            return Ok(round_onto_grid(ball, grid));
        }
        sum += term;
        sum_error += term_error;
        pow = round_rational(&(pow * z2.clone()), grid + 4);
        power_error = rounded_power_error.clone();
        n += 1;
        if n > 1_000_000 {
            return Err(transcendental_arithmetic_overflow());
        }
    }
}

/// Uniform absolute error bound for powers advanced by
/// `p <- round(p * z^2)` on a decimal grid of spacing h, where |z| <= 1/2.
/// The initial power is exact. Each step contributes at most h/2, so the
/// accumulated error is bounded by (h/2)/(1-1/4) = 2h/3. This bound must be
/// carried into every included term and the first omitted term; guard digits
/// alone are not enclosure evidence, even when a rounded power becomes zero.
fn series_power_rounding_bound(digits: u32) -> BigRational {
    ten_pow_rational(digits) * BigRational::new(BigInt::from(2), BigInt::from(3))
}

/// Rational rounded to the 10^-digits grid. Callers must account for the
/// absolute rounding error, which is at most half a grid step.
fn round_rational(q: &BigRational, digits: u32) -> BigRational {
    let scale = BigInt::from(10).pow(digits);
    let m = q.clone() * BigRational::from_integer(scale.clone());
    let rounded = bigdiv_floor(&(m.numer() * 2 + m.denom()), &(m.denom() * 2));
    BigRational::new(rounded, scale)
}

/// Enclosure of ln(q) for an exact positive rational q.
fn ln_rational(q: &BigRational, digits: u32) -> Result<RealBall, BallError> {
    if !q.is_positive() {
        return Err(BallError::ArgumentOutsideDeclaredEnvelope(format!(
            "log of non-positive value {q}"
        )));
    }
    let one = BigRational::one();
    if *q == one {
        return Ok(RealBall::from_i64(0));
    }
    // q = 2^k * m with m in [2/3, 4/3]
    let mut k: i64 = q.numer().bits() as i64 - q.denom().bits() as i64;
    let two = BigRational::from_integer(BigInt::from(2));
    let mut m = q.clone()
        / two
            .pow(k as i32)
            .map_err(|_| transcendental_arithmetic_overflow())?;
    let lo = BigRational::new(BigInt::from(2), BigInt::from(3));
    let hi = BigRational::new(BigInt::from(4), BigInt::from(3));
    while m > hi {
        m /= two.clone();
        k += 1;
    }
    while m < lo {
        m *= two.clone();
        k -= 1;
    }
    let extra = if k == 0 {
        2
    } else {
        ((k.unsigned_abs().ilog2().saturating_add(1)).saturating_mul(30_103) / 100_000) + 2
    };
    let z = (m.clone() - one.clone()) / (m + one);
    let ln_m = atanh_rational(&z, digits + extra)?;
    let ln_m = RealBall {
        midpoint: ln_m.midpoint().clone() * two.clone(),
        radius: ln_m.radius().clone() * two.clone(),
    };
    if k == 0 {
        return Ok(ln_m);
    }
    let third = BigRational::new(BigInt::from(1), BigInt::from(3));
    let ln2_half = atanh_rational(&third, digits + extra)?;
    let kq = BigRational::from_integer(BigInt::from(k));
    let ln2k = RealBall {
        midpoint: ln2_half.midpoint().clone() * two.clone() * kq.clone(),
        radius: ln2_half.radius().clone() * two * kq.abs(),
    };
    Ok(round_onto_grid(ln_m.add(&ln2k), digits + 12))
}

/// Enclosure of atan(q) for an exact rational q.
fn atan_rational(q: &BigRational, digits: u32) -> Result<RealBall, BallError> {
    if q.is_negative() {
        return Ok(atan_rational(&(-q.clone()), digits)?.neg());
    }
    let one = BigRational::one();
    if *q > one {
        let pi = RealBall::pi(digits + 2)?;
        let half_pi = pi.div(&RealBall::from_i64(2))?;
        return Ok(half_pi.sub(&atan_rational(&(one / q.clone()), digits)?));
    }
    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    if *q > half {
        let pi = RealBall::pi(digits + 2)?;
        let quarter_pi = pi.div(&RealBall::from_i64(4))?;
        let z = (q.clone() - one.clone()) / (q.clone() + one);
        return Ok(quarter_pi.add(&atan_rational(&z, digits)?));
    }
    // |q| <= 1/2: alternating series, tail <= first omitted term.
    let target = ten_pow_rational(digits + 4);
    let q2 = q.clone() * q.clone();
    let grid = digits + 12;
    let rounded_power_error = series_power_rounding_bound(grid + 4);
    let mut pow = q.clone();
    let mut power_error = BigRational::zero();
    let mut sum = BigRational::zero();
    let mut sum_error = BigRational::zero();
    let mut n: i64 = 0;
    loop {
        let denominator = BigRational::from_integer(BigInt::from(2 * n + 1));
        let term = &pow / &denominator;
        let term_error = &power_error / &denominator;
        let term_bound = term.abs() + &term_error;
        if term_bound <= target {
            // The alternating-series remainder is at most the exact first
            // omitted term, whose magnitude is enclosed by term_bound.
            let ball = RealBall {
                midpoint: sum,
                radius: sum_error + term_bound,
            };
            return Ok(round_onto_grid(ball, grid));
        }
        if n % 2 == 0 {
            sum += term;
        } else {
            sum -= term;
        }
        sum_error += term_error;
        pow = round_rational(&(pow * q2.clone()), grid + 4);
        power_error = rounded_power_error.clone();
        n += 1;
        if n > 1_000_000 {
            return Err(transcendental_arithmetic_overflow());
        }
    }
}

impl RealBall {
    /// Certified enclosure of ln(x) over a positive ball (monotone).
    pub fn ln(&self, precision_digits: u32) -> Result<Self, BallError> {
        Self::precision_target(precision_digits)?;
        let lo = self.lower();
        let hi = self.upper();
        if !lo.is_positive() {
            return Err(BallError::ArgumentOutsideDeclaredEnvelope(
                "log of a ball that is not strictly positive".to_string(),
            ));
        }
        let a = ln_rational(&lo, precision_digits)?;
        let b = ln_rational(&hi, precision_digits)?;
        let low = a.lower();
        let high = b.upper();
        let two = BigRational::from_integer(BigInt::from(2));
        Ok(Self {
            midpoint: (low.clone() + high.clone()) / two.clone(),
            radius: (high - low) / two,
        })
    }

    /// Certified enclosure of atan(x) over a ball (monotone).
    pub fn atan(&self, precision_digits: u32) -> Result<Self, BallError> {
        Self::precision_target(precision_digits)?;
        let a = atan_rational(&self.lower(), precision_digits)?;
        let b = atan_rational(&self.upper(), precision_digits)?;
        let low = a.lower();
        let high = b.upper();
        let two = BigRational::from_integer(BigInt::from(2));
        Ok(Self {
            midpoint: (low.clone() + high.clone()) / two.clone(),
            radius: (high - low) / two,
        })
    }
}

/// Certified rectangular complex ball $\mathcal{B}_{\mathbb{C}}(x, y) = \mathcal{B}_{\mathbb{R}}(m_x, r_x) + i \mathcal{B}_{\mathbb{R}}(m_y, r_y)$.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComplexBall {
    real: RealBall,
    imag: RealBall,
}

impl ComplexBall {
    /// Constructs a complex ball from certified real and imaginary enclosures.
    pub fn new(real: RealBall, imag: RealBall) -> Self {
        Self { real, imag }
    }

    /// Embeds a real ball on the real axis ($\text{Im}(z) = [0, 0]$).
    pub fn from_real(real: RealBall) -> Self {
        Self {
            real,
            imag: RealBall::from_i64(0),
        }
    }

    /// Constructs an exact complex point ball $a + b i$ with zero radii.
    pub fn exact_complex(re: BigRational, im: BigRational) -> Self {
        Self {
            real: RealBall::exact(re),
            imag: RealBall::exact(im),
        }
    }

    /// Constructs an exact integer complex ball $n + 0i$.
    pub fn from_i64(n: i64) -> Self {
        Self::from_real(RealBall::from_i64(n))
    }

    /// Returns the exact imaginary unit $0 + 1i$.
    pub fn i() -> Self {
        Self {
            real: RealBall::from_i64(0),
            imag: RealBall::from_i64(1),
        }
    }

    /// Real component enclosure.
    pub fn real(&self) -> &RealBall {
        &self.real
    }

    /// Imaginary component enclosure.
    pub fn imag(&self) -> &RealBall {
        &self.imag
    }

    /// Checks whether the exact complex point `re + i * im` lies in this rectangular enclosure.
    pub fn contains(&self, re: &BigRational, im: &BigRational) -> bool {
        self.real.contains(re) && self.imag.contains(im)
    }

    /// Checks whether $0 + 0i$ lies inside this complex ball.
    pub fn contains_zero(&self) -> bool {
        self.real.contains_zero() && self.imag.contains_zero()
    }

    /// Certified complex addition.
    pub fn add(&self, other: &Self) -> Self {
        Self {
            real: self.real.add(&other.real),
            imag: self.imag.add(&other.imag),
        }
    }

    /// Admit all rational additions before constructing a compound enclosure.
    pub(crate) fn checked_add(&self, other: &Self) -> Result<Self, BallError> {
        let height = self
            .power_height()
            .saturating_add(other.power_height())
            .saturating_add(2);
        checked_work_bits("ComplexBall addition", [height.saturating_mul(4)])?;
        Ok(self.add(other))
    }

    /// Certified complex subtraction.
    pub fn sub(&self, other: &Self) -> Self {
        Self {
            real: self.real.sub(&other.real),
            imag: self.imag.sub(&other.imag),
        }
    }

    /// Certified complex negation.
    pub fn neg(&self) -> Self {
        Self {
            real: self.real.neg(),
            imag: self.imag.neg(),
        }
    }

    /// Certified complex conjugate $\overline{x + i y} = x - i y$.
    pub fn conj(&self) -> Self {
        Self {
            real: self.real.clone(),
            imag: self.imag.neg(),
        }
    }

    /// Certified complex multiplication $(a + b i)(c + d i) = (a c - b d) + i(a d + b c)$.
    pub fn mul(&self, other: &Self) -> Self {
        let ac = self.real.mul(&other.real);
        let bd = self.imag.mul(&other.imag);
        let ad = self.real.mul(&other.imag);
        let bc = self.imag.mul(&other.real);
        Self {
            real: ac.sub(&bd),
            imag: ad.add(&bc),
        }
    }

    /// Certified squared modulus $|z|^2 = x^2 + y^2$ using range-tight square enclosures.
    pub fn norm_sq(&self) -> Result<RealBall, BallError> {
        let re_sq = self.real.pow(2)?;
        let im_sq = self.imag.pow(2)?;
        Ok(re_sq.add(&im_sq))
    }

    /// Certified modulus $|z| = \sqrt{x^2 + y^2}$ with `precision_bits` binary square-root precision.
    pub fn abs_ball(&self, precision_bits: u32) -> Result<RealBall, BallError> {
        self.norm_sq()?.sqrt(precision_bits)
    }

    /// Certified complex multiplicative inverse $1/z = \bar{z} / |z|^2$.
    /// Fails closed with `BallError::DivisionByZero` if $0 \in |z|^2$.
    pub fn inv(&self) -> Result<Self, BallError> {
        // Squared-modulus endpoints, reciprocal endpoints, and both
        // component divisions can multiply unrelated denominators. Check
        // before even forming endpoints or formatting a domain refusal.
        checked_work_bits(
            "ComplexBall inverse",
            [self.power_height().saturating_mul(512).saturating_add(256)],
        )?;
        if self.contains_zero() {
            return Err(BallError::DivisionByZero(self.to_string()));
        }
        let n2 = self.norm_sq()?;
        if n2.contains_zero() {
            return Err(BallError::DivisionByZero(self.to_string()));
        }
        let re = self.real.div(&n2)?;
        let im = self.imag.neg().div(&n2)?;
        Ok(Self { real: re, imag: im })
    }

    /// Certified complex division $z_1 / z_2$.
    pub fn checked_div(&self, other: &Self) -> Result<Self, BallError> {
        let inv_other = other.inv()?;
        self.checked_mul(&inv_other)
    }

    /// Certified integer power $z^k$ with bounded intermediate arithmetic.
    ///
    /// Each inversion/product is admitted before allocating its exact
    /// rational intermediates. This is an intrinsic fixed-work envelope,
    /// not a caller-owned budget. Exact unit cycles remain admissible even
    /// at the signed exponent limits.
    pub fn pow(&self, exp: i32) -> Result<Self, BallError> {
        checked_work_bits(
            "ComplexBall integer power",
            [self.power_height().saturating_mul(4).saturating_add(8)],
        )?;
        if exp == 0 {
            if self.contains_zero() {
                return Err(BallError::IndeterminatePower(
                    "zero exponent requires a complex ball that excludes zero".to_string(),
                ));
            }
            return Ok(Self::from_i64(1));
        }
        if exp == 1 {
            return Ok(self.clone());
        }
        let mut mag = exp.unsigned_abs();
        let mut base = if exp < 0 { self.inv()? } else { self.clone() };
        let mut acc = Self::from_i64(1);
        while mag > 0 {
            if mag % 2 == 1 {
                acc = acc.checked_mul(&base)?;
            }
            mag /= 2;
            if mag > 0 {
                base = base.checked_mul(&base)?;
            }
        }
        Ok(acc)
    }

    fn power_height(&self) -> u64 {
        [
            self.real.midpoint.height().max_bits(),
            self.real.radius.height().max_bits(),
            self.imag.midpoint.height().max_bits(),
            self.imag.radius.height().max_bits(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    pub(crate) fn checked_mul(&self, other: &Self) -> Result<Self, BallError> {
        // Each real radius is a sum of three products; a complex component
        // combines two real products. Six denominator products plus guards
        // fit under this conservative bound, including transient sums.
        let height = self
            .power_height()
            .saturating_add(other.power_height())
            .saturating_add(2);
        checked_work_bits("ComplexBall multiplication", [height.saturating_mul(16)])?;
        Ok(self.mul(other))
    }

    /// Canonical BLAKE3 digest of this complex ball.
    pub fn digest(&self) -> Result<[u8; 32], BallError> {
        let re_digest = self.real.digest()?;
        let im_digest = self.imag.digest()?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fsym.complex_ball.v1\0");
        hasher.update(&re_digest);
        hasher.update(&im_digest);
        Ok(*hasher.finalize().as_bytes())
    }
}

impl fmt::Display for ComplexBall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + {}*I", self.real, self.imag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(i: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(i))
    }

    #[test]
    fn new_rejects_negative_radius() {
        let err = RealBall::new(q(0), BigRational::from_integer(BigInt::from(-1))).unwrap_err();
        assert!(matches!(err, BallError::NegativeRadius(_)));
        // Zero radius is allowed: an exact point ball.
        assert!(RealBall::new(q(0), q(0)).is_ok());
    }

    #[test]
    fn exact_and_from_i64_construct_point_balls() {
        let b = RealBall::exact(BigRational::new(1.into(), 3.into()));
        assert_eq!(b.lower(), BigRational::new(1.into(), 3.into()));
        assert_eq!(b.upper(), BigRational::new(1.into(), 3.into()));
        assert!(b.radius().is_zero());

        let b = RealBall::from_i64(5);
        assert_eq!(b.lower(), q(5));
        assert_eq!(b.upper(), q(5));
    }

    #[test]
    fn contains_and_contains_ball_and_contains_zero() {
        let ball = RealBall::new(q(0), q(2)).unwrap();
        assert!(ball.contains(&q(0)));
        assert!(ball.contains(&q(2)));
        assert!(ball.contains(&BigRational::from_integer(BigInt::from(-2))));
        assert!(!ball.contains(&q(3)));
        assert!(!ball.contains(&BigRational::from_integer(BigInt::from(-3))));
        assert!(ball.contains_zero());

        // contains_ball is inclusive on the boundaries.
        let inner = RealBall::new(q(0), q(1)).unwrap();
        let boundary = RealBall::new(q(2), q(0)).unwrap();
        let outside = RealBall::new(q(5), q(0)).unwrap();
        assert!(ball.contains_ball(&inner));
        assert!(ball.contains_ball(&boundary));
        assert!(!ball.contains_ball(&outside));
    }

    #[test]
    fn is_positive_and_is_negative_use_strict_inequalities() {
        // The boundary point zero is neither strictly positive nor
        // strictly negative.
        let zero = RealBall::exact(q(0));
        assert!(!zero.is_positive());
        assert!(!zero.is_negative());

        // A ball that includes zero but is mostly positive is not
        // strictly positive.
        let cross = RealBall::new(q(0), q(1)).unwrap();
        assert!(!cross.is_positive());
        assert!(!cross.is_negative());

        // A ball entirely above zero.
        let pos = RealBall::new(q(2), q(1)).unwrap();
        assert!(pos.is_positive());
        assert!(!pos.is_negative());
    }

    #[test]
    fn add_sub_neg_preserve_radius_rules() {
        let a = RealBall::new(q(1), q(2)).unwrap();
        let b = RealBall::new(q(3), q(4)).unwrap();
        let sum = a.add(&b);
        assert_eq!(sum.midpoint(), &q(4));
        // Radii ADD under ball addition, not the triangle inequality.
        assert_eq!(sum.radius(), &q(6));

        let diff = a.sub(&b);
        assert_eq!(
            diff.midpoint(),
            &BigRational::from_integer(BigInt::from(-2))
        );
        assert_eq!(diff.radius(), &q(6));

        let neg = a.neg();
        assert_eq!(neg.midpoint(), &BigRational::from_integer(BigInt::from(-1)));
        assert_eq!(neg.radius(), &q(2));
    }

    #[test]
    fn mul_uses_abs_midpoint_radius_formula() {
        // (m1, r1) * (m2, r2) has midpoint m1*m2 and radius
        // |m1|*r2 + |m2|*r1 + r1*r2.
        let a = RealBall::new(q(2), q(1)).unwrap();
        let b = RealBall::new(q(3), q(1)).unwrap();
        let prod = a.mul(&b);
        assert_eq!(prod.midpoint(), &q(6));
        // 2*1 + 3*1 + 1*1 = 6
        assert_eq!(prod.radius(), &q(6));

        // Negative midpoint: (m1=-2, r1=1)*(m2=3, r2=1) has midpoint
        // -6 and radius |-2|*1 + 3*1 + 1*1 = 6.
        let neg = RealBall::new(BigRational::from_integer(BigInt::from(-2)), q(1)).unwrap();
        let prod = neg.mul(&b);
        assert_eq!(
            prod.midpoint(),
            &BigRational::from_integer(BigInt::from(-6))
        );
        assert_eq!(prod.radius(), &q(6));
    }

    #[test]
    fn inv_rejects_balls_containing_zero() {
        let crossing = RealBall::new(q(0), q(1)).unwrap();
        assert!(matches!(crossing.inv(), Err(BallError::DivisionByZero(_))));

        let zero_point = RealBall::exact(q(0));
        assert!(matches!(
            zero_point.inv(),
            Err(BallError::DivisionByZero(_))
        ));
    }

    #[test]
    fn inv_is_consistent_for_positive_balls() {
        // 1 / [3, 5] should land in [1/5, 1/3] with midpoint 4/15.
        let ball = RealBall::new(q(3), q(2)).unwrap();
        let inv = ball.inv().unwrap();
        // Lower = 1/5, upper = 1/3.
        assert!(inv.lower() <= BigRational::new(1.into(), 5.into()));
        assert!(inv.upper() >= BigRational::new(1.into(), 3.into()));
    }

    #[test]
    fn intersect_returns_none_for_disjoint() {
        let a = RealBall::new(q(0), q(1)).unwrap();
        let b = RealBall::new(q(5), q(1)).unwrap();
        assert!(a.intersect(&b).is_none());
    }

    #[test]
    fn intersect_returns_tightest_common_enclosure() {
        let a = RealBall::new(q(0), q(3)).unwrap();
        // Ball a = [-3, 3]
        let b = RealBall::new(q(2), q(3)).unwrap();
        // Ball b = [-1, 5]
        let intersection = a.intersect(&b).unwrap();
        // max(-3, -1) = -1, min(3, 5) = 3
        assert_eq!(
            intersection.lower(),
            BigRational::from_integer(BigInt::from(-1))
        );
        assert_eq!(intersection.upper(), q(3));
    }

    #[test]
    fn digest_is_deterministic_and_distinct() {
        let b1 = RealBall::new(q(1), q(2)).unwrap();
        let b2 = RealBall::new(q(1), q(2)).unwrap();
        let b3 = RealBall::new(q(1), q(3)).unwrap();
        assert_eq!(b1.digest().unwrap(), b2.digest().unwrap());
        assert_ne!(b1.digest().unwrap(), b3.digest().unwrap());
        assert_ne!(b1.digest().unwrap(), [0u8; 32]);
    }

    #[test]
    fn digest_refuses_oversized_canonical_numeric_payload() {
        let oversized_bits = u32::try_from(crate::canonical::MAX_SERIALIZED_BYTES)
            .unwrap()
            .checked_mul(8)
            .unwrap();
        let oversized = RealBall::exact(BigRational::from_integer(BigInt::one() << oversized_bits));
        assert!(matches!(
            oversized.digest(),
            Err(BallError::CanonicalEncoding(_))
        ));
    }

    #[test]
    fn test_real_ball_abs_pow_sqrt() {
        // 1. Abs of [-2, 3] is [0, 3]
        let b = RealBall::new(
            BigRational::new(1.into(), 2.into()),
            BigRational::new(5.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(b.lower(), q(-2));
        assert_eq!(b.upper(), q(3));
        let b_abs = b.abs();
        assert_eq!(b_abs.lower(), q(0));
        assert_eq!(b_abs.upper(), q(3));

        // 2. Square of [-2, 3] is [0, 9]
        let b_sq = b.pow(2).unwrap();
        assert_eq!(b_sq.lower(), q(0));
        assert_eq!(b_sq.upper(), q(9));

        // 3. Cube of [-2, 3] is [-8, 27]
        let b_cube = b.pow(3).unwrap();
        assert_eq!(b_cube.lower(), q(-8));
        assert_eq!(b_cube.upper(), q(27));

        // 4. Sqrt of [4, 9] is [2, 3]
        let b_pos = RealBall::new(
            BigRational::new(13.into(), 2.into()),
            BigRational::new(5.into(), 2.into()),
        )
        .unwrap();
        assert_eq!(b_pos.lower(), q(4));
        assert_eq!(b_pos.upper(), q(9));
        let b_sqrt = b_pos.sqrt(16).unwrap();
        assert!(b_sqrt.lower() <= q(2));
        assert!(b_sqrt.upper() >= q(3));
        assert!(b_sqrt.contains(&q(2)));
        assert!(b_sqrt.contains(&q(3)));
    }

    #[test]
    fn power_handles_extreme_signed_exponents_without_recursion() {
        assert_eq!(
            RealBall::from_i64(1).pow(i32::MIN).unwrap(),
            RealBall::from_i64(1)
        );
        assert_eq!(
            RealBall::from_i64(-1).pow(i32::MIN).unwrap(),
            RealBall::from_i64(1)
        );
        assert!(matches!(
            RealBall::from_i64(2).pow(i32::MIN),
            Err(BallError::ResourceLimitExceeded {
                operation: "RealBall integer power",
                ..
            })
        ));
    }

    #[test]
    fn zero_exponent_requires_ball_to_exclude_zero() {
        let crossing = RealBall::new(q(0), q(1)).unwrap();
        assert!(matches!(
            crossing.pow(0),
            Err(BallError::IndeterminatePower(_))
        ));
        assert_eq!(RealBall::from_i64(2).pow(0).unwrap(), RealBall::from_i64(1));
    }

    #[test]
    fn square_root_requires_complete_nonnegative_domain() {
        let crossing = RealBall::new(q(0), q(1)).unwrap();
        assert!(matches!(
            crossing.sqrt(8),
            Err(BallError::NonRealSquareRoot(_))
        ));
        assert!(matches!(
            RealBall::from_i64(-1).sqrt(8),
            Err(BallError::NonRealSquareRoot(_))
        ));
    }

    #[test]
    fn square_root_refuses_extreme_precision_before_shifting() {
        assert!(matches!(
            RealBall::from_i64(2).sqrt(u32::MAX),
            Err(BallError::ResourceLimitExceeded {
                operation: "RealBall square root",
                ..
            })
        ));
    }

    /// Exact rational of a plain decimal string (oracle-derived frozen
    /// reference; the true transcendental value is within 10^-(frac_len+2)
    /// of it, far inside the requested-precision radius).
    fn decimal_rational(s: &str) -> BigRational {
        let (int_part, frac_part) = match s.split_once('.') {
            Some((a, b)) => (a.to_string(), b.to_string()),
            None => (s.to_string(), String::new()),
        };
        let negative = int_part.starts_with('-');
        let digits = format!("{int_part}{frac_part}")
            .trim_start_matches('-')
            .to_string();
        let numer = BigInt::parse_bytes(digits.as_bytes(), 10).expect("decimal digits");
        let denom = BigInt::from(10).pow(frac_part.len() as u32);
        let signed = if negative { -numer } else { numer };
        BigRational::new(signed, denom)
    }

    fn contains_reference(ball: &RealBall, reference: &BigRational) -> bool {
        ball.lower() <= *reference && *reference <= ball.upper()
    }

    /// Identity-oracle property: sin^2 + cos^2 must enclose 1, and
    /// exp(x)*exp(-x) must enclose 1, for arbitrary rationals in the
    /// declared envelope. Identity checks need no external oracle.
    #[test]
    fn identity_oracles_hold_across_random_rationals() {
        for seed in 0..12u64 {
            let numer = (seed * 37 + 11) as i64 % 19 - 9;
            let denom = (seed * 53 + 7) as i64 % 7 + 1;
            let x = RealBall::exact(BigRational::new(BigInt::from(numer), BigInt::from(denom)));
            let s = x.sin(10).expect("sin");
            let c = x.cos(10).expect("cos");
            // sin^2 + cos^2: the enclosure of the identity sum must
            // contain 1 (both squares are non-negative, so widths compose
            // conservatively).
            let s2 = s.mul(&s);
            let c2 = c.mul(&c);
            let sum = s2.add(&c2);
            let one = BigRational::one();
            assert!(
                sum.lower() <= one && one <= sum.upper(),
                "seed {seed}: sin^2+cos^2 = {} must enclose 1",
                sum
            );
            let e_pos = x.exp(10).expect("exp");
            let neg_x = x.neg();
            let e_neg = neg_x.exp(10).expect("exp(-x)");
            let product = e_pos.mul(&e_neg);
            assert!(
                product.lower() <= one && one <= product.upper(),
                "seed {seed}: exp(x)*exp(-x) = {} must enclose 1",
                product
            );
        }
    }

    #[test]
    fn transcendentals_enclose_oracle_references_at_requested_precision() {
        type OracleCase = (
            Box<dyn Fn(&RealBall, u32) -> Result<RealBall, BallError>>,
            &'static str,
            &'static str,
        );
        let cases: Vec<OracleCase> = vec![
            (
                Box::new(|x: &RealBall, d: u32| x.sin(d)),
                "1",
                "0.841470984807896506652502321630299",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.cos(d)),
                "1",
                "0.540302305868139717400936607442976604",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.exp(d)),
                "1",
                "2.7182818284590452353602874713526625",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.sin(d)),
                "2.5",
                "0.598472144103956494051854702186162272",
            ),
            (
                // Odd-k positive reduction (k = round(4/pi) = 1): exercises
                // the parity sign transfer from the positive side
                // (fra-rc-numeric-gate-82w corpus strengthening).
                Box::new(|x: &RealBall, d: u32| x.sin(d)),
                "4",
                "-0.7568024953079282513726390945118291",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.cos(d)),
                "7.75",
                "0.103794357219252971027694067713823037",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.sin(d)),
                "-3",
                "-0.14112000805986722210074480280811028",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.exp(d)),
                "-10",
                "0.0000453999297624848515355915155605506102",
            ),
            (
                Box::new(|x: &RealBall, d: u32| x.exp(d)),
                "3",
                "20.0855369231876677409285296545817179",
            ),
        ];
        for (op, arg, reference) in &cases {
            let x = RealBall::exact(decimal_rational(arg));
            let ball = op(&x, 30).expect("enclosure succeeds");
            // The recorded reference is a 34-digit truncation of the true
            // value: tolerate its own <= 10^-33 rounding error when checking
            // containment of the enclosure.
            let r = decimal_rational(reference);
            let tol = ten_pow_rational(33);
            let ref_lo = r.clone() - &tol;
            let ref_hi = &r + &tol;
            assert!(
                ball.lower() <= ref_hi && ref_lo <= ball.upper(),
                "enclosure {ball} must overlap oracle reference {r} (+/-10^-33) for {arg}"
            );
            assert!(
                ball.radius() <= &ten_pow_rational(28),
                "radius must respect the 30-digit request for {arg}"
            );
        }
    }

    #[test]
    fn large_arguments_reduce_and_stay_certified() {
        let huge = RealBall::exact(BigRational::from_integer(BigInt::from(10).pow(30)));
        let sin_ball = huge.sin(24).expect("sin(10^30)");
        let sin_ref = decimal_rational("-0.0901169019121380580303864289529873303");
        assert!(contains_reference(&sin_ball, &sin_ref));
        let cos_ball = huge.cos(24).expect("cos(10^30)");
        let cos_ref = decimal_rational("-0.995931194405395702394248587997048641");
        assert!(contains_reference(&cos_ball, &cos_ref));
        assert!(sin_ball.radius() <= &ten_pow_rational(22));
        assert!(cos_ball.radius() <= &ten_pow_rational(22));
    }

    #[test]
    fn pi_ball_is_sound_across_precision_requests() {
        for digits in [1u32, 8, 30] {
            let pi = RealBall::pi(digits).expect("pi enclosure");
            let lower_ref = decimal_rational("3.14159265358979323846264338327950288");
            let upper_ref = decimal_rational("3.14159265358979323846264338327950289");
            assert!(pi.lower() <= lower_ref, "pi ball {pi} too high");
            assert!(pi.upper() >= upper_ref, "pi ball {pi} too low");
            assert!(pi.radius() <= &ten_pow_rational(digits));
        }
    }

    #[test]
    fn refinement_monotonically_narrows_the_enclosure() {
        let x = RealBall::exact(decimal_rational("2.5"));
        let coarse = x.sin(12).expect("coarse");
        let fine = x.sin(20).expect("fine");
        // Both enclose the same true value, so they must overlap; the
        // finer request must have strictly smaller radius.
        assert!(
            fine.intersect(&coarse).is_some(),
            "fine and coarse enclosures of the same value must overlap"
        );
        assert!(fine.radius() < coarse.radius());
    }

    #[test]
    fn deterministic_precision_schedule_is_reproducible() {
        let x = RealBall::exact(decimal_rational("7.75"));
        let a = x.cos(20).expect("cos A");
        let b = x.cos(20).expect("cos B");
        assert_eq!(a, b, "same input and precision must give the same ball");
    }

    #[test]
    fn envelope_and_precision_refusals_are_typed() {
        let x = RealBall::from_i64(1);
        assert!(matches!(
            x.sin(0),
            Err(BallError::ArgumentOutsideDeclaredEnvelope(_))
        ));
        assert!(matches!(
            x.exp(RealBall::MAX_TRANSCENDENTAL_PRECISION_DIGITS + 1),
            Err(BallError::ArgumentOutsideDeclaredEnvelope(_))
        ));
        let exp_huge = RealBall::exact(BigRational::from_integer(
            BigInt::from(10).pow(RealBall::MAX_EXP_DECIMAL_MAGNITUDE + 1),
        ));
        assert!(matches!(
            exp_huge.exp(10),
            Err(BallError::ArgumentOutsideDeclaredEnvelope(_))
        ));
        let sin_huge = RealBall::exact(BigRational::from_integer(
            BigInt::from(10).pow(RealBall::MAX_REDUCTION_DECIMAL_MAGNITUDE + 1),
        ));
        assert!(matches!(
            sin_huge.sin(10),
            Err(BallError::ArgumentOutsideDeclaredEnvelope(_))
        ));
    }

    #[test]
    fn test_complex_ball_field_and_abs() {
        // z1 = 3 + 4i, z2 = 1 - 2i
        let z1 = ComplexBall::exact_complex(q(3), q(4));
        let z2 = ComplexBall::exact_complex(q(1), q(-2));

        // z1 + z2 = 4 + 2i
        let sum = z1.add(&z2);
        assert!(sum.contains(&q(4), &q(2)));

        // z1 * z2 = (3 + 8) + (-6 + 4)i = 11 - 2i
        let prod = z1.mul(&z2);
        assert!(prod.contains(&q(11), &q(-2)));

        // |z1| = sqrt(9 + 16) = 5
        let abs_z1 = z1.abs_ball(32).unwrap();
        assert!(abs_z1.contains(&q(5)));

        // (z1 * z2) / z2 encloses z1
        let quot = prod.checked_div(&z2).unwrap();
        assert!(quot.contains(&q(3), &q(4)));

        // i^2 = -1, i^4 = 1
        let i_unit = ComplexBall::i();
        assert!(i_unit.pow(2).unwrap().contains(&q(-1), &q(0)));
        assert!(i_unit.pow(4).unwrap().contains(&q(1), &q(0)));
    }

    #[test]
    fn test_complex_ball_euler_identity_and_transcendentals() {
        // Euler's identity: exp(i * pi) + 1 encloses 0 + 0i
        let pi = RealBall::pi(20).unwrap();
        let i_pi = ComplexBall::new(RealBall::from_i64(0), pi);
        let euler = i_pi.exp(20).unwrap().add(&ComplexBall::from_i64(1));
        assert!(
            euler.contains(&q(0), &q(0)),
            "exp(i*pi) + 1 = {euler} must enclose 0 + 0i"
        );
        assert!(euler.real().radius() <= &ten_pow_rational(18));
        assert!(euler.imag().radius() <= &ten_pow_rational(18));

        // sin^2(z) + cos^2(z) encloses 1 + 0i for complex z = 1 + i/2
        let z = ComplexBall::exact_complex(q(1), BigRational::new(1.into(), 2.into()));
        let sz = z.sin(16).unwrap();
        let cz = z.cos(16).unwrap();
        let pyth = sz.pow(2).unwrap().add(&cz.pow(2).unwrap());
        assert!(
            pyth.contains(&q(1), &q(0)),
            "sin^2(z) + cos^2(z) = {pyth} must enclose 1 + 0i"
        );
    }

    #[test]
    fn test_complex_ball_division_by_zero_refusal() {
        let zero_cross = ComplexBall::new(
            RealBall::new(q(0), q(1)).unwrap(),
            RealBall::new(q(0), q(1)).unwrap(),
        );
        assert!(matches!(
            zero_cross.inv(),
            Err(BallError::DivisionByZero(_))
        ));
        assert!(matches!(
            zero_cross.pow(0),
            Err(BallError::IndeterminatePower(_))
        ));
    }

    #[test]
    fn checked_complex_arithmetic_refuses_before_cancellation_or_zero_absorption() {
        let huge =
            BigRational::from_integer(BigInt::one() << (MAX_REAL_BALL_WORK_BITS / 4 + 64) as u32);
        for value in [huge.clone(), BigRational::one() / huge] {
            let source = ComplexBall::exact_complex(value, q(1));
            assert!(matches!(
                source.checked_add(&source.neg()),
                Err(BallError::ResourceLimitExceeded { .. })
            ));
            assert!(matches!(
                source.checked_mul(&ComplexBall::from_i64(0)),
                Err(BallError::ResourceLimitExceeded { .. })
            ));
            assert!(matches!(
                source.checked_div(&ComplexBall::from_i64(1)),
                Err(BallError::ResourceLimitExceeded { .. })
            ));
        }
        let a = ComplexBall::exact_complex(q(3), q(4));
        let b = ComplexBall::exact_complex(q(1), q(-2));
        assert_eq!(
            a.checked_add(&b).unwrap(),
            ComplexBall::exact_complex(q(4), q(2))
        );
        assert_eq!(
            a.checked_mul(&b).unwrap(),
            ComplexBall::exact_complex(q(11), q(-2))
        );
    }

    #[test]
    fn complex_inverse_preflights_direct_and_quotient_entrypoints() {
        let enormous = BigRational::new(
            BigInt::one(),
            BigInt::one() << (MAX_REAL_BALL_WORK_BITS / 512 + 16) as u32,
        );
        let denominator = ComplexBall::exact_complex(q(1), enormous);
        assert!(matches!(
            denominator.inv(),
            Err(BallError::ResourceLimitExceeded { .. })
        ));
        assert!(matches!(
            ComplexBall::from_i64(0).checked_div(&denominator),
            Err(BallError::ResourceLimitExceeded { .. })
        ));
        // A tiny but admitted nonzero value remains invertible; the fixed
        // envelope must not turn smallness into a mathematical zero.
        let tiny = BigRational::new(BigInt::one(), BigInt::one() << 128u32);
        let source = ComplexBall::exact_complex(tiny.clone(), -tiny);
        let inverse = source.inv().unwrap();
        assert!(source.checked_mul(&inverse).unwrap().contains(&q(1), &q(0)));
    }
}
