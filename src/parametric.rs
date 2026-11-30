//! Original-source root families over a complete declared parameter domain.
//!
//! Unknowns and parameters are separate ordered typed coordinates. Uniform
//! and complete-cover acceptance comes from the independent core checker;
//! adaptive subdivision returns only an untrusted candidate. Accepted family
//! receipts can subsequently supply source-bound solution sensitivities.

#![forbid(unsafe_code)]

use crate::certification::{
    CertificationError, MAX_CERTIFICATION_NAME_BYTES, MAX_CERTIFICATION_SOURCE_BYTES,
    ResidualProblem, charge,
};
use fsym_budget::BudgetMeter;
use fsym_calculus::parametric_cover::{ParametricRootCoverOptions, propose_parametric_root_cover};
use fsym_core::arith::RationalArithmeticError;
use fsym_core::{
    Expr, MAX_ROOT_BOX_LIMBS, MAX_ROOT_BOX_VARIABLES, ParametricRootBoxReceipt,
    ParametricRootBoxWitness, ParametricRootCoverError, ParametricRootCoverReceipt,
    ParametricRootCoverWitness, ParametricSensitivityReceipt, RealBall, RootBoxError, Symbol,
    metered_enclose_parametric_cover_sensitivity, metered_enclose_parametric_root_sensitivity,
    verify_parametric_root_box, verify_parametric_root_cover,
};
use std::mem::size_of;
use thiserror::Error;

/// Refusal, resource exhaustion and incomplete coverage never grant a family.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParametricError {
    #[error(transparent)]
    Certification(#[from] CertificationError),
    #[error(transparent)]
    Cover(#[from] ParametricRootCoverError),
}

impl From<RootBoxError> for ParametricError {
    fn from(error: RootBoxError) -> Self {
        Self::Certification(error.into())
    }
}

fn cover_error(error: ParametricRootCoverError) -> ParametricError {
    match error {
        // Preserve the same cancellation and budget classification as a
        // uniform request; refinement cannot turn an operational refusal
        // into an incomplete mathematical answer or restart its ledger.
        ParametricRootCoverError::Verification(error) => error.into(),
        error => error.into(),
    }
}

pub(crate) fn scalar_error(error: RationalArithmeticError) -> CertificationError {
    match error {
        RationalArithmeticError::Meter(error) => error.into(),
        RationalArithmeticError::AllocationFailure => CertificationError::AllocationFailure,
        RationalArithmeticError::SizeOverflow => {
            RootBoxError::ResourceLimit("parameter-family scalar work size").into()
        }
        RationalArithmeticError::DivisionByZero
        | RationalArithmeticError::InvariantViolation(_) => {
            CertificationError::Encoding("parameter-family scalar normalization failed".into())
        }
    }
}

fn check_dimensions(
    residuals: usize,
    unknowns: usize,
    parameters: usize,
) -> Result<usize, ParametricError> {
    let total = unknowns
        .checked_add(parameters)
        .ok_or(RootBoxError::DimensionMismatch)?;
    if unknowns == 0 || parameters == 0 || residuals != unknowns || total > MAX_ROOT_BOX_VARIABLES {
        return Err(RootBoxError::DimensionMismatch.into());
    }
    Ok(total)
}

fn owned_text<'a>(
    inputs: impl Iterator<Item = &'a str>,
    count: usize,
    meter: &mut impl BudgetMeter,
) -> Result<Vec<String>, CertificationError> {
    charge(meter, 1, (count * size_of::<String>()) as u64, 1)?;
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(count)
        .map_err(|_| CertificationError::AllocationFailure)?;
    for text in inputs {
        charge(meter, text.len() as u64 + 1, text.len() as u64, 1)?;
        let mut copy = String::new();
        copy.try_reserve_exact(text.len())
            .map_err(|_| CertificationError::AllocationFailure)?;
        copy.push_str(text);
        owned.push(copy);
    }
    Ok(owned)
}

/// A square residual system in nonempty unknown and parameter groups.
///
/// There are at most sixteen total coordinates. Registration retains the
/// original source and checks its bounded envelope; it does not establish
/// differentiability, existence, uniqueness or a valid parameter domain.
/// Same-name symbols with different typed identities remain distinct. No
/// unchecked deserializer or mutable coordinate accessor exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParametricProblem {
    source: ResidualProblem,
    unknown_count: usize,
}

impl ParametricProblem {
    /// Take ownership without simplifying source domains or rebinding symbols.
    pub fn from_exprs(
        residuals: Vec<Expr>,
        mut unknowns: Vec<Symbol>,
        parameters: Vec<Symbol>,
        meter: &mut impl BudgetMeter,
    ) -> Result<Self, ParametricError> {
        meter.checkpoint().map_err(CertificationError::from)?;
        let unknown_count = unknowns.len();
        let total = check_dimensions(residuals.len(), unknown_count, parameters.len())?;
        charge(
            meter,
            parameters.len() as u64 + 1,
            (total * size_of::<Symbol>()) as u64,
            1,
        )?;
        unknowns
            .try_reserve_exact(parameters.len())
            .map_err(|_| CertificationError::AllocationFailure)?;
        unknowns.extend(parameters);
        let source = ResidualProblem::new(residuals, unknowns, meter)?;
        Ok(Self {
            source,
            unknown_count,
        })
    }

    /// Parse bounded raw expressions with separate ordered coordinate groups.
    ///
    /// The same parser and source bounds as [`ResidualProblem`] apply. Held
    /// zero factors, cancellation and zero powers retain domain obligations.
    /// Text names denote plain symbols; use [`Self::from_exprs`] for explicit
    /// assumptions/dummy identities. Copying and parsing share the caller's
    /// ledger, and no oversized source/name is copied before admission.
    pub fn parse_sources(
        residuals: &[&str],
        unknowns: &[&str],
        parameters: &[&str],
        meter: &mut impl BudgetMeter,
    ) -> Result<Self, ParametricError> {
        meter.checkpoint().map_err(CertificationError::from)?;
        let total = check_dimensions(residuals.len(), unknowns.len(), parameters.len())?;
        for source in residuals {
            if source.len() > MAX_CERTIFICATION_SOURCE_BYTES {
                return Err(CertificationError::SourceLimit("textual residual bytes").into());
            }
        }
        for name in unknowns.iter().chain(parameters) {
            if name.len() > MAX_CERTIFICATION_NAME_BYTES {
                return Err(CertificationError::InvalidVariable.into());
            }
        }
        let residuals = owned_text(residuals.iter().copied(), residuals.len(), meter)?;
        let variables = owned_text(unknowns.iter().chain(parameters).copied(), total, meter)?;
        let source = ResidualProblem::parse_sources(&residuals, &variables, meter)?;
        Ok(Self {
            source,
            unknown_count: unknowns.len(),
        })
    }

    pub fn residuals(&self) -> &[Expr] {
        self.source.residuals()
    }

    pub fn unknowns(&self) -> &[Symbol] {
        &self.source.variables()[..self.unknown_count]
    }

    pub fn parameters(&self) -> &[Symbol] {
        &self.source.variables()[self.unknown_count..]
    }

    /// All captured typed coordinates, unknowns followed by parameters.
    pub fn variables(&self) -> &[Symbol] {
        self.source.variables()
    }

    /// Independently certify one nonsingular unknown root for every parameter.
    ///
    /// The unknown box requires strict interior inclusion; fixed parameter
    /// coordinates are permitted. The center and preconditioner are untrusted.
    /// The original source is evaluated on the full product domain, including
    /// parameter endpoints and any domains hidden by algebraic cancellation.
    pub fn verify_root_box(
        &self,
        witness: &ParametricRootBoxWitness,
        meter: &mut impl BudgetMeter,
    ) -> Result<ParametricRootBoxReceipt, ParametricError> {
        verify_parametric_root_box(
            self.residuals(),
            self.unknowns(),
            self.parameters(),
            witness,
            meter,
        )
        .map_err(Into::into)
    }

    /// Generate a candidate complete parameter cover in the same unknown box.
    ///
    /// Only parameter coordinates are subdivided. Successful generation does
    /// not authorize publication: call [`Self::verify_cover`] with an independent
    /// verifier meter. Exhaustion or an unresolved leaf returns no partial cover.
    pub fn propose_cover(
        &self,
        unknown_domain: &[RealBall],
        parameter_domain: &[RealBall],
        options: ParametricRootCoverOptions,
        meter: &mut impl BudgetMeter,
    ) -> Result<ParametricRootCoverWitness, ParametricError> {
        propose_parametric_root_cover(
            self.residuals(),
            self.unknowns(),
            self.parameters(),
            unknown_domain,
            parameter_domain,
            options,
            meter,
        )
        .map_err(cover_error)
    }

    /// Independently check every leaf and exact coverage of the parameter box.
    ///
    /// Every leaf must retain the original unknown box and source/coordinate
    /// groups. Partial coverage, repeated references, source holes and invalid
    /// local witnesses cannot produce an accepted family or sensitivity input.
    pub fn verify_cover(
        &self,
        unknown_domain: &[RealBall],
        parameter_domain: &[RealBall],
        witness: &ParametricRootCoverWitness,
        meter: &mut impl BudgetMeter,
    ) -> Result<ParametricRootCoverReceipt, ParametricError> {
        verify_parametric_root_cover(
            self.residuals(),
            self.unknowns(),
            self.parameters(),
            unknown_domain,
            parameter_domain,
            witness,
            meter,
        )
        .map_err(cover_error)
    }
}

/// Each variant contains a private-field core acceptance type. A session never
/// constructs this enum from an unverified proposal or a partial cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParametricFamilyReceipt {
    RootBox(ParametricRootBoxReceipt),
    Cover(ParametricRootCoverReceipt),
}

impl ParametricFamilyReceipt {
    pub fn residuals(&self) -> &[Expr] {
        match self {
            Self::RootBox(receipt) => receipt.residuals(),
            Self::Cover(receipt) => receipt.residuals(),
        }
    }

    pub fn unknowns(&self) -> &[Symbol] {
        match self {
            Self::RootBox(receipt) => receipt.unknowns(),
            Self::Cover(receipt) => receipt.unknowns(),
        }
    }

    pub fn parameters(&self) -> &[Symbol] {
        match self {
            Self::RootBox(receipt) => receipt.parameters(),
            Self::Cover(receipt) => receipt.parameters(),
        }
    }

    pub fn unknown_domain(&self) -> &[RealBall] {
        match self {
            Self::RootBox(receipt) => &receipt.witness().unknown_domain,
            Self::Cover(receipt) => receipt.unknown_domain(),
        }
    }

    pub fn parameter_domain(&self) -> &[RealBall] {
        match self {
            Self::RootBox(receipt) => &receipt.witness().parameter_domain,
            Self::Cover(receipt) => receipt.parameter_domain(),
        }
    }

    /// Whether a proposed closed parameter box lies inside this accepted
    /// family's full domain. Point coordinates and shared faces are included.
    /// Comparisons and endpoint construction use exact metered rational arithmetic.
    pub fn contains_parameter_domain(
        &self,
        domain: &[RealBall],
        meter: &mut impl BudgetMeter,
    ) -> Result<bool, ParametricError> {
        meter.checkpoint().map_err(CertificationError::from)?;
        if domain.len() != self.parameter_domain().len() {
            return Err(RootBoxError::DimensionMismatch.into());
        }
        for (outer, inner) in self.parameter_domain().iter().zip(domain) {
            for value in [inner.midpoint(), inner.radius()] {
                if value.numer().limb_count() > MAX_ROOT_BOX_LIMBS
                    || value.denom().limb_count() > MAX_ROOT_BOX_LIMBS
                {
                    return Err(
                        RootBoxError::ResourceLimit("parameter-domain rational height").into(),
                    );
                }
            }
            let lower = inner
                .midpoint()
                .metered_sub(inner.radius(), meter)
                .map_err(scalar_error)?;
            let outer_lower = outer
                .midpoint()
                .metered_sub(outer.radius(), meter)
                .map_err(scalar_error)?;
            if lower
                .metered_cmp(&outer_lower, meter)
                .map_err(scalar_error)?
                .is_lt()
            {
                return Ok(false);
            }
            let upper = inner
                .midpoint()
                .metered_add(inner.radius(), meter)
                .map_err(scalar_error)?;
            let outer_upper = outer
                .midpoint()
                .metered_add(outer.radius(), meter)
                .map_err(scalar_error)?;
            if upper
                .metered_cmp(&outer_upper, meter)
                .map_err(scalar_error)?
                .is_gt()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn root_enclosure(&self) -> &[RealBall] {
        match self {
            Self::RootBox(receipt) => receipt.root_enclosure(),
            Self::Cover(receipt) => receipt.root_enclosure(),
        }
    }

    pub fn precision_digits(&self) -> u32 {
        match self {
            Self::RootBox(receipt) => receipt.witness().precision_digits,
            Self::Cover(receipt) => receipt.precision_digits(),
        }
    }

    pub fn leaf_count(&self) -> usize {
        match self {
            Self::RootBox(_) => 1,
            Self::Cover(receipt) => receipt.leaf_count(),
        }
    }

    pub(crate) fn leaves(&self) -> &[ParametricRootBoxReceipt] {
        match self {
            Self::RootBox(receipt) => std::slice::from_ref(receipt),
            Self::Cover(receipt) => receipt.leaves(),
        }
    }

    /// Enclose dx_i/dp_j from the accepted family, with unknowns as rows and
    /// parameters as columns. This grants no requested derivative accuracy.
    pub fn enclose_sensitivity(
        &self,
        meter: &mut impl BudgetMeter,
    ) -> Result<ParametricSensitivityReceipt, ParametricError> {
        Ok(match self {
            Self::RootBox(receipt) => metered_enclose_parametric_root_sensitivity(receipt, meter)?,
            Self::Cover(receipt) => metered_enclose_parametric_cover_sensitivity(receipt, meter)?,
        })
    }
}
