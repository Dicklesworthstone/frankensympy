//! Finite-prefix proposals and independent exponential-tail composition.
//!
//! This child module shares the enclosing improper lane's cumulative work
//! envelope. Source inspection, rational construction, cutoff search, every
//! finite prefix, independent checking and receipt retention never reset it.

use super::*;
use fsym_proof_kernel::exponential_tail::{
    MAX_EXPONENTIAL_POLYNOMIAL_DEGREE, MAX_EXPONENTIAL_TAIL_ORDER,
    verify_exponential_factorization, verify_exponential_tail,
};

const MAX_SOURCE_NODES: usize = 4096;
const MAX_SOURCE_DEPTH: usize = 64;
const MAX_NAME_BYTES: usize = 65_536;
const MAX_CUTOFF_ATTEMPTS: usize = 64;
const MAX_TAIL_WORK_BITS: u64 = 32_768;

/// A finite prefix plus one untrusted absolute-tail-bound proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExponentialIntegralPieceWitness {
    pub cutoff: BigRational,
    pub exponential_order: u32,
    pub quadrature: QuadratureWitness,
}

/// Complete held factorization and independently replayable source reductions.
/// Bounds are recomputed by the verifier, never transported as accepted facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExponentialQuadratureWitness {
    pub amplitude: Expr,
    pub exponent: Expr,
    pub amplitude_source: RationalSourceCertificate,
    pub exponent_source: RationalSourceCertificate,
    pub pieces: Vec<ExponentialIntegralPieceWitness>,
}

struct Coefficients {
    numerator: Vec<BigRational>,
    denominator: Vec<BigRational>,
    exponent: Vec<BigRational>,
}

pub(super) fn routes_to_exponential(
    source: &Expr,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<bool> {
    fn visit(
        source: &Expr,
        depth: usize,
        nodes: &mut usize,
        work: &mut Work<'_, impl BudgetMeter>,
    ) -> Result<bool> {
        work.tick(1)?;
        *nodes += 1;
        if *nodes > MAX_SOURCE_NODES || depth > MAX_SOURCE_DEPTH {
            return Err(ImproperQuadratureError::ResourceLimit(
                "exponential routing traversal",
            ));
        }
        match source {
            Expr::Function(name, _) => Ok(name == "exp"),
            Expr::Mul(children) => {
                if children.len() > MAX_SOURCE_NODES.saturating_sub(*nodes) {
                    return Err(ImproperQuadratureError::ResourceLimit(
                        "exponential routing arity",
                    ));
                }
                for child in children {
                    if visit(child, depth + 1, nodes, work)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }
    visit(source, 0, &mut 0, work)
}

fn preflight_source(
    source: &Expr,
    depth: usize,
    nodes: &mut usize,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.tick(1)?;
    *nodes += 1;
    if *nodes > MAX_SOURCE_NODES || depth > MAX_SOURCE_DEPTH {
        return Err(ImproperQuadratureError::ResourceLimit(
            "exponential source traversal",
        ));
    }
    match source {
        Expr::Integer(value) if value.bits() > MAX_COMPACTIFICATION_INPUT_BITS => {
            return Err(ImproperQuadratureError::ResourceLimit(
                "source integer height",
            ));
        }
        Expr::Rational(value) if scalar_bits(value) > MAX_COMPACTIFICATION_INPUT_BITS => {
            return Err(ImproperQuadratureError::ResourceLimit(
                "source rational height",
            ));
        }
        Expr::Sym(symbol) if symbol.name.len() > MAX_NAME_BYTES => {
            return Err(ImproperQuadratureError::ResourceLimit(
                "source variable name",
            ));
        }
        Expr::Add(children) | Expr::Mul(children) | Expr::Function(_, children) => {
            if children.len() > MAX_SOURCE_NODES.saturating_sub(*nodes) {
                return Err(ImproperQuadratureError::ResourceLimit(
                    "exponential source arity",
                ));
            }
            if let Expr::Function(name, _) = source {
                if name.len() > MAX_NAME_BYTES {
                    return Err(ImproperQuadratureError::ResourceLimit(
                        "source function name",
                    ));
                }
            }
            for child in children {
                preflight_source(child, depth + 1, nodes, work)?;
            }
        }
        Expr::Pow(base, exponent) => {
            preflight_source(base, depth + 1, nodes, work)?;
            preflight_source(exponent, depth + 1, nodes, work)?;
        }
        _ => {}
    }
    Ok(())
}

fn propose_factors(source: &Expr, work: &mut Work<'_, impl BudgetMeter>) -> Result<(Expr, Expr)> {
    let mut nodes = 0;
    preflight_source(source, 0, &mut nodes, work)?;
    work.reserve(nodes as u64 * size_of::<&Expr>() as u64, 1)?;
    let mut pending = Vec::with_capacity(nodes);
    pending.push(source);
    work.reserve(nodes as u64 * size_of::<&Expr>() as u64, 1)?;
    let mut factors = Vec::with_capacity(nodes);
    let mut exponent = None;
    // Stack traversal is separate from the verifier's recursive flattening.
    // Reversing insertion preserves the complete original factor order.
    while let Some(node) = pending.pop() {
        work.tick(1)?;
        match node {
            Expr::Mul(children) => pending.extend(children.iter().rev()),
            Expr::Function(name, children) if name == "exp" => {
                if children.len() != 1 || exponent.is_some() {
                    return Err(ExponentialTailError::UnsupportedSource(
                        "exactly one exponential factor is required",
                    )
                    .into());
                }
                exponent = Some(&children[0]);
            }
            _ => factors.push(node),
        }
    }
    let exponent = exponent.ok_or(ExponentialTailError::UnsupportedSource(
        "missing exponential factor",
    ))?;
    reserve_expression(exponent, work, 0, &mut 0)?;
    let exponent = exponent.clone();
    for factor in &factors {
        reserve_expression(factor, work, 0, &mut 0)?;
    }
    work.reserve((factors.len() + 1) as u64 * size_of::<Expr>() as u64, 1)?;
    let amplitude = match factors.len() {
        0 => Expr::from_i64(1),
        1 => factors[0].clone(),
        _ => Expr::Mul(factors.into_iter().cloned().collect()),
    };
    Ok((amplitude, exponent))
}

#[allow(clippy::too_many_arguments)]
fn coefficients_and_domains(
    amplitude: &RationalSourceCertificate,
    exponent: &RationalSourceCertificate,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tails: &[Tail],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<Coefficients> {
    let numerator = dense(&amplitude.fraction.numerator, variable, work)?;
    let denominator = dense(&amplitude.fraction.denominator, variable, work)?;
    let mut g = dense(&exponent.fraction.numerator, variable, work)?;
    let g_denominator = dense(&exponent.fraction.denominator, variable, work)?;
    if g.len() > MAX_EXPONENTIAL_POLYNOMIAL_DEGREE + 1 {
        return Err(ImproperQuadratureError::ResourceLimit(
            "exponential polynomial degree exceeds eight",
        ));
    }
    if g_denominator.len() != 1 || g_denominator[0].is_zero() {
        return Err(ExponentialTailError::UnsupportedSource(
            "exponent must have a nonzero constant rational denominator",
        )
        .into());
    }
    for coefficient in &mut g {
        *coefficient = coefficient.metered_div(&g_denominator[0], work)?;
        if scalar_bits(coefficient) > MAX_COMPACTIFICATION_INPUT_BITS {
            return Err(ImproperQuadratureError::ResourceLimit(
                "exponential coefficient height",
            ));
        }
    }
    // Both forests are obligations of the complete original integrand.
    // Neither a zero amplitude nor an exponent simplification erases a pole.
    check_domains(
        &denominator,
        &amplitude.guards,
        variable,
        lower,
        upper,
        tails,
        work,
    )?;
    check_domains(
        &g_denominator,
        &exponent.guards,
        variable,
        lower,
        upper,
        tails,
        work,
    )?;
    Ok(Coefficients {
        numerator,
        denominator,
        exponent: g,
    })
}

fn scalar_preflight(
    left: &BigRational,
    right: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<()> {
    work.tick(1)?;
    if scalar_bits(left)
        .saturating_add(scalar_bits(right))
        .saturating_add(1)
        > MAX_TAIL_WORK_BITS
    {
        return Err(ImproperQuadratureError::ResourceLimit(
            "exponential cutoff scalar growth",
        ));
    }
    Ok(())
}

fn cutoff_order(
    g: &[BigRational],
    cutoff: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<u32> {
    let mut value = work.scalar_copy(g.last().expect("bounded nonempty exponent"))?;
    for coefficient in g.iter().rev().skip(1) {
        scalar_preflight(&value, cutoff, work)?;
        value = value.metered_mul(cutoff, work)?;
        scalar_preflight(&value, coefficient, work)?;
        value = value.metered_add(coefficient, work)?;
    }
    // Integer binary search avoids an unmetered large integer division. The
    // verifier independently checks the resulting inequality G(T) <= -K.
    let mut low = 0;
    let mut high = MAX_EXPONENTIAL_TAIL_ORDER + 1;
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        let trial = value.metered_add(&BigRational::from_integer(middle.into()), work)?;
        if trial.is_positive() {
            high = middle;
        } else {
            low = middle;
        }
    }
    Ok(low)
}

fn checked_tail(
    coefficients: &Coefficients,
    tail: &Tail,
    cutoff: &BigRational,
    order: u32,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<RealBall> {
    if scalar_bits(cutoff) > MAX_COMPACTIFICATION_INPUT_BITS {
        return Err(ImproperQuadratureError::ResourceLimit(
            "tail cutoff exceeds 4096 bits",
        ));
    }
    let difference = cutoff.metered_sub(&tail.anchor, work)?;
    let outside = match tail.direction {
        RationalTailDirection::Left => difference.is_positive(),
        RationalTailDirection::Right => difference.is_negative(),
    };
    if outside {
        return Err(ImproperQuadratureError::InvalidWitness(
            "tail cutoff is on the wrong side of the finite anchor",
        ));
    }
    let checked = verify_exponential_tail(
        &coefficients.numerator,
        &coefficients.denominator,
        &coefficients.exponent,
        cutoff,
        tail.direction,
        order,
        work,
    )?;
    work.reserve(
        scalar_storage(checked.enclosure().midpoint())
            + scalar_storage(checked.enclosure().radius()),
        4,
    )?;
    Ok(checked.enclosure().clone())
}

fn within_tolerance(
    enclosure: &RealBall,
    tolerance: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<bool> {
    let width = enclosure
        .radius()
        .metered_mul(&BigRational::from_integer(2.into()), work)?;
    Ok(!width.metered_sub(tolerance, work)?.is_positive())
}

fn finite_prefix_tolerance(
    piece_tolerance: &BigRational,
    tail_bound: &RealBall,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<BigRational> {
    let tail_width = tail_bound
        .radius()
        .metered_mul(&BigRational::from_integer(2.into()), work)?;
    let remaining = piece_tolerance.metered_sub(&tail_width, work)?;
    if !remaining.is_positive() {
        return Err(ImproperQuadratureError::Quadrature(
            QuadratureError::AccuracyNotReached,
        ));
    }
    Ok(remaining)
}

fn propose_cutoff(
    coefficients: &Coefficients,
    tail: &Tail,
    tolerance: &BigRational,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<(BigRational, u32, RealBall)> {
    let magnitude = if tail.anchor.is_negative() {
        BigRational::zero().metered_sub(&tail.anchor, work)?
    } else {
        work.scalar_copy(&tail.anchor)?
    };
    let mut step = if magnitude
        .metered_sub(&BigRational::one(), work)?
        .is_positive()
    {
        magnitude
    } else {
        BigRational::one()
    };
    for attempt in 0..MAX_CUTOFF_ATTEMPTS {
        work.tick(1)?;
        let cutoff = if attempt == 0 {
            work.scalar_copy(&tail.anchor)?
        } else {
            let shift = step.metered_mul(
                &BigRational::from_integer(tail.direction.sign().into()),
                work,
            )?;
            tail.anchor.metered_add(&shift, work)?
        };
        if scalar_bits(&cutoff) > MAX_COMPACTIFICATION_INPUT_BITS {
            return Err(ImproperQuadratureError::ResourceLimit(
                "tail cutoff exceeds 4096 bits",
            ));
        }
        let order = cutoff_order(&coefficients.exponent, &cutoff, work)?;
        match checked_tail(coefficients, tail, &cutoff, order, work) {
            Ok(enclosure) if within_tolerance(&enclosure, tolerance, work)? => {
                work.checkpoint()?;
                return Ok((cutoff, order, enclosure));
            }
            Ok(_)
            | Err(ImproperQuadratureError::Exponential(ExponentialTailError::CutoffInsufficient)) =>
                {}
            Err(error) => return Err(error),
        }
        if attempt != 0 {
            step = step.metered_mul(&BigRational::from_integer(2.into()), work)?;
        }
    }
    Err(ImproperQuadratureError::Quadrature(
        QuadratureError::AccuracyNotReached,
    ))
}

fn prefix<'a>(tail: &'a Tail, cutoff: &'a BigRational) -> (&'a BigRational, &'a BigRational) {
    match tail.direction {
        RationalTailDirection::Left => (cutoff, &tail.anchor),
        RationalTailDirection::Right => (&tail.anchor, cutoff),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    options: QuadratureOptions,
    tails: &[Tail],
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<ExponentialQuadratureWitness> {
    let (amplitude, exponent) = propose_factors(source, work)?;
    let amplitude_source =
        propose_rational_source(&amplitude, std::slice::from_ref(variable), work)
            .map_err(|error| work.source_error(error))?;
    let exponent_source = propose_rational_source(&exponent, std::slice::from_ref(variable), work)
        .map_err(|error| work.source_error(error))?;
    let coefficients = coefficients_and_domains(
        &amplitude_source,
        &exponent_source,
        variable,
        lower,
        upper,
        tails,
        work,
    )?;
    let piece_tolerance = part_tolerance(tolerance, tails.len(), work)?;
    let tail_allowance = part_tolerance(&piece_tolerance, 2, work)?;
    work.reserve(
        tails.len() as u64 * size_of::<ExponentialIntegralPieceWitness>() as u64,
        1,
    )?;
    let mut pieces = Vec::with_capacity(tails.len());
    for tail in tails {
        let (cutoff, exponential_order, tail_bound) =
            propose_cutoff(&coefficients, tail, &tail_allowance, work)?;
        // The checked tail often uses much less than its half-share. Spend
        // only the exact remaining width on the prefix, preserving the
        // original total tolerance without unnecessary finite refinement.
        let allowance = finite_prefix_tolerance(&piece_tolerance, &tail_bound, work)?;
        let (start, end) = prefix(tail, &cutoff);
        let quadrature =
            propose_integral_enclosure(source, variable, start, end, &allowance, options, work)?;
        pieces.push(ExponentialIntegralPieceWitness {
            cutoff,
            exponential_order,
            quadrature,
        });
    }
    work.checkpoint()?;
    Ok(ExponentialQuadratureWitness {
        amplitude,
        exponent,
        amplitude_source,
        exponent_source,
        pieces,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify(
    source: &Expr,
    variable: &Symbol,
    lower: &ImproperIntegralEndpoint,
    upper: &ImproperIntegralEndpoint,
    tolerance: &BigRational,
    reversed: bool,
    tails: &[Tail],
    witness: &ExponentialQuadratureWitness,
    work: &mut Work<'_, impl BudgetMeter>,
) -> Result<ImproperIntegralEnclosureReceipt> {
    if witness.pieces.len() != tails.len() {
        return Err(ImproperQuadratureError::InvalidWitness(
            "exponential tail coverage mismatch",
        ));
    }
    if witness.pieces.iter().any(|piece| {
        piece.quadrature.precision_digits != witness.pieces[0].quadrature.precision_digits
    }) {
        return Err(ImproperQuadratureError::InvalidWitness(
            "exponential tail precision settings disagree",
        ));
    }
    verify_exponential_factorization(source, &witness.amplitude, &witness.exponent, work)?;
    let amplitude = verify_rational_source(
        &witness.amplitude,
        std::slice::from_ref(variable),
        &witness.amplitude_source,
        work,
    )
    .map_err(|error| work.source_error(error))?;
    let exponent = verify_rational_source(
        &witness.exponent,
        std::slice::from_ref(variable),
        &witness.exponent_source,
        work,
    )
    .map_err(|error| work.source_error(error))?;
    let coefficients = coefficients_and_domains(
        amplitude.certificate(),
        exponent.certificate(),
        variable,
        lower,
        upper,
        tails,
        work,
    )?;
    let piece_tolerance = part_tolerance(tolerance, tails.len(), work)?;
    let tail_allowance = part_tolerance(&piece_tolerance, 2, work)?;
    let mut midpoint = BigRational::zero();
    let mut radius = BigRational::zero();
    for (tail, piece) in tails.iter().zip(&witness.pieces) {
        let bound = checked_tail(
            &coefficients,
            tail,
            &piece.cutoff,
            piece.exponential_order,
            work,
        )?;
        if !within_tolerance(&bound, &tail_allowance, work)? {
            return Err(ImproperQuadratureError::Quadrature(
                QuadratureError::AccuracyNotReached,
            ));
        }
        // Recompute the prefix's allowance from the independently checked
        // tail; no budget or numerical bound is trusted from the witness.
        let allowance = finite_prefix_tolerance(&piece_tolerance, &bound, work)?;
        let (start, end) = prefix(tail, &piece.cutoff);
        let finite = verify_integral_enclosure(
            source,
            variable,
            start,
            end,
            &allowance,
            &piece.quadrature,
            work,
        )?;
        midpoint = sum_scalar(&midpoint, finite.enclosure().midpoint(), work)?;
        radius = sum_scalar(&radius, finite.enclosure().radius(), work)?;
        midpoint = sum_scalar(&midpoint, bound.midpoint(), work)?;
        radius = sum_scalar(&radius, bound.radius(), work)?;
    }
    if reversed {
        midpoint = midpoint.metered_mul(&BigRational::from_integer((-1).into()), work)?;
    }
    let enclosure = RealBall::new(midpoint, radius)?;
    if !within_tolerance(&enclosure, tolerance, work)? {
        return Err(ImproperQuadratureError::Quadrature(
            QuadratureError::AccuracyNotReached,
        ));
    }
    reserve_expression(source, work, 0, &mut 0)?;
    reserve_expression(&witness.amplitude, work, 0, &mut 0)?;
    reserve_expression(&witness.exponent, work, 0, &mut 0)?;
    reserve_certificate(amplitude.certificate(), work)?;
    reserve_certificate(exponent.certificate(), work)?;
    work.reserve(
        size_of::<ImproperIntegralEnclosureReceipt>() as u64
            + variable.name.len() as u64
            + witness.pieces.len() as u64 * size_of::<ExponentialIntegralPieceWitness>() as u64,
        4,
    )?;
    for endpoint in [lower, upper] {
        if let ImproperIntegralEndpoint::Finite(value) = endpoint {
            work.reserve(scalar_storage(value), 2)?;
        }
    }
    work.reserve(scalar_storage(tolerance), 2)?;
    for piece in &witness.pieces {
        work.reserve(scalar_storage(&piece.cutoff), 2)?;
        work.reserve(
            piece.quadrature.partition.len() as u64 * size_of::<BigRational>() as u64,
            1,
        )?;
        for point in &piece.quadrature.partition {
            work.reserve(scalar_storage(point), 2)?;
        }
    }
    let accepted = ImproperIntegralEnclosureReceipt {
        integrand: source.clone(),
        variable: variable.clone(),
        lower: lower.clone(),
        upper: upper.clone(),
        absolute_tolerance: tolerance.clone(),
        enclosure,
        witness: ImproperQuadratureWitness::Exponential(ExponentialQuadratureWitness {
            amplitude: witness.amplitude.clone(),
            exponent: witness.exponent.clone(),
            amplitude_source: amplitude.certificate().clone(),
            exponent_source: exponent.certificate().clone(),
            pieces: witness.pieces.clone(),
        }),
    };
    work.checkpoint()?;
    Ok(accepted)
}
