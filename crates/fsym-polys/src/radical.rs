//! Checked radicals of monomial and bounded zero-dimensional ideals over QQ.
//!
//! For every coordinate, generation obtains a univariate annihilator in the
//! original ideal and proposes its square-free part h_i. The independent
//! composition checker requires h_i^k_i in I and a Bezout identity proving
//! gcd(h_i,h_i')=1. An accepted Groebner basis is bound to exactly
//! I + <h_1,...,h_n>. This gives I <= J <= radical(I); Seidenberg's lemma
//! makes J radical because it contains a square-free univariate polynomial
//! in every coordinate. Thus J = radical(I), preserving every complex point.
//!
//! These are immutable in-process composition receipts over independently
//! checked Groebner and division identities, not new portable kernel claims.
//! Separate cumulative generator/verifier meters cover all nested operations.
//! Coordinate degree and nilpotence exponent are at most 64; powered witness
//! degree remains at most 256. Monomial presentations in any dimension have a
//! separate support-based generator and divisibility verifier.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::Arc;

use fsym_budget::BudgetMeter;
use fsym_core::{BigRational, Symbol};
use num_traits::{One, Zero};

use crate::division::{
    MAX_BASIS, MAX_DEGREE, MAX_VARIABLES, PolynomialWork, Terms, accumulate, copy_poly,
    divide_with_work, divides, multiply_polynomials, refused, ring_storage, same_ring,
    validate_poly,
};
use crate::{
    MultivariatePoly, PolyError, TermOrder, VerifiedGroebnerBasis, checked_elimination_ideal,
    checked_groebner_basis, verify_bounded_division,
};

const MAX_COORDINATE_DEGREE: u32 = 64;

/// Untrusted witnesses for one coordinate, in the original typed ambient ring.
#[derive(Debug, Clone)]
pub struct RadicalCoordinateWitness {
    pub annihilator: MultivariatePoly,
    pub nilpotence_exponent: u32,
    /// h^k = sum(nilpotent_quotients[j] * source_basis[j]).
    pub nilpotent_quotients: Vec<MultivariatePoly>,
    /// square_free_u*h + square_free_v*dh/dx = 1.
    pub square_free_u: MultivariatePoly,
    pub square_free_v: MultivariatePoly,
}

/// Exact original-ideal and augmented-ideal binding around accepted bases.
#[derive(Debug, Clone)]
pub struct ZeroDimensionalRadicalCertificate {
    pub source_basis: Arc<VerifiedGroebnerBasis>,
    pub radical_basis: Arc<VerifiedGroebnerBasis>,
    pub coordinates: Vec<RadicalCoordinateWitness>,
}

#[derive(Debug, Clone)]
pub struct VerifiedZeroDimensionalRadical {
    generators: Vec<Symbol>,
    certificate: ZeroDimensionalRadicalCertificate,
}

impl VerifiedZeroDimensionalRadical {
    pub fn generators(&self) -> &[Symbol] {
        &self.generators
    }

    pub fn inputs(&self) -> &[MultivariatePoly] {
        self.certificate.source_basis.input_basis()
    }

    pub fn source_basis(&self) -> &VerifiedGroebnerBasis {
        &self.certificate.source_basis
    }

    pub fn basis(&self) -> &VerifiedGroebnerBasis {
        &self.certificate.radical_basis
    }

    pub fn certificate(&self) -> &ZeroDimensionalRadicalCertificate {
        &self.certificate
    }

    /// Reduced Lex bases are unique, so this exact comparison detects whether
    /// removing nilpotents changed the original ideal, rather than its variety.
    pub fn changed_ideal(&self) -> bool {
        self.source_basis().basis() != self.basis().basis()
    }
}

fn unit_basis(basis: &VerifiedGroebnerBasis) -> bool {
    basis.basis().len() == 1 && basis.basis()[0].is_one()
}

fn admit(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<(), PolyError> {
    if generators.is_empty() {
        return Err(refused("zero-dimensional radical requires a nonempty variable ring"));
    }
    admit_sources(inputs, generators, work)
}

fn admit_sources(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<(), PolyError> {
    if generators.len() > MAX_VARIABLES || inputs.len() > MAX_BASIS {
        return Err(refused("radical exceeds eight variables or 64 inputs"));
    }
    // Validate even an empty input's typed ring before dimension decisions.
    work.allocate(ring_storage(generators))?;
    validate_poly(&MultivariatePoly::zero(generators.to_vec()), work)?;
    for input in inputs {
        validate_poly(input, work)?;
        same_ring(input.generators(), generators)?;
    }
    Ok(())
}

fn constant(
    generators: &[Symbol],
    value: i64,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<MultivariatePoly, PolyError> {
    work.allocate(ring_storage(generators) + 256 + generators.len() * 4)?;
    let mut result = MultivariatePoly::zero(generators.to_vec());
    if value != 0 {
        result
            .terms
            .insert(vec![0; generators.len()], BigRational::from(value));
    }
    Ok(result)
}

fn subtract(
    left: &MultivariatePoly,
    right: &MultivariatePoly,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<MultivariatePoly, PolyError> {
    same_ring(left.generators(), right.generators())?;
    let mut result = copy_poly(left, work)?;
    for (powers, coefficient) in right.terms() {
        work.allocate(powers.len() * 4)?;
        let value = work.subtract(&BigRational::zero(), coefficient)?;
        accumulate(&mut result.terms, powers.clone(), value, work)?;
    }
    Ok(result)
}

fn derivative(
    polynomial: &MultivariatePoly,
    coordinate: usize,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<MultivariatePoly, PolyError> {
    let mut result = constant(polynomial.generators(), 0, work)?;
    for (powers, coefficient) in polynomial.terms() {
        if powers[coordinate] != 0 {
            work.allocate(powers.len() * 4)?;
            let mut exponent = powers.clone();
            exponent[coordinate] -= 1;
            let value = work.multiply(
                coefficient,
                &BigRational::from(i64::from(powers[coordinate])),
            )?;
            accumulate(&mut result.terms, exponent, value, work)?;
        }
    }
    Ok(result)
}

/// Bounded generator Euclid, using the sparse division lane for every step.
fn bezout(
    left: &MultivariatePoly,
    right: &MultivariatePoly,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<(MultivariatePoly, MultivariatePoly, MultivariatePoly), PolyError> {
    let generators = left.generators();
    let (mut a, mut b) = (copy_poly(left, work)?, copy_poly(right, work)?);
    let (mut u, mut next_u) = (
        constant(generators, 1, work)?,
        constant(generators, 0, work)?,
    );
    let (mut v, mut next_v) = (
        constant(generators, 0, work)?,
        constant(generators, 1, work)?,
    );
    while !b.is_zero() {
        let (quotients, remainder) =
            divide_with_work(&a, std::slice::from_ref(&b), TermOrder::Lex, work)?;
        let product_u = multiply_polynomials(&quotients[0], &next_u, work)?;
        let product_v = multiply_polynomials(&quotients[0], &next_v, work)?;
        let new_u = subtract(&u, &product_u, work)?;
        let new_v = subtract(&v, &product_v, work)?;
        (a, b) = (b, remainder);
        (u, next_u) = (next_u, new_u);
        (v, next_v) = (next_v, new_v);
    }
    let leading = work.clone_value(
        a.leading_term(TermOrder::Lex)
            .ok_or_else(|| refused("zero Bezout gcd"))?
            .1,
    )?;
    for polynomial in [&mut a, &mut u, &mut v] {
        for value in polynomial.terms.values_mut() {
            *value = work.divide(value, &leading)?;
        }
    }
    Ok((a, u, v))
}

fn coordinate_degree(
    polynomial: &MultivariatePoly,
    generators: &[Symbol],
    coordinate: usize,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<u32, PolyError> {
    validate_poly(polynomial, work)?;
    same_ring(polynomial.generators(), generators)?;
    if polynomial.terms().keys().any(|powers| {
        powers
            .iter()
            .enumerate()
            .any(|(index, &power)| index != coordinate && power != 0)
    }) {
        return Err(refused("annihilator involves another coordinate"));
    }
    let degree = polynomial.degree_in(coordinate);
    if degree == 0
        || degree > MAX_COORDINATE_DEGREE
        || !polynomial
            .leading_term(TermOrder::Lex)
            .is_some_and(|(_, value)| value.is_one())
    {
        return Err(refused(
            "coordinate annihilator must be monic of degree 1..64",
        ));
    }
    Ok(degree)
}

/// Independent dense repeated convolution; generation uses sparse products.
fn reference_power(
    polynomial: &MultivariatePoly,
    coordinate: usize,
    exponent: u32,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<MultivariatePoly, PolyError> {
    let degree = polynomial.degree_in(coordinate) as usize;
    if exponent == 0
        || exponent > MAX_COORDINATE_DEGREE
        || degree as u64 * u64::from(exponent) > MAX_DEGREE
    {
        return Err(refused(
            "nilpotence exponent or powered degree exceeds its bound",
        ));
    }
    work.allocate((degree + 1) * 128)?;
    let mut coefficients = vec![BigRational::zero(); degree + 1];
    for (powers, value) in polynomial.terms() {
        coefficients[powers[coordinate] as usize] = work.clone_value(value)?;
    }
    work.allocate(128)?;
    let mut result = vec![BigRational::one()];
    for _ in 0..exponent {
        work.tick(result.len() * coefficients.len())?;
        work.allocate((result.len() + degree) * 128)?;
        let mut next = vec![BigRational::zero(); result.len() + degree];
        for (i, left) in result.iter().enumerate() {
            for (j, right) in coefficients.iter().enumerate() {
                let product = work.multiply(left, right)?;
                next[i + j] = work.add(&next[i + j], &product)?;
            }
        }
        result = next;
    }
    let mut output = constant(polynomial.generators(), 0, work)?;
    for (power, value) in result.into_iter().enumerate() {
        if !value.is_zero() {
            work.allocate(polynomial.generators().len() * 4)?;
            let mut powers = vec![0; polynomial.generators().len()];
            powers[coordinate] = power as u32;
            accumulate(&mut output.terms, powers, value, work)?;
        }
    }
    Ok(output)
}

/// Check U*h + V*h' = 1 directly from coefficient indices. This neither
/// calls the generator derivative/Euclid nor trusts a reported gcd.
fn verify_square_free(
    witness: &RadicalCoordinateWitness,
    coordinate: usize,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<(), PolyError> {
    let mut terms = Terms::new();
    for (differentiate, coefficient_poly) in [
        (false, &witness.square_free_u),
        (true, &witness.square_free_v),
    ] {
        validate_poly(coefficient_poly, work)?;
        same_ring(
            coefficient_poly.generators(),
            witness.annihilator.generators(),
        )?;
        for (left, a) in coefficient_poly.terms() {
            for (right, b) in witness.annihilator.terms() {
                work.tick(left.len() + 1)?;
                if differentiate && right[coordinate] == 0 {
                    continue;
                }
                work.allocate(left.len() * 4)?;
                let mut powers: Vec<_> = left.iter().zip(right).map(|(x, y)| x + y).collect();
                let mut coefficient = work.multiply(a, b)?;
                if differentiate {
                    powers[coordinate] -= 1;
                    coefficient = work.multiply(
                        &coefficient,
                        &BigRational::from(i64::from(right[coordinate])),
                    )?;
                }
                accumulate(&mut terms, powers, coefficient, work)?;
            }
        }
    }
    if terms != constant(witness.annihilator.generators(), 1, work)?.terms {
        return Err(PolyError::IdentityCheckFailed(
            "coordinate square-free Bezout identity failed".into(),
        ));
    }
    Ok(())
}

fn copy_witness(
    witness: &RadicalCoordinateWitness,
    work: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<RadicalCoordinateWitness, PolyError> {
    work.allocate(witness.nilpotent_quotients.len() * std::mem::size_of::<MultivariatePoly>())?;
    Ok(RadicalCoordinateWitness {
        annihilator: copy_poly(&witness.annihilator, work)?,
        nilpotence_exponent: witness.nilpotence_exponent,
        nilpotent_quotients: witness
            .nilpotent_quotients
            .iter()
            .map(|p| copy_poly(p, work))
            .collect::<Result<_, _>>()?,
        square_free_u: copy_poly(&witness.square_free_u, work)?,
        square_free_v: copy_poly(&witness.square_free_v, work)?,
    })
}

/// Independently establish equality with the radical of the exact supplied
/// ideal. Accepted basis receipts are immutable; all composition links and
/// untrusted polynomial identities are checked again against this request.
pub fn verify_zero_dimensional_radical(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    certificate: &ZeroDimensionalRadicalCertificate,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedZeroDimensionalRadical, PolyError> {
    let mut work = PolynomialWork::new(verifier);
    admit(inputs, generators, &mut work)?;
    let source = &certificate.source_basis;
    let radical = &certificate.radical_basis;
    if source.order() != TermOrder::Lex
        || radical.order() != TermOrder::Lex
        || source.input_basis().len() != inputs.len()
        || source.basis().len() > MAX_BASIS
        || radical.basis().len() > MAX_BASIS
        || source.input_basis() != inputs
    {
        return Err(refused(
            "radical source is not the exact requested Lex ideal",
        ));
    }
    for polynomial in source
        .basis()
        .iter()
        .chain(radical.basis())
        .chain(radical.input_basis())
    {
        validate_poly(polynomial, &mut work)?;
        same_ring(polynomial.generators(), generators)?;
    }
    let coordinate_count = if unit_basis(source) {
        0
    } else {
        generators.len()
    };
    if !unit_basis(source) && (source.basis().is_empty() || !source.is_zero_dimensional()) {
        return Err(refused(
            "radical currently requires a zero-dimensional ideal",
        ));
    }
    if certificate.coordinates.len() != coordinate_count
        || source.basis().len() + coordinate_count > MAX_BASIS
        || radical.input_basis().len() != source.basis().len() + coordinate_count
        || radical.input_basis()[..source.basis().len()] != *source.basis()
    {
        return Err(refused(
            "radical augmented ideal lost an original generator or coordinate",
        ));
    }
    let zero = constant(generators, 0, &mut work)?;
    for (coordinate, witness) in certificate.coordinates.iter().enumerate() {
        coordinate_degree(&witness.annihilator, generators, coordinate, &mut work)?;
        if radical.input_basis()[source.basis().len() + coordinate] != witness.annihilator
            || witness.nilpotent_quotients.len() != source.basis().len()
        {
            return Err(refused(
                "radical coordinate or nilpotence witnesses are not bound to their ideals",
            ));
        }
        verify_square_free(witness, coordinate, &mut work)?;
        let power = reference_power(
            &witness.annihilator,
            coordinate,
            witness.nilpotence_exponent,
            &mut work,
        )?;
        verify_bounded_division(
            &power,
            source.basis(),
            &witness.nilpotent_quotients,
            &zero,
            TermOrder::Lex,
            &mut work,
        )?;
    }
    work.allocate(
        ring_storage(generators)
            + certificate.coordinates.len() * std::mem::size_of::<RadicalCoordinateWitness>(),
    )?;
    let coordinates = certificate
        .coordinates
        .iter()
        .map(|witness| copy_witness(witness, &mut work))
        .collect::<Result<_, _>>()?;
    let result = VerifiedZeroDimensionalRadical {
        generators: generators.to_vec(),
        certificate: ZeroDimensionalRadicalCertificate {
            source_basis: Arc::clone(source),
            radical_basis: Arc::clone(radical),
            coordinates,
        },
    };
    work.tick(1)?;
    Ok(result)
}

fn coordinate_candidate(
    source: &VerifiedGroebnerBasis,
    generators: &[Symbol],
    coordinate: usize,
    generation: &mut PolynomialWork<'_, impl BudgetMeter>,
    verification: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<RadicalCoordinateWitness, PolyError> {
    generation.allocate(ring_storage(generators))?;
    let eliminated: Vec<_> = generators
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != coordinate)
        .map(|(_, variable)| variable.clone())
        .collect();
    let projection = checked_elimination_ideal(
        source.basis(),
        generators,
        &eliminated,
        generation,
        verification,
    )?;
    if projection.basis().len() != 1 {
        return Err(refused(
            "finite coordinate elimination did not produce one annihilator",
        ));
    }
    let univariate = &projection.basis()[0];
    if univariate.generators() != &generators[coordinate..coordinate + 1] {
        return Err(refused("coordinate elimination changed its typed variable"));
    }
    let mut polynomial = constant(generators, 0, generation)?;
    for (power, coefficient) in univariate.terms() {
        generation.allocate(generators.len() * 4)?;
        let mut powers = vec![0; generators.len()];
        powers[coordinate] = power[0];
        let value = generation.clone_value(coefficient)?;
        accumulate(&mut polynomial.terms, powers, value, generation)?;
    }
    let degree = coordinate_degree(&polynomial, generators, coordinate, generation)?;
    let differentiated = derivative(&polynomial, coordinate, generation)?;
    let (gcd, _, _) = bezout(&polynomial, &differentiated, generation)?;
    let (mut quotients, remainder) =
        divide_with_work(&polynomial, &[gcd], TermOrder::Lex, generation)?;
    if !remainder.is_zero() {
        return Err(refused("square-free candidate is not an exact quotient"));
    }
    let annihilator = quotients.remove(0);
    let differentiated = derivative(&annihilator, coordinate, generation)?;
    let (gcd, square_free_u, square_free_v) = bezout(&annihilator, &differentiated, generation)?;
    if !gcd.is_one() {
        return Err(refused("candidate coordinate is not square-free"));
    }
    let mut power = constant(generators, 1, generation)?;
    for nilpotence_exponent in 1..=degree {
        power = multiply_polynomials(&power, &annihilator, generation)?;
        let (nilpotent_quotients, remainder) =
            divide_with_work(&power, source.basis(), TermOrder::Lex, generation)?;
        if remainder.is_zero() {
            return Ok(RadicalCoordinateWitness {
                annihilator,
                nilpotence_exponent,
                nilpotent_quotients,
                square_free_u,
                square_free_v,
            });
        }
    }
    Err(refused(
        "coordinate nilpotence witness search exhausted its degree bound",
    ))
}

/// Reuse a complete checked Lex source basis; no generator search is trusted as
/// proof of radicality. Nested elimination and basis work share the same caps.
pub fn checked_zero_dimensional_radical_from_basis(
    source: Arc<VerifiedGroebnerBasis>,
    generators: &[Symbol],
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedZeroDimensionalRadical, PolyError> {
    let mut generation = PolynomialWork::new(generator);
    let mut verification = PolynomialWork::new(verifier);
    admit(source.input_basis(), generators, &mut generation)?;
    if source.order() != TermOrder::Lex
        || (!unit_basis(&source) && (source.basis().is_empty() || !source.is_zero_dimensional()))
    {
        return Err(refused(
            "radical requires a complete zero-dimensional Lex basis",
        ));
    }
    let count = if unit_basis(&source) {
        0
    } else {
        generators.len()
    };
    if source.basis().len() + count > MAX_BASIS {
        return Err(refused("radical augmented basis exceeds 64 generators"));
    }
    generation.allocate(count * std::mem::size_of::<RadicalCoordinateWitness>())?;
    let mut coordinates = Vec::with_capacity(count);
    for coordinate in 0..count {
        coordinates.push(coordinate_candidate(
            &source,
            generators,
            coordinate,
            &mut generation,
            &mut verification,
        )?);
    }
    generation
        .allocate((source.basis().len() + count) * std::mem::size_of::<MultivariatePoly>())?;
    let mut augmented = source
        .basis()
        .iter()
        .map(|p| copy_poly(p, &mut generation))
        .collect::<Result<Vec<_>, _>>()?;
    for coordinate in &coordinates {
        augmented.push(copy_poly(&coordinate.annihilator, &mut generation)?);
    }
    let radical_basis = checked_groebner_basis(
        &augmented,
        TermOrder::Lex,
        &mut generation,
        &mut verification,
    )?;
    generation.allocate(std::mem::size_of::<VerifiedGroebnerBasis>() + 64)?;
    let certificate = ZeroDimensionalRadicalCertificate {
        source_basis: source,
        radical_basis: Arc::new(radical_basis),
        coordinates,
    };
    let result = verify_zero_dimensional_radical(
        certificate.source_basis.input_basis(),
        generators,
        &certificate,
        &mut verification,
    )?;
    generation.tick(1)?;
    verification.tick(1)?;
    Ok(result)
}

pub fn checked_zero_dimensional_radical(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<VerifiedZeroDimensionalRadical, PolyError> {
    let mut generation = PolynomialWork::new(generator);
    let mut verification = PolynomialWork::new(verifier);
    admit(inputs, generators, &mut generation)?;
    let source =
        checked_groebner_basis(inputs, TermOrder::Lex, &mut generation, &mut verification)?;
    generation.allocate(std::mem::size_of::<VerifiedGroebnerBasis>() + 64)?;
    checked_zero_dimensional_radical_from_basis(
        Arc::new(source),
        generators,
        &mut generation,
        &mut verification,
    )
}

/// Complete, canonical reduced Lex generators of the checked ideal radical.
pub struct CheckedIdealRadical<P> {
    pub(crate) basis: Vec<P>,
    pub(crate) changed: bool,
}

/// Output type of the monomial-only entry point.
pub type CheckedMonomialRadical<P> = CheckedIdealRadical<P>;

impl<P> CheckedIdealRadical<P> {
    pub fn basis(&self) -> &[P] {
        &self.basis
    }

    pub fn changed_ideal(&self) -> bool {
        self.changed
    }
}

/// Generate support-minimal monomials. The verifier works directly with the
/// source exponents, independently of the masks used during generation.
pub(crate) fn monomial_radical_powers<'a, C: 'a>(
    inputs: impl ExactSizeIterator<Item = &'a BTreeMap<Vec<u32>, C>>,
    width: usize,
    generation: &mut PolynomialWork<'_, impl BudgetMeter>,
    verification: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<Option<CheckedIdealRadical<Vec<u32>>>, PolyError> {
    if width > MAX_VARIABLES || inputs.len() > MAX_BASIS {
        return Err(refused(
            "monomial radical exceeds its ring or generator bound",
        ));
    }
    let count = inputs.len();
    generation.allocate(count * std::mem::size_of::<&[u32]>())?;
    generation.allocate(count * std::mem::size_of::<u16>())?;
    let mut originals = Vec::with_capacity(count);
    let mut supports = Vec::with_capacity(count);
    for terms in inputs {
        generation.tick(width + 1)?;
        if terms.len() > 1 {
            return Ok(None);
        }
        if let Some(powers) = terms.keys().next() {
            let mut mask = 0_u16;
            for (axis, &power) in powers.iter().enumerate() {
                if power > 0 {
                    mask |= 1 << axis;
                }
            }
            originals.push(powers.as_slice());
            supports.push(mask);
        }
    }
    generation.tick(supports.len() * supports.len() + 1)?;
    supports.sort_unstable();
    supports.dedup();
    generation.allocate(supports.len() * std::mem::size_of::<Vec<u32>>())?;
    let mut basis: Vec<Vec<u32>> = Vec::with_capacity(supports.len());
    for &mask in &supports {
        generation.tick(supports.len() + width)?;
        if !supports
            .iter()
            .any(|&other| other != mask && other & mask == other)
        {
            generation.allocate(width * std::mem::size_of::<u32>())?;
            basis.push(
                (0..width)
                    .map(|i| u32::from(mask & (1 << i) != 0))
                    .collect(),
            );
        }
    }
    generation.tick(basis.len() * basis.len() * (width + 1) + 1)?;
    basis.sort_unstable_by(|a, b| b.cmp(a));
    let changed = verify_monomial_radical(&originals, &basis, width, verification)?;
    generation.tick(1)?;
    Ok(Some(CheckedIdealRadical { basis, changed }))
}

fn verify_monomial_radical(
    originals: &[&[u32]],
    basis: &[Vec<u32>],
    width: usize,
    verification: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<bool, PolyError> {
    // I ⊆ J. Every source must be a multiple of an output generator.
    for &source in originals {
        verification.tick((basis.len() + 1) * (width + 1))?;
        if !basis.iter().any(|candidate| divides(candidate, source)) {
            return Err(refused("monomial radical omits an input"));
        }
    }

    let mut changed = false;
    for (index, candidate) in basis.iter().enumerate() {
        verification.tick((basis.len() + 2 * originals.len() + 3) * (width + 1))?;
        // A square-free monomial ideal is radical. Minimality and descending
        // Lex order establish that its monic output is the reduced basis.
        if candidate.len() != width
            || candidate.iter().any(|&e| e > 1)
            || (index > 0 && basis[index - 1] <= *candidate)
            || basis
                .iter()
                .enumerate()
                .any(|(j, m)| j != index && divides(m, candidate))
        {
            return Err(refused("invalid reduced square-free monomial basis"));
        }
        // J ⊆ radical(I). A power of this candidate is a multiple of an
        // original generator exactly when it includes that generator's support.
        if !originals.iter().any(|source| {
            source
                .iter()
                .zip(candidate)
                .all(|(&e, &c)| e == 0 || c == 1)
        }) {
            return Err(refused("monomial radical lacks a source power witness"));
        }
        changed |= !originals.iter().any(|source| divides(source, candidate));
    }
    verification.tick(1)?;
    Ok(changed)
}

/// Compute the radical of any ideal presented by monomials over QQ, including
/// the zero ideal in positive dimension. Nonmonomial sources yield None after
/// admission, allowing the caller to use the general zero-dimensional kernel.
pub fn checked_monomial_radical(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<Option<CheckedIdealRadical<MultivariatePoly>>, PolyError> {
    let mut generation = PolynomialWork::new(generator);
    let mut verification = PolynomialWork::new(verifier);
    admit_sources(inputs, generators, &mut generation)?;
    let Some(powers) = monomial_radical_powers(
        inputs.iter().map(MultivariatePoly::terms),
        generators.len(),
        &mut generation,
        &mut verification,
    )?
    else {
        return Ok(None);
    };
    generation.allocate(powers.basis.len() * std::mem::size_of::<MultivariatePoly>())?;
    let mut basis = Vec::with_capacity(powers.basis.len());
    for monomial in powers.basis {
        generation.allocate(ring_storage(generators) + 256)?;
        let mut polynomial = MultivariatePoly::zero(generators.to_vec());
        polynomial.terms.insert(monomial, BigRational::one());
        basis.push(polynomial);
    }
    generation.tick(1)?;
    verification.tick(1)?;
    Ok(Some(CheckedIdealRadical {
        basis,
        changed: powers.changed,
    }))
}

pub(crate) struct LexInitialIdeal {
    pub(crate) square_free: bool,
    pub(crate) finite: bool,
}

/// For a checked Lex basis, the last exponent vector in each BTreeMap is the
/// leading monomial. If the leading ideal is square-free, the ideal is radical:
/// a nonzero normal form r outside I has LM(r) outside in(I), so LM(r)^n is
/// outside in(I) for every positive n. Consequently no power of r lies in I.
pub(crate) fn lex_initial_ideal<'a, C: 'a>(
    inputs: impl Iterator<Item = &'a BTreeMap<Vec<u32>, C>>,
    width: usize,
    verification: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<LexInitialIdeal, PolyError> {
    if width > MAX_VARIABLES {
        return Err(refused("initial ideal exceeds its variable bound"));
    }
    let mut pure_power = [false; MAX_VARIABLES];
    let mut unit = false;
    let mut square_free = true;
    for polynomial in inputs {
        verification.tick(polynomial.len() + 2 * width + 1)?;
        let (head, _) = polynomial
            .last_key_value()
            .ok_or_else(|| refused("zero polynomial in a reduced Groebner basis"))?;
        if head.len() != width {
            return Err(refused("initial monomial has the wrong ring width"));
        }
        square_free &= head.iter().all(|&power| power <= 1);
        let mut axes = head.iter().enumerate().filter(|&(_, power)| *power != 0);
        match (axes.next(), axes.next()) {
            (None, _) => unit = true,
            (Some((axis, _)), None) => pure_power[axis] = true,
            _ => {}
        }
    }
    verification.tick(width + 1)?;
    Ok(LexInitialIdeal {
        square_free,
        finite: unit || pure_power[..width].iter().all(|&pure| pure),
    })
}

fn finish_radical(
    polynomials: &[MultivariatePoly],
    changed: bool,
    generation: &mut PolynomialWork<'_, impl BudgetMeter>,
    verification: &mut PolynomialWork<'_, impl BudgetMeter>,
) -> Result<CheckedIdealRadical<MultivariatePoly>, PolyError> {
    generation.allocate(polynomials.len() * size_of::<MultivariatePoly>())?;
    let basis = polynomials
        .iter()
        .map(|p| copy_poly(p, generation))
        .collect::<Result<Vec<_>, _>>()?;
    generation.tick(1)?;
    verification.tick(1)?;
    Ok(CheckedIdealRadical { basis, changed })
}

/// Compute checked radicals of principal and monomial ideals, finite quotients,
/// and ideals certified by a square-free initial ideal. Nonmonomial sources
/// are normalized through a checked Lex basis before choosing the method.
pub fn checked_ideal_radical(
    inputs: &[MultivariatePoly],
    generators: &[Symbol],
    generator: &mut impl BudgetMeter,
    verifier: &mut impl BudgetMeter,
) -> Result<CheckedIdealRadical<MultivariatePoly>, PolyError> {
    let mut generation = PolynomialWork::new(generator);
    let mut verification = PolynomialWork::new(verifier);
    if let Some(monomial) =
        checked_monomial_radical(inputs, generators, &mut generation, &mut verification)?
    {
        return Ok(monomial);
    }
    let source =
        checked_groebner_basis(inputs, TermOrder::Lex, &mut generation, &mut verification)?;
    // Different source polynomials can cancel to give a monomial ideal.
    if let Some(monomial) = checked_monomial_radical(
        source.basis(),
        generators,
        &mut generation,
        &mut verification,
    )? {
        return Ok(monomial);
    }
    if let [principal] = source.basis() {
        let decomposition =
            crate::checked_multivariate_square_free(principal, &mut generation, &mut verification)?;
        let (_, factors, part) = decomposition.into_parts();
        generation.tick(factors.len())?;
        let changed = factors.iter().any(|factor| factor.multiplicity > 1);
        generation.allocate(size_of::<MultivariatePoly>())?;
        verification.tick(1)?;
        return Ok(CheckedIdealRadical {
            basis: vec![part],
            changed,
        });
    }

    let initial = lex_initial_ideal(
        source.basis().iter().map(MultivariatePoly::terms),
        generators.len(),
        &mut verification,
    )?;
    if initial.square_free {
        return finish_radical(source.basis(), false, &mut generation, &mut verification);
    }
    if !initial.finite {
        // Each generator is divisible by its square-free part, and divides
        // a power of that part. Replacing all generators preserves the radical.
        // At most one such pass and one new checked basis are attempted.
        generation.allocate(source.basis().len() * size_of::<MultivariatePoly>())?;
        let mut parts = Vec::with_capacity(source.basis().len());
        let mut repeated = false;
        for polynomial in source.basis() {
            let decomposition = crate::checked_multivariate_square_free(
                polynomial,
                &mut generation,
                &mut verification,
            )?;
            let (_, factors, part) = decomposition.into_parts();
            generation.tick(factors.len())?;
            repeated |= factors.iter().any(|factor| factor.multiplicity > 1);
            parts.push(part);
        }
        if repeated {
            let reduced = checked_groebner_basis(
                &parts,
                TermOrder::Lex,
                &mut generation,
                &mut verification,
            )?;
            let initial = lex_initial_ideal(
                reduced.basis().iter().map(MultivariatePoly::terms),
                generators.len(),
                &mut verification,
            )?;
            if initial.square_free {
                let changed = reduced.basis() != source.basis();
                return finish_radical(
                    reduced.basis(),
                    changed,
                    &mut generation,
                    &mut verification,
                );
            }
        }
        return Err(refused(
            "positive-dimensional radical lacks a square-free initial ideal certificate",
        ));
    }

    generation.allocate(size_of::<VerifiedGroebnerBasis>() + 64)?;
    let radical = checked_zero_dimensional_radical_from_basis(
        Arc::new(source),
        generators,
        &mut generation,
        &mut verification,
    )?;
    finish_radical(
        radical.basis().basis(),
        radical.changed_ideal(),
        &mut generation,
        &mut verification,
    )
}

#[cfg(test)]
mod monomial_tests {
    use super::*;
    use fsym_budget::Unbounded;

    #[test]
    fn verifier_rejects_missing_added_nonsquarefree_and_nonminimal_generators() {
        let source: &[&[u32]] = &[&[2, 1, 0], &[0, 3, 2]];
        let xy = vec![1, 1, 0];
        let yz = vec![0, 1, 1];
        let mut meter = Unbounded;
        let mut work = PolynomialWork::new(&mut meter);
        assert!(verify_monomial_radical(source, &[xy.clone(), yz.clone()], 3, &mut work).unwrap());
        for wrong in [
            vec![xy.clone()],
            vec![vec![0, 1, 0]],
            vec![vec![2, 1, 0], yz.clone()],
            vec![vec![1, 1, 1], xy.clone(), yz.clone()],
            vec![yz, xy],
        ] {
            assert!(verify_monomial_radical(source, &wrong, 3, &mut work).is_err());
        }
    }
}
