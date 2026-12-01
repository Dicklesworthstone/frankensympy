//! Produce both metered native candidates for the campaign's submitted monic ZZ sextic.
#![forbid(unsafe_code)]

use fsym_budget::{Budget, BudgetLimits};
use fsym_core::{BigInt, BigRational, Symbol};
use fsym_polys::factorization::{metered_complete_factorization, metered_kronecker_factorization};
use fsym_polys::univariate::UnivariatePoly;
use serde_json::{Value, json};
use std::error::Error;

fn integer(value: &BigRational) -> Result<i64, &'static str> {
    if !value.is_integer() {
        return Err("expected a ZZ factor coefficient");
    }
    value
        .numer()
        .to_i64()
        .ok_or("factor coefficient exceeds i64")
}

fn candidate(
    scale: &BigRational,
    factors: impl Iterator<Item = (UnivariatePoly, usize)>,
) -> Result<Value, &'static str> {
    let mut entries = Vec::new();
    for (factor, multiplicity) in factors {
        let coefficients = factor
            .coeffs
            .iter()
            .map(integer)
            .collect::<Result<Vec<_>, _>>()?;
        entries.push(json!({"coefficients": coefficients, "multiplicity": multiplicity}));
    }
    Ok(json!({"unit": integer(scale)?, "factors": entries}))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let raw = args
        .next()
        .ok_or("expected a dense ascending coefficient array")?;
    if args.next().is_some() || raw.len() > 128 {
        return Err("expected one bounded sextic input".into());
    }
    let coefficients: [i16; 7] = serde_json::from_str(&raw)?;
    if coefficients[6] != 1 {
        return Err("expected a monic ZZ sextic".into());
    }
    let poly = UnivariatePoly::new(
        Symbol::new("x0"),
        coefficients
            .into_iter()
            .map(|c| BigRational::from_integer(BigInt::from(i64::from(c))))
            .collect(),
    );
    let mut budget = Budget::new(BudgetLimits::uniform(1 << 29, 0));
    let modular = metered_complete_factorization(&poly, &mut budget)?;
    let kronecker = metered_kronecker_factorization(&poly, &mut budget)?;
    println!(
        "{}",
        json!({
            "berlekamp_hensel_zassenhaus": candidate(&modular.scale, modular.factors.into_iter().map(|f| (f.poly, f.multiplicity)))?,
            "kronecker_divisor_search": candidate(&kronecker.scale, kronecker.factors.into_iter().map(|f| (f.poly, f.multiplicity)))?,
        })
    );
    Ok(())
}
