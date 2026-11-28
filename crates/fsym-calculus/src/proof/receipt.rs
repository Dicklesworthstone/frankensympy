//! Transport of the exact differentiation statement, including operand order,
//! same-name atoms and the coordinate even when absent from the source.

use crate::compile::NumericalDerivativeMeter;
use fsym_budget::Unbounded;
use fsym_core::root_certificate::artifact::{
    JsonNesting, MAX_CERTIFICATION_NAME_BYTES, MAX_ROOT_CERTIFICATE_BYTES, check_source_expression,
    encode,
};
use fsym_core::{Expr, Symbol};

/// Encode a bounded statement before generating or replaying its derivative.
pub fn encode_diff_statement(source: &Expr, variable: &Symbol) -> Result<String, String> {
    let mut caller = Unbounded;
    let mut meter = NumericalDerivativeMeter::new(&mut caller);
    check_source_expression(source, &mut meter).map_err(|error| error.to_string())?;
    if variable.name.len() > MAX_CERTIFICATION_NAME_BYTES {
        return Err("derivative coordinate exceeds name limit".into());
    }
    // The product rule can produce quadratic work even for a shallow source.
    crate::sparse_jacobian::charge_derivative_kernel(source, &mut meter)
        .map_err(|error| error.to_string())?;
    let encoded = encode(&(source, variable), &mut meter).map_err(|error| error.to_string())?;
    String::from_utf8(encoded).map_err(|error| error.to_string())
}

pub fn decode_diff_statement(encoded: &str) -> Result<(Expr, Symbol), String> {
    if encoded.len() > MAX_ROOT_CERTIFICATE_BYTES {
        return Err("derivative statement exceeds byte limit".into());
    }
    JsonNesting::default()
        .scan(encoded.as_bytes())
        .map_err(|error| error.to_string())?;
    let mut caller = Unbounded;
    crate::program_artifact::preflight_diff_statement(
        encoded,
        &mut NumericalDerivativeMeter::new(&mut caller),
    )
    .map_err(|error| error.to_string())?;
    let (source, coordinate): (Expr, Symbol) =
        serde_json::from_str(encoded).map_err(|_| "invalid typed derivative statement")?;
    if encode_diff_statement(&source, &coordinate)? != encoded {
        return Err("noncanonical typed derivative statement".into());
    }
    Ok((source, coordinate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof::{classify_diff_rule, verified_diff, verify_diff_receipt};
    use fsym_core::SymbolIdentity;

    #[test]
    fn ordered_typed_terms_survive_wire_replay_without_reparsing_printed_text() {
        let plain = Symbol::new("x");
        let typed = Symbol::with_identity("x", SymbolIdentity::from_assumptions_digest([42; 32]));
        let expr = Expr::Add(vec![
            Expr::Sym(typed.clone()).pow(Expr::from_i64(2)),
            Expr::Sym(plain),
            Expr::from_i64(-1),
        ]);
        let encoded = encode_diff_statement(&expr, &typed).unwrap();
        let (source, variable) = decode_diff_statement(&encoded).unwrap();
        assert_eq!((&source, &variable), (&expr, &typed));
        let (derivative, _) = verified_diff(&expr, &typed);
        let text = derivative.to_string();
        let rule = classify_diff_rule(&expr, &typed);
        assert!(verify_diff_receipt(&source, &variable, rule, &text, &text).is_ok());
        assert!(verify_diff_receipt(&source, &Symbol::new("x"), rule, &text, &text).is_err());
    }

    #[test]
    fn rejects_noncanonical_oversized_deep_and_quadratic_statements() {
        let x = Symbol::new("x");
        let encoded = encode_diff_statement(&Expr::Sym(x.clone()), &x).unwrap();
        assert!(decode_diff_statement(&format!(" {encoded}")).is_err());
        assert!(decode_diff_statement(&" ".repeat(MAX_ROOT_CERTIFICATE_BYTES + 1)).is_err());
        assert!(decode_diff_statement(&"[".repeat(128)).is_err());
        let wide_product = Expr::Mul(vec![Expr::Sym(x.clone()); 1024]);
        assert!(encode_diff_statement(&wide_product, &x).is_err());
    }
}
