//! Compatibility façade for the WS03 exact-arithmetic ownership crates.
//!
//! Integer value operations are owned by `fsym-bigint`; modular arithmetic,
//! CRT, rational reconstruction support, and deterministic prime primitives
//! are owned by `fsym-modular`. Existing `fsym_core::arith` callers retain
//! one stable import surface while the L1 crates remain independently usable.

#![forbid(unsafe_code)]

pub use fsym_bigint::{
    BigInt, LIMB_BITS, NonZeroBigInt, Strategy as MulStrategy, exact_div, extended_gcd, gcd,
    limb_count_u64, metered_div_rem, metered_div_rem_nonzero, metered_exact_div,
    metered_extended_gcd, metered_gcd, metered_greatest_perfect_power_up_to,
    metered_multiply as metered_mul, metered_nth_root_floor, metered_sqrt_floor, metered_subtract,
    multiply, multiply_with_strategy as mul_with_strategy, select_strategy,
};
pub use fsym_modular::{
    PrimeStream, PrimeStreamError, crt, crt_coprime_slices, crt_pair, is_probable_prime,
    jacobi_symbol, legendre_symbol, metered_crt, metered_crt_pair, metered_is_probable_prime,
    metered_jacobi_symbol, metered_legendre_symbol, metered_mod_inverse,
    metered_rational_reconstruct, mod_inverse, rational_reconstruct,
};
pub use fsym_rational::RationalArithmeticError;
