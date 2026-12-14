//! # fsym-proof-kernel
//!
//! Small, trusted proof kernel and derivation checker for FrankenSymPy (WS06).
//!
//! Layer: L2 (claims and proof kernel).
//! Per `docs/CRATE_ARCHITECTURE_AND_DEPENDENCIES.md` §6.8, this crate contains
//! the small trusted proof-term checker:
//! - Equality, symmetry, transitivity, and congruence;
//! - Immutable assumptions context checking and side-condition verification;
//! - Capture-safe substitution;
//! - Definitional reductions and arithmetic evaluations;
//! - Certificate lemma verification with typed certificate payloads and trusted family dispatcher;
//! - Independent, stateless derivation tree verification.

#![forbid(unsafe_code)]

pub mod capsule;
pub mod claim;
pub mod elementary_rational_definite;
pub mod exponential_tail;
pub mod groebner;
pub mod hermitian_inertia;
pub mod integer_hermite;
pub mod integer_linear_system;
pub mod integer_lll;
pub mod integer_modular_inverse;
pub mod integer_modular_system;
pub mod integer_normal_form;
pub mod kernel;
pub mod linear_system;
pub mod merge;
pub mod mutation;
pub mod rational_compactification;
pub mod rational_definite;
pub mod rational_inertia;
pub mod rational_integral;
pub mod rational_limit;
pub mod rational_product;
pub mod rational_sum;
pub mod rule;
pub mod sparse_determinant;
pub mod sparse_pseudoinverse;
pub mod sparse_rref;

pub use capsule::{
    CAPSULE_SCHEMA_VERSION, Capsule, CapsuleError, CapsuleObject, CapsuleVerdict, DEFAULT_FUEL,
    PolyDomain, PolyIdentityClaim, PolyObject, verify_capsule,
};
pub use claim::{Claim, ClaimKind};
pub use kernel::{
    DerivationStep, DerivationTree, KernelError, MAX_DERIVATION_STEPS, ProofKernel,
    claim_verification_units, derivation_steps_verification_units, derivation_verification_units,
    expression_verification_units, verify_derivation_independent,
};
pub use merge::{
    MERGE_COMMITMENT_DOMAIN, MergeCertError, MergePolicy, MergeWitness, SemanticMergeCertificate,
    WORKSPACE_STATE_ROOT_DOMAIN, WitnessKind, ZERO_DIGEST, merge_commitment, symbol_digest,
    verify_merge_certificate, workspace_state_root,
};
pub use rule::{CertificatePayload, ProofRule, StepId};

pub use groebner::{
    GroebnerBasisWitness, GroebnerSPairWitness, GroebnerTermOrder, GroebnerVerificationError,
    GroebnerVerificationReceipt, SparseRationalPolynomial, SparseRationalTerm,
    verify_groebner_basis_witness,
};
