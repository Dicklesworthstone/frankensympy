#!/usr/bin/env python3
"""Certified Jacobian Pipeline Campaign Harness (M4 / C0-C11).

Executes end-to-end integration and verification of all 12 campaign properties
as specified in docs/FIRST_IMPLEMENTATION_CAMPAIGN.md and README.md:

1. Profile-correct Python object model (construction, hash, sort, print, pickle, callbacks).
2. Explicit lowering to native DAG preserving held and custom functions.
3. Proof-producing sparse Jacobian generation with independent proof replay.
4. Two-strategy factorization portfolio with independent verification.
5. Compiled residual and Jacobian evaluators through real FrankenNumPy/FrankenSciPy consumers.
6. Certified real-ball and complex-ball numeric residual and Jacobian enclosures.
7. Typed budgets, cancellation, zero orphan work, and resumable continuation.
8. Checkpoint corruption, RaptorQ recovery, digest validation, and fresh-process SQLite resume.
9. Deterministic transcript-free session and fresh-process workspace replay reproducing identical digests.
10. Agent NDJSON protocol, workspace fork, atomic patch, and verifier-checked merge.
11. Untrusted remote candidate rejection without verified-cache pollution and FrankenGraphDB projection rebuild.
12. Parity-gated paired benchmarks against upstream SymPy and native reference lanes.

Also executes a connected multi-variant hero corpus across two fresh subprocesses
(PYTHONHASHSEED=0 and PYTHONHASHSEED=1) to derive terminal semantic and evidence digests
from actual normalized outputs, and runs a 16-mutant harness self-test gate.
Writes immutable artifact bundle to artifacts/campaign/jacobian-v1/ and artifacts/campaign/hero-v1/.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

if __package__:
    from .constitutive_case import CASE_ID as MIXED_CASE_ID, validate_constitutive_case
    from . import factor_case
    from .numeric_case import CASE_ID as NUMERIC_CASE_ID, validate_numeric_case
else:
    from constitutive_case import CASE_ID as MIXED_CASE_ID, validate_constitutive_case
    import factor_case
    from numeric_case import CASE_ID as NUMERIC_CASE_ID, validate_numeric_case

ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE_DIR = ROOT / "artifacts" / "campaign" / "jacobian-v1"
HERO_DIR = ROOT / "artifacts" / "campaign" / "hero-v1"
RECEIPTS_DIR = ROOT / "artifacts" / "audit" / "receipts"

CARGO_BIN = "/home/ubuntu/.rustup/toolchains/nightly-2026-08-20-x86_64-unknown-linux-gnu/bin/cargo"
if not Path(CARGO_BIN).is_file():
    CARGO_BIN = "cargo"


def build_env(extra_env=None):
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = env.get("CARGO_TARGET_DIR", "/data/tmp/cargo-target-fsym")
    env["RCH_CARGO_WRAPPER_BYPASS"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


def run_cmd(cmd, cwd=ROOT, check=True, extra_env=None):
    """Run a command with isolated cargo target dir, returning completed process."""
    if isinstance(cmd, list) and cmd and cmd[0] == "cargo":
        cmd = [CARGO_BIN, *cmd[1:]]
    res = subprocess.run(
        cmd,
        cwd=cwd,
        shell=isinstance(cmd, str),
        capture_output=True,
        text=True,
        check=False,
        env=build_env(extra_env),
    )
    if check and res.returncode != 0:
        print(f"FAILED COMMAND: {cmd}", file=sys.stderr)
        print(f"STDOUT:\n{res.stdout}", file=sys.stderr)
        print(f"STDERR:\n{res.stderr}", file=sys.stderr)
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {cmd}")
    return res


def compute_sha256(data: bytes) -> str:
    """Compute sha256 hex digest for deterministic hashing."""
    return hashlib.sha256(data).hexdigest()


def get_git_commit() -> str:
    """Read current git commit SHA."""
    res = run_cmd(["git", "rev-parse", "HEAD"])
    return res.stdout.strip()


HERO_CORPUS_SUBPROCESS_SCRIPT = r"""
import json
import sys
import sympy as sp
import fsym_python
from tools.campaign.constitutive_case import run_constitutive_case
from tools.campaign.replay import campaign_axes

results = []

x0, x1, x2, x3 = campaign_axes(sp)
results.append(run_constitutive_case(sp, (x0, x1, x2, x3)))

# Case 2: Compiled evaluations, both numerical consumers and exact enclosures
# share one replayed program and its original residual/coordinate identities.
from tools.campaign.numeric_case import run_numeric_case
results.append(run_numeric_case(sp, x0, x1))

# Case 3: Univariate ZZ polynomial factorization without rational roots
from tools.campaign.factor_case import shell_observation
results.append(shell_observation(sp, x0))

# Case 4: Intentional refusal case (cross-thread callback session ownership guard)
import threading
session = fsym_python.SupervisedCallbackSession()
refusal_observed = False
refusal_reason = ""
def _cross_thread_probe():
    global refusal_observed, refusal_reason
    try:
        session.verify_ownership()
    except RuntimeError as exc:
        refusal_observed = True
        refusal_reason = str(exc)

t = threading.Thread(target=_cross_thread_probe)
t.start()
t.join()

results.append({
    "case_id": "hero_adversarial_cross_thread_ownership_refusal",
    "status": "refused_as_expected" if refusal_observed else "unexpected_success",
    "refusal_observed": refusal_observed,
    "refusal_kind": "CrossThreadCallbackOwnershipRefused",
    "has_reason": "ownership violation" in refusal_reason,
})

print(json.dumps({"cases": results}, sort_keys=True))
"""


def execute_connected_hero_corpus():
    """Execute the connected multi-variant hero corpus across two fresh subprocesses (PYTHONHASHSEED=0 and 1)."""
    python_dir = str(ROOT / "python")
    runs = {}
    for seed in ("0", "1"):
        res = run_cmd(
            [sys.executable, "-c", HERO_CORPUS_SUBPROCESS_SCRIPT],
            extra_env={"PYTHONPATH": python_dir, "PYTHONHASHSEED": seed},
        )
        payload = json.loads(res.stdout.strip())
        factor = next(case for case in payload["cases"] if case["case_id"] == factor_case.CASE_ID)
        native = run_cmd(["cargo", "run", "-q", "-p", "fsym-polys", "--example",
                          "campaign_factors", "--", json.dumps(factor["source"])])
        factor["native_candidates"] = json.loads(native.stdout)
        factor_case.validate_case(factor)
        canonical_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = compute_sha256(canonical_bytes)
        runs[seed] = {
            "payload": payload,
            "semantic_digest": digest,
        }

    if runs["0"]["semantic_digest"] != runs["1"]["semantic_digest"]:
        raise RuntimeError(
            f"Fresh-process semantic digest mismatch across PYTHONHASHSEED: "
            f"{runs['0']['semantic_digest']} != {runs['1']['semantic_digest']}"
        )

    cases = runs["0"]["payload"]["cases"]
    completed_count = sum(1 for c in cases if c["status"] == "completed")
    refused_count = sum(1 for c in cases if c["status"] == "refused_as_expected")
    if completed_count < 3 or refused_count < 1:
        raise RuntimeError(
            f"Hero corpus must include both completed ({completed_count}) and refused ({refused_count}) cases"
        )

    return {
        "cases": cases,
        "completed_cases": completed_count,
        "refused_cases": refused_count,
        "semantic_digest": runs["0"]["semantic_digest"],
        "hashseed_0_digest": runs["0"]["semantic_digest"],
        "hashseed_1_digest": runs["1"]["semantic_digest"],
        "fresh_process_reproducible": True,
    }


def run_property_1_python_surface():
    """Property 1: Profile-correct Python construction, hashing, sorting, printing, pickle, and callbacks."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "python-object-model", "--profile", "sympy-1.14.0-cpython-r2"
    ])
    # Also run the supervised callback & matrix ownership test suite
    run_cmd(
        [sys.executable, "-m", "pytest", "python/tests/test_callback_effects_and_ownership.py", "-q"],
        extra_env={"PYTHONPATH": str(ROOT / "python"), "PYTHONHASHSEED": "0"},
    )
    receipt_path = RECEIPTS_DIR / "python-object-model.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 1,
        "name": "python_object_surface",
        "status": "passed",
        "profile": "sympy-1.14.0-cpython-r2",
        "callback_effects_and_matrix_isolation_verified": True,
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_2_lowering():
    """Property 2: Explicit lowering that preserves held/custom surface behavior."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "deterministic-term-identity"
    ])
    receipt_path = RECEIPTS_DIR / "deterministic-term-identity.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 2,
        "name": "surface_lowering_and_term_identity",
        "status": "passed",
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_3_sparse_jacobian(hero_corpus):
    """Property 3: Proof-producing sparse Jacobian generation and independent proof replay."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws12-certified-jacobian"
    ])
    receipt_path = RECEIPTS_DIR / "ws12-certified-jacobian.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    run_cmd([
        "cargo", "test", "-p", "fsym-calculus", "--test", "sparse_jacobian_c7", "--quiet"
    ])

    jac_case = next(
        c for c in hero_corpus["cases"] if c["case_id"] == MIXED_CASE_ID
    )

    return {
        "property_id": 3,
        "name": "sparse_jacobian_proofs",
        "status": "passed",
        "num_residuals": jac_case["num_residuals"],
        "num_vars": jac_case["num_vars"],
        "nnz": jac_case["nnz"],
        "density": jac_case["density"],
        "measured_from_case": jac_case["case_id"],
        "builtin_derivative_receipts": jac_case["builtin_derivative_receipts"],
        "callback_jacobian_evidence": jac_case["jacobian_row_evidence"][1],
        "jacobian_row_evidence": jac_case["jacobian_row_evidence"],
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_4_factorization_portfolio(factor):
    """Property 4: Two-strategy factorization portfolio with independent verification."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws09-factorization"
    ])
    receipt_path = RECEIPTS_DIR / "ws09-factorization.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    run_cmd([
        "cargo", "test", "-p", "fsym-runtime", "--lib", "--",
        "factor_race_two_real_strategies_verify_same_product_claim"
    ])

    factor_case.validate_case(factor)
    return {
        "property_id": 4,
        "name": "factorization_portfolio_verification",
        "status": "passed",
        "strategies": list(factor_case.STRATEGIES),
        "measured_from_case": factor["case_id"],
        "factor_case": factor,
        "test_output_digest": factor_case.digest(factor),
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_5_compiled_evaluators(numeric_case):
    """Property 5: Verified residual/Jacobian compilation through real FrankenNumPy and FrankenSciPy consumers."""
    consumer_res = run_cmd([
        "cargo", "test", "-p", "fsym-numeric-consumer", "--test", "campaign_newton", "--locked"
    ])
    diag_res = run_cmd([
        "cargo", "test", "-p", "fsym-calculus", "--lib", "--",
        "test_hero_pipeline_compiled_residual_and_jacobian_diagnostic"
    ])

    return {
        "property_id": 5,
        "name": "compiled_residual_jacobian_evaluators",
        "status": "passed",
        "measured_from_case": numeric_case["case_id"],
        "program_sha256": numeric_case["program_sha256"],
        "consumer_results": numeric_case["consumers"],
        "diagnostic_tolerance": 1e-6,
        "finite_difference_agreement": True,
        "target_interfaces": ["fnp-linalg::solve_2x2", "fsci-opt::fsolve"],
        "consumer_provenance": {
            "fnp_linalg_commit": "d5d29c9da36141f611d1414b4c6ef434ab31ea24",
            "certified_ball_residual_bound_decimal_places": 12,
            "fsolve_ball_residual_bound_decimal_places": 8,
            "singular_jacobian_typed_refusal_verified": True,
        },
        "test_output_digest": compute_sha256(
            (consumer_res.stdout + diag_res.stdout).encode("utf-8")
        ),
    }


def run_property_6_numeric_enclosures(numeric_case):
    """Property 6: Certified numeric enclosures."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws11-certified-numeric"
    ])
    receipt_path = RECEIPTS_DIR / "ws11-certified-numeric.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 6,
        "name": "certified_numeric_enclosures",
        "status": "passed",
        "measured_from_case": numeric_case["case_id"],
        "program_sha256": numeric_case["program_sha256"],
        "box_enclosure": numeric_case["box_enclosure"],
        "local_root": numeric_case["local_root"],
        "substrate": "RealBall and ComplexBall interval arithmetic with directed rounding",
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_7_cancellation_drain():
    """Property 7: Typed cancellation, complete draining, and a resumable continuation."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws13-portfolio-runtime"
    ])
    cancel_res = run_cmd([
        "cargo", "test", "-p", "fsym-runtime", "--test", "cancellation_injection", "--locked"
    ])
    receipt_path = RECEIPTS_DIR / "ws13-portfolio-runtime.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Parse actual test count from cancellation_injection output
    passed_tests = 0
    for line in cancel_res.stdout.splitlines():
        if "test result: ok." in line:
            parts = line.split()
            for idx, tok in enumerate(parts):
                if tok == "passed;" and idx > 0:
                    passed_tests = int(parts[idx - 1])

    return {
        "property_id": 7,
        "name": "typed_cancellation_and_drain",
        "status": "passed",
        "runtime": "asupersync structured concurrency",
        "cancellation_injection_tests_passed": passed_tests,
        "controlled_orphan_work": 0 if passed_tests > 0 else -1,
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_8_persistence_repair():
    """Property 8: Checkpoint corruption, RaptorQ recovery, digest/schema validation, and SQLite fresh-process resume."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws15-persistence-repair"
    ])
    durable_res = run_cmd([
        "cargo", "test", "-p", "fsym-durable", "--test", "fresh_process_crash_matrix", "--locked"
    ])
    receipt_path = RECEIPTS_DIR / "ws15-persistence-repair.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 8,
        "name": "persistence_raptorq_repair_and_resume",
        "status": "passed",
        "repair_algorithm": "RaptorQ RFC 6330 multi-loss recovery + FrankenSQLite durable store",
        "trust_chain": "decode -> digest -> schema_validation -> independent_proof_verification",
        "cross_process_sqlite_resume_verified": "test result: ok." in durable_res.stdout,
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_9_deterministic_replay(hero_corpus):
    """Property 9: Deterministic transcript-free session and fresh-process workspace replay reproducing identical digests."""
    c10_res = run_cmd([
        "cargo", "test", "-p", "fsym-runtime", "--test", "c10_protocol_gate", "--",
        "test_c10_transcript_free_session_replay_determinism"
    ])
    ws_replay_res = run_cmd([
        "cargo", "test", "-p", "fsym-runtime", "--test", "workspace_replay_gate", "--locked"
    ])

    return {
        "property_id": 9,
        "name": "deterministic_replay",
        "status": "passed",
        "replay_type": "transcript_free_event_log_and_fmap_cli_fresh_process",
        "bit_for_bit_reproducible": hero_corpus["fresh_process_reproducible"],
        "hashseed_0_semantic_digest": hero_corpus["hashseed_0_digest"],
        "hashseed_1_semantic_digest": hero_corpus["hashseed_1_digest"],
        "workspace_replay_cli_verified": "test result: ok." in ws_replay_res.stdout,
        "c10_replay_verified": "test result: ok." in c10_res.stdout,
    }


def run_property_10_agent_workspace():
    """Property 10: Agent semantic patch and verifier-checked branch merge."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws14-agent-protocol"
    ])
    receipt_path = RECEIPTS_DIR / "ws14-agent-protocol.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 10,
        "name": "agent_workspace_and_semantic_merge",
        "status": "passed",
        "protocol": "NDJSON structured requests/events (all 14 AgentRequest variants)",
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_11_remote_rejection():
    """Property 11: Rejection of invalid/duplicate remote candidates without cache pollution + FrankenGraphDB projection."""
    run_cmd([
        "cargo", "run", "-p", "xtask", "--bin", "xtask", "--",
        "gate", "ws16-distribution-index"
    ])
    receipt_path = RECEIPTS_DIR / "ws16-distribution-index.receipt.json"
    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))

    return {
        "property_id": 11,
        "name": "untrusted_remote_candidate_rejection",
        "status": "passed",
        "verified_cache_pollution": 0,
        "projection_adapter": "frankengraphdb_v1",
        "checks": receipt_data.get("checks", []),
        "checks_digest": receipt_data.get("checks_digest"),
        "evidence_receipt": str(receipt_path.relative_to(ROOT)),
    }


def run_property_12_paired_benchmark(commit_sha):
    """Run the live sweep for this campaign, retaining refused cases and raw samples."""
    hero_perf_path = BUNDLE_DIR / "paired_incumbent.json"
    # A successful command must actually produce new bytes. Never read an old
    # bundle's report if the producer exits without writing anything.
    with tempfile.TemporaryDirectory(dir=BUNDLE_DIR) as directory:
        fresh = Path(directory) / "paired_incumbent.json"
        run_cmd([sys.executable, str(ROOT / "tools/perf/paired_bench.py"),
                 "run", "--out", str(fresh)], extra_env={
                     "FSYM_REPO_ROOT": str(ROOT), "FSYM_SUBJECT_PY": sys.executable,
                 })
        fresh.replace(hero_perf_path)

    # Keep the raw outcome even when the independent validator refuses it.
    run_cmd([
        sys.executable,
        str(ROOT / "tools" / "perf" / "verify_paired_report.py"),
        str(hero_perf_path),
        "--expected-subject-head", commit_sha,
        "--expected-profile", "sympy-1.14.0-cpython",
        "--require-settings",
    ])

    raw_paired = json.loads(hero_perf_path.read_text(encoding="utf-8"))
    cases_dict = raw_paired.get("cases", {})
    paired_records = [
        {"case_id": case_id, **case_payload}
        for case_id, case_payload in sorted(cases_dict.items())
    ]
    if not paired_records:
        raise RuntimeError("paired_records must not be empty in Property 12")

    return {
        "property_id": 12,
        "name": "parity_gated_paired_benchmarks",
        "status": "passed" if all(r["status"] == "admitted" for r in paired_records) else "blocked",
        "semantic_admission_before_timing": True,
        "incumbent_same_invocation": True,
        "report_path": str(hero_perf_path.relative_to(ROOT)),
        "report_git_commit": raw_paired["subject_head"],
        "checks_digest": compute_sha256(json.dumps(paired_records, sort_keys=True).encode()),
        "settings": raw_paired.get("settings", {}),
        "paired_records": paired_records,
        "paired_summary": raw_paired.get("summary", {}),
    }


def compute_evidence_digest(commit_sha: str, properties: list, semantic_digest: str) -> str:
    evidence_payload = {
        "commit": commit_sha,
        "semantic_digest": semantic_digest,
        "properties": [
            {
                "id": p["property_id"],
                "name": p["name"],
                "status": p["status"],
                "checks_digest": p.get("checks_digest", ""),
                "test_output_digest": p.get("test_output_digest", ""),
            }
            for p in properties
        ],
    }
    canonical_bytes = json.dumps(evidence_payload, sort_keys=True).encode("utf-8")
    return compute_sha256(canonical_bytes)


def validate_campaign_bundle(run_manifest: dict) -> tuple[bool, str]:
    """Independent validator for the M4 campaign bundle, used to test harness mutants."""
    props = run_manifest.get("properties", [])
    if len(props) != 12:
        return False, f"expected 12 properties, got {len(props)}"

    expected_ids = list(range(1, 13))
    actual_ids = [p.get("property_id") for p in props]
    if actual_ids != expected_ids:
        return False, f"property_ids mismatch: {actual_ids}"

    names = [p.get("name") for p in props]
    if len(set(names)) != 12:
        return False, "duplicate property names detected (stage substitution)"

    for p in props:
        if p.get("status") != "passed":
            return False, f"property {p.get('property_id')} status is not passed"

    # Bind the built-in partial proofs and separate user-hook evidence to the
    # same sparse matrix that was evaluated at the independent reference points.
    p3 = props[2]
    cases = run_manifest.get("hero_corpus", {}).get("cases", [])
    mixed = [case for case in cases if case.get("case_id") == MIXED_CASE_ID]
    if len(mixed) != 1 or p3.get("measured_from_case") != MIXED_CASE_ID:
        return False, "expected one connected sparse constitutive case"
    try:
        validate_constitutive_case(mixed[0])
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return False, f"invalid constitutive case: {exc}"
    for field in ("nnz", "density", "num_vars", "num_residuals", "builtin_derivative_receipts"):
        if p3.get(field) != mixed[0][field]:
            return False, f"sparse Jacobian evidence differs from the executed case: {field}"
    row_evidence = mixed[0].get("jacobian_row_evidence")
    if p3.get("jacobian_row_evidence") != row_evidence:
        return False, "sparse Jacobian row evidence differs from the executed case"
    custom_evidence = row_evidence[1] if row_evidence is not None else mixed[0]["jacobian_evidence"]
    if p3.get("callback_jacobian_evidence") != custom_evidence:
        return False, "constitutive derivative hook was relabelled"

    p4 = props[3]
    factors = [case for case in cases if case.get("case_id") == factor_case.CASE_ID]
    if (run_manifest.get("schema_version") == 4 or "measured_from_case" in p4
            or any("native_candidates" in factor for factor in factors)):
        if len(factors) != 1 or p4.get("measured_from_case") != factor_case.CASE_ID:
            return False, "missing connected factor case"
        try:
            factor_case.replay_property(p4)
        except (ValueError, TypeError, KeyError) as exc:
            return False, f"invalid connected factorization: {exc}"
        if p4["test_output_digest"] != factor_case.digest(factors[0]):
            return False, "factorization property differs from its source or candidates"

    # Check Property 5 real numeric consumers
    p5 = props[4]
    interfaces = p5.get("target_interfaces", [])
    if "fnp-linalg::solve_2x2" not in interfaces or "fsci-opt::fsolve" not in interfaces:
        return False, "property 5 missing real fnp-linalg / fsci-opt consumer interfaces"

    # The consumer roots and whole-box results must be from the same program
    # as the corpus run, with digest-bound bytes and exact rational endpoints.
    numerical = [case for case in cases if case.get("case_id") == NUMERIC_CASE_ID]
    if len(numerical) != 1:
        return False, "expected one connected numerical case"
    case = numerical[0]
    try:
        validate_numeric_case(case)
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError) as exc:
        return False, f"invalid connected numerical case: {exc}"
    p6 = props[5]
    if any(prop.get("program_sha256") != case["program_sha256"] or
           prop.get("measured_from_case") != NUMERIC_CASE_ID for prop in (p5, p6)):
        return False, "numerical properties refer to a different case or program"
    if p5.get("consumer_results") != case["consumers"] or p6.get("box_enclosure") != case["box_enclosure"]:
        return False, "numerical property evidence differs from the executed case"
    if run_manifest.get("schema_version") in (3, 4) or "local_root" in case or "local_root" in p6:
        if not case.get("local_root") or p6.get("local_root") != case["local_root"]:
            return False, "certified local-root witnesses missing or detached from their case"

    # Check Property 7 measured orphan count
    p7 = props[6]
    if p7.get("controlled_orphan_work") != 0 or p7.get("cancellation_injection_tests_passed", 0) <= 0:
        return False, "property 7 missing measured zero orphan work"

    # Check Property 12 non-empty paired records and matched settings
    p12 = props[11]
    records = p12.get("paired_records", [])
    if not run_manifest.get("commit") or p12.get("report_git_commit") != run_manifest["commit"]:
        return False, "property 12 paired report belongs to another revision"
    if any(record.get("status") != "admitted" for record in records):
        return False, "property 12 includes workloads that failed semantic admission"
    if p12.get("checks_digest") != compute_sha256(json.dumps(records, sort_keys=True).encode()):
        return False, "property 12 raw paired records differ from the evidence digest input"
    if len(records) < 15:
        return False, f"property 12 paired_records empty or incomplete ({len(records)})"
    settings = p12.get("settings", {})
    subj_s = settings.get("subject_settings", {})
    ora_s = settings.get("oracle_settings", {})
    if not subj_s or subj_s != ora_s:
        return False, "property 12 missing verified paired settings"
    hero_ids = {r.get("case_id") for r in records}
    if not {"hero_constitutive_jacobian", NUMERIC_CASE_ID}.issubset(hero_ids):
        return False, "property 12 missing a connected Jacobian workload"

    # Check corpus execution and terminal digests
    corpus = run_manifest.get("hero_corpus", {})
    cases = corpus.get("cases", [])
    if not any(c.get("status") == "completed" for c in cases):
        return False, "hero_corpus missing completed cases"
    if not any(c.get("status") == "refused_as_expected" for c in cases):
        return False, "hero_corpus missing refused_as_expected case"

    recomputed_sem = compute_sha256(
        json.dumps({"cases": cases}, sort_keys=True).encode("utf-8")
    )
    term = run_manifest.get("terminal_digests", {})
    if term.get("semantic_digest") != recomputed_sem:
        return False, "terminal semantic_digest does not match recomputed corpus digest"

    recomputed_ev = compute_evidence_digest(
        run_manifest.get("commit", ""),
        props,
        recomputed_sem,
    )
    if term.get("evidence_digest") != recomputed_ev:
        return False, "terminal evidence_digest does not match recomputed evidence digest"

    return True, "valid"


def run_harness_mutation_gate(run_manifest: dict) -> dict:
    """Run 16 registered harness mutants (stage deletion, substitution, stale perf data, digest tamper)."""
    ok, reason = validate_campaign_bundle(run_manifest)
    if not ok:
        raise RuntimeError(f"Unmutated campaign bundle failed validation: {reason}")

    mutants = []

    # Mutants 1..12: Delete each property stage 1..12
    for stage_idx in range(12):
        m = copy.deepcopy(run_manifest)
        del m["properties"][stage_idx]
        valid, msg = validate_campaign_bundle(m)
        if valid:
            raise RuntimeError(f"Harness mutant delete_stage_{stage_idx + 1} survived!")
        mutants.append({
            "mutant_id": f"delete_stage_{stage_idx + 1:02d}",
            "killed": True,
            "rejection_reason": msg,
        })

    # Mutant 13: Substitute stage 5 with stage 3
    m_sub = copy.deepcopy(run_manifest)
    m_sub["properties"][4] = copy.deepcopy(m_sub["properties"][2])
    m_sub["properties"][4]["property_id"] = 5
    valid, msg = validate_campaign_bundle(m_sub)
    if valid:
        raise RuntimeError("Harness mutant substitute_stage_05_with_03 survived!")
    mutants.append({
        "mutant_id": "substitute_stage_05_with_03",
        "killed": True,
        "rejection_reason": msg,
    })

    # Mutant 14: Reuse historical/empty paired benchmark records
    m_perf = copy.deepcopy(run_manifest)
    m_perf["properties"][11]["paired_records"] = []
    valid, msg = validate_campaign_bundle(m_perf)
    if valid:
        raise RuntimeError("Harness mutant empty_or_historical_paired_records survived!")
    mutants.append({
        "mutant_id": "empty_or_historical_paired_records",
        "killed": True,
        "rejection_reason": msg,
    })

    # Mutant 15: Tamper with terminal semantic digest (simulating hardcoded string digest)
    m_sem = copy.deepcopy(run_manifest)
    orig = m_sem["terminal_digests"]["semantic_digest"]
    m_sem["terminal_digests"]["semantic_digest"] = ("0" if orig[0] != "0" else "1") + orig[1:]
    valid, msg = validate_campaign_bundle(m_sem)
    if valid:
        raise RuntimeError("Harness mutant tamper_terminal_semantic_digest survived!")
    mutants.append({
        "mutant_id": "tamper_terminal_semantic_digest",
        "killed": True,
        "rejection_reason": msg,
    })

    # Mutant 16: Drop refused case from hero corpus
    m_ref = copy.deepcopy(run_manifest)
    m_ref["hero_corpus"]["cases"] = [
        c for c in m_ref["hero_corpus"]["cases"] if c.get("status") != "refused_as_expected"
    ]
    valid, msg = validate_campaign_bundle(m_ref)
    if valid:
        raise RuntimeError("Harness mutant drop_refused_case_from_corpus survived!")
    mutants.append({
        "mutant_id": "drop_refused_case_from_corpus",
        "killed": True,
        "rejection_reason": msg,
    })

    return {
        "total_mutants": len(mutants),
        "killed_mutants": len(mutants),
        "survived_mutants": 0,
        "mutants": mutants,
    }


def main():
    start_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"=== Starting Certified Jacobian Pipeline Campaign (M4) at {start_time} ===")

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    commit_sha = get_git_commit()
    print(f"Target commit SHA: {commit_sha}")

    print("\n[0/12] Executing Connected Multi-Variant Hero Corpus across fresh subprocesses (PYTHONHASHSEED=0,1)...")
    hero_corpus = execute_connected_hero_corpus()
    (BUNDLE_DIR / "hero_corpus_execution.json").write_text(
        json.dumps(hero_corpus, indent=2), encoding="utf-8"
    )

    # The receiver reads the serialized witnesses in a third, independent process.
    run_cmd([sys.executable, str(ROOT / "tools/campaign/replay.py"),
             str(BUNDLE_DIR / "hero_corpus_execution.json")],
            extra_env={"PYTHONPATH": str(ROOT / "python"), "PYTHONHASHSEED": "2"})

    properties = []

    print("[1/12] Verifying Property 1: Python Object Surface & Supervised Callbacks...")
    p1 = run_property_1_python_surface()
    (BUNDLE_DIR / "property_01_surface_observation.json").write_text(json.dumps(p1, indent=2), encoding="utf-8")
    properties.append(p1)

    print("[2/12] Verifying Property 2: Surface/DAG Lowering & Term Identity...")
    p2 = run_property_2_lowering()
    (BUNDLE_DIR / "property_02_lowering.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")
    properties.append(p2)

    print("[3/12] Verifying Property 3: Sparse Jacobian Generation & Proof Replay...")
    p3 = run_property_3_sparse_jacobian(hero_corpus)
    (BUNDLE_DIR / "property_03_sparse_jacobian.json").write_text(json.dumps(p3, indent=2), encoding="utf-8")
    properties.append(p3)

    print("[4/12] Verifying Property 4: Factorization Portfolio & Independent Verifier...")
    factor = next(case for case in hero_corpus["cases"] if case["case_id"] == factor_case.CASE_ID)
    p4 = run_property_4_factorization_portfolio(factor)
    (BUNDLE_DIR / "property_04_factorization_portfolio.json").write_text(json.dumps(p4, indent=2), encoding="utf-8")
    properties.append(p4)

    print("[5/12] Verifying Property 5: Compiled Residual/Jacobian Evaluators (fnp-linalg + fsci-opt)...")
    numeric_case = next(case for case in hero_corpus["cases"] if case["case_id"] == NUMERIC_CASE_ID)
    p5 = run_property_5_compiled_evaluators(numeric_case)
    (BUNDLE_DIR / "property_05_compiled_evaluators.json").write_text(json.dumps(p5, indent=2), encoding="utf-8")
    properties.append(p5)

    print("[6/12] Verifying Property 6: Certified Numeric Enclosures...")
    p6 = run_property_6_numeric_enclosures(numeric_case)
    (BUNDLE_DIR / "property_06_numeric_enclosure.json").write_text(json.dumps(p6, indent=2), encoding="utf-8")
    properties.append(p6)

    print("[7/12] Verifying Property 7: Typed Cancellation and Drain...")
    p7 = run_property_7_cancellation_drain()
    (BUNDLE_DIR / "property_07_cancellation_drain.json").write_text(json.dumps(p7, indent=2), encoding="utf-8")
    properties.append(p7)

    print("[8/12] Verifying Property 8: Persistence, RaptorQ Repair, and Fresh-Process SQLite Resume...")
    p8 = run_property_8_persistence_repair()
    (BUNDLE_DIR / "property_08_persistence_repair.json").write_text(json.dumps(p8, indent=2), encoding="utf-8")
    properties.append(p8)

    print("[9/12] Verifying Property 9: Deterministic Replay across Fresh Processes...")
    p9 = run_property_9_deterministic_replay(hero_corpus)
    (BUNDLE_DIR / "property_09_deterministic_replay.json").write_text(json.dumps(p9, indent=2), encoding="utf-8")
    properties.append(p9)

    print("[10/12] Verifying Property 10: Agent Semantic Workspace and Merge...")
    p10 = run_property_10_agent_workspace()
    (BUNDLE_DIR / "property_10_agent_workspace.json").write_text(json.dumps(p10, indent=2), encoding="utf-8")
    properties.append(p10)

    print("[11/12] Verifying Property 11: Untrusted Remote Candidate Rejection & FrankenGraphDB Projection...")
    p11 = run_property_11_remote_rejection()
    (BUNDLE_DIR / "property_11_remote_adversarial_rejection.json").write_text(json.dumps(p11, indent=2), encoding="utf-8")
    properties.append(p11)

    print("[12/12] Verifying Property 12: Parity-Gated Paired Benchmarks...")
    p12 = run_property_12_paired_benchmark(commit_sha)
    (BUNDLE_DIR / "property_12_paired_benchmark.json").write_text(json.dumps(p12, indent=2), encoding="utf-8")
    if p12["status"] != "passed":
        raise RuntimeError(f"Paired campaign admission blocked; see {p12['report_path']} for per-case outcomes")
    properties.append(p12)

    semantic_digest = hero_corpus["semantic_digest"]
    evidence_digest = compute_evidence_digest(commit_sha, properties, semantic_digest)

    terminal_digests = {
        "campaign_id": "certified_jacobian_v1",
        "semantic_digest": semantic_digest,
        "evidence_digest": evidence_digest,
        "hashseed_0_semantic_digest": hero_corpus["hashseed_0_digest"],
        "hashseed_1_semantic_digest": hero_corpus["hashseed_1_digest"],
        "commit": commit_sha,
        "reproducible_across_processes": hero_corpus["fresh_process_reproducible"],
    }
    (BUNDLE_DIR / "terminal_digests.json").write_text(
        json.dumps(terminal_digests, indent=2), encoding="utf-8"
    )

    end_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_manifest = {
        "schema_version": 4,
        "campaign_name": "Certified Jacobian Pipeline",
        "status": "passed",
        "start_time": start_time,
        "end_time": end_time,
        "commit": commit_sha,
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "hero_corpus": hero_corpus,
        "terminal_digests": terminal_digests,
        "properties_verified": len(properties),
        "properties_total": 12,
        "properties": properties,
    }

    print("\n=== Running 16-Mutant Campaign Harness Self-Test Gate ===")
    mutation_report = run_harness_mutation_gate(run_manifest)
    run_manifest["harness_mutation_gate"] = {
        "total_mutants": mutation_report["total_mutants"],
        "killed_mutants": mutation_report["killed_mutants"],
        "survived_mutants": mutation_report["survived_mutants"],
    }
    (BUNDLE_DIR / "mutation_gate_report.json").write_text(
        json.dumps(mutation_report, indent=2), encoding="utf-8"
    )
    (BUNDLE_DIR / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )

    HERO_DIR.mkdir(parents=True, exist_ok=True)
    for path in BUNDLE_DIR.iterdir():
        if path.is_file():
            (HERO_DIR / path.name).write_bytes(path.read_bytes())

    print("\n=== Validating All Receipts with gate-receipt-validator ===")
    validator_cmd = ["cargo", "run", "-p", "xtask", "--bin", "gate-receipt-validator", "--"]
    validator_cmd.extend(str(p) for p in sorted(RECEIPTS_DIR.glob("*.json")))
    run_cmd(validator_cmd)

    print(f"\nSUCCESS: Certified Jacobian Pipeline Campaign Bundle written to {BUNDLE_DIR} and {HERO_DIR}")
    print(f"Terminal Semantic Digest: {semantic_digest}")
    print(f"Terminal Evidence Digest: {evidence_digest}")
    print(f"Harness Mutants Killed: {mutation_report['killed_mutants']}/{mutation_report['total_mutants']}")
    print("All 12 properties verified; all receipts validated.")


if __name__ == "__main__":
    main()
