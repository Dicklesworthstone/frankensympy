"""Recheck connected Jacobian witnesses from a campaign manifest or hero corpus.

Run `tools/campaign/run.sh replay FILE` with the local Python extension built.
Only the receiver's fixed equations, supervised law and numerical backends execute.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from . import factor_case
    from . import constitutive_case as mixed
    from . import numeric_case as numeric
    from .local_root import replay_local_root
else:
    import factor_case
    import constitutive_case as mixed
    import numeric_case as numeric
    from local_root import replay_local_root


def campaign_axes(sp):
    return (sp.Symbol("x0", positive=True, real=True), sp.Symbol("x1", real=True),
            sp.Symbol("x2", real=True), sp.Symbol("x3", positive=True, real=True))


def _compare(actual, expected, label, verified_fields=()):
    if actual.keys() != expected.keys():
        raise ValueError(f"unexpected fields in {label}")
    for key, value in expected.items():
        if key in verified_fields:
            continue
        # Tuples arrive as JSON arrays. Preserve the distinction between numbers and booleans.
        if (json.dumps(actual[key], sort_keys=True, allow_nan=False) !=
                json.dumps(value, sort_keys=True, allow_nan=False)):
            raise ValueError(f"{label} differs on replay: {key}")


def replay_constitutive(sp, case, axes):
    from sympy.core import replay_diff_receipt

    mixed.validate_constitutive_case(case)
    rows = mixed.builtin_residuals(sp, axes)
    for record in case["builtin_derivative_receipts"]:
        row, column = record["row"], record["column"]
        if (record.keys() != {"row", "column", "receipt"}
                or type(row) is not int or type(column) is not int
                or not replay_diff_receipt(record["receipt"], expression=rows[row],
                                           variable=axes[column])):
            raise ValueError(f"submitted partial ({row}, {column}) failed source-bound replay")

    # The custom derivative remains user supplied. Re-run its receiver-owned law to check
    # callback supervision, the held matrix snapshot, and the submitted sparse observations.
    observed = mixed.run_constitutive_case(
        sp, axes, verified_rows="jacobian_row_evidence" in case, fit="mixed_fit" in case,
    )
    _compare(case, observed, "constitutive observation", ("builtin_derivative_receipts",))


def replay_numeric(sp, case, axes):
    from sympy.utilities.lambdify import _MAX_VERIFIED_PROGRAM_BYTES

    encoded = case["program_base64"]
    if type(encoded) is not str or len(encoded) > 4 * ((_MAX_VERIFIED_PROGRAM_BYTES + 2) // 3):
        raise ValueError("compiled program exceeds the transport limit")
    candidate = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(candidate).hexdigest() != case["program_sha256"]:
        raise ValueError("compiled program digest mismatch")
    # No reported endpoint or backend name becomes a checker input. Recompute the
    # finite-box result, both proposals, and each exact point enclosure on the admitted bytes.
    budget = numeric.campaign_budget(sp)
    program = sp.load_residual_system(candidate, residuals=numeric.build_system(sp, *axes),
                                      args=axes, budget=budget)
    observed = numeric.observe_numeric_program(program, candidate, budget)
    if "local_root" in case:
        observed["local_root"] = replay_local_root(program, case["local_root"], observed["consumers"], budget)
    _compare(case, observed, "numerical observation")
    return "local_root" in observed


def replay_document(document, sp):
    from_manifest = "hero_corpus" in document
    corpus = document["hero_corpus"] if from_manifest else document
    cases = corpus["cases"]
    if type(cases) is not list:
        raise ValueError("expected a case list")
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError("duplicate campaign case")
    factor = by_id.get(factor_case.CASE_ID)
    axes = campaign_axes(sp)
    if factor is not None:
        if any(k in factor for k in ("source", "shell_candidate", "native_candidates")):
            factor_case.validate_case(factor)
        else:
            # Earlier bundles retained only printed forms, with no native strategy witnesses.
            x = axes[0]
            source = sp.expand((x**2 + x + 1) * (x**2 - x + 1) * (x**2 + 2))
            factored = sp.factor(source)
            _compare(factor, {"case_id": factor_case.CASE_ID, "status": "completed",
                              "expanded": str(source), "factored": str(factored),
                              "roundtrip_zero": sp.expand(factored - source) == 0},
                     "legacy polynomial observation")
    replay_constitutive(sp, by_id[mixed.CASE_ID], axes)
    has_local_root = replay_numeric(sp, by_id[numeric.CASE_ID], axes[:2])
    if from_manifest:
        if __package__:
            from .harness import validate_campaign_bundle
        else:
            from harness import validate_campaign_bundle
        valid, reason = validate_campaign_bundle(document)
        if not valid:
            raise ValueError(reason)
    return has_local_root


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def read_document(path):
    # The Python transport admits at most 16 MiB of program bytes before base64 encoding.
    limit = 32 * 1024 * 1024
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("campaign document exceeds the 32 MiB limit")
    document = json.loads(data, object_pairs_hook=_unique_members)
    if type(document) is not dict:
        raise ValueError("expected a campaign document")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, help="run manifest, hero corpus, or connected factorization property")
    args = parser.parse_args()
    try:
        document = read_document(args.document)
        if document.get("property_id") == 4:
            factor_case.replay_property(document)
            print("Verified the shell factorization and both native products against the original "
                  "sextic, including multiplicities and irreducibility over ZZ.")
            return 0
        import sympy as sp
        has_local_root = replay_document(document, sp)
    except (OSError, ImportError, ValueError, RuntimeError, AttributeError, KeyError,
            TypeError, IndexError, OverflowError, ZeroDivisionError) as error:
        print(f"Campaign replay failed: {error}", file=sys.stderr)
        return 1
    print("Replayed 8 source-bound partials, supervised callback observations, "
          "the compiled 2×2 program, both solver proposals and their original-source enclosures.")
    if has_local_root:
        print("Replayed the unique local root and its nested coordinate enclosure of width at most 1e-20.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
