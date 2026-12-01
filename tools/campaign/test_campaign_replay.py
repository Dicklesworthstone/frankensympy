"""Exercise independent native replay of submitted numerical and derivative witnesses."""

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import factor_case
    from . import constitutive_case as mixed
    from . import numeric_case as numeric
    from . import replay
else:
    import factor_case
    import constitutive_case as mixed
    import numeric_case as numeric
    import replay


ROOT = Path(__file__).resolve().parents[2]


class ReplayInput(unittest.TestCase):
    def test_duplicate_members_rejected_at_any_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.json"
            path.write_text('{"cases":[{"case_id":"a","case_id":"b"}]}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                replay.read_document(path)


class FactorWitnessReplay(unittest.TestCase):
    def setUp(self):
        candidates = {"unit": 1, "factors": [
            {"coefficients": coeffs, "multiplicity": 1}
            for coeffs in [[2, 0, 1], [1, 1, 1], [1, -1, 1]]
        ]}
        self.case = {
            "case_id": factor_case.CASE_ID, "status": "completed",
            "source": [2, 0, 3, 0, 3, 0, 1],
            "shell_candidate": candidates,
            "native_candidates": {name: copy.deepcopy(candidates) for name in factor_case.STRATEGIES},
        }

    def test_exact_products_accept_different_factor_orders(self):
        self.case["native_candidates"]["kronecker_divisor_search"]["factors"].reverse()
        factor_case.validate_case(self.case)

    def test_standalone_factor_property_needs_no_native_extension(self):
        prop = {"property_id": 4, "name": "factorization_portfolio_verification",
                "status": "passed", "measured_from_case": factor_case.CASE_ID,
                "strategies": list(factor_case.STRATEGIES), "factor_case": self.case,
                "test_output_digest": factor_case.digest(self.case)}
        with tempfile.TemporaryDirectory() as folder:
            artifact = Path(folder) / "property_04_factorization_portfolio.json"
            for tamper in (False, True):
                if tamper:
                    prop["factor_case"]["shell_candidate"]["factors"][0]["coefficients"][0] += 2
                    prop["test_output_digest"] = factor_case.digest(self.case)
                artifact.write_text(json.dumps(prop))
                run = subprocess.run([sys.executable, "-S", str(ROOT / "tools/campaign/replay.py"),
                                      str(artifact)], cwd=folder, capture_output=True, text=True)
                self.assertEqual(run.returncode, int(tamper), run.stderr)
                if tamper:
                    self.assertIn("factor product differs", run.stderr)
                else:
                    self.assertIn("irreducibility over ZZ", run.stdout)

    def test_both_strategy_witnesses_required(self):
        for strategy in factor_case.STRATEGIES:
            with self.subTest(strategy=strategy):
                case = copy.deepcopy(self.case)
                del case["native_candidates"][strategy]
                with self.assertRaisesRegex(ValueError, "missing native"):
                    factor_case.validate_case(case)

    def test_factorization_rejects_unfactored_input_and_wrong_exact_products(self):
        for producer in ["shell", *factor_case.STRATEGIES]:
            for mutation in ("unchanged", "multiplicity", "reducible", "wrong_product", "inexact_type"):
                with self.subTest(producer=producer, mutation=mutation):
                    case = copy.deepcopy(self.case)
                    candidate = (case["shell_candidate"] if producer == "shell"
                                 else case["native_candidates"][producer])
                    first = candidate["factors"][0]
                    if mutation == "unchanged":
                        candidate["factors"] = [{"coefficients": case["source"], "multiplicity": 1}]
                    elif mutation == "multiplicity":
                        first["multiplicity"] = 2
                    elif mutation == "reducible":
                        first["coefficients"] = [-1, 0, 1]
                    elif mutation == "wrong_product":
                        first["coefficients"] = [3, 0, 1]
                    else:
                        first["coefficients"] = [2, False, 1]
                    with self.assertRaises(ValueError):
                        factor_case.validate_case(case)

    def test_exact_source_binding(self):
        for replacement in ([False, 0, 3, 0, 3, 0, 1], [2, False, 3, 0, 3, 0, 1]):
            case = dict(self.case, source=replacement)
            with self.assertRaisesRegex(ValueError, "source differs"):
                factor_case.validate_case(case)


class CampaignWitnessReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sympy as sp
        cls.sp = sp
        cls.axes = replay.campaign_axes(sp)
        cls.mixed = mixed.run_constitutive_case(sp, cls.axes)
        cls.numeric = numeric.run_numeric_case(sp, *cls.axes[:2])

    def test_submitted_corpus_replays_in_another_process(self):
        with tempfile.TemporaryDirectory() as folder:
            artifact = Path(folder) / "corpus.json"
            artifact.write_text(json.dumps({"cases": [self.mixed, self.numeric]}))
            env = dict(os.environ, PYTHON_BIN=sys.executable, PYTHONHASHSEED="7")
            run = subprocess.run(["bash", str(ROOT / "tools/campaign/run.sh"), "replay", str(artifact)],
                                 cwd=folder, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Replayed 8 source-bound partials", run.stdout)
            self.assertIn("Replayed the unique local root", run.stdout)

    def test_valid_same_axis_proof_from_other_row(self):
        case = copy.deepcopy(self.mixed)
        proofs = case["builtin_derivative_receipts"]
        proofs[0]["receipt"] = proofs[4]["receipt"]
        mixed.validate_constitutive_case(case)
        with self.assertRaisesRegex(ValueError, "source-bound replay"):
            replay.replay_constitutive(self.sp, case, self.axes)

    def test_valid_program_for_another_system_with_matching_transport_digest(self):
        case = copy.deepcopy(self.numeric)
        x, y = self.axes[:2]
        other = self.sp.compile_residual_system((x + y, x - y), (x, y)).to_bytes()
        case["program_base64"] = base64.b64encode(other).decode()
        case["program_sha256"] = hashlib.sha256(other).hexdigest()
        numeric.validate_numeric_case(case)
        with self.assertRaises(ValueError):
            replay.replay_numeric(self.sp, case, (x, y))

    def test_false_exact_zero_residual_and_fabricated_whole_box(self):
        for field in ("consumers", "box_enclosure"):
            with self.subTest(field=field):
                case = copy.deepcopy(self.numeric)
                if field == "consumers":
                    case[field]["frankennumpy"]["residual_bounds"] = [["0", "0"], ["0", "0"]]
                else:
                    case[field]["residual_bounds"] = [["-100", "100"], ["-100", "100"]]
                numeric.validate_numeric_case(case)
                with self.assertRaisesRegex(ValueError, "differs on replay: " + field):
                    replay.replay_numeric(self.sp, case, self.axes[:2])

    def test_replayed_root_witness_cannot_be_substituted_or_relabeled(self):
        from fractions import Fraction
        for name in ("swapped", "rehashed", "bounds", "candidate_error"):
            with self.subTest(name=name):
                case = copy.deepcopy(self.numeric)
                root = case["local_root"]
                if name == "swapped":
                    root["parent_witness"] = root["refined_witness"]
                elif name == "rehashed":
                    raw = base64.b64decode(root["refined_witness"]["base64"])[:-2]
                    root["refined_witness"] = {"base64": base64.b64encode(raw).decode(),
                                               "sha256": hashlib.sha256(raw).hexdigest()}
                elif name == "candidate_error":
                    root["candidate_absolute_error_bounds"]["frankennumpy"][0] = ["0", "0"]
                else:
                    root["root_enclosure"][0] = ["0", "0"]
                with self.assertRaises(ValueError):
                    replay.replay_numeric(self.sp, case, self.axes[:2])

        # The local claim bounds one real root much tighter than either approximate iterate.
        root = self.numeric["local_root"]
        # Independent scalar reduction y=3-exp(x/2): rational bisection of
        # x+sin(3-exp(x/2))-6/5 with outward Taylor bounds gives these intervals.
        reference = (("0.24442945141442511397816063160103", "0.24442945141442511397816063160105"),
                     ("1.87000328492447673919716391583763", "1.87000328492447673919716391583764"))
        for (lo, hi), (a, b) in zip(root["root_enclosure"], reference, strict=True):
            self.assertLessEqual(Fraction(hi) - Fraction(lo), Fraction(1, 10**20))
            self.assertLessEqual(Fraction(lo), Fraction(b))
            self.assertLessEqual(Fraction(a), Fraction(hi))
        for backend, errors in root["candidate_absolute_error_bounds"].items():
            point = self.numeric["consumers"][backend]["root"]
            for q, (lo, hi), (lower, upper) in zip(point, root["root_enclosure"], errors, strict=True):
                q = Fraction.from_float(q)
                lo, hi = Fraction(lo), Fraction(hi)
                self.assertEqual(Fraction(lower), max(0, lo-q, q-hi))
                self.assertEqual(Fraction(upper), max(abs(lo-q), abs(hi-q)))
        self.assertEqual(root["domain"], [["6/25", "1/4"], ["93/50", "47/25"]])

    def test_earlier_corpus_without_a_root_witness_replays_its_original_claims(self):
        legacy = dict(self.numeric)
        del legacy["local_root"]
        self.assertFalse(replay.replay_numeric(self.sp, legacy, self.axes[:2]))


if __name__ == "__main__":
    unittest.main()
