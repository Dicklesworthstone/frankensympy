"""Exercise the campaign fixture with the real shell, bridge and proof replayer."""

import copy
import unittest

if __package__:
    from .constitutive_case import run_constitutive_case, validate_constitutive_case
else:
    from constitutive_case import run_constitutive_case, validate_constitutive_case


class ConstitutiveCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sympy as sp

        axes = (sp.Symbol("x0", positive=True, real=True), sp.Symbol("x1", real=True),
                sp.Symbol("x2", real=True), sp.Symbol("x3", positive=True, real=True))
        cls.case = run_constitutive_case(sp, axes)

    def test_partial_receipts_replay_and_changed_derivative_refuses(self):
        from sympy.core import replay_diff_receipt

        for record in self.case["builtin_derivative_receipts"]:
            with self.subTest(row=record["row"], column=record["column"]):
                receipt = record["receipt"]
                self.assertTrue(replay_diff_receipt(receipt))
                self.assertFalse(replay_diff_receipt(dict(receipt, derivative="7351", rhs="7351")))

    def test_missing_structural_zero_sample_is_detected(self):
        case = copy.deepcopy(self.case)
        # At (1,0,0,2), the stored x1 and x2 partials of row 1 are zero.
        del case["observations"][0]["jacobian_values"][3]
        with self.assertRaises(ValueError):
            validate_constitutive_case(case)

    def test_user_hook_cannot_be_relabelled_as_verified(self):
        case = dict(self.case, jacobian_evidence="verified")
        with self.assertRaisesRegex(ValueError, "user-callback evidence"):
            validate_constitutive_case(case)

    def test_checked_row_cannot_replace_the_supplied_custom_row(self):
        case = copy.deepcopy(self.case)
        case["jacobian_row_evidence"][1] = "verified_symbolic"
        with self.assertRaisesRegex(ValueError, "row evidence"):
            validate_constitutive_case(case)

    def test_sampled_gradient_and_normal_matrix_action_are_independently_checked(self):
        for key in ("least_squares_gradient", "gauss_newton_product"):
            with self.subTest(field=key):
                case = copy.deepcopy(self.case)
                case["observations"][1][key][2] += 1
                with self.assertRaises(ValueError):
                    validate_constitutive_case(case)

    def test_mixed_fit_is_bound_to_its_reported_point_and_effect_count(self):
        for key in ("point", "callback_inputs", "evidence", "cost"):
            with self.subTest(field=key):
                case = copy.deepcopy(self.case)
                fit = case["mixed_fit"]
                if key == "point":
                    fit["point"][0] += 0.001
                elif key == "callback_inputs":
                    fit["callback_inputs"].pop()
                elif key == "cost":
                    fit["cost"] = -1e-31
                else:
                    fit["evidence"] = "certified"
                with self.assertRaises(ValueError):
                    validate_constitutive_case(case)

    def test_receipt_from_another_axis_is_detected(self):
        case = copy.deepcopy(self.case)
        proofs = case["builtin_derivative_receipts"]
        proofs[0]["receipt"] = proofs[1]["receipt"]
        with self.assertRaisesRegex(ValueError, "misbound"):
            validate_constitutive_case(case)


if __name__ == "__main__":
    unittest.main()
