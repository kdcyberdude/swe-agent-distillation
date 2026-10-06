import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_bf16_softcap_binding_v1 as binding
import qat_recomputed_serial_update_v4 as learner


class ScoreBinding(unittest.TestCase):
    def test_normal_and_exception_exit_restore_exact_original_score_function(self):
        sentinel = object()
        resum = SimpleNamespace(selected_logprobs=sentinel)
        with binding.bind(resum):
            self.assertIs(resum.selected_logprobs, binding.arithmetic.selected_logprobs)
        self.assertIs(resum.selected_logprobs, sentinel)
        with self.assertRaisesRegex(RuntimeError, "cutoff"):
            with binding.bind(resum):
                raise RuntimeError("cutoff")
        self.assertIs(resum.selected_logprobs, sentinel)

    def test_actual_learner_update_selects_identical_arithmetic_and_restores_on_failure(self):
        original = learner.old.resum.selected_logprobs
        def cutoff(args):
            self.assertIs(learner.old.resum.selected_logprobs, binding.arithmetic.selected_logprobs)
            raise RuntimeError("before optimizer")
        with patch.object(learner, "_update", side_effect=cutoff):
            with self.assertRaisesRegex(RuntimeError, "before optimizer"):
                learner.update(object())
        self.assertIs(learner.old.resum.selected_logprobs, original)
        self.assertIs(learner.main.__globals__, learner.__dict__)
        self.assertEqual(learner.CONTRACT["combined_token_ceiling"], 32768)
        self.assertEqual(learner.factory.__name__, "qat_bf16_recomputed_policy_v2")


if __name__ == "__main__":
    unittest.main()
