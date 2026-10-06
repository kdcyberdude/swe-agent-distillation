"""CPU checks for frozen prompt identity and logprob attribution."""

import json
import math
from argparse import Namespace
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_prefix_invariance as probe


class PrefixInvarianceTest(unittest.TestCase):
    def test_math_context_encloses_each_exact_length_forward(self):
        active = False
        entered = []
        math_backend = object()
        attention = ModuleType("torch.nn.attention")
        attention.SDPBackend = SimpleNamespace(MATH=math_backend)

        class MathContext:
            def __enter__(self):
                nonlocal active
                active = True
                entered.append("enter")

            def __exit__(self, *_):
                nonlocal active
                active = False
                entered.append("exit")

        def sdpa_kernel(*, backends):
            self.assertEqual(backends, [math_backend])
            return MathContext()

        attention.sdpa_kernel = sdpa_kernel

        class Tensor:
            def __init__(self, length):
                self.length = length

            def unsqueeze(self, dim):
                self.assert_dim = dim
                return self

            def squeeze(self, dim):
                return self

        seen = []

        def policy(ids):
            self.assertTrue(active)
            self.assertEqual(ids.assert_dim, 0)
            seen.append(ids.length)
            return ids

        with patch.dict(sys.modules, {"torch.nn.attention": attention}):
            for length in (probe.PREFIX_LENGTH, probe.EXTENDED_LENGTH):
                probe.forward_hidden(policy, Tensor(length), "math")
        self.assertEqual(seen, [1332, 2048])
        self.assertEqual(entered, ["enter", "exit", "enter", "exit"])

    def test_math_manifest_has_guarded_six_rank_command_and_unique_output(self):
        manifest = json.loads((LAB / "experiments/Q0PREFIXMATH/manifest.json").read_text())
        command = manifest["command"]
        self.assertIn("--nproc-per-node=6", command)
        self.assertEqual(command[command.index("--attention-backend") + 1], "sdpa")
        self.assertEqual(command[command.index("--sdpa-kernel") + 1], "math")
        self.assertEqual(command[command.index("--output-dir") + 1], str(LAB / "experiments/Q0PREFIXMATH"))
        self.assertEqual(manifest["resource_request"]["physical_gpu_indices"], list(range(6)))
        self.assertEqual(len(manifest["resource_request"]["gpu_uuids"]), 6)
        self.assertLessEqual(manifest["resource_request"]["timeout_seconds"], 1800)
        self.assertEqual(manifest["resource_request"]["docker_slots"], 0)
        self.assertFalse(manifest["optimizer_step"])

    def test_math_rejects_non_sdpa_model_backend(self):
        with self.assertRaisesRegex(ValueError, "requires --attention-backend sdpa"):
            probe.run(Namespace(sdpa_kernel="math", attention_backend="flex_attention"))

    def test_frozen_and_live_prompts_have_identical_1332_id_prefix(self):
        frozen = json.loads(probe.FROZEN.read_text())
        live = json.loads(probe.CAPTURE.read_text())
        short, extended = probe.prefix_pair(frozen, live)
        self.assertEqual(len(short), 1332)
        self.assertEqual(len(extended), 2048)
        self.assertEqual(short, extended[:1332])
        live["cases"][2]["selected"]["prompt_token_ids"][1200] += 1
        with self.assertRaisesRegex(ValueError, "exact prompt IDs"):
            probe.prefix_pair(frozen, live)

    def test_difference_is_attributed_to_shared_position_and_boundary(self):
        short = [-2.0] * 1331
        extended = short.copy()
        extended[1022] += .25  # position 1023
        extended[1023] -= .5   # position 1024
        result = probe.compare_prefix(short, extended)
        self.assertEqual(result["all_shared"]["positions_inclusive"], [1, 1331])
        self.assertEqual(result["through_position_1023"]["max_position"], 1023)
        self.assertEqual(result["positions_1024_to_1331"]["max_position"], 1024)
        self.assertEqual(result["all_shared"]["max_position"], 1024)
        self.assertAlmostEqual(result["all_shared"]["mean_abs_nats"], .75 / 1331)
        self.assertAlmostEqual(result["max_signed_delta_nats"], -.5)
        with self.assertRaisesRegex(ValueError, "every shared position"):
            probe.compare_prefix(short[:-1], extended)
        extended[0] = math.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            probe.compare_prefix(short, extended)


if __name__ == "__main__":
    unittest.main()
