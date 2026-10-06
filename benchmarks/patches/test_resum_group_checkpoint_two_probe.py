"""CPU checks for the unapplied two-layer probe patch.

Set RESUM_GROUP2_TRAINER to an isolated patched trainer path when running.
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

BENCHMARKS = Path(__file__).resolve().parents[1]
TRAINER = Path(os.environ.get("RESUM_GROUP2_TRAINER", BENCHMARKS / "resum_training.py"))
sys.path.insert(0, str(BENCHMARKS))


class GroupTwoProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("resum_training_group2_test", TRAINER)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_training_group2_test", None)

    def test_flags_are_probe_only_and_mutually_exclusive(self):
        captured = []
        for flag in ("--group-checkpoint-two", "--group-checkpoint-four"):
            with self.subTest(flag=flag), mock.patch.object(self.module, "gpu_probe", captured.append), \
                 mock.patch.object(sys, "argv", ["resum_training.py", "probe", flag]):
                self.module.main()
        self.assertTrue(captured[0].group_checkpoint_two)
        self.assertFalse(captured[0].group_checkpoint_four)
        self.assertFalse(captured[1].group_checkpoint_two)
        self.assertTrue(captured[1].group_checkpoint_four)
        for argv in (("probe", "--group-checkpoint-two", "--group-checkpoint-four"),
                     ("train-step", "--group-checkpoint-two")):
            with self.subTest(argv=argv), mock.patch.object(sys, "argv", ["resum_training.py", *argv]), \
                 mock.patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                self.module.main()
            self.assertEqual(error.exception.code, 2)

    def test_two_layer_install_precedes_fsdp_and_default_is_unchanged(self):
        events = []
        parameter = torch.nn.Parameter(torch.ones(1))

        class TextModel:
            def gradient_checkpointing_enable(self, **kwargs):
                events.append("inner")

        policy = SimpleNamespace(text_model=TextModel(), parameters=lambda: [parameter])

        def install(model, **kwargs):
            self.assertIs(model, policy.text_model)
            events.append(("group", kwargs))

        def fsdp(model, base):
            events.append("fsdp")
            return model, object()

        args = SimpleNamespace(base="unused", rank=32, alpha=64,
                               attention_backend="flex_attention", learning_rate=1e-5,
                               group_checkpoint_two=True, group_checkpoint_four=False)
        with mock.patch.object(self.module, "make_policy", return_value=policy), \
             mock.patch.object(self.module, "init_fsdp2_policy", side_effect=fsdp), \
             mock.patch("patches.resum_group_checkpoint_candidate.install_group_checkpoint",
                        side_effect=install), \
             mock.patch("torch.distributed.get_rank", return_value=1):
            self.module._build_distributed(args)
            self.assertEqual(events, ["inner", ("group", {"group_size": 2}), "fsdp"])
            events.clear()
            args.group_checkpoint_two = False
            self.module._build_distributed(args)
            self.assertEqual(events, ["inner", "fsdp"])

    def test_both_modes_rejected_and_two_layer_uses_helper_digest(self):
        args = SimpleNamespace(group_checkpoint_two=True, group_checkpoint_four=True,
                               rank=32, alpha=64)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.module.gpu_probe(args)
        args.group_checkpoint_four = False
        args.probe_lengths = "8192"
        args.memory_diagnostic = False
        args.output = None
        args.selected_tokens = 256
        args.attention_backend = "sdpa"
        with mock.patch.object(self.module, "_file_sha256", return_value="helper-sha") as sha, \
             mock.patch.object(self.module, "_init_distributed", side_effect=RuntimeError("stopped")):
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                self.module.gpu_probe(args)
        sha.assert_called_once_with(self.module.GROUP_CHECKPOINT_HELPER)
        args.rank = 16
        with self.assertRaisesRegex(ValueError, "rank 32"):
            self.module.gpu_probe(args)

    def test_two_layer_helper_matches_cpu_output_and_gradients(self):
        from patches.resum_group_checkpoint_candidate import install_group_checkpoint

        config = Gemma4TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, global_head_dim=16, num_global_key_value_heads=2,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            sliding_window=32, hidden_size_per_layer_input=0,
            attention_k_eq_v=True)
        config._attn_implementation = "sdpa"
        torch.manual_seed(991)
        reference = Gemma4TextModel(config).train()
        candidate = Gemma4TextModel(config).train()
        candidate.load_state_dict(reference.state_dict())
        for model in (reference, candidate):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        install_group_checkpoint(candidate, group_size=2)
        ids = torch.randint(3, config.vocab_size, (1, 24))
        expected = reference(input_ids=ids, use_cache=False).last_hidden_state
        actual = candidate(input_ids=ids, use_cache=False).last_hidden_state
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for (name, left), (other, right) in zip(reference.named_parameters(),
                                                candidate.named_parameters()):
            self.assertEqual(name, other)
            torch.testing.assert_close(right.grad, left.grad, rtol=0, atol=0)
        self.assertTrue(all(layer.gradient_checkpointing for layer in candidate.layers))


if __name__ == "__main__":
    unittest.main()
