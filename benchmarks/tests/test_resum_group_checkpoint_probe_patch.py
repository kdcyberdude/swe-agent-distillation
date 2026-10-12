"""CPU checks of the probe-only group checkpoint integration."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


BENCHMARKS = Path(__file__).resolve().parents[1]
TRAINER = BENCHMARKS / "resum_training.py"
sys.path.insert(0, str(BENCHMARKS))


class GroupCheckpointProbePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("resum_training_group_patch_test", TRAINER)
        cls.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.module
        spec.loader.exec_module(cls.module)

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("resum_training_group_patch_test", None)

    def test_flag_parses_only_on_probe(self):
        captured = []
        with mock.patch.object(self.module, "gpu_probe", captured.append), \
             mock.patch.object(sys, "argv", ["resum_training.py", "probe",
                                            "--group-checkpoint-four"]):
            self.module.main()
        self.assertTrue(captured[0].group_checkpoint_four)
        with mock.patch.object(sys, "argv", ["resum_training.py", "train-step",
                                               "--group-checkpoint-four"]), \
             mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit) as error:
                self.module.main()
        self.assertEqual(error.exception.code, 2)

    def test_hook_runs_after_inner_checkpoints_before_fsdp(self):
        events = []
        parameter = torch.nn.Parameter(torch.ones(1))

        class TextModel:
            def gradient_checkpointing_enable(self, **kwargs):
                self.kwargs = kwargs
                events.append("inner")

        policy = SimpleNamespace(text_model=TextModel(), parameters=lambda: [parameter])

        def initialize(model, base, *, cpu_offload_first_layers):
            self.assertEqual(cpu_offload_first_layers, 0)
            events.append("fsdp")
            return model, object()

        def install(model):
            self.assertIs(model, policy.text_model)
            events.append("group")

        args = SimpleNamespace(base="unused", rank=32, alpha=64,
                               attention_backend="flex_attention",
                               learning_rate=1e-5, group_checkpoint_four=True)
        with mock.patch.object(self.module, "make_policy", return_value=policy), \
             mock.patch.object(self.module, "init_fsdp2_policy", side_effect=initialize), \
             mock.patch("patches.resum_group_checkpoint_candidate.install_group_checkpoint",
                        side_effect=install), \
             mock.patch("torch.distributed.get_rank", return_value=1):
            self.module._build_distributed(args)
        self.assertEqual(events, ["inner", "group", "fsdp"])
        self.assertEqual(policy.text_model.kwargs,
                         {"gradient_checkpointing_kwargs": {"use_reentrant": False}})


if __name__ == "__main__":
    unittest.main()
