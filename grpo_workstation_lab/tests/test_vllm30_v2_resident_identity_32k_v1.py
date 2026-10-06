"""Exercise the actual startup and post-request checker at the new limit."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
from grpo_workstation_lab.tests import test_vllm30_v2_resident_identity_v3 as old
import vllm30_v2_resident_identity_32k_v1 as bounded


class CombinedResidentTests(unittest.TestCase):
    def runner(self, rank=0):
        runner = old.fixture(rank)
        runner.vllm_config.model_config.max_model_len = 32768
        return runner

    def test_original_startup_failure_reproduced_and_new_all_pp_checks_pass(self):
        for rank in range(3):
            runner = self.runner(rank)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                old.witness.capture_base_resident(runner, pp_rank=rank,
                    vllm_root=old.VLLM, require_cuda=False)
            before = bounded.capture_base_resident(runner, pp_rank=rank,
                vllm_root=old.VLLM, require_cuda=False)
            self.assertEqual(before["max_model_len"], 32768)
            self.assertEqual(before["pp_layers"], [rank * 20, (rank + 1) * 20])
            post = bounded.capture_after_request(runner, pp_rank=rank,
                before=before, vllm_root=old.VLLM, require_cuda=False)
            self.assertTrue(post["selected_base_identity_unchanged"])

    def test_64k_and_post_request_context_drift_are_rejected(self):
        runner = self.runner()
        before = bounded.capture_base_resident(runner, pp_rank=0,
            vllm_root=old.VLLM, require_cuda=False)
        runner.vllm_config.model_config.max_model_len = 65536
        for capture in (lambda: bounded.capture_base_resident(runner, pp_rank=0,
                            vllm_root=old.VLLM, require_cuda=False),
                        lambda: bounded.capture_after_request(runner, pp_rank=0,
                            before=before, vllm_root=old.VLLM, require_cuda=False)):
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                capture()

    def test_selected_weight_and_quantization_checks_still_reject_drift(self):
        runner = self.runner()
        runner.model.language_model.model.layers[0].self_attn.o_proj.scheme.group_size = 64
        with self.assertRaisesRegex(ValueError, "compressed W4A16"):
            bounded.capture_base_resident(runner, pp_rank=0,
                vllm_root=old.VLLM, require_cuda=False)

        runner = self.runner()
        with torch.no_grad():
            runner.model.language_model.model.layers[0].input_layernorm.weight[0] += 1
        with self.assertRaisesRegex(ValueError, "resident tensor bytes differ"):
            bounded.capture_base_resident(runner, pp_rank=0,
                vllm_root=old.VLLM, require_cuda=False)

    def test_actual_site_binds_both_callbacks_and_rejects_foreign_hook(self):
        site = ROOT / "grpo_workstation_lab/adapters/qatservicev8_activation_site/sitecustomize.py"
        code = '''
import os, pathlib, sys, types
sys.path.insert(0, sys.argv[1])
root = pathlib.Path(sys.argv[2])
out = root / "experiments/QATSERVICEV8"
for name in ("capture", "imports"):
    (out / name).mkdir(parents=True, mode=0o700)
os.environ.update(GRPO_LAB_V2_RESIDENT_ENABLE="1", INVOCATION_ID="a" * 32,
    GRPO_LAB_QATSERVICEV8_ACTIVATION_CAPTURE_DIR=str(out / "capture"),
    GRPO_LAB_V2_IMPORT_DIR=str(out / "imports"))
activation = types.ModuleType("vllm30_v2_activation_v5")
def activate():
    assert os.environ["GRPO_LAB_CAPTURE_DIR"] == str(out / "capture")
activation.activate = activate
sys.modules[activation.__name__] = activation
import vllm30_v2_resident_hook_v5 as hook
if sys.argv[4] == "foreign":
    hook.capture_after_request = lambda: None
exec(compile(pathlib.Path(sys.argv[3]).read_text(), sys.argv[3], "exec"),
     {"__file__": str(root / "adapters/qatservicev8_activation_site/sitecustomize.py")})
import vllm30_v2_resident_identity_32k_v1 as bounded
assert hook.capture_base_resident is bounded.capture_base_resident
assert hook.capture_after_request is bounded.capture_after_request
assert hook.ResidentGuardError is bounded.ResidentGuardError
assert "GRPO_LAB_CAPTURE_DIR" not in os.environ
'''
        for mode in ("original", "foreign"):
            with tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, "-c", code,
                    str(ROOT / "grpo_workstation_lab/adapters"), directory,
                    str(site), mode], capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0 if mode == "original" else 86,
                                 result.stderr)
                receipts = list(Path(directory).glob("experiments/QATSERVICEV8/imports/eval-scope-*.json"))
                if mode == "original":
                    self.assertEqual(len(receipts), 1)
                    scope = json.loads(receipts[0].read_text())
                    self.assertEqual(scope["max_model_len"], 32768)
                    self.assertTrue(scope["base_and_post_request_bound"])
                else:
                    self.assertEqual(receipts, [])


if __name__ == "__main__":
    unittest.main()
