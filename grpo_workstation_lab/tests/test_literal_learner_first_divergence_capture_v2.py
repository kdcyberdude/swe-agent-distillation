"""Exercise hooks against the real CPU meta factory's optional V projections."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import literal_learner_first_divergence_capture_v2 as capture
import qat_bf16_recomputed_policy_v26 as factory
from qat_train import BASE


class OptionalModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Creates only meta tensors; no checkpoint loading, FSDP, CUDA or forward.
        cls.policy = factory.make_policy(BASE)

    def test_real_meta_factory_optional_V_topology_installs_and_removes_hooks(self):
        rows = capture.LearnerRows().install(self.policy)
        try:
            missing = [i for i, layer in enumerate(self.policy.text_model.layers) if layer.self_attn.v_proj is None]
            self.assertEqual(missing, list(range(5, 60, 6)))
            self.assertEqual([item['layer_index'] for item in rows.omitted_modules], missing)
            self.assertTrue(all(item['module'] == 'v_proj' for item in rows.omitted_modules))
            self.assertEqual(len(rows.handles), 1121)
            self.assertTrue(all(value.is_meta for value in self.policy.parameters()))
            self.assertIs(capture.LearnerRows.save, capture.previous.LearnerRows.save)
            self.assertIs(capture.native_chunk_M_recorder, capture.previous.native_chunk_M_recorder)
        finally:
            rows.close()
        self.assertFalse(any(module._forward_hooks or module._forward_pre_hooks for module in self.policy.modules()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_unexpected_missing_module_is_not_silently_ignored(self):
        rows = capture.LearnerRows()
        with patch.object(self.policy.text_model.layers[5].self_attn, 'use_alternative_attention', False):
            with self.assertRaisesRegex(RuntimeError, 'Unexpected absent learner trace module: v_proj'):
                rows.install(self.policy)
        rows.close()
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
