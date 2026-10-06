"""CPU-only restore identity and optimizer digest checks; no model loading."""

import ast
import copy
from pathlib import Path
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / 'adapters/k6_restore_only_v1.py'
import sys
sys.path.insert(0, str(ENTRY.parent))
import k6_restore_only_v1 as restore


class RestoreOnlyTests(unittest.TestCase):
    def identity(self):
        source, contract, consumed = {'frozen': 'a'*64}, {'kind': 'fixed-v9'}, 'b'*64
        metadata = {'contract': contract, 'source_sha256': source, 'base_sha256': restore.controls.CHECKPOINT_SHA,
            'updates_completed': 1, 'applied_prepared_sha256': [consumed], 'source_policy_version': 'base',
            'policy_version': 'resum-k6-p1', 'adapter_sha256': 'c'*64,
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required',
            'rank_state_sha256': {str(rank): {'optimizer': 'd'*64, 'rng': 'e'*64} for rank in range(6)}}
        return metadata, source, contract, consumed

    def test_already_consumed_group_allowed_for_exact_zero_step_restore(self):
        metadata, source, contract, consumed = self.identity()
        restore.checkpoint_identity(metadata, source, contract, consumed)
        for field, value in [('updates_completed', 2), ('applied_prepared_sha256', ['different']),
                             ('policy_version', None), ('source_sha256', {'changed': 'a'*64})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                restore.checkpoint_identity({**metadata, field: value}, source, contract, consumed)

    def test_all_six_optimizer_and_rng_states_are_required(self):
        metadata, source, contract, consumed = self.identity()
        for fault in ('missing_rank', 'missing_rng', 'invalid_hash'):
            changed = copy.deepcopy(metadata)
            if fault == 'missing_rank': changed['rank_state_sha256'].pop('5')
            elif fault == 'missing_rng': changed['rank_state_sha256']['0'].pop('rng')
            else: changed['rank_state_sha256']['0']['rng'] = 'unknown'
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, 'six optimizer/RNG'):
                restore.checkpoint_identity(changed, source, contract, consumed)

    def test_scalar_steps_and_BF16_optimizer_bytes_are_compared(self):
        import torch
        state = {'state': {0: {'step': torch.tensor(1.),
            'exp_avg': torch.tensor([1., 2.], dtype=torch.bfloat16),
            'exp_avg_sq': torch.tensor([3., 4.], dtype=torch.bfloat16)}},
            'param_groups': [{'params': [0], 'lr': 1e-5}]}
        before = restore.state_summary(state)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'optimizer.pt'
            torch.save(state, path)
            restored = torch.load(path, weights_only=True)
        self.assertEqual(restore.state_summary(restored), before)
        self.assertEqual(before['optimizer_step_values'], [1.])
        restored['state'][0]['exp_avg'][1] = 2.5
        self.assertNotEqual(restore.state_summary(restored), before)
        self.assertFalse(torch.cuda.is_initialized())

    def test_no_optimizer_step_or_training_backward_in_entry(self):
        tree = ast.parse(ENTRY.read_text())
        calls = [node.func.attr for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertNotIn('step', calls)
        self.assertNotIn('backward', calls)
        self.assertIn('restore_resume', calls)
        self.assertIn('load_adapter', calls)


if __name__ == '__main__':
    unittest.main()
