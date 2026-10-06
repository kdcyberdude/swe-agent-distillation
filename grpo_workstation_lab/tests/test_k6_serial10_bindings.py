"""CPU guards for the narrow factory10 update and zero-step restore binding."""

import copy
from pathlib import Path
import sys
from types import FunctionType
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_recomputed_serial_update_v9 as serial9
import qat_recomputed_serial_update_v10 as serial10
import qat_bf16_recomputed_policy_v10 as factory10
import k6_restore_only_v1 as restore1
import k6_restore_only_v10 as restore10


class Serial10BindingTests(unittest.TestCase):
    def test_update_bytecode_and_all_action_audit_are_unchanged(self):
        for name, value in serial9.__dict__.items():
            if name not in ('bound', 'value') and isinstance(value, FunctionType) and value.__globals__ is serial9.__dict__:
                bound = getattr(serial10, name)
                self.assertIs(bound.__code__, value.__code__, name)
                self.assertIs(bound.__globals__, serial10.__dict__, name)
        self.assertIs(serial10.factory, factory10)
        self.assertIn(128, serial10.audit_rollout_parity.__code__.co_consts)
        self.assertIn(.02, serial10.audit_rollout_parity.__code__.co_consts)
        self.assertIn(.10, serial10.audit_rollout_parity.__code__.co_consts)
        self.assertEqual(serial10.CONTRACT, {**serial9.CONTRACT,
            'kind': 'qat_recomputed_serial_update_v10',
            'mlp_arithmetic': 'actor_FP32_tanh_GELU_up_product_single_BF16_round'})
        self.assertNotEqual(serial10.SOURCE_RECORD, serial9.SOURCE_RECORD)
        self.assertNotEqual(serial10.ADMISSIONS, serial9.ADMISSIONS)

    def test_restore_changes_only_the_static_learner_import(self):
        for name, value in restore1.__dict__.items():
            if isinstance(value, FunctionType) and value.__globals__ is restore1.__dict__:
                bound = getattr(restore10, name)
                self.assertEqual(bound.__code__.co_code, value.__code__.co_code, name)
                self.assertEqual(bound.__code__.co_consts, value.__code__.co_consts, name)
                self.assertEqual(bound.__code__.co_names, tuple(
                    'qat_recomputed_serial_update_v10' if entry == 'qat_recomputed_serial_update_v9' else entry
                    for entry in value.__code__.co_names), name)
                self.assertIs(bound.__globals__, restore10.__dict__, name)
        self.assertEqual(restore10.SOURCE_RECORD, serial10.SOURCE_RECORD)
        for function in (restore10.preflight, restore10.run):
            self.assertIn('qat_recomputed_serial_update_v10', function.__code__.co_names)
            self.assertNotIn('qat_recomputed_serial_update_v9', function.__code__.co_names)

    def test_old_contract_or_source_cannot_restore_as_factory10(self):
        source = {'new_factory10': 'a'*64}
        consumed = 'b'*64
        metadata = {'contract': serial10.CONTRACT, 'source_sha256': source,
            'base_sha256': restore10.controls.CHECKPOINT_SHA, 'updates_completed': 1,
            'applied_prepared_sha256': [consumed], 'source_policy_version': 'base',
            'policy_version': 'resum-k6-p1', 'adapter_sha256': 'c'*64,
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required',
            'rank_state_sha256': {str(rank): {'optimizer': 'd'*64, 'rng': 'e'*64} for rank in range(6)}}
        restore10.checkpoint_identity(metadata, source, serial10.CONTRACT, consumed)
        for key, value in [('contract', serial9.CONTRACT), ('source_sha256', {'frozen9': 'a'*64}),
                           ('updates_completed', 2), ('applied_prepared_sha256', ['different'])]:
            changed = copy.deepcopy(metadata)
            changed[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                restore10.checkpoint_identity(changed, source, serial10.CONTRACT, consumed)
        self.assertFalse(serial10.torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
