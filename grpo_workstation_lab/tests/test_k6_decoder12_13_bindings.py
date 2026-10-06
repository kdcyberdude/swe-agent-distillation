"""CPU guards for two conditional factory arms and unchanged update/restore11."""

import copy
from pathlib import Path
import sys
from types import FunctionType
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
import qat_recomputed_serial_update_v11 as frozen_update
import k6_restore_only_v11 as frozen_restore
import qat_recomputed_serial_update_v12 as update12
import qat_recomputed_serial_update_v13 as update13
import k6_restore_only_v12 as restore12
import k6_restore_only_v13 as restore13
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
from qat_actor_aligned_qk_rope_v1 import fused_attention_forward
from qat_actor_fused_norm_residual_v1 import actor_fused_decoder_forward

ARMS = ((12, update12, restore12), (13, update13, restore13))


class DecoderBindingTests(unittest.TestCase):
    def test_actual60_meta_factories_have_distinct_GELU_choices_and_shared_loader(self):
        for version, update, _ in ARMS:
            policy = update.factory.make_policy(update.BASE)
            self.assertEqual(len(policy.text_model.layers), 60)
            self.assertIs(update.factory.init_policy, frozen_update.factory.init_policy)
            self.assertIs(update.factory.bf16_lora_forward, frozen_update.factory.bf16_lora_forward)
            for layer in policy.text_model.layers:
                self.assertIs(layer.forward.__func__, actor_fused_decoder_forward)
                self.assertIs(layer.self_attn.forward.__func__, fused_attention_forward)
                self.assertIs(layer.mlp._original_forward,
                              Gemma4TextMLP.forward if version == 12 else actor_aligned_gelu_forward)
            self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
            self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
            self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
            del policy
        self.assertIn('unchanged_factory9', update12.CONTRACT['mlp_arithmetic'])
        self.assertEqual(update13.CONTRACT['mlp_arithmetic'], frozen_update.CONTRACT['mlp_arithmetic'])

    def test_every_update11_function_code_is_reused_with_new_factory_globals(self):
        for version, update, _ in ARMS:
            for name, function in frozen_update.__dict__.items():
                if name in ('bound', 'value') or not isinstance(function, FunctionType):
                    continue
                if function.__globals__ is frozen_update.__dict__:
                    bound = getattr(update, name)
                    self.assertIs(bound.__code__, function.__code__, name)
                    self.assertIs(bound.__globals__, update.__dict__, name)
            self.assertIs(update.serialized_segment_schedule, update.parallel_segment_schedule)
            self.assertIs(update._update.__globals__['factory'], update.factory)
            self.assertEqual(update.CONTRACT['schedule'], frozen_update.CONTRACT['schedule'])
            self.assertFalse(update.CONTRACT['bf16_reduced_precision_reduction'])
            self.assertIn(128, update.audit_rollout_parity.__code__.co_consts)
            self.assertIn(.02, update.audit_rollout_parity.__code__.co_consts)
            self.assertIn(.10, update.audit_rollout_parity.__code__.co_consts)
            self.assertEqual(update.SOURCE_RECORD.name, f'qat_recomputed_serial_update_v{version}_CPU_candidate.json')
            self.assertEqual(update.ADMISSIONS.name, f'recomputed_serial_learner_admissions_v{version}.json')

    def test_restore11_changes_only_static_learner_imports_and_source_record(self):
        for version, update, restore in ARMS:
            for name, function in frozen_restore.__dict__.items():
                if name in ('bound', 'value') or not isinstance(function, FunctionType):
                    continue
                if function.__globals__ is frozen_restore.__dict__:
                    bound = getattr(restore, name)
                    self.assertEqual(bound.__code__.co_code, function.__code__.co_code, name)
                    self.assertEqual(bound.__code__.co_consts, function.__code__.co_consts, name)
                    self.assertEqual(bound.__code__.co_names, tuple(
                        f'qat_recomputed_serial_update_v{version}' if n == 'qat_recomputed_serial_update_v11' else n
                        for n in function.__code__.co_names), name)
                    self.assertIs(bound.__globals__, restore.__dict__, name)
            self.assertEqual(restore.SOURCE_RECORD, update.SOURCE_RECORD)
            for function in (restore.preflight, restore._bound_run):
                self.assertIn(f'qat_recomputed_serial_update_v{version}', function.__code__.co_names)
                self.assertNotIn('qat_recomputed_serial_update_v11', function.__code__.co_names)

    def test_contracts_reject_cross_arm_and_prior_checkpoints(self):
        source, consumed = {'frozen_scope': 'a'*64}, 'b'*64
        for _, update, restore in ARMS:
            metadata = {'contract': update.CONTRACT, 'source_sha256': source,
                'base_sha256': restore.controls.CHECKPOINT_SHA, 'updates_completed': 1,
                'applied_prepared_sha256': [consumed], 'source_policy_version': 'base',
                'policy_version': 'resum-k6-p1', 'adapter_sha256': 'c'*64,
                'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required',
                'rank_state_sha256': {str(r): {'optimizer': 'd'*64, 'rng': 'e'*64} for r in range(6)}}
            restore.checkpoint_identity(metadata, source, update.CONTRACT, consumed)
            for wrong in (frozen_update.CONTRACT, update13.CONTRACT if update is update12 else update12.CONTRACT):
                changed = copy.deepcopy(metadata)
                changed['contract'] = wrong
                with self.assertRaises(ValueError):
                    restore.checkpoint_identity(changed, source, update.CONTRACT, consumed)

    def test_cloned_update_and_restore_keep_nested_precision_scope_and_finally(self):
        original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('injected arm body fault')
        try:
            for initial in (False, True):
                for _, update, restore in ARMS:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
                    for module, target, call in ((update, '_bound_update', update.update),
                                                 (restore, '_bound_run', restore.run)):
                        with patch.object(module, target, fault), self.assertRaisesRegex(RuntimeError, 'arm body fault'):
                            call(None)
                        self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
