"""Focused plain factory9, parallel learner and zero-step restore binding guards."""

import copy
from pathlib import Path
import sys
from types import FunctionType
import unittest
from unittest.mock import patch
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_bf16_recomputed_policy_v9 as factory9
import qat_recomputed_serial_update_v11 as prior
import k6_restore_only_v11 as prior_restore
import qat_recomputed_serial_update_v16 as update
import k6_restore_only_v16 as restore


class MatchedCastBindingTests(unittest.TestCase):
    def test_plain_factory9_meta_topology_has_no_old_actor_overlays(self):
        self.assertIs(update.factory, factory9)
        policy = update.factory.make_policy(update.BASE)
        for layer in policy.text_model.layers:
            self.assertIs(layer.mlp._original_forward, Gemma4TextMLP.forward)
            self.assertNotIn('qat_actor_', layer.forward.__func__.__module__)
            self.assertNotIn('qat_actor_', layer.self_attn.forward.__func__.__module__)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertEqual(len(policy.state_dict()), 1053)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertFalse(update.CONTRACT['initial_embedding_variance'])
        self.assertEqual(update.CONTRACT['actor_arithmetic_candidate'], 'QATSERVICEV93_emulate_precision_casts_true')

    def test_reviewed_parallel11_code_gate_and_globals_are_exact(self):
        for name, function in prior.__dict__.items():
            if name in ('bound', 'value') or not isinstance(function, FunctionType):
                continue
            if function.__globals__ is prior.__dict__:
                self.assertIs(getattr(update, name).__code__, function.__code__, name)
                self.assertIs(getattr(update, name).__globals__, update.__dict__, name)
        self.assertIs(update.serialized_segment_schedule, update.parallel_segment_schedule)
        self.assertIs(update._update.__globals__['factory'], factory9)
        self.assertEqual(update.CONTRACT['schedule'], prior.CONTRACT['schedule'])
        self.assertFalse(update.CONTRACT['bf16_reduced_precision_reduction'])
        for threshold in (128, .02, .1):
            self.assertIn(threshold, update.audit_rollout_parity.__code__.co_consts)
        self.assertEqual(update.SOURCE_RECORD.name, 'qat_recomputed_serial_update_v16_CPU_candidate.json')

    def test_restore_imports_and_checkpoint_reject_prior_contract(self):
        for name, function in prior_restore.__dict__.items():
            if name in ('bound', 'value') or not isinstance(function, FunctionType):
                continue
            if function.__globals__ is prior_restore.__dict__:
                bound = getattr(restore, name)
                self.assertEqual(bound.__code__.co_code, function.__code__.co_code, name)
                self.assertEqual(bound.__code__.co_consts, function.__code__.co_consts, name)
                self.assertEqual(bound.__code__.co_names, tuple('qat_recomputed_serial_update_v16'
                    if n == 'qat_recomputed_serial_update_v11' else n for n in function.__code__.co_names), name)
                self.assertIs(bound.__globals__, restore.__dict__)
        for function in (restore.preflight, restore._bound_run):
            self.assertIn('qat_recomputed_serial_update_v16', function.__code__.co_names)
        self.assertEqual(restore.SOURCE_RECORD, update.SOURCE_RECORD)
        source, consumed = {'scope': 'a'*64}, 'b'*64
        metadata = {'contract': update.CONTRACT, 'source_sha256': source,
            'base_sha256': restore.controls.CHECKPOINT_SHA, 'updates_completed': 1,
            'applied_prepared_sha256': [consumed], 'source_policy_version': 'base',
            'policy_version': 'resum-k6-p1', 'adapter_sha256': 'c'*64,
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required',
            'rank_state_sha256': {str(r): {'optimizer': 'd'*64, 'rng': 'e'*64} for r in range(6)}}
        restore.checkpoint_identity(metadata, source, update.CONTRACT, consumed)
        changed = copy.deepcopy(metadata)
        changed['contract'] = prior.CONTRACT
        with self.assertRaises(ValueError):
            restore.checkpoint_identity(changed, source, update.CONTRACT, consumed)

    def test_precision_fault_restores_both_initial_values_without_CUDA(self):
        previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('matched-cast binding fault')
        try:
            for initial in (False, True):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
                for module, target, call in ((update, '_bound_update', update.update),
                                            (restore, '_bound_run', restore.run)):
                    with patch.object(module, target, fault), self.assertRaisesRegex(RuntimeError, 'matched-cast binding fault'):
                        call(None)
                    self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
