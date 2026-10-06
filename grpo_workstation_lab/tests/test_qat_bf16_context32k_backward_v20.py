"""Focused capacity12 reuse, factory25 binding and pre-CUDA proof guards."""

import copy
import hashlib
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_bf16_context32k_backward_v12 as prior
import qat_bf16_context32k_backward_v20 as candidate
import qat_bf16_recomputed_policy_v25 as factory25
import qat_recomputed_serial_update_v25 as learner


class NewNormFullCapacityTests(unittest.TestCase):
    def test_exact_proven_forward_backward_gradient_and_owner_gate_code(self):
        for name, function in prior.__dict__.items():
            if isinstance(function, FunctionType) and function.__globals__ is prior.__dict__:
                if name in ('run', 'execution_gate'):
                    bound = getattr(candidate, '_bound_' + name)
                else:
                    bound = getattr(candidate, name)
                self.assertIs(bound.__code__, function.__code__, name)
                self.assertIs(bound.__globals__, candidate.__dict__, name)
        self.assertIs(candidate._bound_run.__globals__['factory'], factory25)
        self.assertIs(candidate.gradient_audit, prior.gradient_audit)
        self.assertIs(candidate.old.activation_storage_context, prior.old.activation_storage_context)
        self.assertIs(factory25.init_policy, prior.factory.init_policy)
        self.assertEqual(candidate.RUN_ID, 'BF16CONTEXT32KBACKWARD20')
        self.assertEqual(candidate.UNIT, 'grpo-lab-bf16context32kbackward20.service')
        self.assertEqual((candidate.TOKENS, candidate.PROMPT_TOKENS, candidate.OUTPUT_TOKENS), (32768, 16384, 16384))
        policy = candidate.factory.make_policy(candidate.BASE)
        self.assertEqual(len(policy.state_dict()), 1053)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertEqual(sum(hasattr(m,'_actor_native_marlin_spec') for m in policy.modules()),410)
        self.assertEqual(sum(hasattr(m,'_actor_eager_norm_stem') for m in policy.modules()),421)
        self.assertEqual(learner.CONTRACT['native_QKV_group_count'],60)
        self.assertEqual(learner.CONTRACT['native_gate_up_group_count'],60)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertEqual(sum(getattr(m, '_grpo_actor_preweight_bf16', False) for m in policy.modules()), 361)
        self.assertEqual(sum(getattr(m, '_grpo_actor_v_rsqrt', False) for m in policy.modules()), 60)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))

    def test_actual_diagnostic_ids_and_action_count_are_balanced32768(self):
        config = SimpleNamespace(bos_token_id=2, vocab_size=262144)
        ids, positions = candidate.diagnostic_inputs(config, 'cpu')
        self.assertEqual(ids.numel(), 32768)
        self.assertEqual(positions.numel(), 16384)
        self.assertEqual(ids[0].item(), 2)
        self.assertTrue(torch.equal(positions, torch.arange(16384, 32768)))
        with self.assertRaises(ValueError):
            candidate.forward_backward(None, ids[:-1], positions)
        with self.assertRaises(ValueError):
            candidate.forward_backward(None, ids, positions[:-1])

    def test_new_runtime_and_stable_full_checkpoint_proof_before_CUDA(self):
        root = LAB.parent
        runtime_path = LAB / 'reports/k6_matched_cast25_actual_runtime_contract_CPU_v1.json'
        proof_path = LAB / 'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
        runtime = json.loads(runtime_path.read_text())
        manifest = {'factory': 'qat_bf16_recomputed_policy_v25', 'prompt_tokens': 16384,
            'action_tokens': 16384, 'rank': 32, 'alpha': 64,
            'bf16_reduced_precision_reduction': False,
            'update_runtime_contract_path': str(runtime_path),
            'checkpoint_full_hash_proof': str(proof_path), 'training_runtime_contract': runtime,
            'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (runtime_path, proof_path)}}
        with patch.object(candidate, '_bound_execution_gate', return_value=manifest):
            self.assertIs(candidate.execution_gate(), manifest)
        for key, wrong in (('factory', 'qat_bf16_recomputed_policy_v9'),
                           ('prompt_tokens', 32767), ('action_tokens', 1),
                           ('rank', 16), ('alpha', 32), ('bf16_reduced_precision_reduction', True)):
            changed = copy.deepcopy(manifest); changed[key] = wrong
            with patch.object(candidate, '_bound_execution_gate', return_value=changed), self.assertRaises(RuntimeError):
                candidate.execution_gate()
        changed = copy.deepcopy(manifest)
        changed['training_runtime_contract']['kind'] = 'qat_recomputed_serial_update_v16'
        with patch.object(candidate, '_bound_execution_gate', return_value=changed), self.assertRaises(RuntimeError):
            candidate.execution_gate()
        changed = copy.deepcopy(manifest)
        changed['source_sha256'][str(runtime_path.relative_to(root))] = '0'*64
        with patch.object(candidate, '_bound_execution_gate', return_value=changed), self.assertRaises(RuntimeError):
            candidate.execution_gate()
        self.assertEqual(runtime['eager_norm_count'],421)
        self.assertEqual(runtime['eager_norm_token_chunk'],1024)
        self.assertEqual(runtime['weighted_norm_count'], 361)
        self.assertEqual(runtime['weighted_norm_preweight_dtype'], 'previous_local_VJP_only_bfloat16')
        self.assertEqual(runtime['kind'], learner.CONTRACT['kind'])

    def test_precision_and_actual_receipt_scope_restore_after_fault(self):
        previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault():
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('capacity norm binding fault')
        try:
            for initial in (False, True):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
                with patch.object(candidate, '_bound_run', fault), self.assertRaisesRegex(RuntimeError, 'capacity norm binding fault'):
                    candidate.run()
                self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
        with patch.object(candidate, '_original_atomic_new_json') as write:
            candidate.atomic_new_json(Path('unused.json'), {'status': 'synthetic_capacity_backward_pass',
                'optimizer_steps': 0, 'GRPO_update_qualified': False})
            record = write.call_args.args[1]
            self.assertEqual(record['eager_norm_count'],421)
            self.assertEqual(record['eager_norm_token_chunk'],1024)
            self.assertEqual(record['native_cache_runtime']['CPU_limit_bytes'],306561024)
            self.assertEqual(record['native_cache_runtime']['CPU_cache_scope'],'one_current_layer')
            self.assertEqual(record['eager_norm_runtime']['norm_hooks'],421)
            self.assertFalse(record['eager_norm_runtime']['finite_precision_native_derivative_identity_proved'])
            self.assertEqual(record['weighted_norm_count'], 361)
            self.assertFalse(record['bf16_reduced_precision_reduction'])
            self.assertTrue(record['frozen_base_sentinels_unchanged'])
            self.assertEqual(record['optimizer_steps'], 0)
            self.assertFalse(record['GRPO_update_qualified'])
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
