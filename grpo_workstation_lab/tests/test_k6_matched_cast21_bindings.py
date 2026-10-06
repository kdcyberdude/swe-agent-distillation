"""Focused native20 binding with unchanged genuine parallel objective/export/restore checks."""

import copy
import hashlib
from pathlib import Path
import sys
from types import FunctionType
import unittest
from unittest.mock import patch
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_bf16_recomputed_policy_v9 as factory9
import qat_recomputed_serial_update_v18 as prior
import k6_restore_only_v11 as prior_restore
import qat_recomputed_serial_update_v21 as update
import k6_restore_only_v21 as restore


class MatchedCastNormBindingTests(unittest.TestCase):
    def test_norm_factory_keeps_actual_meta_topology_and_unmodified_parameter_keys(self):
        reference = factory9.make_policy(update.BASE)
        policy = update.factory.make_policy(update.BASE)
        self.assertEqual(set(policy.state_dict()), set(reference.state_dict()))
        self.assertEqual(len(policy.state_dict()), 1053)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        changed = []
        for (name, before), (after_name, after) in zip(reference.named_modules(), policy.named_modules()):
            self.assertEqual(name, after_name)
            if getattr(before, 'with_scale', False):
                changed.append(name)
                self.assertEqual(tuple(after.weight.shape), tuple(before.weight.shape))
                self.assertEqual(after.weight.requires_grad, before.weight.requires_grad)
                self.assertTrue(after._grpo_actor_preweight_bf16)
                self.assertEqual(after.forward.__func__.__module__, 'qat_actor_matched_cast_rmsnorm_v1')
            elif hasattr(before, 'with_scale'):
                self.assertFalse(after.with_scale)
                self.assertTrue(after._grpo_actor_v_rsqrt)
                self.assertEqual(after.forward.__func__.__module__, 'qat_actor_matched_cast_v_rsqrt_v1')
        self.assertEqual(sum(hasattr(m, '_actor_native_marlin_spec') for m in policy.modules()), 410)
        groups={m._actor_native_marlin_spec['group_stems'] for m in policy.modules() if hasattr(m,'_actor_native_marlin_spec')}
        self.assertEqual(len(groups),240)
        self.assertEqual(sum(len(g)==3 for g in groups),60)
        self.assertEqual(sum(len(g)==2 for g in groups),60)
        self.assertEqual(update.CONTRACT['native_base_projection_count'],410)
        self.assertEqual(update.CONTRACT['native_QKV_group_count'],60)
        self.assertEqual(update.CONTRACT['native_gate_up_group_count'],60)
        self.assertEqual(len(policy._native_geometry_registry),262)
        self.assertEqual(sum(getattr(m.forward,'__func__',None).__name__ == '_geometry_native_linear_forward' for m in policy.modules() if getattr(m.forward,'__func__',None)),410)
        self.assertEqual(update.CONTRACT['native_projection_generated_M'],8)
        self.assertFalse(update.CONTRACT['native_projection_physical_actor_prefill_M_proved'])
        self.assertEqual(len(changed), 361)
        self.assertEqual(sum(getattr(m, '_grpo_actor_v_rsqrt', False) for m in policy.modules()), 60)
        self.assertFalse(update.CONTRACT['initial_embedding_variance'])
        self.assertEqual(update.CONTRACT['actor_arithmetic_candidate'], 'QATSERVICEV93_emulate_precision_casts_true')
        self.assertEqual(update.CONTRACT['weighted_norm_preweight_dtype'], 'bfloat16')

    def test_unchanged_update16_functions_resolve_new_factory_and_fixed_audit(self):
        for name, function in prior.__dict__.items():
            if name in ('bound', 'value') or not isinstance(function, FunctionType):
                continue
            if function.__globals__ is prior.__dict__:
                self.assertIs(getattr(update, name).__code__, function.__code__, name)
                self.assertIs(getattr(update, name).__globals__, update.__dict__, name)
        self.assertIs(update.serialized_segment_schedule, update.parallel_segment_schedule)
        self.assertIs(update._update.__globals__['factory'], update.factory)
        self.assertEqual(update.CONTRACT['schedule'], prior.CONTRACT['schedule'])
        self.assertFalse(update.CONTRACT['bf16_reduced_precision_reduction'])
        for threshold in (128, .02, .1):
            self.assertIn(threshold, update.audit_rollout_parity.__code__.co_consts)
        self.assertEqual(update.SOURCE_RECORD.name, 'qat_recomputed_serial_update_v21_CPU_candidate.json')
        self.assertEqual(update.ADMISSIONS.name, 'recomputed_serial_learner_admissions_v21.json')

    def test_actual_fresh_group_has_exact_130_segments_in_22_parallel_rounds(self):
        prepared = LAB / 'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json'
        provenance = prepared.with_name('prepared_rollouts_provenance.json')
        self.assertEqual(hashlib.sha256(prepared.read_bytes()).hexdigest(),
            'e196eb779540c07eb7924cfdc2d3255bbe247525b4c462fb03adde549c32f9be')
        self.assertEqual(hashlib.sha256(provenance.read_bytes()).hexdigest(),
            '6d680d707454764f1e2aa52fbbae1cb744f0099ae3bc2d69e8743137da8afe15')
        rollouts = update.validate_rollouts(prepared, 'base', restore.controls.CHECKPOINT_SHA, 32768)
        self.assertEqual([r.reward for r in rollouts], [1., 1., 0., 1., 1., 1.])
        advantages = update.old.resum.rollout_advantages(rollouts)
        self.assertTrue(any(advantages.values()))
        self.assertEqual(sum(s.action_count for r in rollouts for s in r.segments), 44754)
        flat = [(r, s, advantages[(r.task_id, r.rollout_id)]) for r in rollouts for s in r.segments]
        self.assertEqual(len(flat), 130)
        seen = []
        counts = []
        for rank in range(6):
            schedule = update.parallel_segment_schedule(rollouts, advantages, rank=rank, world_size=6)
            self.assertEqual(len(schedule), 22)
            counts.append(sum(real for _, _, _, real in schedule))
            for index, (r, s, advantage, real) in enumerate(schedule):
                if real:
                    expected = flat[index * 6 + rank]
                    self.assertIs(r, expected[0])
                    self.assertIs(s, expected[1])
                    self.assertEqual(advantage, expected[2])
                    seen.append(index * 6 + rank)
                else:
                    self.assertEqual(len(s.input_ids), 2)
                    self.assertEqual(tuple(s.action_mask), (False, True))
                    self.assertEqual(advantage, 0.)
        self.assertEqual(counts, [22, 22, 22, 22, 21, 21])
        self.assertEqual(sorted(seen), list(range(130)))

    def test_restore_imports_only21_and_rejects_previous_contract(self):
        for name, function in prior_restore.__dict__.items():
            if name in ('bound', 'value') or not isinstance(function, FunctionType):
                continue
            if function.__globals__ is prior_restore.__dict__:
                bound = getattr(restore, name)
                self.assertEqual(bound.__code__.co_code, function.__code__.co_code, name)
                self.assertEqual(bound.__code__.co_consts, function.__code__.co_consts, name)
                self.assertEqual(bound.__code__.co_names, tuple('qat_recomputed_serial_update_v21'
                    if n == 'qat_recomputed_serial_update_v11' else n for n in function.__code__.co_names), name)
                self.assertIs(bound.__globals__, restore.__dict__)
        for function in (restore.preflight, restore._bound_run):
            self.assertIn('qat_recomputed_serial_update_v21', function.__code__.co_names)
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

    def test_precision_body_fault_restores_both_original_values(self):
        previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('norm update binding fault')
        try:
            for initial in (False, True):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
                for module, target, call in ((update, '_bound_update', update.update),
                                            (restore, '_bound_run', restore.run)):
                    with patch.object(module, target, fault), self.assertRaisesRegex(RuntimeError, 'norm update binding fault'):
                        call(None)
                    self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
