"""CPU boundaries for isolated shared-host adapters; no model or runtime proof."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'adapters'))
import BASE_shared_host_cycle_common_v1 as c
import BASE_shared_host_cycle_worker_v1 as w


class SharedCycleCPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(dist.is_initialized())

    def test_effective_original_core_and_new_entry_bindings(self):
        self.assertIs(w.clip_and_step, w.original_update.clip_and_step)
        self.assertIs(c._owned_start.__globals__['preflight'], c.preflight)
        self.assertIs(c._owned_start.__globals__['coordinator_owner_gate'], c.coordinator_owner_gate)
        self.assertIs(w._update.__globals__, w.__dict__)
        self.assertIs(w._restore.__globals__, w.__dict__)
        self.assertIs(c.diagnostic_metadata.__globals__, c.__dict__)
        self.assertIs(c.validate_diagnostic_export.__globals__, c.__dict__)
        self.assertEqual(c._attention_changes, 1)
        self.assertEqual(w._initial_changes, {'arm': 2, 'baseline': 1, 'prior': 1})
        self.assertFalse(c.PROFILE['private_whole_CPU_cache'])
        self.assertFalse(c.PROFILE['shared_backing_released_before_step'])
        with self.assertRaises(ValueError): w.run(Path('/tmp/unused-fixture'), 'unknown')

    def test_backward_summary_and_exact_guard_precede_original_sole_step(self):
        tree = w._run_trees['_update']
        scope = next(node for node in ast.walk(tree) if isinstance(node, ast.With))
        bodies = [ast.unparse(node) for node in scope.body]
        summary = next(index for index, text in enumerate(bodies) if 'backward-before-comparison-rank' in text)
        compare = next(index for index, text in enumerate(bodies) if text.startswith('comparison = compare_before_step'))
        final_summary = next(index for index, text in enumerate(bodies) if "f'backward-rank{rank}.json'" in text)
        ready = next(index for index, text in enumerate(bodies) if 'Shared READY/inputs changed before sole step' in text)
        step = next(index for index, text in enumerate(bodies) if text.startswith('scale = clip_and_step'))
        self.assertLess(summary, compare); self.assertLess(compare, final_summary)
        self.assertLess(final_summary, ready); self.assertLess(ready, step)
        self.assertEqual(sum(text.startswith('scale = clip_and_step') for text in bodies), 1)
        restore = ast.unparse(w._run_trees['_restore'])
        self.assertIn('verify_restored_against_historical', restore)
        self.assertNotIn('learner.factory.make_policy', restore)
        self.assertNotIn('optimizer.step(', restore)

    def test_split_objective_and_gradient_failures_are_persisted_at_step0(self):
        with tempfile.TemporaryDirectory(dir=G / 'reports') as directory:
            root = Path(directory); previous = root / 'historical-gradients.fixture'; previous.write_bytes(b'CPU-only')
            baseline = {'diagnostic_gradients': {'path': str(previous), 'sha256': c.controls.digest(previous)},
                'backward': {'losses': [1.], 'grad_norm': 2.}}
            good = {'losses': [1.], 'grad_norm': 2., 'all240_packed_buffers_match_baseline': True,
                'all_original_call_selected_forward_outputs_exact_equal': True}
            cases = [('losses', [1.0001]), ('grad_norm', 2.0001), ('all240_packed_buffers_match_baseline', False),
                ('all_original_call_selected_forward_outputs_exact_equal', False), ('gradient', False)]
            with patch.object(w, 'historical_record', return_value=baseline), \
                    patch.object(dist, 'all_reduce', lambda *args, **kwargs: None), \
                    patch.object(w.learner, '_OPTIMIZER_STEPS', 0):
                for index, (key, value) in enumerate(cases):
                    output = root / str(index); output.mkdir()
                    result = dict(good)
                    if key != 'gradient': result[key] = value
                    with patch.object(w, 'compare_gradients', return_value={'all_six_ranks_exact_equal': key != 'gradient'}):
                        with self.assertRaisesRegex(ValueError, 'optimizer step is refused'):
                            w.compare_before_step(Path('/tmp/unused'), {}, c.ARM, 0, result, {}, 'cpu', output)
                    raw = json.loads((output / 'comparison-before-step-rank0.json').read_text())
                    self.assertEqual(raw['candidate_optimizer_steps_at_comparison'], 0)
                    self.assertEqual(set(raw['all6_objective_flags']), {'losses_exact', 'grad_norm_exact',
                        'all240_packed_buffers_exact', 'all_original_selected_forward_outputs_exact'})
                    if key != 'gradient': self.assertFalse(all(raw['all6_objective_flags'].values()))

    def test_all61_actual_original_attention_configs(self):
        configs = [SimpleNamespace(_attn_implementation=c.PROFILE['attention_backend']) for _ in range(61)]
        policy = SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(config=config)) for config in configs[1:]]))
        w.require_original_attention(policy)
        configs[30]._attn_implementation = 'gemma_short_local_head8_attention_v1'
        with self.assertRaises(ValueError): w.require_original_attention(policy)

    def test_updated_and_same_rank_full_restore_equality_no_tolerance(self):
        state, rng = {'CPU_fixture_only': 1}, {'CPU_fixture_only': 2}
        scores = torch.full((259,), -.5)
        old = {'adapter_sha256': 'fixture', 'optimizer_state': state, 'CPU_CUDA_RNG': rng,
            'sampled_action_scores': scores.tolist()}
        segment = SimpleNamespace(input_ids=tuple(range(1561)))
        with patch.object(w, 'historical_record', return_value=old):
            w.verify_updated_against_historical({}, 4, 'fixture', state, rng)
            w.verify_restored_against_historical({}, 4, 'fixture', state, rng, scores, segment)
            with self.assertRaises(ValueError): w.verify_updated_against_historical({}, 4, 'changed', state, rng)
            with self.assertRaises(ValueError): w.verify_updated_against_historical({}, 4, 'fixture', {}, rng)
            scores[0] += .000001
            with self.assertRaises(ValueError):
                w.verify_restored_against_historical({}, 4, 'fixture', state, rng, scores, segment)

    def test_real_owned_header_rejects_namespace_before_CUDA(self):
        path = c.LAB / 'experiments/RESUMBASESHARED1/manifest.json'
        with patch.object(c.controls, 'read_json', return_value={'id': 'wrong'}), \
                patch.object(torch.cuda, 'set_device', side_effect=AssertionError('CUDA must not be reached')):
            with self.assertRaisesRegex(ValueError, 'isolated full144'):
                c._owned_start(path)

    def test_shared_packet_link_and_review_corruption_refuse(self):
        with tempfile.TemporaryDirectory(dir=G / 'reports') as directory:
            root = Path(directory); packet = root / 'packet.json'; review = root / 'review.json'
            p = {'kind': 'BASE_shared_host_cycle_v1_CPU_candidate', 'CUDA_initialized': False,
                'source_sha256': {'fixture_only': '0' * 64}}
            packet.write_text(json.dumps(p)); link = {'path': str(packet), 'sha256': c.controls.digest(packet)}
            base = {'kind': 'BASE_shared_host_cycle_v1_independent_source_review', 'status': 'pass_CPU_source_scope_only',
                'independent_review': True, 'reviewed_packet': link, 'source_sha256': p['source_sha256']}
            for key, value in [('status', 'failure'), ('independent_review', False), ('source_sha256', {})]:
                row = {**base, key: value}; review.write_text(json.dumps(row))
                manifest = {'diagnostic_source_packet': link,
                    'diagnostic_source_review': {'path': str(review), 'sha256': c.controls.digest(review)},
                    'source_sha256': p['source_sha256']}
                with self.assertRaises(ValueError): c.source_review_gate(manifest)
            with self.assertRaises(ValueError): c.check_link({'path': str(packet), 'sha256': 'f' * 64})


if __name__ == '__main__':
    unittest.main()
