"""Independent CPU negative checks for the new diagnostic cycle boundaries."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import BASE_cache_matched_cycle_update_worker_v1 as update
import launch_BASE_cache_matched_cycle_parent_v1 as parent


class IndependentCycleChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_gradients_cannot_override_wrong_objective_or_forward(self):
        comparison = {'all_six_ranks_exact_equal': True, 'global_unequal_elements': 0,
            'global_max_abs_difference': 0, 'global_relative_l2_difference': 0,
            'comparison_tolerance': None}
        valid = {'losses': [1.], 'grad_norm': 2., 'all240_packed_buffers_match_baseline': True,
            'all_original_call_selected_forward_outputs_exact_equal': True}
        baseline = {'diagnostic_gradients': {'path': '/CPU_only', 'sha256': 'CPU'},
            'backward': {'losses': [1.], 'grad_norm': 2.}}
        for changed in ({'losses': [1.125]}, {'grad_norm': 2.125},
            {'all240_packed_buffers_match_baseline': False},
            {'all_original_call_selected_forward_outputs_exact_equal': False}):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with (patch.object(update, 'phase_record', return_value=baseline),
                    patch.object(update.controls, 'digest', return_value='CPU'),
                    patch.object(update, 'compare_gradients', return_value=comparison),
                    patch.object(torch.distributed, 'all_reduce'),
                    patch.object(update.learner, '_OPTIMIZER_STEPS', 0),
                    patch.object(update.learner, 'guarded_optimizer_step') as step):
                    with self.assertRaisesRegex(ValueError, 'optimizer step is refused'):
                        update.compare_before_step(root / 'manifest', {}, parent.ARMS[1],
                            0, {**valid, **changed}, {}, 'cpu', root)
                saved = json.loads((root / 'comparison-before-step-rank0.json').read_text())
                self.assertTrue(saved['all_six_ranks_exact_equal'])
                self.assertFalse(saved['all6_original_losses_norm_forward_and240_buffers_exact'])
                self.assertEqual(saved['candidate_optimizer_steps_at_comparison'], 0)
                step.assert_not_called()

    def test_review_flags_do_not_substitute_for_exact_packet_identity(self):
        digest = 'a' * 64
        valid = {'kind': 'BASE_cache_matched_cycle_v1_independent_source_review',
            'status': 'pass_CPU_source_scope_only', 'independent_review': True,
            'blocking_source_findings': [],
            'reviewed_packet': {'path': str(parent.PACKET), 'sha256': digest}}
        for changed in ({'kind': 'older_review'}, {'independent_review': False},
            {'blocking_source_findings': ['unresolved']},
            {'reviewed_packet': {'path': str(parent.PACKET), 'sha256': 'b' * 64}}):
            with self.subTest(changed=changed), patch.object(parent.c, 'checked', return_value={**valid, **changed}):
                with self.assertRaisesRegex(RuntimeError, 'Exact focused independent'):
                    parent.review_gate({'path': '/CPU_fixture', 'sha256': 'c' * 64}, digest)

    def test_phase_completion_refuses_a_still_live_process(self):
        with tempfile.TemporaryDirectory(dir=parent.R) as directory:
            root = Path(directory); output = root / 'update'; output.mkdir()
            (root / 'manifest.json').write_text('{}')
            manifest = {'resource_request': {'artifact_root': str(root)}, 'source_sha256': {},
                'diagnostic_runtime_profile': parent.PROFILE}
            owner = {'invocation_id': 'CPU_invocation', 'control_group': '/CPU_group'}
            ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
            for rank in range(6):
                row = {'status': 'diagnostic_update_export_reload_complete', 'rank': rank,
                    'arm': 'baseline', 'phase': 'update', 'optimizer_steps': 1,
                    'invocation_id': owner['invocation_id'], 'worker_cgroup': '0::/CPU_group',
                    'manifest_sha256': parent.p.sha(root / 'manifest.json'), 'source_sha256': {},
                    'diagnostic_runtime_profile': parent.PROFILE, 'production_admission': False,
                    'input_consumption': False, 'worker_pid': os.getpid() if rank == 0 else 2000000000 + rank,
                    'worker_start_ticks': ticks if rank == 0 else 1}
                (output / f'rank_{rank}_result.json').write_text(json.dumps(row))
            with self.assertRaisesRegex(RuntimeError, 'process has not closed'):
                parent.require_phase_rows(manifest, owner, 'baseline', 'update', output)

    def test_last_rank_saved_state_and_restored_scores_are_required(self):
        audit = {'strict_native_current_behavior_parity_passed': True, 'calls': 144,
            'actions': 61527, 'nonempty_compaction_intervals': 13, 'mean_limit': .02,
            'max_limit': .1, 'mean_abs_error': 0., 'max_abs_error': 0.}
        backward = {'complete_group_backward': True, 'selected_original_calls': 144,
            'training_macro_rounds': 24, 'real_call_forwards': 24, 'losses': [1.] * 24,
            'actual_learner_selected_forward_outputs': [0.] * 24,
            'original_native_objective_loss_exact': True, 'control_deterministic_algorithms': True,
            'control_deterministic_warn_only': False, 'grad_norm': 2., 'original_native_audit': audit,
            'cache_profile': {'prepared_buffers': {str(i): 'CPU' for i in range(240)},
                'prepared_unique_bytes': 16535715840},
            'attention_config_restored_to_original_V8_before_step': True}
        state = {'tensor_count': 3, 'optimizer_step_values': [1.], 'digest': 'CPU_fixture'}
        row = {'adapter_sha256': 'CPU_adapter', 'optimizer_state': state, 'CPU_CUDA_RNG': 'CPU_rng',
            'initial_state': {'adapter_sha256': 'CPU_initial', 'optimizer_state': 'CPU_empty',
                'CPU_CUDA_RNG': 'CPU_initial_rng', 'historical_training_before_adapter_checksum': 'UNOBSERVED'},
            'comparison_before_step': {'all_six_ranks_exact_equal': True, 'global_unequal_elements': 0,
                'global_max_abs_difference': 0, 'global_relative_l2_difference': 0,
                'all6_original_losses_norm_forward_and240_buffers_exact': True},
            'backward': backward, 'export_reload_exact': True, 'frozen_base_sentinels_unchanged': True,
            'initial_AdamW_and_RNG_unchanged_through_backward': True,
            'cache_closed_before_step': {'whole_CPU_cache_scope_closed': True,
                'attention_config_restored_to_original_V8_before_step': True}}
        restored = {'adapter_sha256': row['adapter_sha256'], 'optimizer_state': state,
            'CPU_CUDA_RNG': row['CPU_CUDA_RNG'], 'CPU_CUDA_RNG_exact': True,
            'exported_vs_restored_scores_exact': True, 'sampled_action_scores': [0.]}
        arms = {}
        for arm in parent.ARMS:
            updates = {str(rank): copy.deepcopy(row) for rank in range(6)}
            for value in updates.values():
                value['backward']['attention_backend'] = ('gemma_tiled_efficient_training_v8'
                    if arm == 'baseline' else 'gemma_short_local_head8_attention_v1')
            arms[arm] = {'rows': {'update': updates,
                'restore': {str(rank): copy.deepcopy(restored) for rank in range(6)}}}
        self.assertTrue(parent.compare_completed(arms)['all6_updated_adapter_AdamW_RNG_exact'])
        for phase, key, value in (('update', 'CPU_CUDA_RNG', 'wrong_rng'),
            ('update', 'optimizer_state', {**state, 'digest': 'wrong_tensor_bytes'}),
            ('restore', 'sampled_action_scores', [.125])):
            changed = copy.deepcopy(arms)
            changed[parent.ARMS[1]]['rows'][phase]['5'][key] = value
            with self.subTest(phase=phase, key=key), self.assertRaises(RuntimeError):
                parent.compare_completed(changed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
