"""Pure CPU interpretation/lease fixtures; no actual outcomes or runtime reads."""
import copy
import io
import os
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_final_paired_internal_v1 as c


def fixture():
    manifest, _ = c.immutable_inputs()
    episodes = [{**{key: row[key] for key in ('arm', 'task_number', 'instance_id', 'seed')},
        'rollout_index': row['attempt_index'], 'status': 'complete', 'request_ids': ['CPU-' + str(row['attempt_index'])],
        'rollout_id': 'CPU-rollout-' + str(row['attempt_index']), 'snapshot_identity': ['CPU', row['instance_id']],
        'grader_version': 'CPU-grader', 'grader_image_id': 'CPU-image', 'resolved': False, 'reward': 0,
        'failure_counted': True, 'all_calls_strict_current_verified': True, 'validation_only': True}
        for row in manifest['episodes']]
    return manifest, {'kind': 'paired_internal_validation_v1', **c.original_summary(episodes), 'episodes': episodes,
        'planned_attempts': 8, 'terminal_attempts': 8, 'retry_count': 0, 'failure_attempts_including_unresolved': 8,
        'validation_only': True, 'optimizer_admission': False,
        'actual_six_iteration_completion': manifest['actual_six_iteration_completion']}


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_unresolved_complete_capture_and_incomplete_keep_original_limits(self):
        manifest, report = fixture()
        self.assertEqual(c.interpret(report, manifest)['status'], 'complete_capture')
        self.assertEqual(len(report['paired_results']), 4)
        self.assertTrue(all(pair['final_minus_BASE'] == 0 for pair in report['paired_results']))
        for key in ('external_generalization_claim', 'quality_improvement_verified', 'wholecycle_50percent_elapsed_claim'):
            self.assertFalse(c.interpret(report, manifest)[key])
        report['episodes'][2].update(status='timeout')
        report.update(c.original_summary(report['episodes']))
        self.assertEqual(c.interpret(report, manifest)['status'], 'incomplete_capture')
        self.assertEqual(report['failure_attempts_including_unresolved'], 8)

    def test_changed_seed_id_order_strict_flag_or_dropped_failure_refused(self):
        manifest, report = fixture()
        for field, value in (('seed', 2026100602), ('rollout_index', 1), ('all_calls_strict_current_verified', False),
                ('failure_counted', False), ('reward', 1)):
            wrong = copy.deepcopy(report); wrong['episodes'][0][field] = value
            with self.assertRaises(RuntimeError): c.interpret(wrong, manifest)
        wrong = copy.deepcopy(report); wrong['episodes'][7]['request_ids'] = wrong['episodes'][0]['request_ids']
        with self.assertRaises(RuntimeError): c.interpret(wrong, manifest)

    def test_default_read_free_dry_and_only_exact_collector_lease_ends(self):
        with (patch.object(sys, 'argv', ['CPU_dry']), patch.object(c, 'immutable_inputs', side_effect=AssertionError('reads')),
                redirect_stdout(io.StringIO()) as output):
            c.main()
        self.assertIn('CPU_dry_only', output.getvalue())
        owner = {'unit': 'CPU-collector.service', 'main_pid': 10}
        keep = {'id': 'serving', 'unit': 'CPU-actor.service', 'main_pid_at_launch': '11', 'state_at_launch': 'active'}
        target = {'id': c.OUT.name, 'unit': owner['unit'], 'main_pid_at_launch': '10', 'state_at_launch': 'active'}
        state = {'leases': [target, copy.deepcopy(keep)], 'active_lab_jobs': [copy.deepcopy(target), copy.deepcopy(keep)]}
        c.original.end_exact_lease(state, c.OUT.name, owner, {'path': 'CPU-proof', 'sha256': 'a' * 64}, 'CPU-now')
        self.assertEqual(state['leases'][1], keep); self.assertEqual(state['active_lab_jobs'], [keep])
        self.assertEqual(target['state_at_launch'], 'ended')


if __name__ == '__main__': unittest.main()
