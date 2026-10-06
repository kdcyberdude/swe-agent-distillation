"""Focused local/global-order, retained-failure, and full-denominator checks."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import read_controlled_resum_4090_panels_CPU_v2 as report


def costs():
    return {'present': False, 'totals': {role: {key: 0 for key in ('HTTP_records',
        'successful_HTTP_responses', 'prompt_tokens', 'completion_tokens')}
        for role in ('agent', 'frozen_compactor')}, 'cost_observation_complete': False}


class ReadoutChecks(unittest.TestCase):
    def row(self, directory):
        return {'order': 7, 'canonical_task_number': 8, 'instance_id': 'requests_7505',
                'partition': 'train', 'arm': 'append262k', 'seed': 42, 'output_directory': str(directory)}

    def receipt(self, directory, status='complete', resolved=False):
        (directory / 'result.json').write_text('{}')
        value = {'order': 1, 'task_number': 8, 'arm': 'append262k', 'seed': 42,
                 'status': status, 'resolved': resolved, 'Docker_cleanup_verified': True,
                 'result_sha256': report.digest(directory / 'result.json')}
        (directory / 'controlled_cell_result_v1.json').write_text(json.dumps(value))
        return value

    def test_local_order_keeps_global_identity_and_unresolved_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.receipt(root)
            with patch.object(report, 'ROOT', root), patch.object(report, 'capture_cost', return_value=costs()):
                row = report.cell_record(self.row(root), 1, {})
            self.assertEqual((row['order'], row['original_plan_order']), (1, 7))
            self.assertTrue(row['failed_cell_counted']); self.assertFalse(row['qualified_resolved'])

    def test_timeout_retained_and_partial_cost_not_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.receipt(root, 'timeout')
            with patch.object(report, 'ROOT', root), patch.object(report, 'capture_cost', return_value=costs()):
                row = report.cell_record(self.row(root), 1, {})
            self.assertEqual(row['status'], 'timeout'); self.assertTrue(row['failed_cell_counted'])
            self.assertFalse(row['actual_HTTP_cost']['cost_observation_complete'])

    def test_wrong_local_order_and_changed_result_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.receipt(root)
            with patch.object(report, 'ROOT', root), patch.object(report, 'capture_cost', return_value=costs()):
                with self.assertRaisesRegex(ValueError, 'local cell identity'):
                    report.cell_record(self.row(root), 0, {})
                (root / 'result.json').write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, 'episode result changed'):
                    report.cell_record(self.row(root), 1, {})

    def test_aggregate_preserves18_cells_and_rejects_owner_change(self):
        template = {'panel_manifest_present': True, 'original_actor_owner': {'main_pid': 1},
                    'server_config_sha256': 'same', 'source_sha256': {}, 'pilot_wall_seconds': None,
                    'sum_available_episode_seconds': 0, 'terminal_cells': 0, 'pending_cells': 6,
                    'paired_triplets': [], 'records': []}
        reports = []
        for number in (1, 2, 3):
            row = copy.deepcopy(template); row['panel_number'] = number
            _, cells = report.expected_cells(number)
            for cell in cells:
                row['records'].append({'original_plan_order': cell['order'], 'arm': cell['arm'],
                    'status': 'pending', 'qualified_resolved': None, 'failed_cell_counted': False,
                    'accepted_compactions': None, 'actual_HTTP_cost': costs()})
            reports.append(row)
        with patch.object(report, 'readout', side_effect=reports):
            result = report.aggregate()
        self.assertEqual((result['planned_cells'], result['pending_cells']), (18, 18))
        self.assertEqual(len(result['records']), 18)
        self.assertEqual(result['per_arm_descriptive_outcomes']['summary32k']['planned_cells'], 6)
        reports[1]['original_actor_owner'] = {'main_pid': 2}
        with patch.object(report, 'readout', side_effect=reports):
            with self.assertRaisesRegex(ValueError, 'actor identity/config changed'):
                report.aggregate()


if __name__ == '__main__': unittest.main()
