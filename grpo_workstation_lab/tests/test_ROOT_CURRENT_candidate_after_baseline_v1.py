"""Refuse incomplete baseline handoff and retain the matched launch workload."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import run_ROOT_CURRENT_candidate_after_baseline_v1 as handoff


class HandoffTests(unittest.TestCase):
    def fixture(self):
        refs = {key: {'path': key, 'sha256': key} for key in
            ('baseline_controller', 'update_manifest', 'update_owner', 'actual_update_launch_execution',
             'update_closure', 'fresh_closure')}
        complete = {key: refs[key] for key in refs if key != 'baseline_controller'}
        complete.update(kind='ROOT_actual_CURRENT_matched_arm_complete_v1', status='pass', arm='baseline',
            control=refs['baseline_controller'], all_GPU_phases_complete=True, new_rollouts=0, campaign_counter_mutations=0)
        update = dict(status='pass', actual_optimizer_updates=5, original_worker_epoch_gone=True,
            selected_GPU_apps_absent=True, raw_gradients_rehashed=True)
        fresh = dict(kind='ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1', status='pass',
            restored_updates_completed=5, optimizer_steps=0, shared_backing_readers=0,
            sequence_tokens=1597, action_tokens=295, original_worker_epochs_gone=True, selected_GPU_apps_absent=True)
        objects = {'baseline_controller': complete, 'update_closure': update, 'fresh_closure': fresh}
        return refs, complete, objects

    def test_fresh_failure_and_other_baseline_cannot_launch(self):
        refs, complete, objects = self.fixture()
        with patch.object(handoff.phases, 'checked', side_effect=lambda ref: objects[ref['path']]):
            self.assertIs(handoff.validate_baseline(refs, complete), complete)
            for field, value in [('shared_backing_readers', 1), ('optimizer_steps', 1),
                    ('restored_updates_completed', 4), ('original_worker_epochs_gone', False)]:
                previous = objects['fresh_closure'][field]; objects['fresh_closure'][field] = value
                with self.assertRaises(RuntimeError): handoff.validate_baseline(refs, complete)
                objects['fresh_closure'][field] = previous
            for field, value in [('all_GPU_phases_complete', False), ('arm', 'candidate'), ('new_rollouts', 6)]:
                altered = {**complete, field: value}
                with self.assertRaises(RuntimeError): handoff.validate_baseline(refs, altered)

    def test_actual_saved_workload_changes_only_launch_identity_and_recipe(self):
        saved = json.loads((LAB / 'reports/ROOT_native_CURRENT_baseline_launch_command_v1.json').read_text())
        original = list(saved['argv']); parent = {'path': 'candidate-parent'}; packet = {'sha256': 'candidate-packet'}
        changed = handoff.candidate_argv(saved, parent, packet, Path('candidate-recipe'))
        positions = {1, *(original.index(key) + 1 for key in
            ('--parent-packet-sha', '--controlled-arm', '--runtime-manifest', '--id'))}
        self.assertEqual(len(changed), len(original))
        self.assertEqual(saved['argv'], original)
        self.assertTrue(all(left == right for index, (left, right) in enumerate(zip(original, changed))
            if index not in positions))
        self.assertEqual(changed[changed.index('--resume') + 1], original[original.index('--resume') + 1])
        self.assertEqual(changed[changed.index('--id') + 1], handoff.FAST.name)


if __name__ == '__main__':
    unittest.main()
