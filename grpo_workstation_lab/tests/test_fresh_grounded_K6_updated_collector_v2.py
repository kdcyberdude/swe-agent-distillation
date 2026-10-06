"""Zero-variance group iterations retain the last actual nonzero update identity."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters'), str(G / 'tests')]
import launch_fresh_grounded_K6_updated_parent_v2 as launcher
import test_fresh_grounded_K6_updated_collector_v1 as previous


class IterationsAndUpdates(unittest.TestCase):
    def test_two_zero_variance_iterations_need_no_fake_export_or_checkpoint(self):
        fixture = previous.UpdatedCollector()
        binding = fixture.binding(2)
        identity = {'path': str(G / 'experiments/CPU-original-step1-export'), 'updates_completed': 1}
        original_policy = dict(binding['policy'])
        for iteration in (2, 3, 4, 5, 6):
            args = fixture.args(iteration)
            manifest = launcher.build(args, binding)
            with (patch.object(launcher.c, 'load', return_value={'CPU_original_actor': True}),
                patch.object(launcher.c, 'sha', return_value='a' * 64),
                patch.object(launcher.adapter, 'export_identity', return_value=identity),
                patch.object(launcher, 'qualified_updated_call', return_value={
                    'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True}})):
                proof = launcher.cpu_updated_ready(manifest)
                self.assertEqual(proof['verified_optimizer_updates'], 1)
                self.assertEqual(proof['training_iteration'], iteration)
                self.assertTrue(proof['zero_variance_iterations_permitted'])
                self.assertEqual(manifest['binding']['policy'], original_policy)
                self.assertEqual(len(manifest['episodes']), 6)
                identity['updates_completed'] = iteration
                with self.assertRaisesRegex(ValueError, 'published update history'):
                    launcher.cpu_updated_ready(manifest)
                identity['updates_completed'] = 0
                with self.assertRaisesRegex(ValueError, 'published update history'):
                    launcher.cpu_updated_ready(manifest)
                identity['updates_completed'] = 1
        for name in ('main', 'build', 'bind_live', 'cpu_updated_ready', '_updated_cpu_gate'):
            self.assertIs(getattr(launcher, name).__globals__, launcher.__dict__)
        self.assertEqual(launcher._changed, 1)


if __name__ == '__main__':
    unittest.main()
