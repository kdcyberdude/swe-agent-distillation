"""Prespecified #5/24 updated groups, honest skipped updates and current-boot pins."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import launch_fresh_grounded_K6_updated_task5_24_parent_v1 as launcher
import test_fresh_grounded_K6_updated_collector_v1 as previous


class UpdatedTask5(unittest.TestCase):
    def args(self, iteration=2):
        return argparse.Namespace(id='FRESHHEADK6FASTAPI5ITER%d' % iteration, task='fastapi_14301',
            iteration=iteration, seed_base=2026100490 + 10 * (iteration - 2),
            parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self):
        binding = previous.UpdatedCollector().binding(2)
        summary = LAB / 'experiments/RESUMFROZENBOOT3P1'
        binding['summary'].update(artifact_root=str(summary), owner_path=str(summary / 'parent_owned_v1.json'),
            unit='grpo-lab-' + summary.name.lower() + '.service', base_url='http://127.0.0.1:8040/v1')
        return binding

    def test_thirty_frozen_fresh_seeds_and_same_task5_call_output_summary_resources(self):
        used = set(range(2026100480, 2026100486))
        for iteration in range(2, 7):
            manifest = launcher.build(self.args(iteration), self.binding())
            seeds = set(manifest['prespecified_six_seeds'])
            self.assertFalse(used & seeds); used.update(seeds)
            self.assertEqual((manifest['task_number'], manifest['maximum_calls'], manifest['training_iteration']), (5, 24, iteration))
            self.assertTrue(manifest['optimizer_updates_counted_separately'])
            self.assertTrue(manifest['zero_variance_iteration_preserves_policy_checkpoint'])
            self.assertTrue(manifest['legacy_development_exposure_preserved'])
            self.assertFalse(manifest['timeout_attempts_assigned_rewards'])
            for row in manifest['episodes']:
                argv = row['argv']
                for flag, expected in (('--max-steps', '24'), ('--compaction-threshold', '8192'),
                    ('--context', '32768'), ('--max-output-tokens', '2048'),
                    ('--policy-checkpoint', manifest['binding']['policy']['checkpoint'])):
                    self.assertEqual(argv[argv.index(flag) + 1], expected)
            req = manifest['resource_request']
            self.assertEqual((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots']),
                (9840, 20, 6, 2))
            self.assertEqual(manifest['command'][3], str(launcher.ENTRY))
        self.assertEqual(len(used), 36)

    def test_reused_cross_iteration_seed_wrong_task_and_base_policy_refused(self):
        for key, value in (('iteration', 1), ('seed_base', 2026100480), ('task', 'requests_7505'), ('parallel_attempts', 1)):
            args = self.args(); setattr(args, key, value)
            with self.assertRaises(ValueError): launcher.build(args, self.binding())
        args = self.args(3); args.seed_base = 2026100490
        with self.assertRaisesRegex(ValueError, 'Exact fresh six-seed'): launcher.build(args, self.binding())
        binding = self.binding(); binding['policy'] = {'version': 'base', 'alias': launcher.c.MODEL, 'checkpoint': 'CPU-base'}
        with self.assertRaisesRegex(ValueError, 'Fresh actual updated'): launcher.build(self.args(), binding)

    def test_zero_variance_iterations_preserve_actual_last_export_and_reject_imagined_history(self):
        binding = self.binding()
        identity = {'path': str(LAB / 'experiments/CPU-only-export-shape'), 'updates_completed': 1}
        policy = dict(binding['policy'])
        for iteration in range(2, 7):
            manifest = launcher.build(self.args(iteration), binding)
            with (patch.object(launcher.c, 'load', return_value={'CPU_original_actor': True}),
                patch.object(launcher.c, 'sha', return_value='a' * 64),
                patch.object(launcher.adapter, 'export_identity', return_value=identity),
                patch.object(launcher, 'qualified_updated_call', return_value={
                    'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True}})):
                proof = launcher.cpu_updated_ready(manifest)
                self.assertEqual((proof['verified_optimizer_updates'], proof['training_iteration']), (1, iteration))
                self.assertEqual(manifest['binding']['policy'], policy)
                self.assertTrue(proof['zero_variance_iterations_permitted'])
                for updates in (0, iteration):
                    identity['updates_completed'] = updates
                    with self.assertRaisesRegex(ValueError, 'published update history'): launcher.cpu_updated_ready(manifest)
                identity['updates_completed'] = 1
        for name in ('main', 'build', 'bind_live', 'cpu_updated_ready', '_updated_cpu_gate'):
            self.assertIs(getattr(launcher, name).__globals__, launcher.__dict__)

    def test_old_boot_parent_or_model_receipt_refused_before_prior_live_gate(self):
        binding = self.binding()
        maps = {}
        for name, source in (('acting', 'resume_head_updated_acting_actor_parent_v3.py'),
            ('summary', 'resume_frozen_compactor_actor_parent_v2.py')):
            maps[Path(binding[name]['artifact_root']) / 'manifest.json'] = {'source_sha256': {
                'grpo_workstation_lab/orchestration/' + source: 'b' * 64,
                'grpo_workstation_lab/reports/root_current_model_full_hash_and_identity_resume_v3.json': 'b' * 64}}
        with (patch.object(launcher.c, 'load', side_effect=lambda path: maps[Path(path)]),
            patch.object(launcher.c, 'sha', return_value='b' * 64),
            patch.object(launcher, '_task5_iteration_bind', return_value={'CPU_prior_gate_preserved': True}) as gate):
            self.assertEqual(launcher.bind_live({'binding': binding}, LAB / 'CPU-binding.json'), {'CPU_prior_gate_preserved': True})
            gate.assert_called_once()
            maps[Path(binding['summary']['artifact_root']) / 'manifest.json']['source_sha256'].clear()
            with self.assertRaisesRegex(ValueError, 'Actual current-boot'): launcher.bind_live({'binding': binding}, LAB / 'CPU-binding.json')
            self.assertEqual(gate.call_count, 1)


if __name__ == '__main__':
    unittest.main()
