"""Fresh reboot namespaces retain #5/24-call controls and actual finish witnesses."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import launch_fresh_grounded_K6_task5_24_parent_v2 as launcher
from test_fresh_grounded_K6_collector_v1 import fixture_binding


class FreshTask5Fallback(unittest.TestCase):
    def args(self):
        return argparse.Namespace(id='FRESHHEADK6FASTAPI5BOOT3', task='fastapi_14301', iteration=1,
            seed_base=2026100480, parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self):
        binding = fixture_binding()
        for name, identity, port in (('acting', 'RESUMHEADBASEBOOT3', 8042), ('summary', 'RESUMFROZENBOOT3', 8040)):
            artifact = LAB / 'experiments' / identity
            binding[name].update(artifact_root=str(artifact), owner_path=str(artifact / 'parent_owned_v1.json'),
                unit='grpo-lab-' + identity.lower() + '.service', base_url='http://127.0.0.1:%d/v1' % port)
        return binding

    def test_new_namespace_preserves_all_prespecified_six_controls_and_resources(self):
        manifest = launcher.build(self.args(), self.binding())
        self.assertEqual((manifest['task_number'], manifest['maximum_calls']), (5, 24))
        self.assertEqual(manifest['prespecified_six_seeds'], list(range(2026100480, 2026100486)))
        self.assertFalse(manifest['rewards_prespecified_or_targeted'])
        self.assertFalse(manifest['timeout_attempts_assigned_rewards'])
        for row in manifest['episodes']:
            argv = row['argv']
            for flag, expected in (('--max-steps', '24'), ('--compaction-threshold', '8192'),
                ('--max-output-tokens', '2048'), ('--context', '32768'), ('--tool-timeout-seconds', '60')):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertEqual(argv[argv.index('--base-url') + 1], 'http://127.0.0.1:8042/v1')
        req = manifest['resource_request']
        self.assertEqual((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots']),
            (9840, 20, 6, 2))

    def test_old_actor_wrong_frozen_namespace_task_seed_bounds_and_updated_policy_refused(self):
        with self.assertRaisesRegex(ValueError, 'Exact fresh'):
            launcher.build(self.args(), fixture_binding())
        for field, value in (('task', 'requests_7505'), ('seed_base', 2026100420), ('parallel_attempts', 1), ('episode_seconds', 1800)):
            args = self.args(); setattr(args, field, value)
            with self.assertRaises(ValueError): launcher.build(args, self.binding())
        binding = self.binding(); binding['policy'] = {'version': 'native-p1', 'alias': 'CPU-updated', 'checkpoint': 'a' * 64}
        with self.assertRaisesRegex(ValueError, 'all3PP adapter proof'): launcher.build(self.args(), binding)

    def test_all_three_actual_finish_install_and_restart_kind_required(self):
        binding = self.binding()
        binding['acting']['original_service_owner'] = {'invocation_id': 'a' * 32}
        actor = Path(binding['acting']['artifact_root']); summary = Path(binding['summary']['artifact_root'])
        actor_manifest = {'id': actor.name, 'actor_manifest_kind': 'resum_native_current_head_base_actor_v3',
            'resource_request': {'timeout_seconds': 12000},
            'source_sha256': {str(launcher.FINISH_SOURCE.relative_to(launcher.ROOT)): 'b' * 64}}
        summary_manifest = {'id': summary.name, 'actor_manifest_kind': 'resum_frozen_compactor_actor_v1',
            'resource_request': {'timeout_seconds': 12000}, 'source_sha256': {
                'grpo_workstation_lab/orchestration/resume_frozen_compactor_actor_parent_v2.py': 'b' * 64,
                'grpo_workstation_lab/reports/root_current_model_full_hash_and_identity_resume_v3.json': 'b' * 64}}
        install = {'event': 'scheduler_finish_wrapper_installed', 'invocation_id': 'a' * 32,
            'actor_manifest_sha256': 'b' * 64, 'source_sha256': actor_manifest['source_sha256'],
            'original_before': {'module': 'vllm30_v2_resident_hook_v5', 'name': 'before_request'},
            'original_after': {'module': 'vllm30_v2_resident_hook_v5', 'name': 'after_request_finished'},
            'admitted_request_finish_unchanged': True, 'never_admitted_finish_density_qualified': False}
        installs = {worker['pid']: {**deepcopy(install), 'pid': worker['pid']} for worker in binding['acting']['workers']}
        def load(path):
            path = Path(path)
            if path == actor / 'manifest.json': return actor_manifest
            if path == summary / 'manifest.json': return summary_manifest
            return installs[int(path.stem.split('-')[-1])]
        with (patch.object(launcher, '_bounded_bind_live_v3', return_value={}),
            patch.object(launcher.c, 'load', side_effect=load), patch.object(launcher.c, 'sha', return_value='b' * 64)):
            self.assertEqual(len(launcher.bind_live({'binding': binding}, launcher.ROOT / 'CPU-binding.json')), 3)
            installs[binding['acting']['workers'][0]['pid']]['never_admitted_finish_density_qualified'] = True
            with self.assertRaisesRegex(ValueError, 'Every actual PP'):
                launcher.bind_live({'binding': binding}, launcher.ROOT / 'CPU-binding.json')
            installs[binding['acting']['workers'][0]['pid']]['never_admitted_finish_density_qualified'] = False
            summary_manifest['actor_manifest_kind'] = 'other'
            with self.assertRaisesRegex(ValueError, 'Exact restarted'):
                launcher.bind_live({'binding': binding}, launcher.ROOT / 'CPU-binding.json')


if __name__ == '__main__':
    unittest.main()
