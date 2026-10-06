"""Observed latency bounds, fresh seeds and actual all3PP finish-install gates."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import launch_fresh_grounded_K6_parent_v3 as launcher
from test_fresh_grounded_K6_collector_v1 import fixture_binding


class BoundedHeadCollector(unittest.TestCase):
    def args(self):
        return argparse.Namespace(id='FRESHHEADK6REQ8ITER3', task='requests_7505', iteration=3,
            seed_base=2026100420, parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self):
        binding = fixture_binding()
        binding['acting'].update(artifact_root=str(launcher.ACTOR),
            owner_path=str(launcher.ACTOR / 'parent_owned_v1.json'),
            unit='grpo-lab-resumheadacting5090v2.service', base_url='http://127.0.0.1:8036/v1')
        return binding

    def test_same_canonical_task_calls_caps_with_fresh_seeds_and_observed_workload_bound(self):
        manifest = launcher.build(self.args(), self.binding())
        self.assertEqual(manifest['task_number'], 8)
        self.assertEqual([row['seed'] for row in manifest['episodes']], list(range(2026100420, 2026100426)))
        self.assertFalse(set(manifest['prespecified_six_seeds']) & set(range(2026100410, 2026100416)))
        self.assertEqual(manifest['episode_timeout_seconds'], 3000)
        req = manifest['resource_request']
        self.assertEqual((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots']),
                         (9840, 20, 6, 2))
        self.assertEqual(manifest['retry_count'], 0)
        self.assertFalse(manifest['timeout_attempts_assigned_rewards'])
        for row in manifest['episodes']:
            argv = row['argv']
            for flag, expected in (('--max-steps', '60'), ('--compaction-threshold', '8192'),
                                   ('--context', '32768'), ('--max-output-tokens', '2048')):
                self.assertEqual(argv[argv.index(flag) + 1], expected)

    def test_original_failed_actor_seed_or_short_bounds_refused(self):
        with self.assertRaisesRegex(ValueError, 'Corrected new actor'):
            launcher.build(self.args(), fixture_binding())
        for name, value in (('seed_base', 2026100410), ('episode_seconds', 1800), ('parallel_attempts', 1)):
            args = self.args(); setattr(args, name, value)
            with self.assertRaises(ValueError):
                launcher.build(args, self.binding())

    def test_all_three_actual_finish_install_witnesses_required_and_density_not_qualified(self):
        binding = self.binding()
        binding['acting']['original_service_owner'] = {'invocation_id': 'a' * 32}
        actor_manifest = {'id': launcher.ACTOR.name, 'resource_request': {'timeout_seconds': 12000},
            'source_sha256': {str(launcher.FINISH_SOURCE.relative_to(ROOT)): 'b' * 64}}
        install = {'event': 'scheduler_finish_wrapper_installed', 'invocation_id': 'a' * 32,
            'actor_manifest_sha256': 'b' * 64, 'source_sha256': actor_manifest['source_sha256'],
            'original_before': {'module': 'vllm30_v2_resident_hook_v5', 'name': 'before_request'},
            'original_after': {'module': 'vllm30_v2_resident_hook_v5', 'name': 'after_request_finished'},
            'admitted_request_finish_unchanged': True, 'never_admitted_finish_density_qualified': False}
        installs = {worker['pid']: {**deepcopy(install), 'pid': worker['pid']} for worker in binding['acting']['workers']}
        def load(path):
            path = Path(path)
            return actor_manifest if path.name == 'manifest.json' else installs[int(path.stem.split('-')[-1])]
        with (patch.object(launcher, '_bounded_bind_live_v3', return_value={}),
              patch.object(launcher.c, 'load', side_effect=load), patch.object(launcher.c, 'sha', return_value='b' * 64)):
            pins = launcher.bind_live({'binding': binding}, ROOT / 'CPU-binding.json')
            self.assertEqual(len(pins), 3)
            installs[binding['acting']['workers'][0]['pid']]['never_admitted_finish_density_qualified'] = True
            with self.assertRaisesRegex(ValueError, 'Every actual PP worker'):
                launcher.bind_live({'binding': binding}, ROOT / 'CPU-binding.json')


if __name__ == '__main__':
    unittest.main()
