"""Prescribed fresh groups and exact updated policy/install qualification gates."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import launch_fresh_grounded_K6_updated_parent_v1 as launcher
from test_fresh_grounded_K6_collector_v1 import fixture_binding


class UpdatedCollector(unittest.TestCase):
    def args(self, iteration=2):
        return argparse.Namespace(id='FRESHHEADK6REQ8UPDATE%d' % iteration, task='requests_7505',
            iteration=iteration, seed_base=2026100430 + 10 * (iteration - 2),
            parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self, iteration=2):
        binding = fixture_binding()
        artifact = LAB / ('experiments/RESUMHEADUPDATEDP%d' % (iteration - 1))
        binding['acting'].update(artifact_root=str(artifact), owner_path=str(artifact / 'parent_owned_v1.json'),
            unit='grpo-lab-' + artifact.name.lower() + '.service', base_url='http://127.0.0.1:8038/v1',
            original_service_owner={'invocation_id': 'a' * 32})
        binding['policy'] = {'version': 'native-p%d' % (iteration - 1), 'alias': 'updated-p%d' % (iteration - 1),
            'checkpoint': 'b' * 64}
        return binding

    def test_all_five_groups_use_distinct_prespecified_seeds_and_same_call_limits(self):
        seeds = set()
        for iteration in range(2, 7):
            manifest = launcher.build(self.args(iteration), self.binding(iteration))
            self.assertEqual(manifest['task_number'], 8)
            planned = manifest['prespecified_six_seeds']
            self.assertFalse(seeds & set(planned))
            seeds.update(planned)
            self.assertEqual(manifest['retry_count'], 0)
            self.assertTrue(manifest['every_original_attempt_retained'])
            self.assertFalse(manifest['timeout_attempts_assigned_rewards'])
            req = manifest['resource_request']
            self.assertEqual((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots']),
                (9840, 20, 6, 2))
            for row in manifest['episodes']:
                argv = row['argv']
                for flag, expected in (('--max-steps', '60'), ('--context', '32768'), ('--max-output-tokens', '2048'),
                    ('--compaction-threshold', '8192'), ('--served-model-alias', manifest['binding']['policy']['alias']),
                    ('--policy-version', manifest['binding']['policy']['version']),
                    ('--policy-checkpoint', manifest['binding']['policy']['checkpoint'])):
                    self.assertEqual(argv[argv.index(flag) + 1], expected)
                self.assertEqual(argv[argv.index('--summary-model-alias') + 1], launcher.c.MODEL)
        self.assertEqual(len(seeds), 30)

    def test_base_reused_seeds_or_short_bounds_refused(self):
        with self.assertRaisesRegex(ValueError, 'Fresh actual updated'):
            launcher.build(self.args(), fixture_binding())
        for field, value in (('iteration', 1), ('seed_base', 2026100420), ('episode_seconds', 1800), ('parallel_attempts', 1)):
            args = self.args(); setattr(args, field, value)
            with self.assertRaises(ValueError):
                launcher.build(args, self.binding())

    def test_saved_only_prelaunch_witness_requires_exact_policy_strict_all3PP_and_immutable_files(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'experiments', prefix='CPU_UPDATED_HEAD_') as directory:
            artifact = Path(directory)
            binding = self.binding()
            binding['acting']['artifact_root'] = str(artifact)
            def write(path, value):
                path.write_text(json.dumps(value))
                return {'path': str(path), 'sha256': launcher.c.sha(path)}
            case = {'prompt': [1], 'generated': [2], 'action_positions': [1], 'server_scores': [-.3]}
            locator = {'case': write(artifact / 'case.json', case), 'http': write(artifact / 'http.json', {'CPU_saved_HTTP': True})}
            binding['updated_policy_current_head_qualification'] = locator
            pp = [{'pp_rank': rank, 'receipts': [write(artifact / f'pp{rank}.json', {'CPU_actual_join_shape': True})]}
                for rank in range(3)]
            verified = {'verified_policy': binding['policy'], 'current_policy_identity_verified': True,
                'density_basis': launcher.adapter.BASIS, 'policy_unchanged_single_update_required': True,
                'forced_sampling_logprobs_used_as_current': False, 'original_behavior_scores_replaced': False,
                'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True,
                    'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}},
                'action_positions': [1], 'current_native_logprobs': [-.300001], 'all3PP_selected_nonzero_adapter_receipts': pp}
            with patch.object(launcher.policy_verify, 'verify_call', return_value=verified) as verify:
                pins = {}
                self.assertEqual(launcher.qualified_updated_call(binding, pins), verified)
                verify.assert_called_once_with(binding, case, locator['http'])
                self.assertEqual(len(pins), 5)
                for key, value in (('verified_policy', {'version': 'wrong'}),
                    ('forced_sampling_logprobs_used_as_current', True), ('all3PP_selected_nonzero_adapter_receipts', pp[:2])):
                    bad = deepcopy(verified); bad[key] = value
                    verify.return_value = bad
                    with self.assertRaises(ValueError):
                        launcher.qualified_updated_call(binding, {})
                verify.return_value = verified
                (artifact / 'pp0.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'PP warm-probe receipt changed'):
                    launcher.qualified_updated_call(binding, {})

    def test_exact_epoch_all3_finish_and_head_install_gate(self):
        binding = self.binding(); artifact = Path(binding['acting']['artifact_root'])
        source = {str(launcher.FINISH_SOURCE.relative_to(ROOT)): 'c' * 64}
        summary_artifact = LAB / 'experiments/RESUMFROZENP1'
        binding['summary'].update(artifact_root=str(summary_artifact),
            unit='grpo-lab-resumfrozenp1.service')
        compactor = {'actor_manifest_kind': 'resum_frozen_compactor_actor_v1', 'id': summary_artifact.name,
            'unit': binding['summary']['unit'], 'frozen_policy': True, 'current_head_capture_enabled': False,
            'source_sha256': {key: 'c' * 64 for key in (
                'grpo_workstation_lab/orchestration/resume_frozen_compactor_actor_parent_v1.py',
                'grpo_workstation_lab/adapters/resume_frozen_compactor_activation_site_v1/sitecustomize.py')}}
        config = {'enabled': True, 'density_basis': launcher.adapter.BASIS,
            'policy_version': binding['policy']['version'], 'policy_alias': binding['policy']['alias'],
            'policy_checkpoint': binding['policy']['checkpoint'], 'base_checkpoint_sha256': launcher.c.MODEL_SHA256,
            'single_update_only': True, 'combined_token_ceiling': 32768, 'adapter_lora_id': 1}
        actor = {'actor_manifest_kind': 'resum_native_current_head_updated_actor_v2', 'id': artifact.name,
            'unit': binding['acting']['unit'], 'resource_request': {'timeout_seconds': 12000},
            'current_head_capture': config, 'source_sha256': source}
        head = {'pid': binding['acting']['workers'][2]['pid'], 'invocation_id': 'a' * 32,
            'manifest_sha256': 'c' * 64, 'source_sha256': source, 'density_basis': launcher.adapter.BASIS,
            'policy_unchanged_single_update_required': True, 'trace_replay_enabled': False}
        finishes = {worker['pid']: {'event': 'scheduler_finish_wrapper_installed', 'pid': worker['pid'],
            'invocation_id': 'a' * 32, 'actor_manifest_sha256': 'c' * 64, 'source_sha256': source,
            'original_before': {'module': 'native_current_head_adapter_resident_v1', 'name': 'before_request'},
            'original_after': {'module': 'native_current_head_adapter_resident_v1', 'name': 'after_request_finished'},
            'admitted_request_finish_unchanged': True, 'never_admitted_finish_density_qualified': False}
            for worker in binding['acting']['workers']}
        identity = {'updates_completed': 1, 'path': str(LAB / 'experiments/CPU-only-export-path')}
        def load(path):
            path = Path(path)
            if path.parent == summary_artifact:
                return compactor if path.name == 'manifest.json' else {'argv': ['--max-model-len', '32768']}
            if path.name == 'manifest.json':
                return actor
            if path.name.startswith('current-head-'):
                return head
            return finishes[int(path.stem.split('-')[-1])]
        with (patch.object(launcher, '_generic_bind_live', return_value={}),
            patch.object(launcher.c, 'load', side_effect=load), patch.object(launcher.c, 'sha', return_value='c' * 64),
            patch.object(launcher.adapter, 'export_identity', return_value=identity),
            patch.object(launcher, 'qualified_updated_call', return_value={'CPU_reused_exact_policy_verifier': True}),
            patch.object(launcher, '_updated_cpu_gate', side_effect=launcher.cpu_updated_ready)):
            pins = launcher.bind_live({'binding': binding, 'iteration': 2}, ROOT / 'CPU-binding.json')
            self.assertEqual(len(pins), 8)
            identity['updates_completed'] = 2
            with self.assertRaisesRegex(ValueError, 'published update history'):
                launcher.bind_live({'binding': binding, 'iteration': 2}, ROOT / 'CPU-binding.json')
            identity['updates_completed'] = 1
            compactor['frozen_policy'] = False
            with self.assertRaisesRegex(ValueError, 'frozen-base compactor'):
                launcher.bind_live({'binding': binding, 'iteration': 2}, ROOT / 'CPU-binding.json')
            compactor['frozen_policy'] = True
            finishes[binding['acting']['workers'][0]['pid']]['never_admitted_finish_density_qualified'] = True
            with self.assertRaisesRegex(ValueError, 'Every actual updated PP'):
                launcher.bind_live({'binding': binding, 'iteration': 2}, ROOT / 'CPU-binding.json')


if __name__ == '__main__':
    unittest.main()
