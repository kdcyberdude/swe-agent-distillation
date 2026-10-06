"""Actual saved updated-policy configs/arguments, stopped before checkpoint hashing."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import fresh_grounded_K6_capture_PP1_three_actor_v3 as capture
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v3 as parent


class ExistingExportHashBoundary(Exception): pass


class ModelPathCPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.original = json.loads((LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER2/manifest.json').read_text())
        self.args = []
        for row in self.original['episodes']:
            argv = row['argv']; value = lambda flag: argv[argv.index(flag) + 1]
            self.args.append(SimpleNamespace(model=value('--model'), harness=value('--harness'),
                history_mode=value('--history-mode'), capture_training_data=True,
                server_config=Path(value('--server-config')), base_url=value('--base-url'),
                context=int(value('--context')), served_model_alias=value('--served-model-alias'),
                policy_version=value('--policy-version'), policy_checkpoint=value('--policy-checkpoint')))

    def validator(self, module):
        namespace = module.run_frozen_entry.__globals__
        original_bounds = namespace['_bound_docker_args']
        def stop_main(runner):
            original_bounds(runner)
            runner.main = lambda: runner.validate_qat_updated_policy
        with patch.dict(namespace, {'_bound_docker_args': stop_main}):
            return module.run_frozen_entry(parent.ROOT / 'benchmarks/run_one.py', run_name='__main__')

    def test_all_actual_configs_and_six_actual_arguments_reach_unchanged_export_hashes(self):
        function = self.validator(capture)
        for args in self.args:
            config = json.loads(args.server_config.read_text()); self.assertNotIn('model_path', config)
            self.assertEqual(Path(config['argv'][2]).resolve(), parent.ROOT / 'models' / args.model)
            with patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}), patch.object(
                    function.__globals__['hashlib'], 'sha256', side_effect=ExistingExportHashBoundary) as hash:
                with self.assertRaises(ExistingExportHashBoundary): function(args)
                hash.assert_called_once_with()
        old = self.validator(capture._validator_capture_source_v3)
        with patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}), self.assertRaisesRegex(ValueError, 'model, alias, endpoint'):
            old(self.args[0])

    def test_explicit_wrong_model_path_and_original_argv_alias_endpoint_context_checks_refuse(self):
        function = self.validator(capture); actual = self.args[0]
        original_read = Path.read_text; original_config = json.loads(actual.server_config.read_text())
        def check(config, args):
            def read(path, *positional, **kwargs):
                return json.dumps(config) if path == actual.server_config else original_read(path, *positional, **kwargs)
            with (patch.object(Path, 'read_text', read), patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}),
                    patch.object(function.__globals__['hashlib'], 'sha256') as hash):
                with self.assertRaises(ValueError): function(args)
                hash.assert_not_called()
        bad = copy.deepcopy(original_config); bad['model_path'] = '/CPU-wrong-explicit-model'; check(bad, actual)
        bad = copy.deepcopy(original_config); bad['argv'][2] = '/CPU-wrong-argv-model'; check(bad, actual)
        bad = copy.deepcopy(original_config); bad['argv'][bad['argv'].index('--served-model-name')+1] = 'wrong'; check(bad, actual)
        bad = copy.deepcopy(original_config); bad['argv'][bad['argv'].index('--max-model-len')+1] = '16384'; check(bad, actual)
        check(original_config, SimpleNamespace(**{**vars(actual), 'model': 'wrong'}))
        check(original_config, SimpleNamespace(**{**vars(actual), 'base_url': 'http://127.0.0.1:8059/v1'}))
        check(original_config, SimpleNamespace(**{**vars(actual), 'context': 32769}))
        check(original_config, SimpleNamespace(**{**vars(actual), 'policy_checkpoint': '0'*64}))
        check(original_config, SimpleNamespace(**{**vars(actual), 'policy_version': 'wrong'}))

    def test_additive_collector_retains_resources_queues_seeds_and_preserves_infrastructure_failure(self):
        args = SimpleNamespace(id='FRESHHEADPP1THREEFASTAPI5ITER2B', iteration=2, task='fastapi_14301',
            seed_base=2026100490, parallel_attempts=3, episode_seconds=3000,
            model_receipt=parent.gate.MODEL_RECEIPT, first_cycle=None, launch_review=None,
            learner_review=None, single_launch_review=None, resource_review=None, validator_review=None)
        manifest = parent.build(args, self.original['actor_binding_bundle'])
        self.assertEqual(manifest['actor_queues'], self.original['actor_queues'])
        self.assertEqual([r['seed'] for r in manifest['episodes']], [r['seed'] for r in self.original['episodes']])
        self.assertEqual(manifest['resource_request']['host_ram_peak_gib_estimate'], 22)
        self.assertEqual(manifest['Docker_memory_limit_bytes'], 6*2**30)
        self.assertTrue(all(row['argv'][1] == str(parent.RUNNER) for row in manifest['episodes']))
        self.assertEqual(manifest['command'][3], str(parent.ENTRY))
        self.assertEqual(manifest['preserved_pre_model_infrastructure_failure'], parent.PRE_MODEL_FAILURE)
        self.assertEqual(parent.c.sha(Path(parent.PRE_MODEL_FAILURE['path'])), parent.PRE_MODEL_FAILURE['sha256'])
        self.assertIs(parent.main.__globals__, parent.__dict__)
        self.assertIs(capture.main.__globals__, capture.__dict__)
        self.assertIs(capture.main.__globals__['install_capture'], capture.install_capture)
        self.assertEqual(capture.run_frozen_entry.__code__, capture._validator_capture_source_v3.run_frozen_entry.__code__)
        self.assertIs(capture.run_frozen_entry.__globals__['adapt_updated_gate'], capture.adapt_updated_gate)
        self.assertEqual(parent.apply_bounds.__code__, parent._validator_parent_source_v3.apply_bounds.__code__)


if __name__ == '__main__': unittest.main(verbosity=2)
