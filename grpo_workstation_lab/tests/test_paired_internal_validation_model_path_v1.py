"""Exact paired protocol and original8GiB runner with reviewed argv fallback."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import paired_internal_validation_capture_v2 as capture
import paired_internal_validation_common_v2 as common
import paired_internal_validation_entry_v2 as entry
import launch_paired_internal_validation_parent_v2 as parent
import fresh_grounded_K6_capture_PP1_three_actor_v3 as reviewed
import test_paired_internal_validation_v1 as original_tests


class ExistingExportHashBoundary(Exception): pass


class PairedModelPathCPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')

    def manifest(self):
        bundle = {'policy_bindings': dict(zip(common.ARMS, (original_tests.binding('CPUFIXBASE', 8042),
            original_tests.binding('CPUFIXFINAL', 8043, True)))),
            'native_qualifications': {arm: {'case': None, 'http': None} for arm in common.ARMS}}
        args = SimpleNamespace(id='PAIRINTERNALFINALMODELPATHCPU', completion=None, first_cycle=None, validator_review=None)
        return parent.build(args, bundle), parent._paired_parent_source_v2.build(args, bundle)

    def test_exact_original_paired_controls_waves_resources_and_path_gate(self):
        new, old = self.manifest()
        normalized = copy.deepcopy(new); normalized.pop('independent_validator_review')
        normalized['command'][3] = str(parent._paired_parent_source_v2.ENTRY)
        for row in normalized['episodes']: row['argv'][1] = str(parent._paired_parent_source_v2.RUNNER)
        self.assertEqual(normalized, old)
        self.assertEqual(common.WAVES, ((0,2),(1,3),(4,6),(5,7)))
        self.assertEqual(common.TASKS, ((63,'fastapi_14360'),(1,'rich_3471')))
        self.assertEqual((new['resource_request']['host_ram_peak_gib_estimate'],
            new['resource_request']['docker_slots'], new['resource_request']['timeout_seconds']), (20,2,9900))
        self.assertEqual(len(new['episodes']), 8)
        self.assertIs(common.manifest_gate(new), new)
        with self.assertRaises(ValueError): common.manifest_gate(old)
        with self.assertRaises(ValueError): parent._paired_parent_source_v2.v.manifest_gate(new)
        self.assertEqual(common.completion_gate.__code__, common._paired_common_source_v2.completion_gate.__code__)
        self.assertEqual(entry.run_attempt.__code__, entry._paired_entry_source_v2.run_attempt.__code__)
        self.assertEqual(entry.run_waves.__code__, entry._paired_entry_source_v2.run_waves.__code__)
        self.assertEqual(parent.runtime_window.__code__, parent._paired_parent_source_v2.runtime_window.__code__)
        self.assertIs(parent.main.__globals__, parent.__dict__)
        self.assertIs(capture.main.__globals__, capture.__dict__)
        self.assertIs(entry.main.__globals__, entry.__dict__)

    def test_real_hash_checked_eval_runner_keeps8g_and_reviewed_actual_updated_validator(self):
        util = importlib.util
        def spec(path_name, path):
            result = util.spec_from_file_location(path_name, path); original_loader = result.loader
            def load(module):
                original_loader.exec_module(module)
                module.main = lambda: (module.docker_args(Path('/CPU-only/workspace')),
                    module.validate_qat_updated_policy)
            result.loader = SimpleNamespace(create_module=original_loader.create_module, exec_module=load)
            return result
        with (patch.dict(capture.run_frozen_entry.__globals__, {'importlib': SimpleNamespace(util=SimpleNamespace(
                spec_from_file_location=spec, module_from_spec=util.module_from_spec))}),
                patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'})):
            docker, function = capture.run_frozen_entry(parent.ROOT / 'benchmarks/run_one.py', run_name='__main__')
        self.assertIn('--memory=8g', docker); self.assertNotIn('--memory=6g', docker); self.assertIn('--cpus=2', docker)
        self.assertIs(capture.adapt_updated_gate, reviewed.adapt_updated_gate)
        manifest = json.loads((LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER2/manifest.json').read_text())
        argv = manifest['episodes'][0]['argv']; value = lambda flag: argv[argv.index(flag)+1]
        args = SimpleNamespace(model=value('--model'), harness=value('--harness'), history_mode=value('--history-mode'),
            capture_training_data=True, server_config=Path(value('--server-config')), base_url=value('--base-url'),
            context=int(value('--context')), served_model_alias=value('--served-model-alias'),
            policy_version=value('--policy-version'), policy_checkpoint=value('--policy-checkpoint'))
        with patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}), patch.object(
                function.__globals__['hashlib'], 'sha256', side_effect=ExistingExportHashBoundary):
            with self.assertRaises(ExistingExportHashBoundary): function(args)
        config = json.loads(args.server_config.read_text()); config['model_path'] = '/CPU-explicit-wrong-base'
        read = Path.read_text
        def altered(path, *positional, **kw):
            return json.dumps(config) if path == args.server_config else read(path, *positional, **kw)
        with (patch.object(Path, 'read_text', altered), patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}),
                self.assertRaisesRegex(ValueError, 'model, alias, endpoint')):
            function(args)
        with self.assertRaises(ValueError):
            capture.run_frozen_entry(parent.ROOT / 'benchmarks/run_one.py', run_name='wrong')

    def test_capture_preserves_original_install_before_binding_correct8g_entry_and_missing_completion_refuses(self):
        with patch.object(capture, '_original_install_capture_v2') as original, patch.object(
                capture.source.frozen.capture1, 'runpy'):
            binding = {'CPU_fixture': True}; capture.install_capture(binding)
            original.assert_called_once_with(binding)
            self.assertIs(capture.source.frozen.capture1.runpy.run_path, capture.run_frozen_entry)
        self.assertEqual(capture.run_frozen_entry.__code__, capture.source.frozen.run_frozen_entry.__code__)
        with self.assertRaises(TypeError): common.completion_gate(None, original_tests.binding('CPUFIXFINAL',8043,True))


if __name__ == '__main__': unittest.main(verbosity=2)
