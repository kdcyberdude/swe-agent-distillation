"""Run the registry callback and match actual V4 prerequisite bytecode literals."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters'), str(G / 'tests')]
import launch_resum_native_K6_update_parent_v2 as parent
import resum_grpo_training_native_value_v4 as learner
import test_resum_grpo_training_native_value_v4 as fixtures


class FinalNativePrerequisite(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StablePolicyTraining()
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def test_actual_parent_callback_matches_unchanged_native_admission_keys(self):
        needed = next(value for value in learner._parent_admission.__code__.co_consts
            if isinstance(value, frozenset) and 'tiled_cuda' in value) | {'backward32k'}
        self.assertEqual(needed, {'tiled_cuda', 'backward32k', 'native_current_values', 'resources'})
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'CPU_ROOT_CALLBACK_ONLY'
            registry = Path(directory) / 'CPU_ONLY_registry.json'
            owner = {'unit': 'grpo-lab-cpu-fixture.service', 'invocation_id': 'a' * 32,
                'main_pid': 1, 'main_start_ticks': 1}
            self.fixture.proof()
            native = self.fixture.directory / 'CPU-native.json'
            provenance = self.fixture.directory / 'CPU-provenance.json'
            native.write_text('{}'); provenance.write_text('{}')
            args = SimpleNamespace(output=artifact / 'updated', rollouts=self.fixture.path,
                provenance=provenance, native_current_values=native, resume=None, base_sha256='a' * 64,
                policy_version='base', next_policy_version='native-p1', learning_rate=1e-5,
                maximum_segment_tokens=32768, backward_only=False)
            runtime = learner.runtime_contract(args)
            manifest = {'resource_request': {'artifact_root': str(artifact)},
                'command': ['/usr/bin/python3', 'CPU-worker.py', '--', 'CPU-torchrun'],
                'runtime_contract': runtime}
            ready = {'gate': {'complete_group_binding': learner._PREPARATION['complete_group_binding']},
                     'runtime_contract': manifest['runtime_contract']}
            def launch(manifest, artifact, callback, allowed):
                callback(owner)
                parent.p.create(artifact / 'parent_owned_v1.json', owner)
                return owner
            with (patch.object(parent, 'REGISTRY', registry),
                  patch.object(parent.c, 'live_preflight', return_value={'CPU_fixture': True}),
                  patch.object(parent.c, 'launch_owned', side_effect=launch),
                  patch.object(parent.lease, 'LOCK', Path(directory) / 'CPU_ONLY.lock')):
                result = parent.execute(manifest, ready)
            record = json.loads(registry.read_text())['admissions'][str(artifact / 'updated')]
            self.assertEqual(set(record['prerequisites']), needed)
            review = json.loads(Path(record['independent_review']['path']).read_text())
            self.assertEqual(set(review['prerequisite_sha256']), needed)
            self.assertEqual(record['source_sha256'], json.loads(learner.SOURCE_RECORD.read_text())['source_sha256'])
            self.assertTrue(result['whole_group_native_current_strict_passed'])
            state_path = G / 'orchestration/state.json'
            state = {'active_lab_jobs': [{'id': artifact.name, 'unit': owner['unit'],
                'gpu_uuids': parent.c.load(G / 'inventory/hardware.json')['gpus'][:6],
                'main_pid_at_launch': '1'}]}
            state['active_lab_jobs'][0]['gpu_uuids'] = [gpu['uuid'] for gpu in state['active_lab_jobs'][0]['gpu_uuids']]
            original_read = Path.read_text
            def read(path, *args, **kwargs):
                if path == state_path:
                    return json.dumps(state)
                if path == Path('/proc/self/cgroup'):
                    return '0::/CPU-only/' + owner['unit']
                return original_read(path, *args, **kwargs)
            environment = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5',
                'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'INVOCATION_ID': owner['invocation_id']}
            live = 'MainPID=1\nActiveState=active\nInvocationID=' + owner['invocation_id'] + '\n'
            with (patch.object(learner, 'ADMISSIONS', registry), patch.object(Path, 'read_text', read),
                  patch.object(learner, 'os', SimpleNamespace(environ=environment)),
                  patch.object(learner, 'subprocess', SimpleNamespace(check_output=lambda *a, **kw: live)),
                  patch.object(learner, '_PREPARATION_NATIVE', None, create=True),
                  patch.object(learner, 'verify_native_values', return_value={'CPU_verified_typed_values': True}),
                  patch.object(learner.factory, 'make_policy', side_effect=AssertionError('model load'))):
                self.assertEqual(learner.require_execution_admission(args), record)
                changed = json.loads(registry.read_text())
                links = changed['admissions'][str(artifact / 'updated')]['prerequisites']
                links['natural_policy_parity'] = links.pop('native_current_values')
                registry.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, 'Required independently reviewed raw prerequisites'):
                    learner.require_execution_admission(args)


if __name__ == '__main__':
    unittest.main()
