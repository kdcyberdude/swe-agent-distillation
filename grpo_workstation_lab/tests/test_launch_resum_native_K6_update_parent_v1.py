"""CPU checks for saved-group admission and the bounded all-six root command."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters'), str(G / 'tests')]
import launch_resum_native_K6_update_parent_v1 as parent
import resum_grpo_training_native_value_v4 as learner
import test_resum_grpo_training_native_value_v4 as fixtures


class NativeRootUpdate(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StablePolicyTraining()
        self.fixture.setUp()
        self.spec = {'rollouts': str(self.fixture.path), 'provenance': str(self.fixture.directory / 'proof.json'),
            'native_current_values': str(self.fixture.directory / 'native.json'),
            'output': str(self.fixture.directory / 'updated'), 'resume': None,
            'policy_version': 'base', 'next_policy_version': 'native-p1', 'base_sha256': parent.BASE_SHA,
            'policy_factory': 'qat_bf16_recomputed_policy_v25', 'learning_rate': 1e-5,
            'maximum_segment_tokens': 32768, 'backward_only': False, 'preflight': False}
        self.proof = {'complete_group_binding': {'path': 'CPU-original-six', 'sha256': 'a' * 64}}

    def tearDown(self):
        self.fixture.tearDown()

    def ready(self):
        with (patch.object(learner, 'validate_rollouts', return_value=self.fixture.rollouts),
              patch.object(learner, 'verify_preparation', return_value=self.proof),
              patch.object(learner, 'verify_native_values'),
              patch.object(learner, 'runtime_contract', return_value={'kind': 'resum_grpo_training_native_value_v4'}),
              patch.object(parent.p, 'sha', return_value='b' * 64)):
            return parent.cpu_ready(self.spec)

    def test_strict_saved_gate_retains_original_failed_attempts_and_refuses_one_bad_action(self):
        ready = self.ready()
        gate = ready['gate']
        self.assertEqual(gate['rewards'], [r.reward for r in self.fixture.rollouts])
        self.assertEqual(gate['original_rollout_ids'], [r.rollout_id for r in self.fixture.rollouts])
        self.assertEqual(gate['calls'], sum(len(r.segments) for r in self.fixture.rollouts))
        self.assertEqual(gate['actions'], sum(r.action_count for r in self.fixture.rollouts))
        key = next(iter(learner._NATIVE_VALUES))
        learner._NATIVE_VALUES[key][0] -= .3
        with self.assertRaisesRegex(RuntimeError, 'CURRENT/behavior gate failed'):
            self.ready()

    def test_zero_variance_never_reads_native_or_constructs_runtime_or_launches(self):
        for rollout in self.fixture.rollouts:
            object.__setattr__(rollout, 'reward', 0.)
        with (patch.object(learner, 'validate_rollouts', return_value=self.fixture.rollouts),
              patch.object(learner, 'verify_preparation', return_value=self.proof),
              patch.object(learner, 'verify_native_values', side_effect=AssertionError('native read')),
              patch.object(learner, 'runtime_contract', side_effect=AssertionError('runtime'))):
            ready = parent.cpu_ready(self.spec)
        self.assertEqual(ready['status'], 'genuine_zero_variance_no_update')
        self.assertEqual(ready['optimizer_steps'], 0)
        self.assertFalse(ready['native_values_read'])

    def test_concrete_command_reuses_factory25_and_exact_all_six_bounds_without_side_effects(self):
        args = SimpleNamespace(execute=False, id='RESUMNATIVEK6UPDATECPUTEST',
            rollouts=G / 'experiments/CPU_NOT_ACTUAL/prepared_rollouts.json',
            provenance=G / 'experiments/CPU_NOT_ACTUAL/preparation_proof.json',
            native_current_values=G / 'experiments/CPU_NOT_ACTUAL/native_current_values.json',
            resume=None, policy_version='base', next_policy_version='native-p1')
        ready = {'status': 'complete_native_K6_strict_CPU_gate_pass', 'gate': self.proof,
                 'runtime_contract': {'kind': 'resum_grpo_training_native_value_v4'}}
        with (patch.object(parent.subprocess, 'run', return_value=SimpleNamespace(returncode=0,
                  stdout=json.dumps(ready), stderr='')),
              patch.object(parent.c, 'live_preflight', side_effect=AssertionError('live GPU preflight')),
              patch.object(parent.c, 'launch_owned', side_effect=AssertionError('launch'))):
            manifest, actual = parent.build(args)
        command = manifest['command']
        self.assertEqual(command[command.index('--policy-factory') + 1], 'qat_bf16_recomputed_policy_v25')
        self.assertEqual(command[command.index('--maximum-segment-tokens') + 1], '32768')
        self.assertIn('--nproc-per-node=6', command)
        self.assertIn('--master-port=29798', command)
        self.assertIn(str(learner.SOURCE_RECORD.parent.parent / 'adapters/resum_grpo_training_native_value_v4.py'), command)
        request = manifest['resource_request']
        self.assertEqual(request['physical_gpu_indices'], list(range(6)))
        self.assertEqual(request['cpu_threads'], 24)
        self.assertEqual(request['host_ram_peak_gib_estimate'] + request['host_ram_reserve_gib'], 192)
        self.assertEqual(request['timeout_seconds'], 10800)
        self.assertEqual(manifest['optimizer_steps_authorized'], 1)
        self.assertFalse(Path(request['artifact_root']).exists())

    def test_execute_refuses_missing_actual_group_before_live_preflight(self):
        args = SimpleNamespace(execute=True, rollouts=None, provenance=None, native_current_values=None)
        with (patch.object(parent.c, 'live_preflight', side_effect=AssertionError('live GPU preflight')),
              self.assertRaisesRegex(RuntimeError, 'exact actual prepared/provenance/native-values paths')):
            parent.build(args)

    def test_zero_variance_parent_accepts_absent_native_artifact_and_creates_no_launch(self):
        args = SimpleNamespace(execute=True, id='RESUMNATIVEK6UPDATECPUTEST',
            rollouts=G / 'experiments/CPU_NOT_ACTUAL/prepared_rollouts.json',
            provenance=G / 'experiments/CPU_NOT_ACTUAL/preparation_proof.json',
            native_current_values=None, resume=None, policy_version='base', next_policy_version='native-p1')
        ready = {'status': 'genuine_zero_variance_no_update', 'rewards': [0] * 6,
                 'optimizer_steps': 0, 'native_values_read': False}
        with (patch.object(parent.subprocess, 'run', return_value=SimpleNamespace(returncode=0,
                  stdout=json.dumps(ready), stderr='')),
              patch.object(parent.c, 'live_preflight', side_effect=AssertionError('live GPU preflight'))):
            manifest, actual = parent.build(args)
        self.assertIsNone(manifest)
        self.assertFalse(actual['launch_admitted'])
        self.assertFalse(actual['native_values_read'])


if __name__ == '__main__':
    unittest.main()
