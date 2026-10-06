"""Projection bridge guard/delegation fixtures; no actual episode or CUDA claim."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(ok, message):
    if not ok: raise RuntimeError(message)


class ProjectionBridgeChecks(unittest.TestCase):
    def fixture(self, directory):
        run = directory / 'base'; run.mkdir()
        raw = {'messages': [{'role': 'system', 'content': 'System', 'extra': {'internal': 'raw retained'}},
            {'role': 'user', 'content': 'Task'}, {'role': 'tool', 'content': '<returncode>1</returncode>failure'}]}
        visible = [{'role': 'system', 'content': 'System'}, {'role': 'user', 'content': 'Task'},
            {'role': 'tool', 'content': '<returncode>1</returncode>failure'}]
        (run / 'trajectory.json').write_text(json.dumps(raw))
        receipt = run / 'summary_projection_receipts_v1.jsonl'; receipt.write_text('{"fixture":true}\n')
        proof = {'raw_trajectory_file_sha256': sha(run / 'trajectory.json'), 'projection_receipts_sha256': sha(receipt),
            'complete_per_message_source_equality_verified': True, 'first_two_projected_base_messages_verified': True,
            'raw_trajectory_preserved': True, 'raw_message_count': 3, 'projected_message_count': 3}
        (directory / 'result.json').write_text(json.dumps({'actual_compactions': 1,
            'raw_to_acting_API_projection_proof': proof}))
        original = ModuleType('long32k_summary_replay_binding_v1')
        original.__file__ = str(LAB / 'adapters/long32k_summary_replay_binding_v1.py')
        original.__dict__.update(ROOT=ROOT, LAB=LAB, require=need, sha=sha, json=json, Path=Path)
        preparation = ModuleType('preparation_fixture')
        observed = []
        def segments_from_capture(*args, **kwargs):
            observed.append(kwargs['trajectory_messages'])
            return [{'server_scores': [-.3, -.4], 'action_positions': [3, 4], 'generated': [8, 9]}]
        preparation.segments_from_capture = segments_from_capture
        original.preparation = preparation
        exec("""def freeze(output):
    identity = 'LONG32KSUMMARYEPISODE1'
    limit = 64
    raw = json.loads((RUN / 'trajectory.json').read_text())
    cases = preparation.segments_from_capture(trajectory_messages=raw['messages'])
    return {'cases': cases, 'identity': identity, 'limit': limit,
        'source_sha256': {str((RUN / 'trajectory.json').relative_to(ROOT)): sha(RUN / 'trajectory.json')}}
def validate(spec, pins):
    return freeze(spec['path'])
""", original.__dict__)
        projection = ModuleType('summary_fidelity_API_projection_v1')
        projection.RECEIPTS = receipt.name
        projection.source_pins = lambda: {}
        calls = []
        def validate_projection_receipts(path, actual):
            self.assertEqual(path, run); self.assertEqual(actual, raw); calls.append(path)
            return visible, copy.deepcopy(proof)
        projection.validate_projection_receipts = validate_projection_receipts
        episode = ModuleType('long32k_summary_episode_entry_v3')
        path = LAB / 'adapters/long32k_summary_replay_binding_v3.py'
        with patch.dict(sys.modules, {original.__name__: original, projection.__name__: projection, episode.__name__: episode}):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            binder = importlib.util.module_from_spec(spec); spec.loader.exec_module(binder)
        binder.DIRECTORY, binder.RUN = directory, run
        return binder, original, proof, visible, observed, calls

    def test_only_shared_projection_delegates_to_original_segments(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as name:
            directory = Path(name); binder, original, proof, visible, observed, calls = self.fixture(directory)
            output = directory / 'evidence.json'; before = (binder.RUN / 'trajectory.json').read_bytes()
            value = binder.freeze(output)
            self.assertEqual(observed, [visible]); self.assertEqual(len(calls), 1)
            self.assertEqual(value['cases'][0]['server_scores'], [-.3, -.4])
            self.assertEqual(value['cases'][0]['action_positions'], [3, 4])
            self.assertEqual(value['raw_to_acting_API_projection_proof'], proof)
            self.assertEqual((binder.RUN / 'trajectory.json').read_bytes(), before)
            self.assertEqual(binder._freeze_code.co_code, original.freeze.__code__.co_code)
            self.assertIs(binder.validate.__code__, original.validate.__code__)
            self.assertIs(binder.validate.__globals__['freeze'], binder.freeze)
            self.assertEqual(value['identity'], 'LONG32KSUMMARYEPISODE3'); self.assertEqual(value['limit'], 128)
            with self.assertRaises(FileExistsError): binder.freeze(output)

    def test_changed_completion_proof_rejected_before_context_rejoin(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as name:
            directory = Path(name); binder, _, _, _, observed, _ = self.fixture(directory)
            value = json.loads((directory / 'result.json').read_text())
            value['raw_to_acting_API_projection_proof']['raw_trajectory_preserved'] = False
            (directory / 'result.json').write_text(json.dumps(value)); output = directory / 'evidence.json'
            with self.assertRaisesRegex(RuntimeError, 'Exact completed raw-to-acting-API'): binder.freeze(output)
            self.assertEqual(observed, []); self.assertFalse(output.exists())

    def test_changed_raw_bytes_after_shared_validation_rejected_before_publish(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as name:
            directory = Path(name); binder, _, _, _, _, _ = self.fixture(directory)
            original = binder.projection.validate_projection_receipts
            def changed(*args):
                result = original(*args)
                with (binder.RUN / 'trajectory.json').open('a') as stream: stream.write(' ')
                return result
            binder.projection.validate_projection_receipts = changed
            output = directory / 'evidence.json'
            with self.assertRaisesRegex(RuntimeError, 'Original raw trajectory/projection receipt bytes changed'):
                binder.freeze(output)
            self.assertFalse(output.exists())
        self.assertNotIn('torch', sys.modules)

    def test_replay4_retains_private5090_controls_and_frozen_run(self):
        previous = ModuleType('long32k_summary_attention_two_arm_world3_5090_replay_v3')
        previous.ROOT, previous.LAB = ROOT, LAB
        previous.preflight = lambda path: path
        previous.run = lambda path: path
        controls = ModuleType('private5090_controls_fixture')
        previous._scope = {'controls': controls, 'ARMS': ('frozen_FP32', 'frozen_BF16')}
        binding = ModuleType('long32k_summary_replay_binding_v3')
        path = LAB / 'adapters/long32k_summary_attention_two_arm_world3_5090_replay_v4.py'
        with patch.dict(sys.modules, {previous.__name__: previous, binding.__name__: binding}):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
        self.assertIs(entry.run.__code__, previous.run.__code__)
        self.assertIs(entry.preflight.__code__, previous.preflight.__code__)
        self.assertIs(entry.run.__globals__['controls'], controls)
        self.assertIs(entry.run.__globals__['binding'], binding)
        self.assertIs(entry.run.__globals__['preflight'], entry.preflight)
        self.assertEqual(entry.run.__globals__['ARMS'], previous._scope['ARMS'])
        self.assertEqual(entry.OUT, LAB / 'experiments/LONG32KSUMMARYATTENTIONPAIRWORLD35090V4')


if __name__ == '__main__': unittest.main()
