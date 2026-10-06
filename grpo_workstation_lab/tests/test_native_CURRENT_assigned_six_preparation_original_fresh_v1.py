"""New fresh namespace and static-first dynamic-pin boundary; CPU fixtures only."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as worker
import native_CURRENT_connections_outer_MLP_fresh_restore_worker_v1 as old_worker
import launch_native_CURRENT_assigned_six_preparation_original_fresh_v1 as parent
import launch_native_CURRENT_connections_outer_MLP_fresh_parent_v1 as old_parent
import root_close_native_CURRENT_assigned_six_preparation_original_fresh_v1 as closure
import root_close_native_CURRENT_connections_outer_MLP_original_fresh_v1 as old_closure
import torch


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def fixture(directory):
    root = Path(directory); packet_path = root / 'packet.json'
    packet = {'kind': 'native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation',
        'CPU_checks_status': 'pass', 'CUDA_initialized': False, 'GPU_runtime_actions': 0,
        'source_sha256': {'static.py': 'a' * 64}}
    packet_ref = write(packet_path, packet)
    review = {'kind': 'native_CURRENT_assigned_six_preparation_v1_independent_source_review',
        'status': 'pass_CPU_source_scope_only', 'independent_review': True,
        'reviewed_packet': packet_ref, 'source_sha256': packet['source_sha256']}
    review_ref = write(root / 'review.json', review)
    update = {'id': worker.current.IDENT, 'controlled_arm': 'candidate',
        'assigned_preparation': {'source_packet': packet_ref, 'independent_review': review_ref}}
    update_ref = write(root / 'update.json', update)
    manifest = {'restore_CPU_candidate': packet_ref, 'independent_restore_source_review': review_ref,
        'CURRENT_update_manifest': update_ref, 'source_sha256': dict(packet['source_sha256']),
        'resource_request': {'artifact_root': str(root)}, 'independent_V6_source_review': {'fixture': True},
        'first_actual_cycle': {'fixture': True}}
    return packet_path, packet, review, update, manifest


class CPU(unittest.TestCase):
    def test_exact_original_numeric_code_defaults_globals_and_child_protocol(self):
        self.assertFalse(torch.cuda.is_initialized())
        for name in ('run', 'preflight', 'prepare_learner', 'checkpoint_identity', 'restore_mode'):
            actual, original = getattr(worker, name), getattr(old_worker, name)
            self.assertIs(actual.__code__, original.__code__)
            self.assertEqual(actual.__defaults__, original.__defaults__)
            self.assertEqual(actual.__kwdefaults__, original.__kwdefaults__)
            self.assertIs(actual.__globals__, vars(worker))
        for name, actual in vars(closure).items():
            original = vars(old_closure).get(name)
            if not name.startswith('_') and isinstance(actual, FunctionType) and isinstance(original, FunctionType) \
                    and original.__globals__ is vars(old_closure):
                self.assertIs(actual.__code__, original.__code__)
                self.assertEqual(actual.__defaults__, original.__defaults__)
                self.assertIs(actual.__globals__, vars(closure))
        self.assertEqual(closure.IDS, {parent.RESTORE_IDENT: 'candidate'})
        self.assertEqual(parent.PORT, 29856)
        self.assertIs(parent.build.__globals__, vars(parent))
        self.assertEqual(parent.main.__defaults__, old_parent.main.__defaults__)
        self.assertIs(worker.current, parent.current)
        self.assertEqual(worker.SOURCE_RECORD, old_worker.SOURCE_RECORD)
        code = next(value for value in parent._original_validate.__code__.co_consts
            if isinstance(value, str) and 'restore.preflight(expected)' in value)
        self.assertIn('import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as restore', code)
        self.assertEqual(Path(parent.__file__).resolve(), parent.FRESH_SOURCE)

    def test_actual_validator_merges_earned_pins_before_original_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            packet_path, packet, review, update, manifest = fixture(directory)
            events = []
            def evidence(actual):
                self.assertEqual(actual, update); events.append('earned')
                return {'source_sha256': {**packet['source_sha256'], 'dynamic.json': 'b' * 64}}
            def subprocess(command, **kwargs):
                events.append('original-CPU-validator')
                received = json.loads(kwargs['input'])
                self.assertEqual(received['source_sha256']['dynamic.json'], 'b' * 64)
                self.assertIn('import native_CURRENT_assigned_six_preparation_original_fresh_worker_v1 as restore', command[2])
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '2')
                return SimpleNamespace(returncode=0, stdout=json.dumps({'status': 'fixture_CPU_validator',
                    'CUDA_initialized': False, 'optimizer_steps': 0}), stderr='')
            with patch.object(parent, 'PARENT_PACKET', packet_path), \
                    patch.object(parent.current, 'assigned_source_gate', side_effect=evidence), \
                    patch.object(parent.subprocess, 'run', side_effect=subprocess):
                result = parent.validate_manifest_without_writing(manifest)
            self.assertEqual(result['optimizer_steps'], 0)
            self.assertEqual(events, ['earned', 'original-CPU-validator'])

    def test_bad_static_review_and_dynamic_conflict_refuse_before_cpu_validator(self):
        with tempfile.TemporaryDirectory() as directory:
            packet_path, packet, review, update, manifest = fixture(directory)
            original = copy.deepcopy(manifest)
            review['status'] = 'pass'
            manifest['independent_restore_source_review'] = write(Path(directory) / 'bad-review.json', review)
            with patch.object(parent, 'PARENT_PACKET', packet_path), \
                    patch.object(parent.current, 'assigned_source_gate') as earned, \
                    patch.object(parent.subprocess, 'run') as child:
                with self.assertRaises(RuntimeError): parent.validate_manifest_without_writing(manifest)
                earned.assert_not_called(); child.assert_not_called()
            with patch.object(parent, 'PARENT_PACKET', packet_path), \
                    patch.object(parent.current, 'assigned_source_gate', return_value={'source_sha256': {'static.py': 'c' * 64}}), \
                    patch.object(parent.subprocess, 'run') as child:
                with self.assertRaisesRegex(RuntimeError, 'dynamic pins'): parent.validate_manifest_without_writing(original)
                child.assert_not_called()

    def test_worker_requires_same_full_earned_evidence_before_original_actor_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            packet_path, packet, review, update, manifest = fixture(directory)
            evidence = {'source_sha256': {**packet['source_sha256'], 'dynamic.json': 'b' * 64}}
            with patch.object(worker, 'RESTORE_PACKET', packet_path), \
                    patch.object(worker.current, 'assigned_source_gate', return_value=evidence), \
                    patch.object(worker.gate, 'current_model') as model, \
                    patch.object(worker.gate, 'launch_review') as launch, \
                    patch.object(worker.gate, 'first_cycle_gate') as first:
                with self.assertRaises(ValueError): worker.restore_source_gate(manifest)
                model.assert_not_called(); launch.assert_not_called(); first.assert_not_called()
                manifest['source_sha256'].update(evidence['source_sha256'])
                worker.restore_source_gate(manifest)
                model.assert_called_once(); launch.assert_called_once(); first.assert_called_once()

    def test_original_prepare_learner_keeps_original_configure_restore_and_live_namespace(self):
        manifest = {'CURRENT_update_manifest': {'fixture': 'update'}, 'update_dir': '/CPU/updated',
            'original_update_registry': '/CPU/registry.json',
            'fresh_execution_profile': 'original_factory25_original_V8_strict_COMMON_no_shared_readers',
            'shared_backing_readers': 0}
        update = {'kind': 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1', 'production_admission': False,
            'campaign_counter_mutations': 0, 'new_rollouts': 0, 'resource_request': {'artifact_root': '/CPU'},
            'admission_registry': '/CPU/registry.json'}
        profile = {'profile': worker.current.PROFILE, 'arm': 'candidate',
            'source_packet': {'path': str(worker.current.PACKET), 'sha256': worker.current.sha(worker.current.PACKET)}}
        namespace = {}; configure = lambda name: None; restore = lambda *args: None
        fake_runtime = SimpleNamespace(namespace=namespace, _configure=configure, _restore=restore)
        original = SimpleNamespace(configure_policy_factory=lambda name: None)
        with patch.dict(sys.modules, {'resum_grpo_training_native_value_v6': original}), \
                patch.object(worker.current, 'checked', return_value=update), \
                patch.object(worker.controls, 'read_json', return_value={'runtime_contract': {'controlled_CURRENT_execution': profile}}), \
                patch.object(worker.current, 'CurrentRuntime', return_value=fake_runtime):
            worker.prepare_learner(manifest)
        self.assertIs(namespace['configure_policy_factory'], configure)
        self.assertIs(namespace['restore_resume'], restore)
        namespace['_GROUP'] = {'original': True}
        self.assertEqual(worker.learner._GROUP, namespace['_GROUP'])
        worker.learner._GROUP = {'after-original-parse': True}
        self.assertEqual(namespace['_GROUP'], {'after-original-parse': True})
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
