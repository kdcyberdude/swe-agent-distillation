"""Startup admission/ordering fixtures; every live, FD and subprocess action mocked."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_native_CURRENT_assigned_six_preparation_parent_v1 as parent
import native_CURRENT_assigned_six_preparation_parent_support_v1 as support


class CPU(unittest.TestCase):
    def manifest(self):
        plan, assignments, hashes = support.component.original_inputs()
        manifest = {'id': support.IDENT, 'unit': support.UNIT, 'controlled_arm': 'candidate',
            'production_admission': False, 'campaign_counter_mutations': 0, 'new_rollouts': 0,
            'resource_request': {**support.FULL_RESOURCE, 'artifact_root': str(support.O),
                'gpu_uuids': list(support.component.UUIDS)}, 'source_sha256': {'new_startup': 'source'},
            'shared_backing_plan': support.leaf.PLAN_REF,
            'assigned_preparation_expected_build_receipts': support.leaf.EXPECTED_BUILD_RECEIPTS,
            'assigned_preparation_assignments': assignments,
            'assigned_preparation_writer_commands': [['/usr/bin/python3', str(support.ENTRY),
                '--assigned-writer', '--execute', '--manifest', str(support.O / 'manifest.json'),
                '--rank', str(rank)] for rank in range(6)],
            'shared_backing_ready_path': str(support.O / 'assigned_six_READY_v1.json'),
            'assigned_preparation': {'kind': 'test_only'},
            'fresh_execution_profile': 'original_factory25_no_shared_backing'}
        return manifest, plan, hashes

    def owner(self):
        return {'main_pid': os.getpid(), 'invocation_id': 'a' * 32, 'control_group': '/mock-only'}

    def test_effective_original_functions_use_new_namespace_and_entry(self):
        for name in ('main', '_assigned_previous_build', '_current_build', '_outer_build', '_eight_parent_build',
                '_original_cpu_ready', '_current_execute', 'execute', 'release_worker', 'dispatch_released', '_released'):
            self.assertIs(getattr(parent, name).__globals__, vars(parent), name)
        self.assertIn('native_CURRENT_assigned_six_preparation_runtime_v1', parent._original_cpu_ready.__code__.co_names)
        self.assertTrue(any('adapters/native_CURRENT_assigned_six_preparation_update_v1.py' in value.__code__.co_consts
            for value in vars(parent).values() if isinstance(value, FunctionType) and value.__globals__ is vars(parent)))
        self.assertEqual(parent.IDENTITIES, {'candidate': (support.IDENT, 29855)})
        original = getattr(parent, '__parent_source')
        self.assertEqual(parent.eight.PROFILE, original.eight.PROFILE)
        self.assertIs(parent.eight.source_gate, original.eight.source_gate)
        self.assertEqual(parent.PACKET, original.PACKET)

    def test_real_script_default_candidate_is_stdlib_held(self):
        result = subprocess.run(['/usr/bin/python3', str(Path(parent.__file__).resolve()),
            '--controlled-arm', 'candidate', '--id', support.IDENT], cwd=LAB / 'orchestration',
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                'PYTHONPATH': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        row = json.loads(result.stdout)
        self.assertFalse(row['launch_admitted']); self.assertEqual(row['GPU_actions'], 0)
        self.assertEqual(row['port'], 29855)

    def test_actual_build_writer_commands_and_whole_fallback(self):
        manifest, _, _ = self.manifest()
        original = {**manifest, 'shared_gpu_builder_command': ['old_GPU0'],
            'shared_native_prepared_GPU_builder_authorized': True}
        with mock.patch.object(parent, '_assigned_previous_build', return_value=(original, {'CPU': True})):
            built, _ = parent.build(None)
        self.assertNotIn('shared_gpu_builder_command', built)
        self.assertNotIn('shared_native_prepared_GPU_builder_authorized', built)
        self.assertEqual(built['assigned_preparation_writer_commands'], manifest['assigned_preparation_writer_commands'])
        with mock.patch.object(parent, '_assigned_previous_build', return_value=(None, {'original_fallback': True})), \
                mock.patch.object(support.component, 'original_inputs', side_effect=AssertionError('backing plan opened')):
            self.assertEqual(parent.build(None), (None, {'original_fallback': True}))
        with self.assertRaises(RuntimeError): parent.build_packed(None)

    def test_inherited_complete_build_uses_exact_new_child_and_CPU_runtime(self):
        import native_CURRENT_shared_MLP_stream_update_v1 as original_entry
        import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
        args = SimpleNamespace(controlled_arm='candidate', id=support.IDENT, execute=False,
            rollouts=LAB / 'CPU_fixture_rollouts.json', provenance=LAB / 'CPU_fixture_proof.json',
            native_current_values=LAB / 'CPU_fixture_native.json', resume=LAB / 'CPU_fixture_P4',
            resume_compatibility=None, runtime_manifest=LAB / 'CPU_fixture_recipe.json',
            policy_version='native-p4', next_policy_version='native-p5-controlled-proof',
            launch_review={'path': str(LAB / 'CPU_fixture_launch.json'), 'sha256': '0' * 64},
            learner_review={'path': str(LAB / 'CPU_fixture_learner.json'), 'sha256': '0' * 64},
            first_cycle={'path': str(LAB / 'CPU_fixture_cycle.json'), 'sha256': '0' * 64})
        recipe = {'independent_controlled_source_review': {'path': str(LAB / 'CPU_fixture_review.json'), 'sha256': '0' * 64},
            'assigned_preparation': {'kind': 'CPU_fixture_not_admitted'}}
        packet = {'source_sha256': {}}
        ready = {'status': 'complete_native_K6_strict_CPU_gate_pass', 'gate': {}, 'updates_before': 4,
            'CUDA_initialized': False, 'earned_original_CPU_gate': recipe['independent_controlled_source_review'],
            'runtime_contract': {'kind': 'actual_new_CPU_contract_fixture'}, 'original_resume_compatibility_payload': {'P4': True}}
        def load(path):
            if Path(path) == args.runtime_manifest: return recipe
            if Path(path).name == 'hardware.json':
                return {'gpus': [{'uuid': value} for value in [*support.component.UUIDS, 'excludedGPU6']]}
            return packet
        def bootstrap(command, **kwargs):
            self.assertEqual(command[1], parent.__file__)
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            request = json.loads(kwargs['input'])
            self.assertEqual(request['controlled_manifest']['assigned_preparation'], recipe['assigned_preparation'])
            self.assertEqual(request['runtime_manifest'], str(support.O / 'manifest.json'))
            return SimpleNamespace(returncode=0, stdout=json.dumps(ready), stderr='')
        review = {'kind': 'resum_grpo_training_native_value_v6_source_review', 'status': 'pass', 'source_sha256': {}}
        immutable_inputs = support.component.original_inputs()
        with mock.patch.object(parent.c, 'load', side_effect=load), mock.patch.object(parent.c, 'checked', return_value=packet), \
                mock.patch.object(parent.c, 'verify_pins'), mock.patch.object(parent.p, 'sha', return_value='0' * 64), \
                mock.patch.object(parent, 'execution_review', return_value=review), mock.patch.object(parent, 'capacity_gate', return_value={}), \
                mock.patch.object(parent.gate, 'current_model', return_value=recipe['independent_controlled_source_review']), \
                mock.patch.object(parent.gate, 'launch_review'), mock.patch.object(parent.gate, 'learner_review'), \
                mock.patch.object(parent.gate, 'first_cycle_gate', return_value={'source_and_raw_proofs': {}}), \
                mock.patch.object(parent.gate, 'pinned', return_value={}), mock.patch.object(parent.subprocess, 'run', side_effect=bootstrap), \
                mock.patch.object(original_entry, 'selection', return_value={'changed_runtime_enabled': True, 'maximum_full_segment_tokens': 8534}), \
                mock.patch.object(sidecar, 'source_gate', return_value={'source_sha256': {}}), \
                mock.patch.object(parent, 'candidate_source_gate'), \
                mock.patch.object(support.component, 'original_inputs', return_value=immutable_inputs):
            manifest, actual = parent.build(args)
        self.assertEqual(actual['runtime_contract'], ready['runtime_contract'])
        self.assertEqual(manifest['runtime_contract'], ready['runtime_contract'])
        self.assertIn(str(support.ENTRY), manifest['coordinator_command'])
        self.assertIn('OMP_NUM_THREADS=4', manifest['command']); self.assertIn('MKL_NUM_THREADS=4', manifest['command'])
        self.assertIn('PYTORCH_ALLOC_CONF=backend:cudaMallocAsync', manifest['command'])
        self.assertIn('PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync', manifest['command'])
        self.assertEqual(manifest['resource_request'], {**support.FULL_RESOURCE, 'artifact_root': str(support.O),
            'gpu_uuids': list(support.component.UUIDS)})
        self.assertEqual(manifest['assigned_preparation_writer_commands'][5][-2:], ['--rank', '5'])

    def test_source_merge_conflict_and_missing_proof_refuse_before_FD(self):
        with mock.patch.object(parent, '_assigned_previous_candidate_gate'), \
                mock.patch.object(support, 'assigned_preparation_gate', return_value={'source_sha256': {'same': 'changed'}}):
            with self.assertRaises(RuntimeError): parent.candidate_source_gate({'source_sha256': {'same': 'old'}})
        with mock.patch.object(parent, '_assigned_previous_candidate_gate'), \
                mock.patch.object(support, 'assigned_preparation_gate', return_value={'source_sha256': {'new': 'digest'}}):
            manifest = {'source_sha256': {'old': 'fixed'}}; parent.candidate_source_gate(manifest)
            self.assertEqual(manifest['source_sha256'], {'old': 'fixed', 'new': 'digest'})
        with mock.patch.object(support.os, 'open', side_effect=AssertionError('FD before proof')):
            with self.assertRaises((RuntimeError, KeyError)):
                support.assigned_preparation_gate({'assigned_preparation': {'kind': 'unearned'}})

    def test_private_writer_gate_changed_epoch_refuses_before_FD(self):
        manifest, plan, hashes = self.manifest()
        writer = {'rank': 2, 'pid': os.getpid() + 1, 'start_ticks': 1}
        with mock.patch.dict(support._gate_namespace, {'validate_manifest': lambda *args: (plan, hashes),
                'runtime_owner': lambda manifest: self.owner(), 'wait_file': lambda *args: None}), \
                mock.patch.object(support.c, 'load', side_effect=[manifest, writer]), \
                mock.patch.object(support.os, 'open', side_effect=AssertionError('FD before epoch')):
            with self.assertRaises(RuntimeError): support.writer_gate(support.O / 'manifest.json', 2)
        with mock.patch.object(support.c, 'load', side_effect=AssertionError('wrong GPU read')):
            with self.assertRaises(RuntimeError): support.writer_gate(support.O / 'manifest.json', 6)

    @contextlib.contextmanager
    def fake_backing(self, *, failure=None):
        manifest, plan, hashes = self.manifest(); owner = self.owner(); events = []; published = {}
        class Backing:
            def __init__(self, *args): events.append('backing')
            def fileno(self, region): return 99
            def seal(self): events.append('seal')
            def close(self): events.append('close')
        processes = [SimpleNamespace(pid=100 + rank) for rank in range(6)]
        def spawn(command, *, env):
            rank = int(command[-1]); self.assertEqual(env['OMP_NUM_THREADS'], '4')
            self.assertEqual(env['MKL_NUM_THREADS'], '4'); events.append('writer' + str(rank))
            return processes[rank]
        def wait(processes, owner):
            events.append('join')
            if failure == 'writer': raise RuntimeError('saved failed writer')
            return [{'sample_only': True}]
        def rows(*args):
            events.append('rows')
            if failure == 'partial': raise RuntimeError('partial writer receipts')
        def create(path, row):
            published[Path(path).name] = copy.deepcopy(row); events.append(Path(path).name)
        with contextlib.ExitStack() as stack:
            for target, name, values in (
                (support, '_validate_manifest', {'return_value': (plan, hashes)}),
                (support, '_runtime_owner', {'return_value': owner}),
                (support.os, 'fstat', {'return_value': SimpleNamespace(st_dev=1, st_ino=2, st_size=3)}),
                (support.fcntl, 'fcntl', {'return_value': 15}),
                (support.subprocess, 'Popen', {'side_effect': spawn}),
                (support.p, 'command_line', {'side_effect': lambda pid: manifest['assigned_preparation_writer_commands'][pid - 100]}),
                (support.p, 'Ops', {'return_value': SimpleNamespace(start_ticks=lambda pid: 1,
                    cgroup_pids=lambda group: {os.getpid()})}),
                (support.p, 'sha', {'return_value': 'x' * 64}),
                (support.p, 'create', {'side_effect': create}),
                (support.c, 'load', {'return_value': {'mock_only': True}}),
                (support.component, 'wait_writers', {'side_effect': wait}),
                (support, '_require_rows', {'side_effect': rows}),
                (support.component, 'sealed_hashes', {'side_effect': lambda *args: events.append('hash890') or hashes}),
                (support.component, 'memory_snapshot', {'return_value': {'mock_only': True}}),
                (support.component, 'close_owned_children', {'side_effect': lambda owner: events.append('reader_cleanup')
                    or {'owned_children_gone': True}})):
                stack.enter_context(mock.patch.object(target, name, **values))
            stack.enter_context(mock.patch('shared_frozen_memfd_backing_v2.FrozenMemfdBacking', Backing))
            yield manifest, owner, events, published

    def test_failed_and_partial_writer_never_seal_or_start_training(self):
        for failure in ('writer', 'partial'):
            with self.fake_backing(failure=failure) as (manifest, owner, events, published):
                with self.assertRaises(RuntimeError):
                    with support.prepared_backing(manifest, owner): events.append('training')
                self.assertNotIn('seal', events); self.assertNotIn('hash890', events)
                self.assertNotIn('training', events); self.assertNotIn('assigned_six_READY_v1.json', published)
                self.assertLess(events.index('reader_cleanup'), events.index('close'))

    def test_seal_hash_READY_then_training_and_every_reader_before_close(self):
        with self.fake_backing() as (manifest, owner, events, published):
            with support.prepared_backing(manifest, owner):
                events.append('training_and_export_readers_live')
                self.assertNotIn('close', events); self.assertNotIn('reader_cleanup', events)
                ready = published['assigned_six_READY_v1.json']; post = published['assigned_six_post_seal_v1.json']
                self.assertEqual(len(ready), 9); self.assertEqual(len(post), 13)
                self.assertEqual(len(post['tensor_sha256']), 890)
                self.assertEqual(ready['writers'], post['writers']); self.assertEqual(len(ready['writers']), 6)
                self.assertNotIn('build_receipts', ready); self.assertNotIn('card_memory_samples', post)
            for earlier, later in [('join', 'rows'), ('rows', 'seal'), ('seal', 'hash890'),
                    ('hash890', 'assigned_six_READY_v1.json'), ('assigned_six_READY_v1.json', 'training_and_export_readers_live'),
                    ('training_and_export_readers_live', 'reader_cleanup'), ('reader_cleanup', 'close')]:
                self.assertLess(events.index(earlier), events.index(later))
            self.assertTrue(published['shared_backing_released_after_update_v1.json']['all_parent_readers_and_FDs_released'])

    def test_training_subprocess_preserves_original_threads_inside_backing_scope(self):
        manifest, _, _ = self.manifest(); events = []
        @contextlib.contextmanager
        def held(*args):
            events.append('held')
            try: yield
            finally: events.append('released')
        def spawn(command, *, env):
            self.assertEqual(env['OMP_NUM_THREADS'], '4'); self.assertEqual(env['MKL_NUM_THREADS'], '4')
            events.append('original_training'); return SimpleNamespace(wait=lambda **kwargs: 0)
        with mock.patch.object(parent.c, 'load', return_value=self.owner()), \
                mock.patch.object(support, 'prepared_backing', side_effect=held), \
                mock.patch.object(support.subprocess, 'Popen', side_effect=spawn), \
                mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}):
            parent.candidate_coordinator(manifest, ['original_TORCHRUN'])
        self.assertEqual(events, ['held', 'original_training', 'released'])

    def tearDown(self): self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
