"""Startup provenance/namespace fixtures; stdlib only, no payload or live actions."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_assigned_six_preparation_runtime_v1 as runtime
import native_CURRENT_assigned_six_preparation_update_v1 as entry
import native_CURRENT_connections_outer_MLP_runtime_v1 as previous
import native_CURRENT_shared_MLP_stream_runtime_v1 as core
import native_CURRENT_connections_outer_MLP_configuration_v1 as configuration
import shared_frozen_assigned_six_preparation_worker_v1 as creator

PLAN = json.loads(Path(creator.PLAN_REF['path']).read_text())
EXPECTED = {}
for ref in creator.EXPECTED_BUILD_RECEIPTS.values():
    EXPECTED.update(json.loads(Path(ref['path']).read_text())['raw_hashes']['tensor_sha256'])


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True)); return {
        'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def fixtures(directory):
    lab = Path(directory); artifact = lab / 'experiments' / runtime.IDENT
    artifact.mkdir(parents=True)
    owner = {'unit': 'fixture-owned.service', 'main_pid': 991, 'main_start_ticks': 9910,
        'invocation_id': 'fixture-invocation', 'control_group': '/fixture-owned', 'cmdline': ['fixture-coordinator']}
    manifest = {'id': runtime.IDENT, 'unit': owner['unit'], 'source_sha256': {'fixture.py': 'a' * 64},
        'resource_request': {'artifact_root': str(artifact)}, 'shared_backing_plan': creator.PLAN_REF,
        'shared_backing_ready_path': str(artifact / 'assigned_six_READY_v1.json')}
    manifest_ref = write(artifact / 'manifest.json', manifest)
    links = {'dense': {'path': '/proc/991/fd/10', 'fstat': [1, 10, PLAN['lengths']['dense']]},
        'packed': {'path': '/proc/991/fd/11', 'fstat': [1, 11, PLAN['lengths']['packed']]}}
    writers = []
    for rank in range(6):
        selected = creator.assignment(PLAN, rank)
        started = {'rank': rank, 'pid': 1000 + rank, 'start_ticks': 10000 + rank,
            'cmdline': ['fixture-writer', str(rank)], 'manifest_sha256': manifest_ref['sha256'],
            'control_group': owner['control_group'], 'invocation_id': owner['invocation_id']}
        write(artifact / f'writer-started-rank-{rank}.json', started)
        row = {'kind': runtime.WRITER_KIND, 'status': 'pass', 'rank': rank, 'physical_index': rank,
            'GPU_uuid': configuration.UUIDS[rank], 'actual_GPU': {'uuid': configuration.UUIDS[rank]},
            'writer': started, 'owner': owner, 'source_sha256': manifest['source_sha256'],
            'manifest_sha256': manifest_ref['sha256'], 'plan': creator.PLAN_REF,
            'assigned_layers': selected['layers'], 'assigned_ranges': selected['ranges'],
            'descriptors': {name: PLAN['descriptors'][name] for name in selected['ranges']},
            'original_bytes_equal': True, 'writable_aliases_released': True, 'mappings_closed': True,
            'caches_empty': True, 'both_branches_joined': True, 'optimizer_steps': 0,
            'allocator_backend': 'cudaMallocAsync', 'torch_peak_allocated_device_bytes': 16,
            'torch_peak_reserved_device_bytes': 32, 'CUDA_connection_environment_before_Torch': {
                'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'},
            'dense_tensor_sha256': {name: EXPECTED[name] for name in selected['dense_names']},
            'packed_tensor_sha256': {name: EXPECTED[name] for name in selected['packed_names']}}
        writers.append(write(artifact / f'rank-{rank}.json', row))
    common = {'owner': owner, 'source_sha256': manifest['source_sha256'], 'manifest_sha256': manifest_ref['sha256'],
        'plan': creator.PLAN_REF, 'fd_links': links, 'all_four_seals': True, 'writers': writers}
    post = {**common, 'kind': 'shared_frozen_assigned_six_POSTSEAL_v1',
        'expected_build_receipts': creator.EXPECTED_BUILD_RECEIPTS, 'tensor_sha256': EXPECTED,
        'descriptors': PLAN['descriptors'], 'all_writers_exited': True, 'post_seal_hashes_exact': True}
    post_ref = write(artifact / 'assigned_six_post_seal_v1.json', post)
    ready = {**common, 'kind': 'shared_frozen_assigned_six_READY_v1', 'post_seal': post_ref}
    ref = write(artifact / 'assigned_six_READY_v1.json', ready)
    return lab, artifact, manifest, owner, ready, post, ref


class Tests(unittest.TestCase):
    def test_actual_sealed_object_and_complete_provenance_not_payload_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            lab, artifact, manifest, owner, ready, post, ref = fixtures(directory)
            with patch.object(runtime, 'LAB', lab), patch.object(runtime, '_writer_epoch_gone', return_value=True), \
                    patch.object(runtime, '_fd_state', return_value={'all_four_seals': True}) as check_fd:
                actual, observed = runtime.ready_gate(manifest, owner)
            self.assertEqual(actual, ref); self.assertEqual(observed, ready)
            self.assertEqual(check_fd.call_count, 2)
            instance = SimpleNamespace(provider=SimpleNamespace(plan=PLAN), ready_link=ref)
            witness = runtime.post_seal_witness(instance, ready)
            self.assertEqual(witness['owner_post_seal_payload_ranges_hashed'], 890)
            self.assertEqual(witness['reader_dense_payload_ranges_rehashed'], 0)
            self.assertEqual(witness['fd_links'], post['fd_links'])
            instance.provider.plan = {**PLAN, 'lengths': {'dense': 1, 'packed': 2}}
            with self.assertRaisesRegex(ValueError, 'header/stat'): runtime.post_seal_witness(instance, ready)

    def test_hash_descriptor_owner_partial_writer_and_live_epoch_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            lab, artifact, manifest, owner, ready, post, ref = fixtures(directory)
            old_post = copy.deepcopy(post)
            mutations = (
                lambda row: row['tensor_sha256'].__setitem__(next(iter(EXPECTED)), '0' * 64),
                lambda row: row['descriptors'][next(iter(EXPECTED))].__setitem__('stride', [1, 1]),
                lambda row: row['owner'].__setitem__('main_pid', 992),
                lambda row: row.__setitem__('all_writers_exited', False))
            with patch.object(runtime, 'LAB', lab), patch.object(runtime, '_writer_epoch_gone', return_value=True), \
                    patch.object(runtime, '_fd_state') as fd:
                for mutate in mutations:
                    post = copy.deepcopy(old_post); mutate(post)
                    ready['post_seal'] = write(artifact / 'assigned_six_post_seal_v1.json', post)
                    write(artifact / 'assigned_six_READY_v1.json', ready)
                    with self.assertRaises(ValueError): runtime.ready_gate(manifest, owner)
                fd.assert_not_called()
                ready['post_seal'] = write(artifact / 'assigned_six_post_seal_v1.json', old_post)
                write(artifact / 'assigned_six_READY_v1.json', ready)
                row_path = artifact / 'rank-4.json'; row = json.loads(row_path.read_text())
                row['packed_tensor_sha256'].pop(next(iter(row['packed_tensor_sha256'])))
                updated = write(row_path, row)
                ready['writers'][4] = updated; old_post['writers'][4] = updated
                ready['post_seal'] = write(artifact / 'assigned_six_post_seal_v1.json', old_post)
                write(artifact / 'assigned_six_READY_v1.json', ready)
                with self.assertRaisesRegex(ValueError, 'partial'): runtime.ready_gate(manifest, owner)
            with tempfile.TemporaryDirectory() as second:
                lab, artifact, manifest, owner, ready, post, ref = fixtures(second)
                with patch.object(runtime, 'LAB', lab), patch.object(runtime, '_writer_epoch_gone', return_value=False), \
                        patch.object(runtime, '_fd_state') as fd:
                    with self.assertRaisesRegex(ValueError, 'exited'): runtime.ready_gate(manifest, owner)
                    fd.assert_not_called()

    def test_actual_fd_inspection_refuses_foreign_inode_or_missing_seal(self):
        owner = {'main_pid': 991}; entry = {'path': '/proc/991/fd/10', 'fstat': [1, 10, 16]}
        with patch.object(runtime.os, 'open', return_value=77), patch.object(runtime.os, 'close') as close, \
                patch.object(runtime.os, 'fstat', return_value=SimpleNamespace(st_dev=1, st_ino=10, st_size=16)), \
                patch.object(runtime.fcntl, 'fcntl', return_value=15):
            runtime._fd_state(entry, owner, 16); close.assert_called_once_with(77)
        for inode, seals in ((11, 15), (10, 7)):
            with patch.object(runtime.os, 'open', return_value=77), patch.object(runtime.os, 'close'), \
                    patch.object(runtime.os, 'fstat', return_value=SimpleNamespace(st_dev=1, st_ino=inode, st_size=16)), \
                    patch.object(runtime.fcntl, 'fcntl', return_value=seals):
                with self.assertRaisesRegex(ValueError, 'sealed object'): runtime._fd_state(entry, owner, 16)

    def test_inverse_configure_and_beforeclip_only_startup_changes(self):
        tree = copy.deepcopy(runtime._configure_tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == 'ready_gate':
                node.func = ast.parse('common.ready_gate', mode='eval').body
        original = ast.parse(__import__('textwrap').dedent(__import__('inspect').getsource(core.CurrentRuntime.configure)))
        body = original.body[0].body
        index = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
            and ast.unparse(node).startswith("dense = checked(ready['build_receipts']['dense'])"))
        tree.body[0].body[-1:] = copy.deepcopy(body[index:])
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(original, include_attributes=False))
        before = copy.deepcopy(runtime._before_tree); changes = 0
        for node in ast.walk(before):
            if isinstance(node, ast.Dict):
                indexes = [i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)
                    and key.value == 'actual_assigned_preparation']
                for index in reversed(indexes): node.keys.pop(index); node.values.pop(index); changes += 1
        self.assertEqual(changes, 1)
        self.assertEqual(ast.dump(before, include_attributes=False), ast.dump(previous._heterogeneous_before_tree, include_attributes=False))
        for name in ('backward', 'close_backward', 'restore', 'step', 'state', '__init__'):
            self.assertIs(getattr(runtime.CurrentRuntime, name).__code__, getattr(previous.CurrentRuntime, name).__code__)

    def test_real_original_pre_torch_config_new_id_and_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory); path = artifact / 'manifest.json'
            own = Path(configuration.__file__).resolve()
            manifest = {'id': runtime.IDENT, 'controlled_arm': 'candidate',
                'source_sha256': {str(own.relative_to(runtime.ROOT)): hashlib.sha256(own.read_bytes()).hexdigest()},
                'resource_request': {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
                    'gpu_uuids': list(configuration.UUIDS)},
                'connections_execution': {'configuration': configuration.CONFIGURATION}}
            ref = write(path, manifest)
            admission = {'manifest_sha256': ref['sha256'], 'source_sha256': manifest['source_sha256'],
                'root_authorized_once': True, 'all_selected_GPUs_released_before_launch': True,
                'production_admission': False, 'input_consumption': False}
            write(artifact / 'parent_admission_v1.json', admission)
            env = {'LOCAL_RANK': '2', 'RANK': '2', 'WORLD_SIZE': '6', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5', 'CUDA_DEVICE_MAX_CONNECTIONS': '8',
                'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
            with patch.object(configuration, '_CONFIGURED', None), patch.dict(os.environ, env, clear=True):
                observed = runtime.configure_worker(path)
                self.assertEqual(observed, configuration.snapshot())
                self.assertEqual(observed['CUDA_DEVICE_MAX_CONNECTIONS'], '32')
                with self.assertRaisesRegex(ValueError, 'fresh'): runtime.configure_worker(path)
            admission['source_sha256'] = {}; write(artifact / 'parent_admission_v1.json', admission)
            with patch.object(configuration, '_CONFIGURED', None), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError): runtime.configure_worker(path)
                self.assertIsNone(configuration._CONFIGURED)
                self.assertEqual(os.environ['CUDA_DEVICE_MAX_CONNECTIONS'], '8')
        self.assertNotIn('torch', sys.modules)

    def test_entry_long_fallback_and_writer_default_before_fast_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            records = Path(directory) / 'rollouts.json'
            records.write_text(json.dumps([{'segments': [{'input_ids': [0] * 8768}]}]))
            args = SimpleNamespace(rollouts=records, controlled_arm='candidate', execute=True, preflight=False)
            with patch.object(entry.original, 'run', return_value='whole-original') as old, \
                    patch.object(runtime, 'configure_worker') as configure, patch.object(runtime, 'assigned_source_gate') as gate:
                self.assertEqual(entry.run(args), 'whole-original'); old.assert_called_once_with(args)
                configure.assert_not_called(); gate.assert_not_called()
            with patch.object(runtime, 'run_assigned_writer') as writer:
                result = entry.main(['--assigned-writer', '--manifest', str(records), '--rank', '5'])
                self.assertFalse(result['Torch_imported']); writer.assert_not_called()
                entry.main(['--assigned-writer', '--execute', '--manifest', str(records), '--rank', '5'])
                writer.assert_called_once_with(records.resolve(), 5)

    def test_failed_actual_preparation_gate_precedes_configuration_and_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            records, manifest = Path(directory) / 'rollouts.json', Path(directory) / 'manifest.json'
            records.write_text(json.dumps([{'segments': [{'input_ids': [0, 1]}]}]))
            manifest.write_text(json.dumps({'id': runtime.IDENT}))
            args = SimpleNamespace(rollouts=records, controlled_arm='candidate', execute=True,
                preflight=False, runtime_manifest=manifest)
            with patch.object(runtime.gate, 'before_torch'), \
                    patch.object(runtime, 'assigned_source_gate', side_effect=ValueError('failed actual standalone proof')), \
                    patch.object(runtime, 'configure_worker') as configure, patch.object(runtime, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'standalone proof'): entry.run(args)
                configure.assert_not_called(); run.assert_not_called()
            self.assertIs(runtime.run.__globals__['CurrentRuntime'], runtime.CurrentRuntime)
            self.assertEqual(runtime.run.__defaults__, previous.run.__defaults__)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
