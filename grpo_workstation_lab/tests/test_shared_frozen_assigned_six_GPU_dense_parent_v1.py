"""New namespace and real tiny readonly-byte threading; no FD/Torch/GPU work."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_ROOT_shared_frozen_assigned_six_GPU_dense_v1 as parent
import test_ROOT_shared_frozen_assigned_six_preparation_parent_v1 as original_fixture


class BytesBacking:
    def __init__(self, plan, *, fail_after=None):
        self.creator = threading.get_ident(); self.refs = []; self.fail_after = fail_after
        self.payloads = {name: f'{index:08d}'.encode().ljust(size, b'.')
            for index, (name, (_, _, size)) in enumerate(plan['layout'].items())}
    def readonly_view(self, name):
        if threading.get_ident() != self.creator: raise AssertionError('Weak bookkeeping changed in a hash thread')
        if self.fail_after is not None and len(self.refs) == self.fail_after: raise RuntimeError('partial serial view creation')
        view = memoryview(self.payloads[name]); self.refs.append(weakref.ref(view)); return view
    def close(self):
        if any(ref() is not None for ref in self.refs): raise BufferError('Released view owner retained after hashing')


class CPU(unittest.TestCase):
    def tiny_plan(self):
        plan = copy.deepcopy(parent.original_inputs()[0]); offsets = {'dense': 0, 'packed': 0}
        for name, entry in plan['layout'].items():
            region = entry[0]; descriptor = plan['descriptors'][name]
            descriptor['shape'] = [2, 2]; descriptor['stride'] = [2, 1]
            size = 16 if descriptor['dtype'] == 'int32' else 8
            plan['layout'][name] = [region, offsets[region], size]; offsets[region] += size
        plan['lengths'] = offsets
        return plan

    def tiny_assignments(self, plan):
        # Original fixed name partition is earned from the exact full metadata.
        # Only test byte lengths change; production leaf.assignment still refuses
        # any non-original region lengths before admitting a real backing.
        rows = copy.deepcopy(parent.original_inputs()[1])
        for row in rows: row['ranges'] = {name: plan['layout'][name] for name in row['ranges']}
        return rows

    def test_six_real_hash_threads_exact_SHA_disjoint_serial_views_and_no_retained_owners(self):
        plan = self.tiny_plan(); backing = BytesBacking(plan); barrier = threading.Barrier(6)
        original = parent._hash_existing_views; threads = set(); lock = threading.Lock()
        def once(batch):
            self.assertEqual(len(backing.refs), 890)
            with lock: threads.add(threading.get_ident())
            barrier.wait(timeout=5)
            return original(batch)
        with mock.patch.object(parent, 'assignments', return_value=self.tiny_assignments(plan)), \
                mock.patch.object(parent, '_hash_existing_views', new=once): result = parent.sealed_hashes(backing, plan)
        self.assertEqual(len(threads), 6)
        self.assertEqual(result, {name: hashlib.sha256(value).hexdigest() for name, value in backing.payloads.items()})
        backing.close()

    def test_failed_hash_joins_every_thread_and_drops_all_released_view_owners(self):
        plan = self.tiny_plan(); backing = BytesBacking(plan); barrier = threading.Barrier(6)
        original_hash = parent.hashlib.sha256; original = parent._hash_existing_views; done = []
        def fail(view):
            if bytes(view).startswith(b'00000000'): raise RuntimeError('deliberate hash failure')
            return original_hash(view)
        def once(batch):
            barrier.wait(timeout=5)
            result = original(batch); done.append(threading.get_ident()); return result
        with mock.patch.object(parent, 'assignments', return_value=self.tiny_assignments(plan)), \
                mock.patch.object(parent.hashlib, 'sha256', new=fail), mock.patch.object(parent, '_hash_existing_views', new=once):
            with self.assertRaisesRegex(RuntimeError, 'deliberate hash failure'): parent.sealed_hashes(backing, plan)
        self.assertEqual(len(done), 6); self.assertEqual(len(set(done)), 6); backing.close()

    def test_partial_serial_view_creation_releases_every_existing_view_before_error(self):
        plan = self.tiny_plan(); backing = BytesBacking(plan, fail_after=19)
        with mock.patch.object(parent, 'assignments', return_value=self.tiny_assignments(plan)), \
                mock.patch.object(parent, '_hash_existing_views', side_effect=AssertionError('hash before all views')):
            with self.assertRaisesRegex(RuntimeError, 'partial serial view creation'): parent.sealed_hashes(backing, plan)
        self.assertEqual(len(backing.refs), 19); backing.close()

    def test_actual_default_main_new_ID_exact_ENV_and_transitive_globals_without_Torch(self):
        with mock.patch.object(sys, 'argv', [parent.__file__]), mock.patch.object(parent, 'execute', side_effect=AssertionError('live')), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            parent.main()
        value = json.loads(output.getvalue()); manifest = value['manifest']
        self.assertFalse(value['Torch_imported']); self.assertFalse(value['launch_admitted'])
        self.assertEqual(manifest['id'], 'SHAREDFROZENASSIGNEDSIXGPUDENSE1')
        self.assertEqual(manifest['kind'], 'ROOT_shared_frozen_assigned_six_GPU_dense_manifest_v1')
        self.assertEqual(manifest['resource_request']['ports'], [])
        for key, expected in parent.ENV.items(): self.assertIn(key + '=' + expected, manifest['command'])
        self.assertEqual(manifest['coordinator_command'][1], parent.__file__)
        for rank, command in enumerate(manifest['writer_commands']):
            self.assertEqual(command[1], parent.leaf.__file__); self.assertEqual(command[-2:], ['--rank', str(rank)])
        for name in ('owner_gate', 'runtime_owner', 'writer_gate', 'execute', 'validate_manifest', 'coordinator', 'main'):
            self.assertIs(getattr(parent, name).__globals__, vars(parent), name)
        result = subprocess.run(['/usr/bin/python3', parent.__file__], cwd=LAB / 'orchestration',
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': '', 'PYTHONDONTWRITEBYTECODE': '1'},
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:]); self.assertFalse(json.loads(result.stdout)['Torch_imported'])

    def test_old_ID_GPU6_missing_predecessor_and_host_cap_refuse_before_FD_GPU(self):
        manifest, _ = parent.build(); bad = copy.deepcopy(manifest); bad['id'] = 'SHAREDFROZENASSIGNEDSIXPREP1'
        with mock.patch.object(parent, 'source_gate', side_effect=AssertionError('source before identity')):
            with self.assertRaises(RuntimeError): parent.validate_manifest(bad, parent.O / 'manifest.json')
        with mock.patch.object(parent.c, 'load', side_effect=AssertionError('GPU6 file')):
            with self.assertRaises(RuntimeError): parent.writer_gate(parent.O / 'manifest.json', 6)
        with mock.patch.object(parent.c, 'live_preflight', side_effect=AssertionError('resource gate before predecessor')):
            with self.assertRaises(RuntimeError): parent.execute({'preceding_closed_qualification': None}, [], parent.stamp())
        with mock.patch.object(Path, 'read_text', autospec=True, side_effect=lambda path:
                str({'memory.current': 100, 'memory.peak': 161 * 2**30, 'memory.max': 192 * 2**30}[path.name])):
            with self.assertRaises(RuntimeError): parent.memory_snapshot({'control_group': '/fixture'})

    def test_actual_coordinator_failure_joins_releases_before_close_and_never_publishes_PASS(self):
        # Original failure-before-seal fixture is reused with the NEW effective coordinator.
        with mock.patch.object(original_fixture, 'parent', parent):
            original_fixture.ParentChecks().test_failed_writer_cleanup_precedes_backing_close_and_never_seals()
        plan = self.tiny_plan(); tiny_rows = self.tiny_assignments(plan)
        manifest, _ = parent.build(); events = []; published = {}
        owner = {'main_pid': os.getpid(), 'invocation_id': 'a' * 32, 'control_group': '/fixture'}
        class Backing(BytesBacking):
            def __init__(self, *args): super().__init__(plan)
            def fileno(self, region): return 99
            def seal(self): events.append('seal')
            def close(self): super().close(); events.append('close')
        processes = [SimpleNamespace(pid=100 + rank) for rank in range(6)]
        original_hash = parent.hashlib.sha256
        def fail(view):
            if bytes(view).startswith(b'00000000'): raise RuntimeError('component hash failure')
            return original_hash(view)
        with mock.patch.object(parent.c, 'load', return_value=manifest), \
                mock.patch.object(parent, 'validate_manifest', return_value=(plan, {})), \
                mock.patch.object(parent, 'runtime_owner', return_value=owner), \
                mock.patch('shared_frozen_memfd_backing_v2.FrozenMemfdBacking', Backing), \
                mock.patch.object(parent.os, 'fstat', return_value=SimpleNamespace(st_dev=1, st_ino=2, st_size=3)), \
                mock.patch.object(parent.fcntl, 'fcntl', return_value=15), \
                mock.patch.object(parent.subprocess, 'Popen', side_effect=processes), \
                mock.patch.object(parent.p, 'command_line', side_effect=lambda pid: manifest['writer_commands'][pid - 100]), \
                mock.patch.object(parent.p, 'Ops', return_value=SimpleNamespace(start_ticks=lambda pid: 1,
                    cgroup_pids=lambda group: {os.getpid()})), \
                mock.patch.object(parent.p, 'create', side_effect=lambda path, row: published.update({Path(path).name: row})), \
                mock.patch.object(parent.p, 'sha', return_value='x' * 64), \
                mock.patch.object(parent, 'wait_writers', return_value=[]), \
                mock.patch.object(parent, 'require_writer_rows'), \
                mock.patch.object(parent, 'assignments', return_value=tiny_rows), \
                mock.patch.object(parent.hashlib, 'sha256', new=fail), \
                mock.patch.object(parent, 'close_owned_children', side_effect=lambda owned: events.append('cleanup') or {}):
            with self.assertRaisesRegex(RuntimeError, 'component hash failure'): parent.coordinator(parent.O / 'manifest.json')
        self.assertEqual(events, ['seal', 'cleanup', 'close']); self.assertNotIn('result.json', published)

    def tearDown(self): self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
