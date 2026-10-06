"""Focused stdlib assignment/admission/failure tests; no backing or GPU creation."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_ROOT_shared_frozen_assigned_six_preparation_v1 as parent


class ParentChecks(unittest.TestCase):
    def test_original_assignments_are_exhaustive_and_overlap_refused(self):
        plan, rows, hashes = parent.original_inputs()
        self.assertEqual([len(row['dense_names']) for row in rows], [69, 68, 68, 69, 68, 68])
        self.assertEqual([len(row['packed_group_keys']) for row in rows], [40] * 6)
        self.assertEqual(len(hashes), 890)
        broken = copy.deepcopy(plan)
        names = list(broken['layout'])
        first = next(name for name in names if broken['layout'][name][0] == 'dense')
        second = next(name for name in names if name != first and broken['layout'][name][0] == 'dense')
        broken['layout'][second][1] = broken['layout'][first][1]
        with self.assertRaises((ValueError, RuntimeError)): parent.assignments(broken)

    def test_actual_main_default_has_no_actions_or_Torch(self):
        with mock.patch.object(sys, 'argv', [str(parent.__file__)]), mock.patch.object(parent, 'execute', side_effect=AssertionError('execute')), contextlib.redirect_stdout(io.StringIO()) as out:
            parent.main()
        row = json.loads(out.getvalue())
        self.assertFalse(row['Torch_imported']); self.assertFalse(row['launch_admitted'])
        manifest = row['manifest']
        self.assertEqual(manifest['resource_request'], {**parent.RESOURCE, 'artifact_root': str(parent.O), 'gpu_uuids': list(parent.UUIDS)})
        self.assertEqual(len(manifest['writer_commands']), 6)
        for rank, command in enumerate(manifest['writer_commands']):
            self.assertEqual(command[-2:], ['--rank', str(rank)])
        self.assertEqual(manifest['resource_request']['ports'], [])
        self.assertEqual(manifest['command'][-len(manifest['coordinator_command']):], manifest['coordinator_command'])

    def test_real_script_directory_default_is_stdlib_only(self):
        result = subprocess.run(['/usr/bin/python3', str(Path(parent.__file__).resolve())],
            cwd=LAB / 'orchestration', env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': '',
                'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['Torch_imported'])

    def test_wrong_rank_and_missing_predecessor_refuse_before_runtime(self):
        with mock.patch.object(parent, 'validate_manifest', side_effect=AssertionError('live gate reached')):
            with self.assertRaises(RuntimeError): parent.writer_gate(parent.O / 'manifest.json', 6)
        with mock.patch.object(parent.c, 'live_preflight', side_effect=AssertionError('resources reached')):
            with self.assertRaises(RuntimeError): parent.execute({'preceding_closed_qualification': None}, [], parent.stamp())

    def test_changed_owner_refuses_before_source_FD_or_CUDA(self):
        owner = {'unit': parent.UNIT, 'cmdline': ['original'], 'main_pid': 123, 'main_start_ticks': 456,
            'control_group': '/owner', 'invocation_id': 'a' * 32}
        changed = {**owner, 'main_start_ticks': 457}
        with self.assertRaises(RuntimeError): parent.owner_gate({'coordinator_command': ['original']}, owner, {}, changed, [])

    def test_actual_writer_gate_changed_epoch_refuses_before_FD(self):
        manifest, _ = parent.build()
        plan, _, hashes = parent.original_inputs()
        owner = {'main_pid': 123, 'invocation_id': 'a' * 32, 'control_group': '/fixture'}
        writer = {'rank': 3, 'pid': os.getpid() + 1, 'start_ticks': 1}
        with mock.patch.object(parent.c, 'load', side_effect=[manifest, writer]), \
                mock.patch.object(parent, 'validate_manifest', return_value=(plan, hashes)), \
                mock.patch.object(parent, 'runtime_owner', return_value=owner), mock.patch.object(parent, 'wait_file'), \
                mock.patch.object(parent.os, 'open', side_effect=AssertionError('FD opened before writer identity')):
            with self.assertRaises(RuntimeError): parent.writer_gate(parent.O / 'manifest.json', 3)

    def test_host_cap_and_duration_parser(self):
        with mock.patch.object(Path, 'read_text', autospec=True, side_effect=lambda path: str({'memory.current': 100,
                'memory.peak': 161 * 2**30, 'memory.max': 192 * 2**30}[path.name])):
            with self.assertRaises(RuntimeError): parent.memory_snapshot({'control_group': '/fixture'})
        self.assertEqual(parent.duration_us('1h'), parent.duration_us('3600s'))
        with self.assertRaises(RuntimeError): parent.duration_us('infinity')

    def test_failed_writer_cleanup_precedes_backing_close_and_never_seals(self):
        events = []
        plan, _, _ = parent.original_inputs()
        manifest, _ = parent.build()
        owner = {'main_pid': os.getpid(), 'main_start_ticks': 1, 'invocation_id': 'a' * 32,
            'control_group': '/fixture'}
        class Backing:
            def __init__(self, *args): events.append('backing')
            def fileno(self, region): return 99
            def seal(self): events.append('seal')
            def close(self): events.append('close')
        processes = [SimpleNamespace(pid=100 + rank, poll=lambda: 2) for rank in range(6)]
        with mock.patch.object(parent.c, 'load', return_value=manifest), mock.patch.object(parent, 'validate_manifest', return_value=(plan, {})), \
                mock.patch.object(parent, 'runtime_owner', return_value=owner), mock.patch('shared_frozen_memfd_backing_v2.FrozenMemfdBacking', Backing), \
                mock.patch.object(parent.os, 'fstat', return_value=SimpleNamespace(st_dev=1, st_ino=2, st_size=3)), \
                mock.patch.object(parent.subprocess, 'Popen', side_effect=processes), \
                mock.patch.object(parent.p, 'command_line', side_effect=lambda pid: manifest['writer_commands'][pid - 100]), \
                mock.patch.object(parent.p, 'Ops', return_value=SimpleNamespace(start_ticks=lambda pid: 1)), \
                mock.patch.object(parent.p, 'create'), mock.patch.object(parent.p, 'sha', return_value='x' * 64), \
                mock.patch.object(parent, 'card_sample', side_effect=AssertionError('sample after failure')), \
                mock.patch.object(parent, 'close_owned_children', side_effect=lambda owned: events.append('cleanup') or {'closed': True}):
            with self.assertRaises(RuntimeError): parent.coordinator(parent.O / 'manifest.json')
        self.assertEqual(events, ['backing', 'cleanup', 'close'])

    def tearDown(self): self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
