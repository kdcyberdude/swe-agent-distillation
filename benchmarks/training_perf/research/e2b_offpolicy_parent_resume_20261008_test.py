"""Real CPU orphan regression and strict identity/affinity rejection checks."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import e2b_offpolicy_parent_resume_20261008 as entry
import e2b_offpolicy_parent_v4 as previous


class AdoptedRoles(unittest.TestCase):
    def parent(self, directory):
        runtime = entry.prepared()
        parent = runtime.Parent({'graphics_session': {}}, directory)
        parent.baseline = {'gpus': {i: {'memory_mib': 0} for i in (0, 2)}}
        parent.peak_RSS = 0
        return runtime, parent

    def test_real_subreaper_orphan_reproduces_v4_failure_then_passes_new_gate(self):
        libc = ctypes.CDLL(None)
        old = ctypes.c_int()
        self.assertEqual(libc.prctl(37, ctypes.byref(old), 0, 0, 0), 0)
        self.assertEqual(libc.prctl(36, 1, 0, 0, 0), 0)
        affinity = os.sched_getaffinity(0)
        root = child = None
        try:
            os.sched_setaffinity(0, [12, 13])
            with tempfile.TemporaryDirectory() as temporary:
                runtime, parent = self.parent(Path(temporary))
                code = ('import subprocess,sys; p=subprocess.Popen([sys.executable,"-c",'
                        '"import time; time.sleep(20)"]); print(p.pid,flush=True); sys.stdin.readline()')
                root = subprocess.Popen([sys.executable, '-c', code], start_new_session=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                child = int(root.stdout.readline())
                parent.processes.append(root); parent.roles[root.pid] = [12, 13]
                entry.record_group(parent, root, [12, 13], 'collector0')
                root.stdin.write('exit\n'); root.stdin.flush(); root.wait(timeout=3)
                rows = runtime.owner.tree(os.getpid())
                self.assertEqual(rows[child]['ppid'], os.getpid())
                self.assertNotIn(root.pid, rows)
                snapshot = {'active_lab_jobs': [], 'gpus': {i: {'memory_mib': 0} for i in (0, 2)}}
                old_runtime = previous.prepared()
                with patch.object(old_runtime.owner_evidence, 'check_owners', return_value=(snapshot, rows)):
                    with self.assertRaisesRegex(ValueError, 'Owned thread escaped'):
                        old_runtime.Parent.gate(parent)
                with patch.object(runtime.owner_evidence, 'check_owners', return_value=(snapshot, rows)):
                    parent.gate()
                self.assertEqual(parent.pid_roles[(child, rows[child]['ticks'])], [12, 13])
                bindings = [json.loads(line) for line in (parent.output/'cpu-partition-bindings.jsonl').read_text().splitlines()]
                self.assertEqual(bindings[-1]['binding'], 'adopted_spawned_group')
        finally:
            if child is not None:
                try:
                    os.kill(child, 9); os.waitpid(child, 0)
                except (ProcessLookupError, ChildProcessError):
                    pass
            if root is not None:
                if root.poll() is None:
                    root.kill(); root.wait(timeout=3)
                root.stdin.close(); root.stdout.close()
            os.sched_setaffinity(0, affinity)
            self.assertEqual(libc.prctl(36, old.value, 0, 0, 0), 0)

    def fixture(self, directory):
        _, parent = self.parent(Path(directory))
        group = {'pid': 101, 'ticks': 1000, 'ppid': os.getpid(), 'pgid': 101,
                 'sid': 101, 'uid': os.getuid(), 'cores': [12, 13], 'label': 'collector0'}
        child = {'pid': 102, 'ticks': 1001, 'ppid': os.getpid(), 'pgid': 101, 'sid': 101, 'uid': os.getuid()}
        parent.role_groups[101] = group
        rows = {102: {**child, 'rss': 100}}
        def reader(pid):
            if pid == 101:
                raise ProcessLookupError(pid)
            return child.copy()
        return parent, group, child, rows, reader

    def test_foreign_missing_recycled_groups_and_pids_reject_with_receipt(self):
        for change in ('missing_group', 'foreign_session', 'foreign_user', 'recycled_child', 'recycled_leader', 'foreign_parent'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                parent, group, child, rows, reader = self.fixture(temporary)
                if change == 'missing_group': parent.role_groups.clear()
                if change == 'foreign_session': child['sid'] = 999
                if change == 'foreign_user': child['uid'] += 1
                if change == 'recycled_child': parent.role_members[102] = {**child, 'ticks': 999}
                if change == 'recycled_leader': reader = lambda pid: {**group, 'ticks': 999} if pid == 101 else child.copy()
                if change == 'foreign_parent': child['ppid'] = rows[102]['ppid'] = 999
                with patch.object(entry, 'process_identity', side_effect=reader):
                    with self.assertRaisesRegex(ValueError, 'Owned thread escaped'):
                        entry.bind_roles(parent, rows)
                self.assertTrue(json.loads((parent.output/'cpu-partition-rejection.json').read_text())['reason'])

    def test_adopted_role_checks_every_thread_and_rejects_affinity_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent, _, child, rows, reader = self.fixture(temporary)
            with patch.object(entry, 'process_identity', side_effect=reader):
                entry.bind_roles(parent, rows)
                with patch.object(entry.os, 'sched_getaffinity', return_value={12}):
                    entry.check_thread(parent, 102, rows[102], 102)
                with patch.object(entry.os, 'sched_getaffinity', return_value={12, 8}):
                    with self.assertRaisesRegex(ValueError, 'thread affinity escaped'):
                        entry.check_thread(parent, 102, rows[102], 103)
            evidence = json.loads((parent.output/'cpu-partition-rejection.json').read_text())
            self.assertEqual((evidence['tid'], evidence['affinity'], evidence['assigned_cores']), (103, [8, 12], [12, 13]))

    def test_thread_start_reuse_rejects(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent, _, child, rows, reader = self.fixture(temporary)
            with patch.object(entry, 'process_identity', side_effect=reader): entry.bind_roles(parent, rows)
            with patch.object(entry, 'process_identity', side_effect=[child, {**child, 'ticks': 1002}]), \
                    patch.object(entry.os, 'sched_getaffinity', return_value={12, 13}):
                with self.assertRaisesRegex(ValueError, 'thread start identity changed'):
                    entry.check_thread(parent, 102, rows[102], 102)

    def test_v4_dispatch_rebinds_to_new_entry_and_machine_json_preflight(self):
        runtime = entry.prepared()
        self.assertEqual(runtime.main.__globals__['__file__'], str(Path(entry.__file__).resolve()))
        self.assertEqual(runtime.main.__globals__['_offpolicy_collect'].__globals__['__file__'], str(Path(entry.__file__).resolve()))
        packet = entry.HERE/'e2b-offpolicy-current-cycle-v4-packet.json'
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
               'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
        result = subprocess.run([str(previous.COLLECTOR_PYTHON), entry.__file__, '--cpu-preflight'],
            input=packet.read_text(), capture_output=True, text=True, timeout=30, env=env, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report['status'], 'CPU_runner_preflight_pass')
        self.assertEqual(report['model_HTTP_Docker_GPU_calls'], 0)
        self.assertFalse(report['Torch_imported'])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main(verbosity=2)
