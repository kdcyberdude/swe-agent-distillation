"""Focused stdlib owned-session identity/affinity regression; no job starts."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e2b_offpolicy_parent_session_resume_20261008 as worker

HERE = Path(__file__).resolve().parent


def fixture(directory):
    parent_pid = os.getpid()
    leader = {'pid': 101, 'ticks': 100, 'ppid': parent_pid, 'pgid': 101, 'sid': 101, 'uid': 1000}
    father = {'pid': 202, 'ticks': 110, 'ppid': 101, 'pgid': 101, 'sid': 101, 'uid': 1000}
    child = {'pid': 303, 'ticks': 120, 'ppid': 202, 'pgid': 303, 'sid': 101, 'uid': 1000}
    group = {**leader, 'label': 'collector0', 'cores': [12, 13]}
    parent = SimpleNamespace(output=Path(directory), role_groups={101: group}, role_members={101: leader},
        pid_roles={(101, 100): [12, 13]})
    identities = {101: leader, 202: father, 303: child}
    rows = copy.deepcopy(identities)
    def identity(pid):
        if pid not in identities:
            raise ProcessLookupError(pid)
        return copy.deepcopy(identities[pid])
    return parent, identities, rows, identity


class Proof(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.parent, self.ids, self.rows, self.identity = fixture(self.temporary.name)

    def test_old_pgid_only_gate_rejects_owned_new_group_new_session_gate_passes(self):
        with patch.object(worker.basis, 'process_identity', side_effect=self.identity):
            with self.assertRaisesRegex(ValueError, 'no recorded spawned group'):
                worker.basis.bind_roles(self.parent, self.rows)
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        self.assertEqual(self.parent.pid_roles[(303, 120)], [12, 13])
        rows = [json.loads(line) for line in (self.parent.output / 'cpu-partition-bindings.jsonl').read_text().splitlines()]
        self.assertEqual(rows[-1]['binding'], 'live_spawned_session_descendant')
        self.assertEqual(rows[-1]['identity']['pgid'], 303)
        self.assertEqual(rows[-1]['group']['sid'], 101)
        self.assertEqual(rows[-1]['recorded_leader_current']['ticks'], 100)

    def test_stable_process_may_create_new_pgid_inside_verified_session(self):
        prior = {**self.ids[303], 'pgid': 101}
        self.parent.role_members[303] = prior
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        self.assertEqual(self.parent.role_members[303]['pgid'], 303)

    def test_foreign_session_user_start_and_recycled_leader_member_reject(self):
        for target, field, value in [(303, 'sid', 999), (303, 'uid', 999), (303, 'ticks', 1),
                                     (101, 'ticks', 999), (202, 'sid', 999)]:
            with self.subTest(target=target, field=field):
                parent, ids, rows, identity = fixture(self.temporary.name)
                ids[target][field] = value
                rows[target][field] = value
                with patch.object(worker, 'process_identity', side_effect=identity), self.assertRaises(ValueError):
                    worker.bind_roles(parent, rows)
        self.parent.role_members[303] = {**self.ids[303], 'ticks': 119}
        with patch.object(worker, 'process_identity', side_effect=self.identity), self.assertRaisesRegex(ValueError, 'start/session/user'):
            worker.bind_roles(self.parent, self.rows)

    def test_unknown_orphan_new_group_needs_live_leader_or_prior_anchor(self):
        self.ids.pop(101)
        self.rows.pop(101)
        self.ids[303]['ppid'] = self.rows[303]['ppid'] = os.getpid()
        self.ids.pop(202)
        self.rows.pop(202)
        with patch.object(worker, 'process_identity', side_effect=self.identity), self.assertRaisesRegex(ValueError, 'prior session anchor'):
            worker.bind_roles(self.parent, self.rows)
        self.parent.role_members[303] = copy.deepcopy(self.ids[303])
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        self.assertEqual(self.parent.pid_roles[(303, 120)], [12, 13])

    def test_previously_bound_owned_ancestor_anchors_new_group_after_leader_exit(self):
        self.parent.role_members[202] = copy.deepcopy(self.ids[202])
        self.ids.pop(101)
        self.rows.pop(101)
        self.ids[202]['ppid'] = self.rows[202]['ppid'] = os.getpid()
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        self.assertEqual(self.parent.pid_roles[(303, 120)], [12, 13])

    def test_original_same_group_orphan_adoption_remains_accepted(self):
        orphan = {303: {**self.ids[303], 'ppid': os.getpid(), 'pgid': 101}}
        self.ids.clear()
        self.ids.update(orphan)
        self.rows = copy.deepcopy(self.ids)
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        self.assertEqual(self.parent.pid_roles[(303, 120)], [12, 13])

    def test_every_thread_current_group_affinity_and_start_identity_checked(self):
        with patch.object(worker, 'process_identity', side_effect=self.identity):
            worker.bind_roles(self.parent, self.rows)
        thread = {**self.ids[303], 'pid': 404, 'ticks': 121}
        self.ids[404] = copy.deepcopy(thread)
        with patch.object(worker, 'process_identity', side_effect=self.identity), patch.object(worker.os, 'sched_getaffinity', return_value={12, 13}):
            worker.check_thread(self.parent, 303, self.rows[303], 404)
        with patch.object(worker, 'process_identity', side_effect=self.identity), patch.object(worker.os, 'sched_getaffinity', return_value={11, 12}), self.assertRaisesRegex(ValueError, 'affinity'):
            worker.check_thread(self.parent, 303, self.rows[303], 404)
        failure = json.loads((self.parent.output / 'cpu-partition-rejection.json').read_text())
        self.assertEqual(failure['assigned_cores'], [12, 13])
        self.assertEqual(failure['tid'], 404)
        self.ids[404]['pgid'] = 101
        with patch.object(worker, 'process_identity', side_effect=self.identity), self.assertRaisesRegex(ValueError, 'current group'):
            worker.check_thread(self.parent, 303, self.rows[303], 404)
        self.ids[404] = thread
        def changing(pid):
            value = self.identity(pid)
            if pid == 404 and hasattr(changing, 'seen'):
                value['ticks'] += 1
            if pid == 404:
                changing.seen = True
            return value
        with patch.object(worker, 'process_identity', side_effect=changing), patch.object(worker.os, 'sched_getaffinity', return_value={12, 13}), self.assertRaisesRegex(ValueError, 'thread start'):
            worker.check_thread(self.parent, 303, self.rows[303], 404)

    def test_frozen_lifecycle_callback_and_own_entry_binding_no_guard_changes(self):
        runtime = worker.prepared()
        self.assertIs(runtime.Parent.gate.__globals__['_resume_bind_roles'], worker.bind_roles)
        self.assertIs(runtime.Parent.gate.__globals__['_resume_check_thread'], worker.check_thread)
        self.assertEqual(runtime.main.__globals__['__file__'], str(Path(worker.__file__).resolve()))
        self.assertEqual(runtime.Parent._collect.__globals__['__file__'], str(Path(worker.__file__).resolve()))
        import sys
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('pynvml', sys.modules)


if __name__ == '__main__':
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Proof)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    receipt = {'schema': 'e2b_GRPO_owned_session_CPU_proof_v1', 'status': 'PASS' if result.wasSuccessful() else 'FAIL',
        'test_count': result.testsRun, 'seconds': time.monotonic() - began,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'worker_sha256': worker.sha(worker.__file__), 'test_source_sha256': worker.sha(__file__),
        'GPU_model_HTTP_Docker_calls': 0, 'actual_new_payload_reads': 0,
        'scope': 'Focused synthetic owned-new-PGID reproduction/identity/ancestor/affinity/dispatch regression; original real orphan and collector preflight successes retained without repetition. No GPU fullcycle or quality claim.'}
    if result.wasSuccessful():
        output = HERE / 'e2b-grpo-session-resume-20261008-CPU-proof-v1.json'
        with output.open('x') as stream:
            json.dump(receipt, stream, indent=2)
            stream.write('\n')
        print(json.dumps({'path': str(output), 'sha256': worker.sha(output)}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
