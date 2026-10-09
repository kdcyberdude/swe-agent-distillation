"""V4 lifecycle with start-bound CPU roles for owned adopted descendants.

No model, owner probe, HTTP, Docker or GPU action occurs during preparation.
The original collector/environment/context and all resource guards are reused.
"""
import ast
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

from e2b_offpolicy_admission_v1 import load, require, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'e2b_offpolicy_parent_v4.py'
SOURCE_SHA = '39ade0a13ad9a396a0c9dbffbc1d3324e39652990fc133ed305e5b4cdd1626a6'
VERSION = 'e2b_prospective_offpolicy_parent_resume_20261008'


def process_identity(pid):
    try:
        path = Path('/proc')/str(pid)
        fields = (path/'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'ticks': int(fields[19]), 'ppid': int(fields[1]),
                'pgid': int(fields[2]), 'sid': int(fields[3]), 'uid': path.stat().st_uid}
    except FileNotFoundError as error:
        raise ProcessLookupError(pid) from error


def receipt(parent, name, value):
    with (parent.output/name).open('a') as stream:
        stream.write(json.dumps({'wall_time_ns': time.time_ns(), **value}, allow_nan=False)+'\n')


def reject(parent, reason, **evidence):
    value = {'reason': reason, 'role_groups': list(parent.role_groups.values()), **evidence}
    (parent.output/'cpu-partition-rejection.json').write_text(json.dumps(value, indent=2)+'\n')
    raise ValueError('Owned thread escaped actor/learner/collector CPU partition: '+reason)


def record_group(parent, process, cores, label):
    identity = process_identity(process.pid)
    require(identity['ppid'] == os.getpid() and identity['pgid'] == identity['sid'] == process.pid
            and identity['uid'] == os.getuid() and identity['ticks'] > 0,
            'Spawned role must have an owned new-session start identity')
    require(identity['pgid'] not in parent.role_groups, 'Reused spawned process-group ID')
    group = {**identity, 'cores': list(cores), 'label': label}
    parent.role_groups[identity['pgid']] = group
    parent.role_members[process.pid] = identity
    parent.pid_roles[(process.pid, identity['ticks'])] = list(cores)
    receipt(parent, 'cpu-partition-bindings.jsonl', {'binding': 'spawned_group', **group})


def bind_roles(parent, rows):
    for pid, row in rows.items():
        if pid == os.getpid():
            continue
        try:
            identity = process_identity(pid)
        except ProcessLookupError:
            continue  # The original gate also ignores threads that have exited.
        if any(identity[key] != row[key] for key in ('ticks', 'pgid', 'ppid')):
            reject(parent, 'process snapshot/start identity changed', pid=pid, row=row, identity=identity)
        group = parent.role_groups.get(identity['pgid'])
        if group is None:
            reject(parent, 'no recorded spawned group', pid=pid, row=row, identity=identity)
        if identity['sid'] != group['sid'] or identity['uid'] != group['uid'] or identity['ticks'] < group['ticks']:
            reject(parent, 'foreign session/user/start identity', pid=pid, identity=identity, group=group)
        previous = parent.role_members.get(pid)
        if previous is not None and previous != identity:
            # Parent adoption may change ppid; the start/group/session must not change.
            if any(previous[key] != identity[key] for key in ('ticks', 'pgid', 'sid', 'uid')):
                reject(parent, 'recycled or moved recorded process', pid=pid, previous=previous, identity=identity)
        try:
            leader = process_identity(group['pid'])
        except ProcessLookupError:
            leader = None
        if leader is not None and any(leader[key] != group[key] for key in ('ticks', 'pgid', 'sid', 'uid')):
            reject(parent, 'recorded group leader ID recycled', pid=pid, group=group, leader=leader)
        ancestor, visited = pid, set()
        while ancestor != os.getpid():
            if ancestor in visited or ancestor not in rows or rows[ancestor]['pgid'] != group['pgid']:
                reject(parent, 'not an owned descendant of spawned session', pid=pid, rows=rows)
            visited.add(ancestor)
            ancestor = rows[ancestor]['ppid']
        parent.pid_roles[(pid, identity['ticks'])] = group['cores']
        parent.role_members[pid] = identity
        if previous is None:
            receipt(parent, 'cpu-partition-bindings.jsonl', {
                'binding': 'live_group_descendant' if leader is not None else 'adopted_spawned_group',
                'identity': identity, 'group': group})


def check_thread(parent, pid, row, tid):
    before = process_identity(tid)
    if pid == os.getpid():
        cores = [12, 13]
    else:
        member = parent.role_members.get(pid)
        group = parent.role_groups.get(row['pgid'])
        cores = parent.pid_roles.get((pid, row['ticks']))
        if member is None or group is None or cores is None or member['ticks'] != row['ticks']:
            reject(parent, 'missing start-bound process role', pid=pid, tid=tid, row=row, thread=before)
        if any(before[key] != group[key] for key in ('pgid', 'sid', 'uid')):
            reject(parent, 'thread session/group differs', pid=pid, tid=tid, thread=before, group=group)
    affinity = sorted(os.sched_getaffinity(tid))
    after = process_identity(tid)
    if before != after or (tid == pid and before['ticks'] != row['ticks']):
        reject(parent, 'thread start identity changed', pid=pid, tid=tid, before=before, after=after, row=row)
    if not set(affinity) <= set(cores):
        reject(parent, 'thread affinity escaped assigned cores', pid=pid, tid=tid,
               thread=before, affinity=affinity, assigned_cores=cores, row=row)


def basis_namespace():
    require(sha(SOURCE) == SOURCE_SHA, 'Immutable combined V4 parent changed')
    code = SOURCE.read_text()
    require(code.count('e2b_prospective_offpolicy_parent_v4') == 1, 'V4 version seam changed')
    namespace = {'__name__': '_e2b_resume_20261008_basis', '__file__': str(Path(__file__).resolve())}
    exec(compile(code.replace('e2b_prospective_offpolicy_parent_v4', VERSION),
                 str(SOURCE)+':owned-adoption-roles', 'exec'), namespace)
    return namespace


def prepared():
    runtime = basis_namespace()['prepared']()
    globals_ = runtime.main.__globals__
    original_init, original_spawn = runtime.Parent.__init__, runtime.Parent.spawn
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.role_groups, self.role_members = {}, {}
    def spawn(self, command, cores, gpu, label, environment=None):
        process = original_spawn(self, command, cores, gpu, label, environment)
        record_group(self, process, cores, label)
        return process
    runtime.Parent.__init__, runtime.Parent.spawn = initialize, spawn
    tree = ast.parse(load(HERE/'e2b_offpolicy_parent_v1.py', '_resume_original_gate').lifecycle_source())
    gate = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'Parent'
                for n in c.body if isinstance(n, ast.FunctionDef) and n.name == 'gate')
    role_loop = [n for n in gate.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'self.processes']
    require(len(role_loop) == 1, 'Original role-refresh seam changed')
    gate.body[gate.body.index(role_loop[0])] = ast.parse('_resume_bind_roles(self, rows)').body[0]
    thread_try = [n for n in ast.walk(gate) if isinstance(n, ast.Try)]
    require(len(thread_try) == 1 and len(thread_try[0].body) == 2
            and ast.unparse(thread_try[0].body[0]).startswith('cores ='), 'Original thread-affinity seam changed')
    thread_try[0].body = ast.parse('_resume_check_thread(self, pid, rows[pid], int(task.name))').body
    globals_.update(_resume_bind_roles=bind_roles, _resume_check_thread=check_thread)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[gate], type_ignores=[])),
                 str(SOURCE)+':start-bound-affinity', 'exec'), globals_)
    runtime.Parent.gate = globals_['gate']
    original_admission = runtime.admission
    def admission(packet):
        require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
                    (Path(__file__).resolve(), SOURCE, HERE/'e2b_offpolicy_parent_resume_20261008_test.py')),
                'Complete resumed parent/basis/regression source pins required')
        return original_admission(packet)
    runtime.admission = globals_['admission'] = admission
    return runtime


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-preflight']:
        with redirect_stdout(sys.stderr):
            report = basis_namespace()['cpu_preflight'](json.load(sys.stdin))
        print(json.dumps(report))
    else:
        prepared().main()
