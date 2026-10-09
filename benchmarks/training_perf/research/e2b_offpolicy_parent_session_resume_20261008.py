"""Start-bound owned-session roles for descendants that create a new PGID.

The frozen resumed parent supplies the entire lifecycle and all original guards.
Only its two CPU-role callbacks are rebound; source preparation starts no jobs.
New process groups require live recorded leader or prior same-session ancestry.
"""
import os
from pathlib import Path

from e2b_offpolicy_admission_v1 import load, require, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_offpolicy_parent_resume_20261008.py'
SOURCE_SHA = '3eb334cb5c80624341f1921abf7e672640216306b969ee4e63baf03cce05305a'
VERSION = 'e2b_prospective_offpolicy_parent_session_resume_20261008'
basis = load(SOURCE, '_e2b_session_identity_basis')
process_identity, receipt, reject = basis.process_identity, basis.receipt, basis.reject


def session_group(parent, identity):
    group = parent.role_groups.get(identity['sid'])
    if group is None or group['sid'] != group['pid'] or group['pgid'] != group['sid']:
        reject(parent, 'no recorded spawned session', identity=identity)
    if identity['uid'] != group['uid'] or identity['ticks'] < group['ticks']:
        reject(parent, 'foreign session user/start identity', identity=identity, group=group)
    try:
        leader = process_identity(group['pid'])
    except ProcessLookupError:
        leader = None
    if leader is not None and any(leader[key] != group[key] for key in ('ticks', 'pgid', 'sid', 'uid')):
        reject(parent, 'recorded session leader ID recycled', identity=identity, group=group, leader=leader)
    return group, leader


def bind_roles(parent, rows):
    for pid, row in rows.items():
        if pid == os.getpid():
            continue
        try:
            identity = process_identity(pid)
        except ProcessLookupError:
            continue
        if any(identity[key] != row[key] for key in ('ticks', 'pgid', 'ppid')):
            reject(parent, 'process snapshot/start identity changed', pid=pid, row=row, identity=identity)
        group, leader = session_group(parent, identity)
        previous = parent.role_members.get(pid)
        if previous is not None and any(previous[key] != identity[key] for key in ('ticks', 'sid', 'uid')):
            reject(parent, 'recorded process start/session/user changed', pid=pid, previous=previous, identity=identity)
        ancestor, visited, anchored = pid, set(), previous is not None
        while ancestor != os.getpid():
            if ancestor in visited or ancestor not in rows:
                reject(parent, 'not an owned descendant of spawned session', pid=pid, rows=rows)
            visited.add(ancestor)
            try:
                current = process_identity(ancestor)
            except ProcessLookupError:
                reject(parent, 'owned session ancestry disappeared during admission', pid=pid, ancestor=ancestor)
            if any(current[key] != rows[ancestor][key] for key in ('ticks', 'pgid', 'ppid')):
                reject(parent, 'owned ancestry snapshot changed', pid=pid, ancestor=ancestor, identity=current)
            if current['sid'] != group['sid'] or current['uid'] != group['uid'] or current['ticks'] < group['ticks']:
                reject(parent, 'foreign owned-session ancestry', pid=pid, ancestor=ancestor, identity=current, group=group)
            prior = parent.role_members.get(ancestor)
            if prior is not None:
                if any(prior[key] != current[key] for key in ('ticks', 'sid', 'uid')):
                    reject(parent, 'recorded ancestor ID recycled', pid=pid, ancestor=ancestor, previous=prior, identity=current)
                anchored = True
            ancestor = current['ppid']
        # Without a live leader, a newly observed *different* process group
        # needs an already start-bound member/ancestor. This does not infer an
        # unobserved session birth from a recycled integer SID alone.
        if identity['pgid'] != group['pgid'] and leader is None and not anchored:
            reject(parent, 'new process group lacks live leader or prior session anchor', pid=pid, identity=identity, group=group)
        parent.pid_roles[(pid, identity['ticks'])] = group['cores']
        parent.role_members[pid] = identity
        if previous is None or previous['pgid'] != identity['pgid']:
            receipt(parent, 'cpu-partition-bindings.jsonl', {
                'binding': 'live_spawned_session_descendant' if leader is not None else 'adopted_anchored_session_descendant',
                'identity': identity, 'group': group,
                'recorded_leader_current': leader, 'prior_start_bound_session_anchor': anchored})


def check_thread(parent, pid, row, tid):
    before = process_identity(tid)
    if pid == os.getpid():
        cores = [12, 13]
    else:
        member = parent.role_members.get(pid)
        cores = parent.pid_roles.get((pid, row['ticks']))
        if member is None or cores is None or member['ticks'] != row['ticks'] or member['pgid'] != row['pgid']:
            reject(parent, 'missing current start-bound session role', pid=pid, tid=tid, row=row, thread=before)
        group, _ = session_group(parent, member)
        if before['pgid'] != member['pgid'] or before['sid'] != group['sid'] or before['uid'] != group['uid']:
            reject(parent, 'thread current group/session/user differs', pid=pid, tid=tid, thread=before, member=member, group=group)
    affinity = sorted(os.sched_getaffinity(tid))
    after = process_identity(tid)
    if before != after or (tid == pid and before['ticks'] != row['ticks']):
        reject(parent, 'thread start identity changed', pid=pid, tid=tid, before=before, after=after, row=row)
    if not set(affinity) <= set(cores):
        reject(parent, 'thread affinity escaped assigned cores', pid=pid, tid=tid,
               thread=before, affinity=affinity, assigned_cores=cores, row=row)


def prepared():
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen resumed lifecycle changed')
    source = SOURCE.read_text()
    old = "VERSION = 'e2b_prospective_offpolicy_parent_resume_20261008'"
    require(source.count(old) == 1, 'Unique resumed lifecycle version seam changed')
    namespace = {'__name__': '_e2b_session_resumed_lifecycle', '__file__': str(Path(__file__).resolve())}
    exec(compile(source.replace(old, 'VERSION = ' + repr(VERSION)), str(SOURCE) + ':session-role-entry', 'exec'), namespace)
    runtime = namespace['prepared']()
    runtime.Parent.gate.__globals__.update(_resume_bind_roles=bind_roles, _resume_check_thread=check_thread)
    original = runtime.admission
    def admission(packet):
        require(packet['source_sha256'].get(str(SOURCE)) == SOURCE_SHA
                and packet['source_sha256'].get(str(HERE / 'e2b_offpolicy_parent_session_resume_20261008_test.py'))
                    == sha(HERE / 'e2b_offpolicy_parent_session_resume_20261008_test.py'),
                'Session resumed lifecycle/regression pins required')
        return original(packet)
    runtime.main.__globals__['admission'] = runtime.admission = admission
    return runtime


if __name__ == '__main__':
    import json
    import sys
    from contextlib import redirect_stdout
    if sys.argv[1:] == ['--cpu-preflight']:
        source = SOURCE.read_text()
        require(sha(SOURCE) == SOURCE_SHA, 'Frozen preflight basis changed')
        namespace = {'__name__': '_e2b_session_preflight', '__file__': str(Path(__file__).resolve())}
        exec(compile(source, str(SOURCE), 'exec'), namespace)
        with redirect_stdout(sys.stderr):
            report = namespace['basis_namespace']()['cpu_preflight'](json.load(sys.stdin))
        print(json.dumps(report))
    else:
        prepared().main()
