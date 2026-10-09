"""Prospective strict owned-session guard for an observed target exiting midscan."""
import ast
from pathlib import Path

import e2b_offpolicy_parent_session_resume_20261008 as original

basis = original.basis
process_identity,receipt,reject,require,sha = original.process_identity,original.receipt,original.reject,original.require,original.sha
os = original.os
SOURCE = Path(original.__file__).resolve()
SOURCE_SHA = 'c775134a4415bb35286a71db0582a591e0878e25ac687b7d9060f8703022f5d5'
require(sha(SOURCE) == SOURCE_SHA,'Frozen strict session guard source changed')
_source = SOURCE.read_text()
_tree = ast.parse(_source)
_sources = {n.name:ast.get_source_segment(_source,n) for n in _tree.body if isinstance(n,ast.FunctionDef)}
_before = _sources['bind_roles']
_anchor = "        ancestor, visited, anchored = pid, set(), previous is not None\n"
_missing = "            except ProcessLookupError:\n                reject(parent, 'owned session ancestry disappeared during admission', pid=pid, ancestor=ancestor)\n"
_finish = "        # Without a live leader, a newly observed *different* process group\n"
_recheck = """            except ProcessLookupError:
                for retry in range(2):
                    try:
                        live_target = process_identity(pid)
                    except ProcessLookupError:
                        receipt(parent, 'cpu-partition-exited-targets.jsonl', {
                            'binding': 'observed_target_confirmed_absent_during_admission',
                            'initial_identity': identity, 'missing_ancestor': ancestor,
                            'retry_index': retry, 'no_live_role_admitted': True})
                        exited_target = True
                        break
                    if any(live_target[key] != identity[key] for key in ('ticks','ppid','pgid','sid','uid')):
                        reject(parent, 'observed target birth or ownership changed during ancestry retry',
                               pid=pid, initial_identity=identity, live_target=live_target, ancestor=ancestor)
                    try:
                        current = process_identity(ancestor)
                        break
                    except ProcessLookupError:
                        pass
                else:
                    reject(parent, 'owned session ancestry disappeared during admission',
                           pid=pid, ancestor=ancestor, twice_rechecked_live_target=live_target)
                if exited_target:
                    break
"""
require(all(_before.count(s) == 1 for s in (_anchor,_missing,_finish)),'Unique target-exit source seams')
_changed = _before.replace(_anchor,_anchor+'        exited_target = False\n').replace(_missing,_recheck).replace(_finish,'        if exited_target:\n            continue\n'+_finish)
_recovered = _changed.replace('        if exited_target:\n            continue\n'+_finish,_finish).replace(_recheck,_missing).replace(_anchor+'        exited_target = False\n',_anchor)
require(_recovered == _before,'Whole strict bind-role inverse except bounded target-exit retry')
for _name in ('session_group','check_thread'):
    exec(compile(_sources[_name],str(SOURCE)+':unchanged-'+_name,'exec'),globals())
exec(compile(_changed,str(SOURCE)+':verified-target-exit','exec'),globals())


def prepared():
    require(sha(SOURCE) == SOURCE_SHA,'Pinned original session source changed')
    runtime = original.prepared()
    runtime.Parent.gate.__globals__.update(_resume_bind_roles=bind_roles,_resume_check_thread=check_thread)
    runtime.main.__globals__['__file__'] = str(Path(__file__).resolve())
    runtime.Parent._collect.__globals__['__file__'] = str(Path(__file__).resolve())
    prior_admission = runtime.admission
    def admission(packet):
        require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
            (Path(__file__).resolve(),SOURCE,Path(__file__).with_name('e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_test_v1.py'))),
            'Prospective target-exit source/fixture and original session pins required')
        return prior_admission(packet)
    runtime.main.__globals__['admission'] = runtime.admission = admission
    return runtime


if __name__ == '__main__':
    print('{"dispatch_allowed":false,"GPU_HTTP_Docker_calls":0}')
