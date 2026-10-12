"""Default-off graph2 diagnostic: expose a rejected owned-thread affinity only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import traceback
from types import ModuleType

H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-affinity-context-prep-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=H/(G+'worker-v1.py')
OLD_SHA='4e130b3c3ed31e32b1a8edfbf44d18188d5098c5b9dc86624536d0ec5527bf71'
BEFORE="""                try:require(os.sched_getaffinity(int(tid.name)).issubset(parent_cores if pid==parent else actor_cores),
                    'Owned thread escaped actor-only CPU partition')"""
AFTER="""                try:
                    _allowed=parent_cores if pid==parent else actor_cores
                    _observed=os.sched_getaffinity(int(tid.name))
                    if not _observed.issubset(_allowed):
                        _affinity_failure_context(output,pid,int(tid.name),parent,_allowed,_observed,record)
                    require(_observed.issubset(_allowed),
                        'Owned thread escaped actor-only CPU partition')"""

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact frozen graph2 worker')
    module=ModuleType('_frozen_graph2_affinity_source');module.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(module));return module

def proc_identity(pid,tid=None):
    path=Path('/proc')/str(pid)
    if tid is not None:path=path/'task'/str(tid)
    path=path/'stat'
    try:
        with path.open('rb') as stream:raw=stream.read(4097)
        require(len(raw)<=4096,'Bounded rejected-thread proc stat')
        text=raw.decode();prefix,fields=text.rsplit(') ',1);fields=fields.split()
        require(int(prefix.split(' (',1)[0])==(pid if tid is None else tid),'Exact proc PID/TID record')
        return dict(path=str(path),pid=pid,tid=tid,start_ticks=int(fields[19]),state=fields[0],
            comm=prefix.split(' (',1)[1][:128])
    except (OSError,ValueError,IndexError,UnicodeError) as error:
        return dict(path=str(path),pid=pid,tid=tid,start_ticks=None,identity_error=type(error).__name__+': '+str(error)[:256])

def failure_context(output,pid,tid,parent,allowed,observed,record):
    """Once-only bounded metadata; original rejection remains the primary error."""
    path=Path(output)/'affinity-failure-context.json'
    try:
        require(type(pid)is int and type(tid)is int and pid>0 and tid>0
            and len(allowed)<=1024 and len(observed)<=1024,'Bounded affinity context')
        frames=traceback.extract_stack(limit=8)
        row=dict(schema='e2b_native_graph2_rejected_owned_thread_affinity_context_v1',PID=pid,TID=tid,parent_PID=parent,
            role='coordinator_thread' if pid==parent else 'owned_actor_thread',allowed_mask=sorted(allowed),
            observed_mask=sorted(observed),predicate_passed=set(observed).issubset(allowed),
            process_identity=proc_identity(pid),thread_identity=proc_identity(pid,tid),
            stage=dict(lifecycle_status=record.get('status'),completed_arms=len(record.get('arms',[])),
                stack=[dict(file=frame.filename,function=frame.name,line=frame.lineno) for frame in frames]),
            worker_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            original_error='Owned thread escaped actor-only CPU partition',affinity_changed=False,diagnostic_only=True)
        raw=(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        require(len(raw)<=16384,'16KiB affinity context cap')
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        record['affinity_failure_context']=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    except FileExistsError:pass  # Another rejecting thread retained the first context.
    except Exception as error:
        errors=record.setdefault('affinity_context_secondary_errors',[])
        if len(errors)<8:errors.append(type(error).__name__+': '+str(error)[:256])

def namespace():
    graph=original();ns=graph.namespace();source=graph.source()
    before='_graph_head=_graph_check_head,_current_graphics_gate=owner.current_graphics_gate'
    after='_affinity_failure_context=_affinity_failure_context,'+before
    require(source.count(before)==1 and after not in source,'One actual fork namespace binding')
    changed=source.replace(before,after)
    require(changed.replace(after,before)==source,'Whole worker source inverse except diagnostic global')
    node=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    ns.update(__file__=str(Path(__file__).resolve()),PREPARATION=H/(P+'preparation-v1.json'),_affinity_failure_context=failure_context)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__+':diagnostic_namespace_only','exec'),ns)
    native_fork=ns['fork_source']
    def fork_source():
        source,seams=native_fork()
        require(source.count(BEFORE)==1 and AFTER not in source,'Exact existing owned-thread CPU rejection')
        changed=source.replace(BEFORE,AFTER)
        require(changed.replace(AFTER,BEFORE)==source,'Whole native lifecycle inverse except failure metadata')
        return changed,seams+[(BEFORE,AFTER)]
    ns.update(fork_source=fork_source,_context_worker_source=changed,_original_worker_source=source)
    return ns

if __name__=='__main__':namespace()['main']()
