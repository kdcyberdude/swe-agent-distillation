"""CPU source/command/RPC controls; generated actor run never executes."""
import argparse
import ast
from abc import ABC, abstractmethod
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-current-native-graph-profile-next-resume-20261011-'
WORKER = HERE/(PREFIX+'worker-v1.py')
PREP = HERE/(PREFIX+'preparation-v1.json')
ROOT = HERE.parents[2]

def require(ok,message):
    if not ok: raise ValueError(message)

def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path): return dict(path=str(path),bytes=Path(path).stat().st_size,sha256=sha(path))

def load_worker():
    ns = dict(__name__='_native_profile_source_proof',__file__=str(WORKER))
    exec(compile(WORKER.read_bytes(),str(WORKER),'exec'),ns)
    return ns

def native_profiler_controls():
    path = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/profiler/wrapper.py'
    source = path.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='WorkerProfiler')
    logger = SimpleNamespace(info_once=lambda *a:None,warning=lambda *a:None,debug=lambda *a:None)
    ns = dict(ABC=ABC,abstractmethod=abstractmethod,ProfilerConfig=SimpleNamespace,logger=logger)
    exec(compile('from __future__ import annotations\n'+ast.get_source_segment(source,node),str(path)+':native-profiler-source','exec'),ns)
    events = []
    class Probe(ns['WorkerProfiler']):
        def _start(self): events.append('start')
        def _stop(self): events.append('stop')
    probe = Probe(SimpleNamespace(delay_iterations=8,max_iterations=16))
    probe.start();active=[]
    for step in range(1,26):
        probe.step()
        if probe.is_running: active.append(step)
    require(active==list(range(8,24)) and events==['start','stop'], 'Native delay8/max16 worker-step scope')
    probe.stop()
    require(events==['start','stop'], 'Explicit stop after native automatic stop is idempotent')
    return dict(path=str(path),sha256=sha(path),model_step_positions=active,
                scope='Actual native class with kernel-free start/stop callbacks; profiler.step precedes the model context')

def fixture(worker, output):
    prep = read(PREP)
    old_plan = read(HERE/'e2b-grpo-private-expand-root-assembly-resume-20261011-root-plan-v1.json')
    authority = read(old_plan['current_root_authority']['path'])
    objects = {}
    def ram(value,name):
        data = json.dumps(value,sort_keys=True,separators=(',',':')).encode()
        path = str(output.parent/(name+'.json')); objects[path] = (value,data)
        return dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    actor_plan = copy.deepcopy(old_plan)
    authority['fresh_dispatch'] = ram(dict(schema='strict_synthetic_dispatch',boot_id=authority['boot_id']),'fresh-dispatch')
    authority_ref = ram(authority,'authority')
    actor_plan['current_root_authority'] = authority_ref
    plan_ref = ram(actor_plan,'actor-plan')
    profile_sources = {**prep['source_sha256'],str(PREP):sha(PREP)}
    review_ref = ram(dict(source_review_passed=True,blockers=[],reviewed_source_sha256=dict(prep['source_sha256'])),'review')
    admission_ref = ram(dict(passed=True,profile_preparation=pin(PREP),independent_review=review_ref,
                            profile_source_sha256=profile_sources,arm='native',framework_GPU_calls=0),'admission')
    cost_ref = ram(dict(schema='e2b_current_native_graph_profile_root_cost_v1',limits=worker['COST'],
                       decision='original_native_graph_decode_diagnostic_only'),'cost')
    permit = dict(schema='e2b_current_native_graph_profile_root_permit_v1',root_authorized_once=True,
        dispatch_admitted=True,default_off=False,arm='native',cost_limits=worker['COST'],output=str(output),
        boot_id=authority['boot_id'],UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',allocated_cores=[0,1,2],
        issued_monotonic_ns=time.monotonic_ns(),profile_preparation=pin(PREP),profile_source_sha256=profile_sources,
        independent_review=review_ref,root_source_admission=admission_ref,root_cost=cost_ref,actor_plan=plan_ref,
        current_actor_authority=authority_ref,fresh_dispatch=authority['fresh_dispatch'],performance_qualified=False,
        quality_qualified=False,whole_cycle_qualified=False,automatic_promotion=False)
    permit['permit'] = str(output.parent/'permit.json')
    permit_ref = ram(permit,'permit')
    actual_metadata = worker['metadata']
    def metadata(ref):
        if ref['path'] not in objects: return actual_metadata(ref)
        value,data = objects[ref['path']]
        require(ref['bytes']==len(data) and ref['sha256']==hashlib.sha256(data).hexdigest(),'Strict serialized RAM pin')
        return copy.deepcopy(value)
    worker['metadata'] = metadata
    worker['os'] = SimpleNamespace(environ=dict(CUDA_VISIBLE_DEVICES=permit['UUID']),
        sched_getaffinity=lambda _: {0,1,2},sched_setaffinity=lambda *args: None)
    return prep,actor_plan,permit,permit_ref,metadata,objects

def physical(worker_source, output):
    ns = dict(__name__='__main__',__file__=str(WORKER))
    observed = {}
    original_import = __import__
    def parser(*args,**kwargs):
        prep,plan,permit,permit_ref,metadata,objects = fixture(ns,output)
        observed.update(prep=prep,plan=plan,permit=permit,objects=objects)
        Path(permit_ref['path']).write_bytes(objects[permit_ref['path']][1])
        real_load = ns['load']
        def load(path,digest):
            module = real_load(path,digest)
            if Path(path) == ns['ACTOR']:
                original = module.current_gate
                observed['current_gate_exact_code_sha'] = hashlib.sha256(original.__code__.co_code).hexdigest()
                def current_gate(actual,actor_prep,actor_ref):
                    require(actual==plan and actor_ref==prep['original_actor_preparation']
                            and actor_prep['source_sha256']=={k:v for k,v in prep['original_actor_source_sha256'].items()
                                if k != actor_ref['path']}, 'Original unchanged127 preflight arguments')
                    observed['original_current_gate_invocations'] = observed.get('original_current_gate_invocations',0)+1
                    return permit['boot_id']
                module.current_gate = current_gate
            return module
        ns['load'] = load
        def stop(code,namespace,arm_plan,path,child):
            observed.update(composed_source=code,namespace=namespace,arm_plan=arm_plan)
            require(namespace['__file__']==str(WORKER) and namespace['_entry_sha']()==sha(WORKER)
                    and arm_plan['expand_arm']=='native' and arm_plan['arms']==['original'], 'Physical native profile identity')
            raise RuntimeError('CPU_SOURCE_SENTINEL_BEFORE_GENERATED_ACTOR_RUN')
        ns['execute'] = stop
        sys.argv = [str(WORKER),'--run','--permit',permit_ref['path'],'--permit-sha',permit_ref['sha256'],'--output',str(output)]
        return argparse.ArgumentParser(*args,**kwargs)
    def importing(name,*args,**kwargs):
        require(name.split('.')[0] not in ('torch','vllm','triton','numpy'),'Framework import forbidden')
        return SimpleNamespace(ArgumentParser=parser) if name=='argparse' else original_import(name,*args,**kwargs)
    ns['__builtins__'] = dict(vars(__import__('builtins')),__import__=importing)
    old_argv,old_path,old_bytecode = sys.argv[:],sys.path[:],sys.dont_write_bytecode
    try:
        exec(compile(worker_source,str(WORKER),'exec'),ns)
    except SystemExit as error:
        require(error.code==1,'Expected retained source sentinel status')
    finally:
        sys.argv=old_argv;sys.path[:]=old_path;sys.dont_write_bytecode=old_bytecode
    result = read(output/'profile-runtime.json')
    require(result['status']=='FAILURE_RETAINED' and 'CPU_SOURCE_SENTINEL' in result['error']
            and observed['original_current_gate_invocations']==1, 'Full physical main/factory before generated run')
    return observed

def main():
    started=time.perf_counter();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44/empty CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    logical_source_metadata_bytes=0
    def audit(event,args):
        nonlocal logical_source_metadata_bytes
        if event=='import':
            require(str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy'),'No framework import')
        if event!='open' or isinstance(args[0],int):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        writing=(isinstance(mode,str) and any(k in mode for k in ('w','a','x','+'))) or bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT))
        if writing:
            require(str(path).startswith('/tmp/e2b-native-profile-source-') or path==HERE/(PREFIX+'source-proof-v1.json'),
                    'Only own proof/temp writes')
            return
        require('/models/' not in str(path) and '/engine-terminals/' not in str(path)
                and not str(path).endswith(('.safetensors','.pt.trace.json','.pt.trace.json.tmp','.so')), 'No payload/trace/DSO read')
        if path.is_file():
            size=path.stat().st_size
            require(size<=2*2**20 and logical_source_metadata_bytes+size<=32*2**20,'Logical source/metadata pre-read budget')
            logical_source_metadata_bytes+=size
    sys.addaudithook(audit)
    sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/e2b-native-profile-source-never-write-cache'
    worker=load_worker();source=WORKER.read_bytes();negatives=[]
    profiler_controls=native_profiler_controls()
    with tempfile.TemporaryDirectory(prefix='e2b-native-profile-source-',dir='/tmp') as temp:
        base=Path(temp);observed=physical(source,base/'physical-output')
        actor=worker['load'](worker['ACTOR'],worker['ACTOR_SHA']);graph=actor.graph_provider()
        plan=observed['plan'];packet=read(plan['original_eight_request_packet']['path'])
        arm_plan=dict(plan,expand_arm='native')
        code,namespace=worker['factory'](actor,graph,arm_plan)
        command=namespace['_profile_actor_command'](packet,'graph',base/'native')
        native=actor.actor_command(graph,packet)
        require(command[:-2]==native and command[-2]=='--profiler-config'
                and json.loads(command[-1])['torch_profiler_dir']==str(base/'native/torch-profile'),'Actual factory/current command/profile args')
        run=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='run')
        rpc=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='rpc')
        calls=[];writes=[]
        def http(path,data,timeout):
            calls.append((path,data,timeout));return dict(results=[dict(synthetic_native_profile_ack=True)]),'{}',200
        rpc_ns=dict(http=http,write=lambda *args:writes.append(args),require=require)
        exec(compile(ast.get_source_segment(code,rpc),str(WORKER)+':exact-RPC-source','exec'),rpc_ns)
        for args in ([True,'E2B_GRAPH_DECODE_DIAGNOSTIC'],[False]): rpc_ns['rpc']('profile',args,base/'rpc.json')
        require([c[1]['args'] for c in calls]==[[True,'E2B_GRAPH_DECODE_DIAGNOSTIC'],[False]]
                and all(c[0]=='/collective_rpc' and c[1]['method']=='profile' and c[2]==35 for c in calls),'Exact RPC body with RAM HTTP only')
        w=load_worker();prep,ap,permit,permit_ref,_,objects=fixture(w,base/'gate-output')
        w['profile_gate'](permit,permit_ref,base/'gate-output')
        for field,value in [('arm','candidate'),('cost_limits',{}),('dispatch_admitted',False),('profile_source_sha256',{}),
                            ('performance_qualified',True),('issued_monotonic_ns',0),('current_actor_authority',{})]:
            bad=copy.deepcopy(permit);bad[field]=value
            try:w['profile_gate'](bad,permit_ref,base/'gate-output')
            except (ValueError,KeyError):negatives.append(field)
            else:raise AssertionError(field)
        provider=next(iter(prep['added_profile_source_sha256']))
        review=objects[permit['independent_review']['path']][0];saved=review['reviewed_source_sha256'].pop(provider)
        data=json.dumps(review,sort_keys=True,separators=(',',':')).encode();objects[permit['independent_review']['path']]=(review,data)
        bad=copy.deepcopy(permit);bad['independent_review']=dict(path=permit['independent_review']['path'],bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        try:w['profile_gate'](bad,permit_ref,base/'gate-output')
        except ValueError:negatives.append('published_provider_omission')
        else:raise AssertionError('published_provider_omission')
        artifacts=base/'artifacts';artifacts.mkdir();trace=artifacts/'one.pt.trace.json'
        with trace.open('wb') as f:f.truncate(worker['RAW_CAP'])
        require(worker['artifact_gate'](artifacts,True)['raw_trace_independent_hash'] is False,'Raw exact cap/no raw hashing')
        with trace.open('r+b') as f:f.truncate(worker['RAW_CAP']+1)
        try:worker['artifact_gate'](artifacts)
        except ValueError:negatives.append('raw_cap_plus_one')
        else:raise AssertionError('raw cap')
        trace.unlink();partial=artifacts/'one.pt.trace.json.tmp';partial.write_bytes(b'partial')
        try:worker['artifact_gate'](artifacts,True)
        except ValueError:negatives.append('tmp_only_incomplete_export')
        else:raise AssertionError('tmp export')
        require(partial.exists(),'Partial retained')
        partial.unlink();other=artifacts/'other'
        with other.open('wb') as f:f.truncate(worker['ARTIFACT_CAP'])
        worker['artifact_gate'](artifacts)
        with other.open('r+b') as f:f.truncate(worker['ARTIFACT_CAP']+1)
        try:worker['artifact_gate'](artifacts)
        except ValueError:negatives.append('artifact_cap_plus_one')
        else:raise AssertionError('all cap')
        other.unlink();(artifacts/'alias').symlink_to(base)
        try:worker['artifact_gate'](artifacts)
        except ValueError:negatives.append('artifact_symlink')
        else:raise AssertionError('symlink')
    old=sys.argv;sys.argv=[str(WORKER)]
    try:exec(compile(source,str(WORKER),'exec'),dict(__name__='__main__',__file__=str(WORKER)))
    finally:sys.argv=old
    require(not any(m in sys.modules for m in ('torch','vllm','triton','numpy')),'No framework loaded')
    report=dict(schema='e2b_current_native_graph_profile_source_proof_v1',source_preparation_passed=True,
        gates=10,negative_controls=negatives,physical_main_reaches_exact_factory=True,native_profiler_controls=profiler_controls,
        original_current_gate_arguments_exact=True,original_current_gate_full_body='reused earlier126-map independent proof, metadata collaborator here; no new model/header/source126 scan',
        original_actor_source_map=read(PREP)['original_actor_source_sha256'],reviewed_source_sha256=read(PREP)['source_sha256'],
        source_pins={str(p):pin(p) for p in (WORKER,PREP,Path(__file__))},
        composed_profile_SHA=hashlib.sha256(code.encode()).hexdigest(),physical_entry=str(WORKER),
        actual_command_chain='physical main/profile_gate -> exact current127 arguments -> original graph_provider/fork -> constructor -> native actor argv +profiler args -> generated-run sentinel',
        RPC_scope='actual nested RPC callable extracted from composed source; strict RAM HTTP, no generated actor run execution',
        sparse_cap_fixture='private sparse stat-only temp files; no raw trace bytes read, tempfile cleanup only',
        source_read_scope='bounded selected current actor/profile source and compact retained metadata, declared original127 map reused',
        runtime_capture_fit_trace_hash_attribution_quality_comparison='HELD',
        CPU44_cost=dict(math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_limit_bytes=2**30,source_metadata_read_bytes=logical_source_metadata_bytes,wall_seconds=time.perf_counter()-started,
                        max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_actor_framework_GPU_payload_header_DSO_trace_services_leases_calls=0)
    out=HERE/(PREFIX+'source-proof-v1.json')
    with out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(pin(out)))

if __name__=='__main__': main()
