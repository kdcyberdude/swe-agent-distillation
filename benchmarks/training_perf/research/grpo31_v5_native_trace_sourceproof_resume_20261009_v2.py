"""Bounded CPU source/inverse/observer semantics proof; no framework/profiler run."""
import ast
import copy
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import resource
import struct
import sys
import tempfile
import time
import types

HERE=Path(__file__).resolve().parent

def load(name):
    path=HERE/(name+'.py')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    started=time.perf_counter()
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    checks={}
    overlay=load('grpo31_v5_native_trace_overlay_resume_20261009_v2')
    controller=load('grpo31_v5_native_trace_controller_resume_20261009_v2')
    routes=load('grpo31_v5_native_trace_worker_routes_resume_20261009_v2')
    original_site=(HERE/'grpo31-TRAIN7-action-journal-site-v5/sitecustomize.py').read_bytes()
    site=(HERE/'grpo31_v5_native_trace_site_resume_20261009_v2/sitecustomize.py').read_bytes()
    checks['whole_site_byte_inverse']=site.replace(b'grpo31_v5_native_trace_install_resume_20261009_v2',
        b'grpo31_TRAIN7_action_journal_install_resume_20261009_v5')==original_site
    original_tree=ast.parse((HERE/'grpo31_current_diagnostic_actor_v1.py').read_text())
    worker=copy.deepcopy(next(n for n in original_tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker'))
    # Replay the only two v5 worker seams from the frozen v5 service source.
    tmp_index=next(i for i,n in enumerate(worker.body) if isinstance(n,ast.Assign)
                   and ast.unparse(n)=="tmp = private_tmp(m['id'])")
    worker.body[tmp_index:tmp_index]=ast.parse('write_runtime(out,m)').body
    env_call=next(n for n in ast.walk(worker) if isinstance(n,ast.Call) and ast.unparse(n.func)=='env.update')
    env_call.keywords.append(ast.keyword(arg='GRPO_LAB_TRAIN7_ACTION_JOURNAL_ADMISSION',value=ast.parse(
        "str(out/'train7-action-journal-runtime-admission-v5.json') if m['diagnostic_role']=='actor' else ''",mode='eval').body))
    routed,seams=routes.routed_worker(worker)
    compile(ast.Module(body=[routed],type_ignores=[]),'<held-next-v5-worker>','exec')
    checks['whole_worker_AST_inverse']=seams['full_worker_inverse']
    checks['unchanged_model_and_SUMMARY_argv']=seams['unchanged_original_actor_argv'] and seams['unchanged_SUMMARY_argv']
    tree=ast.parse((HERE/'grpo31_v5_native_trace_install_resume_20261009_v2.py').read_text())
    calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
    checks['original_v5_install_exactly_once']=calls.count('original.install')==1 and calls.count('overlay.install')==1
    for path in [HERE/'grpo31_v5_native_trace_overlay_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_controller_resume_20261009_v2.py']:
        compile(path.read_text(),str(path),'exec')
    checks['no_added_CUDA_wait_or_math_import']=all(not any(w in p.read_text() for w in
        ['cuda.synchronize(','.copy_event.synchronize(','import torch','import numpy','random.'])
        for p in [HERE/'grpo31_v5_native_trace_overlay_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_controller_resume_20261009_v2.py'])
    class NVTX:
        def __init__(self):self.starts=[];self.ends=[];self.fail_start=False;self.fail_end=False
        def start_range(self,*args,**kwargs):
            if self.fail_start:raise RuntimeError('annotation start fixture failure')
            self.starts.append((args,kwargs));return len(self.starts)
        def end_range(self,handle):
            if self.fail_end:raise RuntimeError('annotation end fixture failure')
            self.ends.append(handle)
    nvtx=NVTX();buffer=bytearray(overlay.BUFFER_BYTES);observer=overlay.Observer({},nvtx,buffer)
    observer.start('native-fixed-fixture')
    count=[];value=object()
    def original(*args,**kwargs):count.append((args,kwargs));return value
    wrapped=overlay.wrapped(observer,'sample_tokens',original)
    checks['call_once_args_kwargs_and_return_identity']=wrapped(7,key='x') is value and count==[((7,),{'key':'x'})]
    error=ValueError('original native fixture failure')
    def failing():raise error
    try:observer.call('sample_tokens',failing)
    except ValueError as observed:checks['original_exception_identity']=observed is error
    for position in range(64):observer.committed('native-fixed-fixture',position)
    checks['exact64_ack_cap_and_range_end']=observer.actions==64 and observer.ended>0 and observer.reason==1
    previous=observer.events;wrapped()
    checks['no_events_after64_cap_native_call_continues']=observer.events==previous and len(count)==2
    snapshot=controller.decode(buffer)
    checks['bounded_event_snapshot']=snapshot['actions']==64 and snapshot['dropped_events']==0
    buffer[80]=1
    try:controller.decode(buffer)
    except ValueError:checks['in_progress_publication_rejected']=True
    buffer[80]=0
    nvtx=NVTX();nvtx.fail_start=True;observer=overlay.Observer({},nvtx,bytearray(overlay.BUFFER_BYTES));observer.started=time.perf_counter_ns();count=[]
    checks['annotation_start_failure_preserves_native']=observer.call('sample_tokens',original) is value and len(count)==1
    nvtx=NVTX();observer=overlay.Observer({},nvtx,bytearray(overlay.BUFFER_BYTES));observer.start('native-fixed-fixture');nvtx.fail_end=True
    try:observer.call('sample_tokens',failing)
    except ValueError as observed:checks['annotation_end_failure_preserves_native_error']=observed is error
    nvtx=NVTX();observer=overlay.Observer({},nvtx,bytearray(overlay.BUFFER_BYTES));observer.start('native-fixed-fixture');observer.started=time.perf_counter_ns()-30*10**9
    checks['expired_window_stops_annotations_without_wait']=not observer.active() and observer.reason==2
    nvtx=NVTX();observer=overlay.Observer({},nvtx,bytearray(overlay.BUFFER_BYTES));observer.start('selected-native')
    observer.terminal('foreign-native')
    checks['foreign_terminal_cannot_end_selected_window']=observer.ended==0
    observer.committed('foreign-native',0)
    checks['foreign_ack_cannot_advance_selected_window']=observer.actions==0
    observer.committed('selected-native',0);observer.terminal('selected-native')
    previous=observer.events;count=[]
    checks['early_selected_terminal_stops_before_next_request']=observer.reason==3 and observer.actions==1 and observer.ended>0
    checks['next_request_native_call_continues_without_annotation']=observer.call('sample_tokens',original) is value and len(count)==1 and observer.events==previous
    prior=load('grpo31_v5_native_trace_overlay_resume_20261009_v1')
    prior_observer=prior.Observer({},NVTX(),bytearray(prior.BUFFER_BYTES));prior_observer.start('selected-native')
    checks['v1_early_terminal_gap_reproduced']=not hasattr(prior_observer,'terminal') and prior_observer.active()
    try:overlay.bind_imports(dict(loaded_imports=[dict(module='vllm._C',native_library=True)]),None)
    except ValueError as error:checks['wrong_native_module_rejected_before_import_or_hash']='Exact installed native Marlin module' in str(error)
    # Exact protected writer body replay. The control and annotated copy share code/defaults/closure.
    sys.path.insert(0,str(HERE))
    codec=load('grpo31_ACTING_observer_profile_action_journal_resume_20261009')
    journal_tree=ast.parse((HERE/'grpo31_TRAIN7_action_journal_requests_resume_20261009_v5.py').read_text())
    node=copy.deepcopy(next(n for c in journal_tree.body if isinstance(c,ast.ClassDef) and c.name=='RequestJournals'
                            for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='write'))
    def write_all(fd,payload):
        while payload:payload=payload[os.write(fd,payload):]
    namespace=dict(os=os,time=time,hashlib=hashlib,json=json,codec=codec,require=overlay.require,write_all=write_all)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<exact-frozen-v5-write>','exec'),namespace)
    native_write=namespace['write']
    def arm(directory,fn,fail_fsync=False):
        directory.mkdir();capture=directory/'capture';capture.mkdir(mode=0o700)
        fd=os.open(directory/'actions.bin',os.O_CREAT|os.O_WRONLY,0o600)
        prompt=hashlib.sha256(b'fixed represented prompt').hexdigest();ctx=dict(acked=0,pending=[],bytes=0,fd=fd,previous=codec.ZERO,
            binding=dict(requested_max_output_tokens=2048,prompt_sha256=prompt,prompt_token_count=23),
            timing=dict(materialize_ns=0,frame_encode_ns=0,journal_write_fsync_ns=0))
        class State:
            def __init__(self):self.capture=capture;self.contexts={'fixed-native':ctx};self.binding=dict(pid=os.getpid());self.total_actions=0;self.per_request_bytes=2**20;self.reserved=0
            def context(self,*args):return ctx
            def reserve(self,n):self.reserved+=n;overlay.require(self.reserved<2**20,'Fixture quota')
        state=State();common=dict(native_request_id='fixed-native',pid=os.getpid(),prompt_sha256=prompt,prompt_token_count=23)
        raw=dict(common,selected_token_id=17,current_native_logprob=-2.0)
        raw_name=fn(state,'current-head-raw','fixed-native',0,raw)
        fn(state,'worker','fixed-native',0,dict(common,sampled_token_id=17))
        committed=dict(raw,raw_current_receipt=raw_name,raw_current_receipt_sha256=hashlib.sha256(codec.canonical(raw)).hexdigest())
        fn(state,'current-head-worker','fixed-native',0,committed)
        os.close(fd)
        return dict(journal=(directory/'actions.bin').read_bytes(),capture={x.name:x.read_bytes() for x in capture.iterdir()},acked=ctx['acked'],pending=ctx['pending'],actions=state.total_actions)
    nvtx=NVTX();observer=overlay.Observer({},nvtx,bytearray(overlay.BUFFER_BYTES));observer.start('fixed-native')
    fsync_calls=[]
    class OSProxy:
        def __getattr__(self,name):return getattr(os,name)
        def fsync(self,fd):fsync_calls.append(fd);return observer.call('journal_fsync',os.fsync,fd)
    cloned=types.FunctionType(native_write.__code__,dict(native_write.__globals__,os=OSProxy()),native_write.__name__,native_write.__defaults__,native_write.__closure__)
    with tempfile.TemporaryDirectory(prefix='grpo31_trace_CPU_sourceproof_') as temporary:
        control=arm(Path(temporary)/'control',native_write)
        candidate=arm(Path(temporary)/'candidate',cloned)
    checks['exact_writer_code_defaults_closure']=cloned.__code__ is native_write.__code__ and cloned.__defaults__==native_write.__defaults__ and cloned.__closure__==native_write.__closure__
    checks['exact_triplet_and_journal_bytes']=control['capture']==candidate['capture'] and control['journal']==candidate['journal']
    checks['one_actual_fsync_before_ack']=len(fsync_calls)==1 and control['acked']==candidate['acked']==1 and control['actions']==candidate['actions']==1 and not candidate['pending']
    plan=dict(schema='grpo31_v5_native_trace_runtime_admission_v1',root_authorized_once=True,diagnostic_only=True,acting_only=True,policy_version='base',max_actions=64,max_seconds=30,max_trace_bytes=256*2**20,original_actor_argv=['/fixed/vllm','serve','/fixed/model'],nsys_session='grpo31_fixed_trace',trace_output_base='/fixed/tmpfs/trace')
    argv=controller.profile_argv(plan['original_actor_argv'],plan)
    checks['whole_native_argv_prefix_inverse']=argv[-len(plan['original_actor_argv']):]==plan['original_actor_argv']
    checks['stop_only_no_actor_shutdown']= '--kill=none' in argv and '--capture-range-end=stop' in argv and "controlled_call(['shutdown'" not in (HERE/'grpo31_v5_native_trace_controller_resume_20261009_v2.py').read_text()
    rejects=0
    for key,value in [('max_actions',65),('max_seconds',31),('max_trace_bytes',257*2**20),('root_authorized_once',False),('acting_only',False),('policy_version','changed')]:
        changed=dict(plan,**{key:value})
        try:controller.profile_argv(plan['original_actor_argv'],changed)
        except ValueError:rejects+=1
    checks['six_changed_authority_contracts_rejected']=rejects==6
    checks['no_framework_import_or_profiler_dispatch']=not any(n=='torch' or n.startswith('vllm.') for n in sys.modules)
    pins=[]
    for path in [HERE/'grpo31_v5_native_trace_overlay_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_controller_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_worker_routes_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_install_resume_20261009_v2.py',HERE/'grpo31_v5_native_trace_site_resume_20261009_v2/sitecustomize.py',Path(__file__)]:
        raw=path.read_bytes();pins.append(dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    result=dict(schema='grpo31_v5_native_trace_CPU_sourceproof_v2',status='PASS_SOURCE_ONLY_HELD' if all(checks.values()) else 'FAIL_RETAINED_SOURCE_FIRST_ERROR',checks=checks,source_pins=pins,
        supersedes_source_preparation='grpo31_v5_native_trace_sourceproof_resume_20261009_result_v1.json; historical v1 sources remain unchanged',
        scope='CPU mocks plus actual frozen writer-body/represented-record byte replay. No actual framework, native library, actor, GPU, nsys profile or training qualification.',
        remaining=['Actual eligible original ACTING continuation and selection producer','Fresh root-pinned native-library payload digest and actual next-epoch import/map witness','Root-reviewed worker/site/runtime manifest integration and actor parent/cgroup lifecycle','Hard trace quota, profiler resource bounds and actual30s capture-stop semantics/overhead'],
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),AS_limit_bytes=2**30,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,wall_seconds=time.perf_counter()-started,GPU_calls=0))
    target=HERE/'grpo31_v5_native_trace_sourceproof_resume_20261009_result_v2.json'
    with target.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(dict(status=result['status'],checks=checks,result=str(target),wall_seconds=result['resources']['wall_seconds'],peak_RSS_bytes=result['resources']['peak_RSS_bytes'])))
    if not all(checks.values()):raise SystemExit(1)

if __name__=='__main__':run()
