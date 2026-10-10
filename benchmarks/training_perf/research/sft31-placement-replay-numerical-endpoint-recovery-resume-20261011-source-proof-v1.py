"""Real native/control/placement MRO endpoint probes; original body, no frameworks."""
import ast
import contextlib
from copy import deepcopy
import hashlib
import importlib.machinery
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-'
ROOT_PREFIX='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'
OLD='sft31-placement-replay-numerical-capture-next-resume-20261011-'
READ_BYTES=Path.read_bytes
cache={};physical=0

def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):
    global physical
    path=Path(path).absolute();st=path.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    require(path.suffix in ('.py','.json','.md') and st.st_size<=2*2**20,'Source/compact metadata only')
    if str(path) in cache:
        require(cache[str(path)][0]==identity,'Frozen cached source identity');return cache[str(path)][1]
    require(physical+st.st_size<=32*2**20,'32MiB source read bound')
    raw=READ_BYTES(path);physical+=len(raw);cache[str(path)]=(identity,raw);return raw

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

def rejected(fn,kind=(ValueError,AssertionError)):
    try:fn()
    except kind:return
    raise AssertionError('Expected negative')

class Device:
    type='cuda'
    def __str__(self):return 'cuda:0'

def check():
    gates={};negative=0;began=time.monotonic()
    os.environ['LOCAL_RANK']='0'  # Source-only rank metadata fixture; no distributed initialization.
    worker=load(HERE/(PREFIX+'worker-v1.py'),'fixed_endpoint_source')
    prep=json.loads(read(HERE/(PREFIX+'preparation-v1.json')))
    old=load(HERE/(OLD+'worker-v2.py'),'frozen_failed_endpoint_source')
    for key in ('cost','qualification','capture_contract','expected_counts','artifact_proposal'):
        require(prep[key]==json.loads(read(HERE/'sft31-placement-replay-numerical-root-dispatch-workspace-resume-20261011-preparation-v1.json'))[key],'Unchanged protected '+key)
    require(worker._inverse==worker._original,'Whole frozen capture V2 inverse')
    outcomes={}
    for arm in ('control','candidate'):
        base=worker.provider(prep,arm);plan=json.loads(read(prep['arms'][arm]['AP']['path']))
        route=worker.build_route(arm,plan,plan,base,HERE/(PREFIX+'NEVER_ACTUAL_OUTPUT'),prep)
        runtime=route.runtime
        native=base.tp.Runtime if arm=='control' else base._ready.tp.Runtime
        parent=base.Runtime if arm=='control' else base.PlacementRuntime
        require(issubclass(parent,native) and list(inspect.signature(native.complete).parameters)==['self','step','row'],'Actual native two-argument API')
        require(native.__mro__[1].complete.__code__.co_argcount==5,'Actual native cohort four-argument API')
        batch=plan['original_corpus']['batches'][0]
        warm=dict(optimizer_step=1,repetition=0,batch_index=0)
        if arm=='candidate':warm['placement_witness']=base._placement.witness(base._placement.prior.load_policy(),0,0)
        runtime.rank,runtime.device=0,Device()
        before_state=(runtime.started,runtime.done,runtime.completed_updates,len(runtime.rows),runtime.control_broadcasts)
        calls=[]
        def profile(frame,event,arg):
            if event=='call' and frame.f_code in (native.complete.__code__,native.__mro__[1].complete.__code__,parent.complete.__code__):calls.append(frame.f_code)
        saved=sys.getprofile();sys.setprofile(profile)
        try:runtime.complete(0,deepcopy(warm))
        finally:sys.setprofile(saved)
        require((runtime.started,runtime.done,runtime.completed_updates,len(runtime.rows),runtime.control_broadcasts)==before_state,'Warmup discarded without productive work/controls')
        require(calls.count(native.__mro__[1].complete.__code__)==1 and calls.count(native.complete.__code__)==1,'Original TP/cohort warm methods execute exactly once')
        if arm=='candidate':require(calls.count(parent.complete.__code__)==1,'Original placement witness wrapper executes')
        rejected(lambda:runtime.complete(0,{**warm,'optimizer_step':0}));negative+=1
        old_type,_=old.endpoint_source(native,parent,native.complete.__globals__,route.numerical_capture,base._placement if arm=='candidate' else None)
        bad=old_type(plan);bad.rank=0
        rejected(lambda:bad.complete(0,deepcopy(warm)),(TypeError,));negative+=1
        def broadcast(values):runtime.control_broadcasts+=1;return values
        runtime.broadcast=broadcast
        runtime.begin({'original':'warm-reset-boundary'},None,plan['GPU_UUIDs'],0)
        require(runtime.started and runtime.completed_updates==0 and runtime.control_broadcasts==1,'Original begin/root clock after warm reset')
        runtime.marker(1,0,batch['sha256'],'b'*64,batch['global_target_tokens'])
        require(route.numerical_capture.marker_value==(1,0,batch['sha256'],'b'*64,batch['global_target_tokens']),'Actual capture marker matches native marker')
        row=dict(optimizer_step=1,repetition=1,batch_index=0,profiled=False,batch_sha256=batch['sha256'],global_input_tokens=batch['global_input_tokens'],global_target_tokens=batch['global_target_tokens'],useful_model_training_flops_estimate=1.0)
        if arm=='candidate':row['placement_witness']=warm['placement_witness']
        for change in ({'optimizer_step':2},{'profiled':True},{'batch_index':1},{'batch_sha256':'0'*64},{'global_target_tokens':418}):
            rejected(lambda change=change:runtime.complete(1,{**row,**change}));negative+=1
        if arm=='candidate':rejected(lambda:runtime.complete(1,{**row,'placement_witness':{}}));negative+=1
        runtime.complete(1,row)
        require(runtime.done and runtime.completed_updates==1 and len(runtime.rows)==1 and runtime.control_broadcasts==2,'Genuine Adam1 endpoint after one warm discard')
        rejected(lambda:runtime.complete(2,{**row,'repetition':2,'optimizer_step':2,'batch_index':1}));negative+=1
        runtime.power=NS(interval=lambda start,end:dict(joules=None));report=runtime.report()
        result={'measured_loop':{'original_legacy':True}}
        runtime.account([{'sustained':deepcopy(report),'rows':[deepcopy(warm),deepcopy(runtime.rows[0])]} for _ in range(6)],result,1124100000000000)
        require(result['measured_loop']['updates']==1 and result['measured_loop']['profiling_diagnostic'] and not result['measured_loop']['throughput_comparable'],'Actual account diagnostic only')
        complete=route.numerical_endpoint_sources['complete'];original=route.numerical_endpoint_sources['original_complete']
        inverse=complete
        if arm=='candidate':inverse=inverse.replace("    require(row['placement_witness']==_placement.witness(_placement.prior.load_policy(),row['batch_index'],self.rank), 'Exact selected example on warm and Adam1')\n",'',1)
        inverse=inverse.replace('step >= 1','step >= 6').replace('step == 1)','step == 6)').replace('return super().complete(0, row)','return super().complete(0, row, {}, {})',1)
        require(inverse==original,'Exact complete inverse outside stop/witness/parent warm-call seams')
        raw=read(plan['selected_worker_snapshot']).decode();tensor=route.namespace['training_source'](raw,'candidate')
        require(hashlib.sha256(tensor.encode()).hexdigest()==prep['arms'][arm]['capture_tensor_sha256'],'Unchanged actual tensor/export body SHA')
        require(tensor.count('_sustained_complete(repetition, row)')==1 and tensor.index('_sustained_complete(repetition, row)')<tensor.index('_numerical_capture.export('),'Actual generated call is two args, export follows endpoint')
        for name,target,source in [('raw_outer_source','globals_',inspect.getsource(route.route.worker.original.run)),('route_main_source','namespace',inspect.getsource(route.route.worker.original.load_prior().main))]:
            changed=route.namespace[name](source)
            require(target+'.update(_numerical_capture=_numerical_capture)' in changed,'Both actual compiler capture callbacks')
            if arm=='candidate':require(all(key in changed for key in ('_placement_route','_gate_up_cache_marker','_gate_up_cache_terminal')),'Placement/cache compiler callbacks unchanged')
        require(route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace,'Actual worker/compiler/lease identity joined')
        outcomes[arm]=dict(warm_native_calls=1,warm_cohort_calls=1,Adam_updates=1,tensor_sha256=hashlib.sha256(tensor.encode()).hexdigest(),original_parent=parent.__name__)
    gates['actual_native_control_and_placement_MRO_warm_begin_marker_Adam1_report_account']=True
    gates['old_generated_warm_TypeError_reproduced_both_arms']=True
    gates['all_endpoint_fields_and_two_actual_compiler_callback_maps_preserved']=True
    gates['whole_capture_source_tensor_export_retirement_and_cleanup_inverse']=True
    # Reuse only frozen setup/prelock fixture bodies; outputs stay serialized RAM.
    prior_source=read(HERE/(ROOT_PREFIX+'source-proof-v1.py')).decode()
    old_prefix="PREFIX='"+ROOT_PREFIX+"'";new_prefix="PREFIX='"+PREFIX+"'"
    require(prior_source.count(old_prefix)==1,'One fixture identity alias')
    scope={'__file__':__file__,'__name__':'independent_endpoint_RAM_fixture'}
    exec(compile(prior_source.replace(old_prefix,new_prefix,1),str(HERE/(ROOT_PREFIX+'source-proof-v1.py'))+':owned_RAM_fixture_alias','exec'),scope)
    for arm in ('control','candidate'):
        helper=load(HERE/(PREFIX+'assemble-v1.py'),'endpoint_actual_helper_'+arm)
        current=load(HERE/(PREFIX+'worker-v1.py'),'endpoint_helper_worker_'+arm)
        controller=load(HERE/(PREFIX+'controller-v1.py'),'endpoint_actual_controller_'+arm)
        fx=scope['fixture'](helper,current,prep,arm)
        with contextlib.redirect_stdout(io.StringIO()):fx.run()
        scope['prelock'](controller,current,prep,arm,fx)
        manifest=json.loads(fx.files[str(HERE/(PREFIX+'queue-manifest-'+arm+'-v1.json'))])
        require(manifest['environment']=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'} and fx.calls['MF_validate']==1 and fx.calls['prelock']==1,'Actual helper/admission/queue.validate/original prelock retains workspace')
    gates['actual_helper_admission_manifest_original_controller_prelock_RAM']=True
    for suffix in ('worker-v1.py','controller-v1.py','assemble-v1.py'):
        saved=sys.argv
        try:
            sys.argv=[str(HERE/(PREFIX+suffix))]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(compile(read(HERE/(PREFIX+suffix)),str(HERE/(PREFIX+suffix)),'exec'),{'__file__':str(HERE/(PREFIX+suffix)),'__name__':'__main__'})
            require(json.loads(out.getvalue())['default_off'] is True,'Physical default off before providers')
        finally:sys.argv=saved
    require(not set(sys.modules)&{'torch','triton','numpy','safetensors'},'No framework imports')
    gates['physical_worker_controller_helper_default_off_and_no_framework']=True
    return dict(schema='sft31_numerical_endpoint_recovery_source_proof_v1',source_review_passed=True,gates=gates,negative_controls=negative,arms=outcomes,all_qualification_held=True,actual_arrays_read=False,actual_capture=False,actual_prelock=False,source_metadata_bytes_read=physical,elapsed_seconds=time.monotonic()-began,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,unchanged_capture_controls_reused='Capture V2 origin/copy/lifetime/export/cleanup proof and original root dispatch terminal220 controls; no new arrays or broad numerical tests')

def main():
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44/empty CUDA')
    require(all(os.environ.get(n)=='1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s source bound')));signal.alarm(120)
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/numerical-endpoint-recovery-source-only-20261011'
    original_data=importlib.machinery.SourceFileLoader.get_data
    def source_data(loader,path):
        if str(path).startswith(str(HERE)):
            require(str(path).endswith('.py'),'Source-only sibling loader');return read(path)
        return original_data(loader,path)
    importlib.machinery.SourceFileLoader.get_data=source_data
    Path.read_bytes=lambda p:read(p) if str(p).startswith(str(HERE)) else READ_BYTES(p)
    original_text=Path.read_text
    Path.read_text=lambda p,*a,**kw:read(p).decode() if str(p).startswith(str(HERE)) else original_text(p,*a,**kw)
    allowed={str(HERE/(PREFIX+'source-proof-v1.json')),str(HERE/(PREFIX+'proof-harness-failure-v2.json'))}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            name=os.fsdecode(args[0]);mode=args[1]
            if isinstance(mode,str) and any(c in mode for c in 'wax+'):require(name in allowed,'No canonical proof writes')
            elif name.startswith(str(HERE)):require(Path(name).suffix in ('.py','.json','.md'),'No artifact/header/tensor/library reads')
    sys.addaudithook(audit)
    try:result=check()
    except BaseException as error:
        with open(HERE/(PREFIX+'proof-harness-failure-v2.json'),'x') as handle:json.dump(dict(schema='source_proof_harness_failure_v1',type=type(error).__name__,message=str(error),actual_arrays_read=False),handle,indent=2)
        raise
    with open(HERE/(PREFIX+'source-proof-v1.json'),'x') as handle:json.dump(result,handle,indent=2);handle.write('\n')
    signal.alarm(0);print(json.dumps(result))
if __name__=='__main__':main()
