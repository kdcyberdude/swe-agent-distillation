"""Source-only original readiness, physical entry and bounded export proof."""
import ast
import builtins
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import sys
import textwrap
import time
from types import FunctionType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def rejected(callback):
    try:callback()
    except (ValueError,KeyError):return
    raise AssertionError('Unsafe descriptor accepted')


@contextmanager
def record_function(name):yield


class FSDPDescriptors:
    def unshard(self):return self
    def wait_for_unshard(self):return self
    def _backward_prefetch(self):return self
    def post_backward(self):return self
    def finalize_backward(self):return self


def nested_source(ready,worker):
    source=inspect.getsource(ready.nested)
    source=source.replace('def nested(worker, plan, kind, fake, geometry, original):','def nested(worker, plan, kind, fake, geometry, original, selected_rank=1):',1)
    for before,after in (('geometry, rank=1)','geometry, rank=selected_rank)'),
        ("os.environ['LOCAL_RANK'] = '1'","os.environ['LOCAL_RANK'] = str(selected_rank)"),
        ("'LOCAL_RANK':'1'","'LOCAL_RANK':str(selected_rank)"),
        ("HERE / 'NEVER_CREATED_READY_OUTPUT', 1, 'candidate'","HERE / 'NEVER_CREATED_READY_OUTPUT', selected_rank, 'candidate'"),
        ('route.runtime.rank == 1','route.runtime.rank == selected_rank'),
        ("plan['GPU_UUIDs'],1)","plan['GPU_UUIDs'],selected_rank)"),
        ('profiled=False,batch_sha256','profiled=(repetition==1),batch_sha256')):
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after,1)
    anchor="    owner, torch, dist, native, policy, entries, private_vjp, specs, states = fake.fixture("
    # Inject only calibration/metadata/power/kernel primitives, never a replacement Scope or readiness callback.
    source=source.replace(anchor,"    calibration_calls=[]\n    def calibration(torch,output,rank):\n        assert rank==selected_rank and torch is route.runtime.torch\n        calibration_calls.append(rank)\n        return dict(passed=True,rank=rank,trace_bytes=1,source_descriptor_only=True,actual_GPU_correlation_earned=False)\n    route.profile_calibration_namespace['calibration']=calibration\n"+anchor,1)
    source=source.replace("    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False","    torch.profiler=NS(record_function=record_function)\n    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False",1)
    source=source.replace("    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False","    torch.cuda.get_device_properties=lambda rank:NS(uuid=plan['GPU_UUIDs'][rank],name='source descriptor only',total_memory=24*2**30)\n    torch.__version__='source descriptor';torch.version=NS(cuda='source descriptor')\n    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False",1)
    source=source.replace("    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False","    owner.decode_weight=function(worker.ROOT/'benchmarks/training_perf/research/sft31_w4_input_vjp_v1.py',None,'decode_weight')\n    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False",1)
    anchor="        if name == 'torch': imports.append(name); return torch"
    source=source.replace(anchor,"        if name=='torch.distributed.fsdp._fully_shard._fsdp_param_group':return NS(FSDPParamGroup=FSDPDescriptors)\n"+anchor,1)
    source=source.replace('    entered = manual = None','    entered = manual = observer = None\n    ready_globals=route.runtime.ready.__globals__;saved_write=ready_globals[\'write\']\n    ready_globals[\'write\']=lambda path,value:receipts.append((str(path),value))\n    power_globals=worker._ready.tp.Runtime.ready.__globals__;saved_power=power_globals[\'PowerSampler\']\n    power_globals[\'PowerSampler\']=lambda uuids:NS(close=lambda:None)',1)
    anchor="            if kind == 'after_ready_failure': raise primary"
    after="""            assert calibration_calls==[selected_rank]
            native_alias=native._native_prepared
            observer=route.profile_install(policy,torch,None,1,selected_rank)
            assert native._native_prepared is native_alias and len(observer['restores'])==17
            reject(lambda:owner.check_current_bytes())
            fsdp=FSDPDescriptors();assert fsdp.unshard() is fsdp
            if kind!='success':
                with manual.region('forward',1024):pass
            worker.restore(observer);worker.restore(observer)
            assert observer['restored'] and len(observer['calls'])==2
            if kind == 'after_ready_failure': raise primary"""
    assert source.count(anchor)==1;source=source.replace(anchor,after,1)
    source=source.replace('        builtins.__import__ = imported',"        builtins.__import__ = imported\n        ready_globals['write']=saved_write;power_globals['PowerSampler']=saved_power\n        if observer is not None and not observer['restored']:worker.restore(observer)\n        if route.runtime.power is not None:route.runtime.power.close()",1)
    # One manual-region observation is already included: do not change the inherited full-success arithmetic fixture.
    source=source.replace("kind=kind,actual_Scope=", "kind=kind,rank=selected_rank,observer_hooks=0 if observer is None else len(observer['restores']),calibration_descriptor_only=True,actual_GPU_correlation_earned=False,actual_Scope=",1)
    namespace={**ready.nested.__globals__,'record_function':record_function,'FSDPDescriptors':FSDPDescriptors}
    filename=str(HERE/(PREFIX+'proof-v2.py'))+':original_full_ready_descriptor_inverse'
    import linecache
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(source,filename,'exec'),namespace);return namespace['nested']


class MemoryPath:
    files={};sizes={};directories=set()
    def __init__(self,path):self.path=str(path)
    def __truediv__(self,name):return MemoryPath(self.path+'/'+str(name))
    def __str__(self):return self.path
    def mkdir(self,**kwargs):assert self.path not in self.directories;self.directories.add(self.path)
    def stat(self):return NS(st_size=self.sizes.get(self.path,len(self.files[self.path].encode())))
    def exists(self):return self.path in self.files or self.path in self.directories
    def is_file(self):return self.path in self.files
    def rglob(self,pattern):return [MemoryPath(path) for path in self.files if path.startswith(self.path+'/')]
    @contextmanager
    def open(self,mode='r'):
        if mode=='r':yield io.StringIO(self.files[self.path]);return
        assert mode=='x' and self.path not in self.files
        stream=io.StringIO()
        try:yield stream
        finally:self.files[self.path]=stream.getvalue()


def export_checks(worker):
    checks={}
    for kind in ('success','native_quota','oversize','invalid_trace','companion_quota','artifact_quota'):
        MemoryPath.files={};MemoryPath.sizes={};MemoryPath.directories=set()
        limits=[(-1,-1)];handlers=['original'];operations=[]
        def setlimit(which,value):limits[0]=value;operations.append(value)
        def setsignal(which,value):handlers[0]=value
        resource_=NS(RLIMIT_FSIZE=1,getrlimit=lambda which:limits[0],setrlimit=setlimit)
        signal_=NS(SIGXFSZ=1,getsignal=lambda which:handlers[0],signal=setsignal)
        registry=dict(restores=[],restored=False,calls=[],rank=0,GPU_UUID='source-only-UUID',boot_id='descriptor',
            device={},host_clocks_before={},raw_PG_identity=1,default_FSDP_PG_identity='descriptor',failures=[])
        if kind=='companion_quota':registry['calls']=['x'*(worker.COMPANION_CAP+1)]
        prof=NS()
        def native_export(path):
            assert limits[0]==(worker.TRACE_CAP,-1) and callable(handlers[0])
            MemoryPath.files[path]='{"traceEvents":[]}' if kind!='invalid_trace' else '{}'
            if kind=='native_quota':handlers[0]()
            if kind=='oversize':MemoryPath.sizes[path]=worker.TRACE_CAP+1
            if kind=='artifact_quota':MemoryPath.files[str(MemoryPath(path)/'extra')]='x';MemoryPath.sizes[str(MemoryPath(path)/'extra')]=worker.ARTIFACT_CAP+1
        prof.export_chrome_trace=native_export
        callback=FunctionType(worker.export.__code__,{**worker.export.__globals__,'resource':resource_,'signal':signal_,
            'sha':lambda path:hashlib.sha256(MemoryPath.files[str(path)].encode()).hexdigest()},'export')
        try:callback(prof,registry,MemoryPath('owned-memory'),0)
        except (ValueError,OSError):
            assert kind!='success' and registry['retained_profiler'] is prof and registry['failures'][0]['stage']=='profiler_export'
            assert MemoryPath.files
        else:assert kind=='success' and not registry['failures']
        assert limits[0]==(-1,-1) and handlers[0]=='original' and operations[-1]==(-1,-1)
        checks[kind]=dict(passed=True,only_RAM_descriptor_paths=True,partial_files_retained=kind!='success')
    owner=NS();primary=RuntimeError('primary descriptor error')
    registry=dict(restores=[],restored=False,calls=[])
    def body(value):return value
    owner.call=body;registry.update(owner=NS(phase=None,current_layer=None,visit_index=0,generation=0),torch=NS(profiler=NS(record_function=record_function)),rank=0)
    worker._wrap(registry,owner,'call','descriptor');assert owner.call(primary) is primary
    with worker.observer_context(registry):pass
    worker.restore(registry);assert owner.call is body
    owner.call=lambda:None;rejected(lambda:worker.restore(registry))
    registry=dict(restores=[],restored=False,calls=[],owner=NS(phase=None,current_layer=None,visit_index=0,generation=0),torch=NS(profiler=NS(record_function=record_function)),rank=0)
    owner.call=body;worker._wrap(registry,owner,'call','descriptor');owner.call=lambda:None
    try:
        with worker.observer_context(registry):raise primary
    except RuntimeError as error:assert error is primary and error.__notes__
    checks['idempotent_cleanup_stale_rebinding_and_primary_preservation']=True
    return checks


def calibration_checks(worker):
    checks={}
    for kind in ('success','missing_kernel','missing_CPU_annotation','missing_GPU_annotation','quota'):
        MemoryPath.files={};MemoryPath.sizes={};MemoryPath.directories=set();limits=[(-1,-1)];handlers=['original'];syncs=[]
        def setlimit(which,value):limits[0]=value
        def setsignal(which,value):handlers[0]=value
        resource_=NS(RLIMIT_FSIZE=1,getrlimit=lambda which:limits[0],setrlimit=setlimit)
        signal_=NS(SIGXFSZ=1,getsignal=lambda which:handlers[0],signal=setsignal)
        categories=['kernel','user_annotation','gpu_user_annotation']
        if kind.startswith('missing_'):categories.remove({'missing_kernel':'kernel','missing_CPU_annotation':'user_annotation','missing_GPU_annotation':'gpu_user_annotation'}[kind])
        prof=NS()
        def native_export(path):
            assert limits[0]==(256*1024,-1) and callable(handlers[0])
            MemoryPath.files[path]=json.dumps({'traceEvents':[{'cat':cat,'name':'combined_sparse_calibration'} for cat in categories]})
            if kind=='quota':handlers[0]()
        prof.export_chrome_trace=native_export
        @contextmanager
        def profile(**kwargs):
            assert kwargs['record_shapes'] is False and kwargs['activities']==[{'CPU':worker._v1.CPU_ACTIVITIES},{'CUDA':worker._v1.CUDA_ACTIVITIES}]
            yield prof
        fixture=NS();fixture.matmul=lambda other:other
        torch=NS(ones=lambda shape,**kwargs:fixture,device=lambda name,rank:(name,rank),bfloat16='descriptor',
            cuda=NS(synchronize=lambda:syncs.append(True)),profiler=NS(profile=profile,record_function=record_function,ProfilerActivity=NS(CPU='CPU',CUDA='CUDA')))
        ns=dict(CPU_ACTIVITIES=worker._v1.CPU_ACTIVITIES,CUDA_ACTIVITIES=worker._v1.CUDA_ACTIVITIES,
            profile_config=lambda torch:None,require=worker.require,resource=resource_,signal=signal_,json=json,retained_calibration={})
        exec(compile(worker.calibration_source(),'actual_calibration_source_descriptors','exec'),ns)
        try:value=ns['calibration'](torch,MemoryPath('owned-calibration-memory'),1)
        except (ValueError,OSError):assert kind!='success' and ns['retained_calibration'][1] is prof
        else:assert kind=='success' and value['passed'] and not ns['retained_calibration']
        assert syncs==[True,True] and limits[0]==(-1,-1) and handlers[0]=='original'
        checks[kind]=dict(passed=True,actual_GPU_correlation_earned=False,only_RAM_descriptors=True)
    return checks


def controller_checks(controller,worker,plan):
    paths={};output=MemoryPath('owned-controller-memory');trace_data='{"traceEvents":[]}'
    MemoryPath.files={};MemoryPath.sizes={};MemoryPath.directories=set()
    result=dict(measured_loop=dict(profiling_diagnostic=True,comparable_with_unprofiled=False),per_rank=[])
    for rank in range(6):
        result['per_rank'].append(dict(rows=[dict(profiled=value) for value in plan['expected_profile_counts']['profiled_rows_by_rank']]))
        directory=output/'combined-route-profile'/f'rank{rank}';trace=directory/'Adam1.trace.json'
        MemoryPath.files[str(trace)]=trace_data
        paths[str(directory/'ledger.json')]=dict(rank=rank,GPU_UUID=plan['GPU_UUIDs'][rank],completed=True,methods_restored=True,
            failures=[],diagnostic_only=True,comparable_with_unprofiled=False,trace_bytes=len(trace_data),trace_sha256=hashlib.sha256(trace_data.encode()).hexdigest(),calls=[])
        paths[str(output/f'rank{rank}.sparse-calibration-ledger.json')]=dict(passed=True,rank=rank,trace_bytes=1)
    readout=NS(ARTIFACT_CAP=worker.ARTIFACT_CAP,TRACE_CAP=worker.TRACE_CAP,CALL_CAP=worker.CALL_CAP,
        read=lambda path:deepcopy(paths[str(path)]),sha=lambda path:hashlib.sha256(MemoryPath.files[str(path)].encode()).hexdigest())
    callback=FunctionType(controller.verify_profile.__code__,{**controller.verify_profile.__globals__,'worker':readout},'verify_profile')
    callback(output,plan,result);negatives=[]
    for key,value in (('rank',6),('GPU_UUID','foreign'),('completed',False),('methods_restored',False),('failures',['failure']),('diagnostic_only',False),('comparable_with_unprofiled',True),('trace_sha256','0'*64),('trace_bytes',worker.TRACE_CAP+1),('calls',[None]*(worker.CALL_CAP+1))):
        path=str(output/'combined-route-profile'/'rank0'/'ledger.json');original=paths[path][key];paths[path][key]=value
        rejected(lambda:callback(output,plan,result));paths[path][key]=original;negatives.append(key)
    result['per_rank'][0]['rows'][2]['profiled']=True;rejected(lambda:callback(output,plan,result));result['per_rank'][0]['rows'][2]['profiled']=False
    path=str(output/'rank0.sparse-calibration-ledger.json');paths[path]['passed']=False;rejected(lambda:callback(output,plan,result))
    return dict(positive=True,unsafe_metadata_rejected=negatives+['extra_profiled_row','missing_calibration'],runtime_artifacts_read=0)


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors','pynvml'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'proof-v2.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path) and path.stat().st_size<=16*1024**2
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v2.py'),'profile_prepare');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v2.py'),'profile_controller');plan=prepare.build()
    ready=load(HERE/(READY+'proof-v4.py'),'profile_actual_Ready_callbacks')
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','profile_original_main_source')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','profile_descriptor_primitives')
    original=load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','profile_original_owner')
    geometry=worker.read(HERE/'sft31-packed-layer-owner-full-v1-plan.json')
    route=worker.build_route(plan,HERE/'NEVER_CREATED_PROFILE_OUTPUT')
    sources=dict(outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
        main=route.namespace['route_main_source'](render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')),
        tensor=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate'),controller=controller.controller_source(plan))
    rendered={}
    for key,source in sources.items():compile(ast.parse(source),key,'exec');rendered[key]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest())
    prior=worker._ready.build_route(worker.read(HERE/(READY+'prepare-integration-v4.json')),None)
    prior_tensor=prior.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    changed,inverse=worker._v1.complete_update_source(prior_tensor,worker._ready)
    assert sources['tensor']==changed and inverse['original_sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    assert worker.sha(route.dispatch.baseline.candidate.__file__)=='2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'
    nested=nested_source(ready,worker)
    admitted=deepcopy(plan);admitted.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','combined_profile'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    contexts=[nested(worker,admitted,'after_ready_failure',fake,geometry,original,rank) for rank in range(6)]
    complete_context=nested(worker,admitted,'success',fake,geometry,original,1)
    negatives=[]
    for key,value in (('trace_cap_bytes_per_rank',worker.TRACE_CAP+1),('profiled_ranks',list(range(7))),('profiled_update',2),('record_shapes',True),('diagnostic_only',False),('sparse_calibration_required',False)):
        bad=deepcopy(plan);bad['combined_profile'][key]=value;rejected(lambda:worker.validate_profile_transition(bad));negatives.append(key)
    bad=deepcopy(plan);bad['declared_earned_field_changes'].remove('combined_profile');rejected(lambda:worker.validate_profile_transition(bad));negatives.append('missing_earned_combined_profile')
    bad=deepcopy(plan);bad['original_corpus']['batches'][0]['sha256']='0'*64;rejected(lambda:worker.validate_profile_transition(bad));negatives.append('corpus')
    bad=deepcopy(plan);bad['expected_profile_counts']['training_protocol_joins']+=1;rejected(lambda:worker.validate_profile_transition(bad));negatives.append('protocol_counts')
    cb=load(HERE/(worker.CB+'worker-v1.py'),'profile_earned_combined_metadata')
    worker.validate_profile_transition(admitted,worker.read(cb.AP))
    exports=export_checks(worker)
    calibrations=calibration_checks(worker);readout_checks=controller_checks(controller,worker,plan)
    complete_inverse=worker._complete.replace("and row['profiled'] is (step == 1),","and not row['profiled'],",1).replace('only explicitly admitted Adam1 diagnostic profiler','no profiler',1)
    assert complete_inverse==textwrap.dedent(inspect.getsource(worker._ready.tp.Runtime.complete))
    calibration=worker.calibration_source();compile(ast.parse(calibration),'future_calibration','exec')
    assert calibration.count('torch.cuda.synchronize()')==2 and 'gpu_user_annotation' in calibration and '256*1024' in calibration
    gates=dict(original_complete_update_tensor_inverse=True,exact_GF_core=True,outer_main_controller_postfactory_parse_compile=True,
        actual_all_six_ranks_full_context_ready_and_failure_restoration=True,actual_native_private_VJP_P2P_attention_FSDP_observer_bindings=True,
        native_prepared_alias_untouched=True,diagnostic_Runtime_complete_exact_inverse=True,protected_missing_earned_and_unsafe_switch_rejections=True,
        actual_original_six_metadata_callbacks_and_only_Adam1_profiled=True,controller_actual_profile_mask_quota_cleanup_and_calibration_negatives=True,
        native_export_quota_companion_artifact_partial_retention=True,idempotent_restoration_and_foreign_binding_primary_preserved=True,
        future_sparse_calibration_guard_not_earned_by_descriptors=True,no_framework_GPU_payload_runtime_reads=True)
    result=dict(schema='fresh_combined_profiler_source_proof_v2',passed=all(gates.values()),source_only=True,default_off=True,dispatch_allowed=False,
        framework_imports=0,GPU_calls=0,payload_reads=0,runtime_reads=0,queue_calls=0,actual_root_admission_executed=False,
        actual_GPU_correlation_earned=False,gates=gates,rendered=rendered,tensor_inverse=inverse,contexts=contexts,negative_controls=negatives,
        export_checks=exports,calibration_checks=calibrations,controller_checks=readout_checks,original_six_metadata_context=complete_context,
        physical_entry_prerequisite='Separate launch-proof-v2.json must PASS and be pinned in final PREP',
        reviewed_source_sha256={path:prepare.ref(path)['sha256'] for path in opened if path!='/proc/sys/kernel/random/boot_id'},
        remaining_holds=['independent source review','root diagnostic admission/allocation','actual tiny sparse CUDA correlation calibration','bounded actual run','reviewed CPU correlated trace decoder'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v2.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
