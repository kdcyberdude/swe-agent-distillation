"""Default-off original-six combined diagnostic; all definitions precede main."""
import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import textwrap
import time
from types import FunctionType,MethodType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
ENTRY=Path(__file__).resolve()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


_v1=load(HERE/(PREFIX+'worker-v1.py'),'frozen_combined_profile_source_tools')
_ready=_v1.load_ready()
require,read,write,sha,seams=_ready.require,_ready.read,_ready.write,_ready.sha,_ready.seams
validate_mount_transition=_ready.validate_mount_transition
_mount_refs,_mount_pinned=_ready._mount_refs,_ready._mount_pinned
TRACE_CAP,ARTIFACT_CAP,COMPANION_CAP,CALL_CAP=_v1.TRACE_CAP,_v1.ARTIFACT_CAP,_v1.COMPANION_CAP,_v1.CALL_CAP
device_partition=_v1.device_partition


def restore(registry):
    if registry.get('restored'):
        require(all((obj.__dict__.get(name) if descriptor else getattr(obj,name,None)) is prior
            if had else name not in obj.__dict__
            for obj,name,had,prior,replacement,descriptor in registry['restores']),
            'Restored observer identities remain exact')
        return
    _v1.restore(registry)


@contextmanager
def observer_context(registry):
    primary=None
    try:yield
    except BaseException as error:primary=error;raise
    finally:
        if registry is not None:
            try:restore(registry)
            except BaseException as secondary:
                if primary is None:raise
                primary.add_note('Profiler observer cleanup: '+str(secondary))
_profile_refs={
    'source_tools_proof':dict(path=str(HERE/(PREFIX+'proof-v1.json')),bytes=20274,sha256='a486847f7cd95fb7b3e78445da5dbe2ee7b9b75620e97ff232d647732b1c903f'),
    'Ready_V4_source_proof':dict(path=str(HERE/(OLD+'proof-v4.json')),bytes=22010,sha256='e555c3fc5ffb8ecef8ae3d338ccea6b11f042c62a4e80394dd89085c7f23e05c'),
    'Ready_V4_independent_review':dict(path=str(HERE/(OLD+'independent-review-v4.json')),bytes=26400,sha256='a1aa7e494abfe29826bfcd2fb3f7e115468ebc1649e5d79085bbfe2dde080f80')}
PROFILE_NEW_FIELDS={'combined_profile','combined_profile_prerequisites','expected_profile_counts'}


def profile_configuration(admitted=False):
    return dict(root_admitted=admitted,source_review_passed=admitted,profiled_update=1,profiled_ranks=list(range(6)),
        trace_cap_bytes_per_rank=TRACE_CAP,artifact_cap_bytes_per_rank=ARTIFACT_CAP,
        companion_cap_bytes_per_rank=COMPANION_CAP,owned_call_cap=CALL_CAP,
        CPU_activities=_v1.CPU_ACTIVITIES,CUDA_activities=_v1.CUDA_ACTIVITIES,
        trace_only=True,record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,
        sparse_calibration_required=True,calibration_trace_cap_bytes=256*1024,
        calibration_fixture_shape=[32,32],calibration_new_device_joins=2,
        diagnostic_only=True,new_training_CUDA_synchronizations=0)


def validate_profile_transition(plan,earned=None,review=None):
    require(plan['sustained_runtime']['mode']=='integration' and plan['combined_profile']==profile_configuration(not plan['default_off']),
        'Only original-six exact bounded all-rank Adam1 diagnostic')
    require(plan['combined_profile_prerequisites']==_profile_refs,'Exact unchanged Ready/source-tools prerequisites')
    records={key:_ready._mount_pinned(value) for key,value in _profile_refs.items()}
    require(records['source_tools_proof']['passed'] and records['Ready_V4_source_proof']['passed']
        and records['Ready_V4_independent_review']['source_review_passed'],'Frozen source prerequisite PASS')
    prior=read(HERE/(OLD+'prepare-integration-v4.json'))
    require(sha(HERE/(OLD+'prepare-integration-v4.json'))=='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320','Exact original workload predecessor')
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256',
        'root_binding','held_commands','future_queue_schema','declared_earned_field_changes','default_off',
        'dispatch_allowed','hold_reason','root_source_admission','layer_sharded_binding','inner_mlp_replay',
        'centered_attention','fused_attention','two_buffer_prefetch'}|PROFILE_NEW_FIELDS
    require(set(plan)<=set(prior)|PROFILE_NEW_FIELDS|{'root_source_admission'}
        and all(plan[key]==value for key,value in prior.items() if key not in allowed),'Every other math/corpus/objective/raw-cap/checkpoint/moment/budget field exact')
    require(set(plan['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|PROFILE_NEW_FIELDS
        and plan['expected_profile_counts']==dict(productive_updates=6,profiled_rows_by_rank=[False,True,False,False,False,False,False],
            raw_gathers=827,async_gathers=413,private_VJPs=4900,training_protocol_joins=1654),
        'Explicit earned diagnostic fields, original-six counts, profile Adam1 only')
    flags=dict(root_admitted=True,source_review_passed=True)
    require(all(plan[key]==(prior[key] if plan['default_off'] else {**prior[key],**flags}) for key in
        ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch')),
        'Only original binding root opt-in flags')
    if earned is not None:
        require(all(plan[key]==earned[key] for key in ('layer_sharded_binding','inner_mlp_replay','two_buffer_prefetch','raw_resident')),
            'Original admitted adapter/MLP/raw contract exact')
    if review is not None:require(review['combined_profile_prerequisites']==_profile_refs,'Root review pins diagnostic prerequisites')


_complete=seams.change(textwrap.dedent(inspect.getsource(_ready.tp.Runtime.complete)),(
    ("and row['batch_index'] == (step - 1) % 6 and not row['profiled'],",
     "and row['batch_index'] == (step - 1) % 6 and row['profiled'] is (step == 1),"),
    ('no profiler','only explicitly admitted Adam1 diagnostic profiler')))
_complete_ns={**_ready.tp.Runtime.complete.__globals__}
_complete_ns['_CompleteBase']=_ready.tp.Runtime
exec(compile('class _DiagnosticComplete(_CompleteBase):\n'+textwrap.indent(_complete,'    '),__file__+':exact_diagnostic_complete_inverse','exec'),_complete_ns)
require(_complete_ns['_DiagnosticComplete'].complete.__code__.co_freevars==_ready.tp.Runtime.complete.__code__.co_freevars,
    'Preserve original Runtime __class__ closure for zero-argument super')


class ProfileRuntime(_ready.Runtime):
    complete=FunctionType(_complete_ns['_DiagnosticComplete'].complete.__code__,_complete_ns,'complete',closure=_ready.tp.Runtime.complete.__closure__)
    def report(self):
        value=super().report();value['profiling_diagnostic']=True;return value
    def account(self,*args):
        super().account(*args)
        args[1]['measured_loop'].update(profiling_diagnostic=True,comparable_with_unprofiled=False)


def _wrap(registry,obj,name,label,info=None,descriptor=False):
    prior=obj.__dict__[name] if descriptor else getattr(obj,name)
    callback=prior.__func__ if descriptor else prior
    source=inspect.unwrap(callback)
    position=dict(path=source.__code__.co_filename,line=source.__code__.co_firstlineno,
        code_sha256=hashlib.sha256(source.__code__.co_code).hexdigest())
    def observed(*args,**kwargs):
        require(len(registry['calls'])<CALL_CAP,'Bounded scalar profiler calls')
        ordinal=len(registry['calls']);owner=registry['owner']
        props=dict(phase=owner.phase,layer=owner.current_layer,visit=owner.visit_index,generation=owner.generation)
        if info:props.update(info(args,kwargs))
        name_=f'combined/rank{registry["rank"]}/Adam1/{label}/{ordinal}'
        values=[value for value in args if hasattr(value,'shape') and hasattr(value,'dtype')]
        registry['calls'].append(dict(label=name_,source=position,properties=props,
            inputs=[dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device)) for value in values]))
        with registry['torch'].profiler.record_function(name_):return callback(*args,**kwargs)
    replacement=staticmethod(observed) if descriptor else observed
    registry['restores'].append((obj,name,name in obj.__dict__,prior,replacement,descriptor));setattr(obj,name,replacement)


def _spec(args,kwargs):
    spec=next((value for value in args if isinstance(value,dict) and 'stem' in value),None)
    if spec is None and args:spec=getattr(args[0],'spec',None)
    return {} if spec is None else {key:spec[key] for key in ('stem','shape','group_shape','output_slice') if key in spec}


def install(route,plan,policy,torch,arithmetic,repetition,rank):
    require(repetition==1 and rank in range(6) and plan['combined_profile']==profile_configuration(True),'All-rank actual Adam1 only')
    gpu=route.route.worker.base;active=gpu.base.ACTIVE
    require(active['training_ready'] and len(gpu.STRICT_SCOPES)==1,'Full original Scope/MLP/attention ready before observers')
    scope=active['scope'];owner=scope.owner
    props=torch.cuda.get_device_properties(rank)
    require(str(props.uuid).removeprefix('GPU-').lower()==plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower(),
        'Actual physical profiled rank UUID')
    registry=dict(rank=rank,torch=torch,owner=owner,calls=[],restores=[],restored=False,
        GPU_UUID=plan['GPU_UUIDs'][rank],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        device=dict(rank=rank,name=str(props.name),UUID=str(props.uuid),total_memory_bytes=int(props.total_memory),
            torch_version=str(torch.__version__),CUDA_build_version=str(torch.version.cuda)),
        host_clocks_before=dict(monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns()),failures=[],
        raw_PG_identity=id(owner.group),default_FSDP_PG_identity='default six-rank mesh; actual FSDP scope module FQN recorded')
    try:
        _wrap(registry,owner.native,'_native_forward','native_frozen_forward',_spec)
        _wrap(registry,owner,'decode_weight','original_BF16_weight_reconstruction')
        classes={inspect.getclosurevars(module.forward.__func__).nonlocals.get('function') for module,_,_,_ in scope.binding.entries}
        require(len(classes)==1 and len(scope.binding.entries)==410,'Actual shared 410-module private fixed-base VJP')
        _wrap(registry,classes.pop(),'backward','original_fixed_base_input_VJP',_spec,True)
        for name in ('_issue','_retire_current','enter_layer','prefetch_next','check_current_bytes'):
            _wrap(registry,owner,name,'raw_P2P/'+name)
        for name in ('enter','drain_FSDP','sync'):_wrap(registry,scope.protocol,name,'layer_protocol/'+name)
        manual=gpu.STRICT_SCOPES[0];prior=manual.region
        @contextmanager
        def region(phase,window):
            with torch.profiler.record_function(f'combined/rank{rank}/Adam1/centered_attention/{phase}/window{window}'),prior(phase,window):yield
        registry['restores'].append((manual,'region','region' in manual.__dict__,prior,region,False));manual.region=region
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
        for name in ('unshard','wait_for_unshard','_backward_prefetch','post_backward','finalize_backward'):
            _wrap(registry,FSDPParamGroup,name,'default_FSDP/'+name,
                lambda args,kwargs:dict(module_fqn=getattr(args[0],'_module_fqn',None),training_state=str(getattr(args[0],'_training_state',None))))
    except BaseException:
        restore(registry);raise
    return registry


def export(prof,registry,output,rank):
    """Bound native writer; failed exports retain profiler and partial files."""
    restore(registry)
    directory=output/'combined-route-profile'/f'rank{rank}';directory.mkdir(parents=True,exist_ok=False)
    trace=directory/'Adam1.trace.json';ledger=directory/'ledger.json'
    old_limit=resource.getrlimit(resource.RLIMIT_FSIZE);old_handler=signal.getsignal(signal.SIGXFSZ)
    def exceeded(*args):raise OSError('Native profiler trace64MiB cap exceeded')
    try:
        soft=min([TRACE_CAP]+[value for value in old_limit if value>=0])
        signal.signal(signal.SIGXFSZ,exceeded);resource.setrlimit(resource.RLIMIT_FSIZE,(soft,old_limit[1]))
        prof.export_chrome_trace(str(trace))
        require(0<trace.stat().st_size<=TRACE_CAP,'Bounded native trace')
        with trace.open() as stream:content=json.load(stream)
        require(isinstance(content.get('traceEvents'),list),'Complete valid native Chrome trace')
        del content
        payload=dict(schema='fresh_combined_profile_rank_v2',rank=rank,GPU_UUID=registry['GPU_UUID'],boot_id=registry['boot_id'],
            device=registry['device'],calls=registry['calls'],host_clocks_before=registry['host_clocks_before'],
            host_clocks_after=dict(monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns()),
            trace_bytes=trace.stat().st_size,trace_sha256=sha(trace),raw_PG_identity=registry['raw_PG_identity'],
            default_FSDP_PG_identity=registry['default_FSDP_PG_identity'],methods_restored=registry['restored'],
            diagnostic_only=True,comparable_with_unprofiled=False,completed=True,failures=[])
        raw=json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n'
        require(len(raw.encode())<=COMPANION_CAP,'Profiler companion4MiB cap')
        with ledger.open('x') as stream:stream.write(raw)
        require(sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())<=ARTIFACT_CAP,
            'Exact profiler artifact128MiB cap per rank')
    except BaseException as error:
        registry['retained_profiler']=prof;registry['failures'].append(dict(stage='profiler_export',type=type(error).__name__,message=str(error)))
        raise
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE,old_limit);signal.signal(signal.SIGXFSZ,old_handler)


def calibration_source():
    """Future tiny GPU check; header names alone never establish correlation."""
    return '''def calibration(torch,output,rank):
    fixture=torch.ones((32,32),device=torch.device('cuda',rank),dtype=torch.bfloat16)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[{torch.profiler.ProfilerActivity.CPU:CPU_ACTIVITIES},{torch.profiler.ProfilerActivity.CUDA:CUDA_ACTIVITIES}],record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,experimental_config=profile_config(torch)) as prof:
        with torch.profiler.record_function('combined_sparse_calibration'):
            result=fixture.matmul(fixture)
        torch.cuda.synchronize()
    path=output/f'rank{rank}.sparse-calibration.json'
    retained_calibration[rank]=prof
    require(not path.exists(),'Append-only sparse calibration')
    old=resource.getrlimit(resource.RLIMIT_FSIZE);old_handler=signal.getsignal(signal.SIGXFSZ)
    def exceeded(*args):raise OSError('Sparse calibration256KiB cap exceeded')
    try:
        signal.signal(signal.SIGXFSZ,exceeded)
        resource.setrlimit(resource.RLIMIT_FSIZE,(min([256*1024]+[v for v in old if v>=0]),old[1]))
        prof.export_chrome_trace(str(path))
    except BaseException:
        retained_calibration[rank]=prof
        raise
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE,old);signal.signal(signal.SIGXFSZ,old_handler)
    require(0<path.stat().st_size<=256*1024,'Tiny calibration256KiB cap')
    with path.open() as stream:trace=json.load(stream)
    events=trace['traceEvents']
    require(any(e.get('cat')=='kernel' for e in events),'Actual CUDA kernel captured')
    require(any(e.get('name')=='combined_sparse_calibration' and e.get('cat')=='user_annotation' for e in events),'Actual selected CPU annotation captured')
    require(any(e.get('name')=='combined_sparse_calibration' and e.get('cat')=='gpu_user_annotation' for e in events),'Actual source-correlated GPU annotation required; otherwise sparse causal attribution held')
    del result,fixture
    retained_calibration.pop(rank)
    return dict(passed=True,rank=rank,trace_bytes=path.stat().st_size,scope='Tiny fixture outside warm/reset and productive accounting; correlation support only, no performance/quality qualification')
'''


def _profile_build_route(plan,output):
    validate_profile_transition(plan)
    calibration_ns=dict(CPU_ACTIVITIES=_v1.CPU_ACTIVITIES,CUDA_ACTIVITIES=_v1.CUDA_ACTIVITIES,
        profile_config=_v1.profile_config,require=require,resource=resource,signal=signal,json=json,retained_calibration={})
    exec(compile(calibration_source(),__file__+':future_sparse_calibration','exec'),calibration_ns)
    class BoundRuntime(ProfileRuntime):
        def ready(self,uuids,rank):
            super().ready(uuids,rank)
            value=calibration_ns['calibration'](self.torch,output,rank)
            write(output/f'rank{rank}.sparse-calibration-ledger.json',value)
    namespace={**_ready.build_route.__globals__,'Runtime':BoundRuntime,'ENTRY':ENTRY,'AP':AP,'PREP':PREP,'admission':admission}
    route=FunctionType(_ready.build_route.__code__,namespace,'build_route')(plan,output)
    tensor_before=route.namespace['training_source']
    route.namespace['training_source']=lambda source,mode:_v1.complete_update_source(tensor_before(source,mode),_ready)[0]
    callbacks=dict(_profile_install=lambda policy,torch,arithmetic,repetition,rank:install(route,plan,policy,torch,arithmetic,repetition,rank),
        _profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context,_profile_config=_v1.profile_config)
    for name,target in (('raw_outer_source','globals_'),('route_main_source','namespace')):
        before=route.namespace[name]
        anchor=target+'.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        def renderer(source,before=before,anchor=anchor,target=target):
            return seams.change(before(source),((anchor,anchor+'\n    '+target+'.update('+','.join(key+'='+key for key in callbacks)+')'),))
        route.namespace[name]=renderer
    route.namespace.update(callbacks)
    route.run=FunctionType(route.route.run.__code__,route.namespace,'run')
    route.profile_install=callbacks['_profile_install'];route.profile_calibration_namespace=calibration_ns
    return route


_source=_ready._ready_source
_main=next(node for node in ast.parse(_source).body if isinstance(node,ast.If) and ast.unparse(node.test)=="__name__ == '__main__'")
_main_source=''.join(_source.splitlines(keepends=True)[_main.lineno-1:_main.end_lineno])
_build=next(node for node in ast.parse(_source).body if isinstance(node,ast.FunctionDef) and node.name=='build_route')
_build_source=''.join(_source.splitlines(keepends=True)[_build.lineno-1:_build.end_lineno])
_source=seams.change(_source,(
    ("PREFIX = '"+OLD+"'","PREFIX = '"+PREFIX+"'"),
    ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v2.json'"),
    ("f'admitted-{mode}-v4.json'","f'admitted-{mode}-v2.json'"),
    ("PREFIX + 'controller-v4.py'","PREFIX + 'controller-v2.py'"),
    ("for mode in ('integration', 'sustained')","for mode in ('integration',)"),
    ("'checkpoint_identity', 'checkpoint_mount_prerequisites'))","'checkpoint_identity', 'checkpoint_mount_prerequisites', 'combined_profile', 'combined_profile_prerequisites', 'expected_profile_counts'))"),
    (_build_source,'build_route=_profile_build_route\n'),
    ("'centered_attention', 'fused_attention', 'two_buffer_prefetch'}","'centered_attention', 'fused_attention', 'two_buffer_prefetch', 'combined_profile'}"),
    ('"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\'):"',
     '"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\', \'combined_profile\'):"'),
    ("    refs = plan['combined_actual_prerequisites']","    validate_profile_transition(plan,earned,review)\n    refs = plan['combined_actual_prerequisites']"),
    (_main_source,'# Actual original main is deferred until every diagnostic definition is installed.\n')))
exec(compile(_source,__file__+':complete_Ready_V4_diagnostic_inverse','exec'),globals())


if __name__=='__main__':
    exec(compile(_main_source,__file__+':original_physical_main_last','exec'),globals())
