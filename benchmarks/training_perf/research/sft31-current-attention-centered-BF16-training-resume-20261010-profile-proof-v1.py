"""Focused actual manual-hook, namespace, complete-controller scalar proof."""
import ast,builtins,copy,dis,hashlib,importlib.util,inspect,io,json,os,resource,signal,sys,time
from contextlib import contextmanager,redirect_stdout
from pathlib import Path
from types import MethodType,SimpleNamespace as NS
H=Path(__file__).resolve().parent;P='sft31-current-attention-centered-BF16-training-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def run():
    began=time.monotonic();checks={};pins={};logical=0
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(90)
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks[name]=True
    def pin(path):
        nonlocal logical
        path=Path(path);b=path.read_bytes();logical+=len(b);assert logical<=32*2**20
        ref=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());pins[str(path)]=ref;return ref
    def reject(name,action):
        try:action()
        except ValueError:check(name,True);return
        raise AssertionError(name)
    check('CPU46_math1_emptyCUDA',os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('OMP_NUM_THREADS')=='1')
    sys.path.insert(0,str(H));w=load(H/(P+'profile-worker-v1.py'),'actual_manual_profile_worker');c=load(H/(P+'profile-controller-v1.py'),'actual_manual_profile_controller')
    earned=json.loads(w.current.AP.read_text());raw=Path(earned['selected_worker_snapshot']).read_text();original=w.current.training_source(raw,'candidate');body=w.training_source(raw,'candidate')
    inverse=w.validation_inverse(w.helpers()['inverse_source'](body.replace('record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)','record_shapes=args.profile_shapes)',1)))
    check('Whole_main_inverse_to_actual_original6_d773',inverse==original and hashlib.sha256(original.encode()).hexdigest()=='d773a7ab1e7c8071e510cda044f2a7e8a3f1afc356978c0efc80365510dcc141')
    inverse=c.controller_source()
    for a,b in reversed(c.SEAMS):assert inverse.count(b)==1;inverse=inverse.replace(b,a,1)
    check('Whole_controller_inverse_only_namespace_diagnostic_and_2GiB_caps',inverse==c.ancestor.controller_source())
    inv=json.loads((H/(P+'profile-worker-source-inverse-v1.json')).read_text());source=Path(w.__file__).read_text();inverse=source
    for a,b in reversed(inv['seams']):assert inverse.count(b)==1;inverse=inverse.replace(b,a,1)
    check('Whole_worker_inverse_to_retained_profile_with_checked_manual_seams',hashlib.sha256(inverse.encode()).hexdigest()==inv['prior']['sha256'])
    check('Actual_run_lease_NEW_AP_namespace',w._rank_run.__code__ is w.current.run.__code__ and w.queued_leases.__code__ is w.current.queued_leases.__code__ and w._rank_run.__globals__ is w.queued_leases.__globals__ and w._rank_run.__globals__['AP']==w.AP and w._rank_run.__globals__['admission'] is w.admission)
    check('Actual_controller_same_code_new_globals',c.run.__code__ is c.ancestor.run.__code__ and c.run.__globals__['AP']==w.AP and c.run.__globals__['worker'] is c.worker and c.worker.AP==w.AP and c.run.__globals__['controller_source'] is c.controller_source)
    for module in (w,c):
        argv=sys.argv;sys.argv=[module.__file__]
        try:
            with redirect_stdout(io.StringIO()) as captured:module.main()
            check('Actual_defaultoff_'+Path(module.__file__).name,json.loads(captured.getvalue())==dict(default_off=True,framework_imports=0,GPU_calls=0))
        finally:sys.argv=argv
    complete=next(n for n in ast.walk(ast.parse(body)) if isinstance(n,ast.With) and any('SFT31/complete_update' in ast.unparse(i) for i in n.items))
    text=ast.unparse(complete)
    check('Complete_scope_backward_clip_norm_collective_Adam_final_sync',all(k in text for k in ('loss.backward()','optimizer.step()','dist.all_reduce(norm_squared)','dist.barrier()','torch.cuda.synchronize()','stop = energy.snapshot()')))
    check('Rank2_update1_only_no_shape_memory_stack_capture_export_outside',"profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)" in body and 'record_shapes=False,profile_memory=False,with_flops=False,with_stack=False' in body and '_profile_export' not in text)
    check('No_new_device_syncs_whole_inverse',body.count('torch.cuda.synchronize()')==original.count('torch.cuda.synchronize()'))
    mainroute=w.route_main_source(inspect.getsource(w.original.load_prior().main));outerroute=w.raw_outer_source(inspect.getsource(w.original.run))
    check('Actual_main_outer_CALLBACK_profile_globals_bound','namespace.update(_profile_install=_profile_install' in mainroute and 'globals_.update(_profile_install=install' in outerroute)
    # Exact current manual Owner: actual region and flag restoration, math functions scalar stand-ins.
    i=load(w.current.INSTALLER,'actual_original6_owner');state=NS(det=False,warn=False);matmul=NS(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)
    class Function:pass
    class Tensor:pass
    class Linear:pass
    torch=NS(are_deterministic_algorithms_enabled=lambda:state.det,is_deterministic_algorithms_warn_only_enabled=lambda:state.warn,
      use_deterministic_algorithms=lambda value,warn_only=False:(setattr(state,'det',value),setattr(state,'warn',warn_only)),backends=NS(cuda=NS(matmul=matmul)),
      autograd=NS(Function=Function,function=NS(once_differentiable=lambda fn:fn)),nn=NS(Linear=Linear),Tensor=Tensor,is_grad_enabled=lambda:True)
    labels=[]
    @contextmanager
    def record(label):labels.append(label);yield
    torch.profiler=NS(record_function=record);torch._C=NS(_get_deterministic_fill_uninitialized_memory=lambda:True)
    native_attn=NS(NAME='native',tiled_attention_forward=lambda *a:None,_ReleasedInputsBackward=NS(backward=lambda *a:None))
    class Registry(dict):
        def register(self,name,value):self[name]=value
    env=os.environ.get('CUBLAS_WORKSPACE_CONFIG');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    owner=i.build(native_attn,torch,Registry(native=native_attn.tiled_attention_forward),2,'candidate',root_admitted=True)
    for phase,kinds in [('forward',[1024]*100+[None]*20),('backward',[1024]*50+[None]*10)]:
        for window in kinds:
            with owner.region(phase,window):pass
    owner.set_step(1,0,i.BATCH_SHA[0],'a'*64,417)
    owner.core.forward=lambda x:x+1;owner.core.vjp=lambda x:x+2
    class RecomputedMLP:
        def forward(self,x):return x+3
    mlps=[RecomputedMLP() for _ in range(60)];policy=NS(text_model=NS(layers=[NS(mlp=m) for m in mlps]),named_modules=lambda:[(f'text_model.layers.{j}.mlp',m) for j,m in enumerate(mlps)])
    native=NS(_cpu_input_layout=lambda *a:None,_native_prepared=lambda *a:None,_native_forward=lambda *a:None)
    class FSDPParamGroup:
        def unshard(self):pass
        def wait_for_unshard(self):pass
        def _backward_prefetch(self):pass
    rawowner=NS(decode_weight=lambda *a:3)
    def frozen_backward(ctx,gradient):return rawowner.decode_weight()+gradient
    frozen=type('OwnerFixedBase',(),{'backward':staticmethod(frozen_backward)})
    def make_forward(function):
        def forward(self,*args):return function
        return forward
    module=NS();module.forward=MethodType(make_forward(frozen),module)
    protocol=NS(enter=lambda index:index,drain_FSDP=lambda:None,sync=lambda:None)
    active=w.current.worker.worker.ACTIVE;active.clear();active.update(training_ready=True,scope=NS(owner=rawowner,protocol=protocol,binding=NS(entries=[(module,None,None,None)]*410)))
    strict=w.current.raw.STRICT_SCOPES;strict.append(owner)
    original_import=builtins.__import__;late_failure=False
    def imports(name,*args,**kwargs):
        if name=='qat_recomputed_mlp_policy_v1':return NS(RecomputedMLP=RecomputedMLP)
        if name=='qat_actor_native_marlin_linear_v4':return native
        if name=='torch.distributed.fsdp._fully_shard._fsdp_param_group':
            if late_failure:raise ImportError('scalar late retained FSDP import failure')
            return NS(FSDPParamGroup=FSDPParamGroup)
        return original_import(name,*args,**kwargs)
    originals=(owner.core.forward,owner.core.vjp,rawowner.decode_weight,protocol.enter,frozen.__dict__['backward'],mlps[0].forward.__func__)
    arithmetic=NS(phase='forward');builtins.__import__=imports
    try:
        reg=w.install(policy,torch,arithmetic,1,2)
        with w.observer_context(reg):
            for window in [1024]*100+[None]*20:
                with owner.region('forward',window):assert owner.core.forward(4)==5
            arithmetic.phase='backward'
            for window in [1024]*50+[None]*10:
                with owner.region('backward',window):assert owner.core.vjp(4)==6
            check('Actual_manual_owned_hooks_return_scalars_under_real_regions',frozen.backward(NS(spec={'stem':'actual.scalar.stem'}),4)==7)
            protocol.enter(0);protocol.drain_FSDP();protocol.sync();mlps[0].forward(2)
        check('Actual_profile120FW60VJP_and_restoration',reg['manual_call_counts']==dict(forward=120,backward=60) and reg['owned_restored'] and reg['restored'])
        check('Actual_readonly_fill_getter_before_manual_phases_after_restore',all(reg['fill_policy'][k] is True for k in ('before_profile','first_manual_forward','first_manual_backward','after_restore')) and reg['fill_policy']['policy_mutated_by_observer'] is False)
        old_export=w.helpers()['export'];w.helpers()['export']=lambda *a:None
        try:
            w.export(None,reg,H,2);check('Actual_export_count_guard_passes',True)
            reg['manual_call_counts']['forward']=0;reject('Missed_manual_alias_export_rejected',lambda:w.export(None,reg,H,2));reg['manual_call_counts']['forward']=120
        finally:w.helpers()['export']=old_export
        check('No_scalar_tensor_shape_stride_capture',all(x['input_metadata']==[] for x in reg['module_calls']))
        late_failure=True
        try:w.install(policy,torch,arithmetic,1,2)
        except ImportError as e:check('Late_actual_retained_install_failure_primary_preserved',str(e)=='scalar late retained FSDP import failure')
        else:raise AssertionError('Missing late installer failure')
        check('All_actual_private_and_retained_hooks_restore_on_partial_failure',(owner.core.forward,owner.core.vjp,rawowner.decode_weight,protocol.enter,frozen.__dict__['backward'],mlps[0].forward.__func__)==originals)
    finally:
        builtins.__import__=original_import;strict.clear();active.clear()
        owner.finish(False)
        if env is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:os.environ['CUBLAS_WORKSPACE_CONFIG']=env
    check('Source_labels_manual_decode_VJP_layer',all(any(tag in label for label in labels) for tag in ('manual_centered/forward','manual_centered/backward','frozen_BF16_reconstruction','frozen_BF16_input_VJP','layer_protocol/drain_FSDP')))
    # Full real compiled controller with virtual filesystem, process, NVML, checkpoint and lease stand-ins.
    files={};writes=[];stops=[];commands=[]
    class VPath:
        def __init__(self,p):self.p=str(p)
        def __truediv__(self,n):return VPath(self.p+'/'+str(n))
        def __str__(self):return self.p
        def __eq__(self,o):return str(self)==str(o)
        def __hash__(self):return hash(self.p)
        @property
        def parent(self):return VPath(self.p.rsplit('/',1)[0])
        @property
        def name(self):return self.p.rsplit('/',1)[-1]
        def mkdir(self,**kwargs):pass
        def exists(self):return self.p in files
        def is_file(self):return self.exists()
        def stat(self):return NS(st_size=len(json.dumps(files.get(self.p,{}))))
        def rglob(self,*a):return [VPath(p) for p in files if p.startswith(self.p+'/')]
        def glob(self,*a):return []
        def open(self,*a):return io.StringIO()
    root=VPath('/virtual/source-proof');out=root/'benchmarks/results/training_perf/gpu_queue/jobs'/earned['job_label']/'worker'
    plan=copy.deepcopy(earned);plan['worker_arguments_by_arm']['candidate']+=w.PROFILE_ARGS
    plan['job_label']='sft31_current_centered_BF16_attention_original6_profile_rank2_resume_20261010_v1';out=root/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label']/'worker'
    fake_ap=VPath(str(w.AP));manifest=dict(source_sha256={**plan['source_sha256'],str(fake_ap):'scalarAP'},kind='diagnostic',diagnostic_timing=True,gpus=list(range(6)),cpu_threads=24,worker_threads=4,max_ram_gib=180,timeout_seconds=300,max_gpu_memory_mib=plan['budget']['GPU_memory_MiB'])
    files[str(out.parent/'job.json')]=manifest;files[str(out.parent/'launch.json')]=dict(pid=os.getpid(),command=[str(root/'benchmarks/.venv/bin/python'),str(Path(c.__file__).resolve()),'--run','--plan',str(fake_ap),'--output',str(out)],job_sha256='scalarMF',source_sha256=manifest['source_sha256'])
    actual_root=w.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/earned['job_label']/'worker/candidate'
    attention=[json.loads((actual_root/f'centered-attention-original6-backward-rank{r}.json').read_text()) for r in range(6)]
    class Process:
        pid=424242;returncode=0;polls=0
        def poll(self):self.polls+=1;return None if self.polls==1 else 0
    def popen(command,**kwargs):
        commands.append(command)
        for r,record in enumerate(attention):files[str(out/'candidate'/f'centered-attention-original6-backward-rank{r}.json')]=record;files[str(out/'candidate'/f'packed-retention-rank{r}.json')]={}
        files[str(out/'candidate'/'adapters.full.safetensors')]={'virtual_presence_only':True}
        return Process()
    snapshot=dict(active_lab_jobs=[],gpus=[dict(owners=[],memory_mib=0) for _ in range(6)])
    lifetime=NS(UUIDS=plan['GPU_UUIDs'],inherited_leases=lambda *a:{i:100+i for i in range(6)},child_caps=lambda *a:None,
     stop_rank_groups=lambda *a:stops.append('ranks'),stop=lambda *a:stops.append('process'),process_usage=lambda *a:(0,0),descendant=lambda *a:True)
    class Board:
        def __init__(self,*a):pass
        def snapshot(self):return 0
        def interval(self,*a):return dict(seconds=1,joules=1)
    def ctrlimports(name,*a,**kw):
        if name=='pm_sft_controller_v1':return lifetime
        if name=='gpu_queue':return NS(LAB=object(),sample=lambda *a:snapshot)
        if name=='energy':return NS(BoardEnergy=Board)
        return original_import(name,*a,**kw)
    namespace={**c.ancestor.run.__globals__,**vars(c)}
    # Inherit the real stdlib symbols from the actual controller's original scope.
    namespace.update(vars(c.prior.prior.prior.prior.prior.prior.grouped.original));namespace.update(ROOT=root,HERE=VPath(str(H)),AP=fake_ap,__file__=str(Path(c.__file__)),
      admission=lambda p:plan,read=lambda p:files[str(p)],sha=lambda p:'scalarAP' if str(p)==str(fake_ap) else 'scalarMF',
      write=lambda p,d:(files.__setitem__(str(p),d),writes.append(str(p))),condition_checkpoint=lambda p:dict(scope='stand-in'),subprocess=NS(Popen=popen,STDOUT=0),time=NS(monotonic=time.monotonic,sleep=lambda *a:None))
    saved_affinity=os.sched_getaffinity;saved_env=os.environ.get('CUDA_VISIBLE_DEVICES');saved_import=builtins.__import__
    os.sched_getaffinity=lambda *a:set(range(24));os.environ['CUDA_VISIBLE_DEVICES']=','.join(plan['GPU_UUIDs']);builtins.__import__=ctrlimports
    try:
        exec(compile(c.controller_source(),str(c.__file__)+':actual_virtual_controller','exec'),namespace);namespace['controller'](out)
    finally:os.sched_getaffinity=saved_affinity;builtins.__import__=saved_import;os.environ['CUDA_VISIBLE_DEVICES']=saved_env
    check('Real_compiled_controller_with_standins_full_path',files[str(out/'result.json')]['productive_Adam_updates']==6 and files[str(out/'result.json')]['rank2_complete_update_profile'] is True and len(commands)==1)
    check('Actual_controller_NEW_worker_AP_argv_and_cleanup',commands[0][4]==str(H/(P+'profile-worker-v1.py')) and commands[0][7]==str(fake_ap) and stops.count('ranks')==2 and stops.count('process')==1)
    for name,fn in [('run',w._rank_run),('lease',w.queued_leases),('manual_install',w.install),('controller',namespace['controller']),('retained_restore',w.helpers()['restore'])]:
        missing={i.argval for i in dis.get_instructions(fn) if i.opname=='LOAD_GLOBAL'}-set(fn.__globals__)-set(vars(builtins));check('Used_globals_'+name,not missing)
    # Execute the actual new AP guard/schema with hash/pristine-I/O stand-ins only.
    runtime_path=H/(P+'runtime-readout-original6-v1.json');runtime=json.loads(runtime_path.read_text());runtime_ref=pin(runtime_path)
    prep=copy.deepcopy(earned);prep.pop('root_source_admission');prep.update(default_off=True,dispatch_allowed=False)
    prep['job_label']=plan['job_label'];prep['worker_arguments_by_arm']['candidate']+=w.PROFILE_ARGS
    prep['resource_proposal']['artifact_cap_GiB']=2
    prep['profile']=dict(trace_cap_bytes=1024*2**20,artifact_cap_bytes=2*2**30,companion_cap_bytes=8*2**20,owned_call_cap=16384,previous_original6_runtime=runtime_ref,independent_original6_finite_required_for_this_diagnostic=False)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention'):prep[key].update(root_admitted=False,source_review_passed=False)
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention'):plan[key].update(root_admitted=True,source_review_passed=True)
    review=dict(path=str(H/(P+'future-profile-root-review.json')),bytes=1,sha256='e'*64,source_review_passed=True,all_qualification_held=True,previous_original6_runtime=runtime_ref,
      reviewed_source_sha256={str(p):pin(p)['sha256'] for p in (w.ENTRY,H/(P+'profile-controller-v1.py'),Path(w.current.__file__))})
    plan['root_source_admission']=review;plan['source_sha256']={**prep['source_sha256'],str(w.PREP):'d'*64,review['path']:review['sha256']}
    digests={**plan['source_sha256'],**review['reviewed_source_sha256']}
    saved_read,saved_sha,saved_admission,saved_pin=w.read,w.sha,w.current.admission,w.current.base.pinned
    w.read=lambda p:prep if Path(p)==w.PREP else plan;w.sha=lambda p:digests[str(p)]
    w.current.admission=lambda p:earned;w.current.base.pinned=lambda r,label:runtime if r==runtime_ref else {}
    try:
        check('Actual_new_AP_schema_runtime_prerequisite_and_2GiB_exception',w.admission(w.AP) is plan)
        plan['resource_proposal']['CPU_threads']=25;reject('Altered_CPU_resource_rejected',lambda:w.admission(w.AP));plan['resource_proposal']['CPU_threads']=24
        plan['worker_arguments_by_arm']['candidate'].append('--profile-shapes');reject('Altered_profile_argv_rejected',lambda:w.admission(w.AP));plan['worker_arguments_by_arm']['candidate'].pop()
        runtime['qualification']['pilot']=True;reject('Numerical_quality_inheritance_rejected',lambda:w.admission(w.AP));runtime['qualification']['pilot']=False
    finally:w.read,w.sha,w.current.admission,w.current.base.pinned=saved_read,saved_sha,saved_admission,saved_pin
    check('No_framework_GPU_tensor_trace_payload',not set(sys.modules)&{'torch','triton','numpy','transformers','safetensors'})
    for path in [Path(w.__file__),Path(c.__file__),Path(earned['selected_worker_snapshot']),w.current.AP,H/(P+'profile-worker-source-inverse-v1.json'),H/(P+'runtime-readout-original6-v1.json')]:pin(path)
    return dict(schema='centered_original6_rank2_complete_profile_source_scalar_proof_v1',passed=True,checks_count=len(checks),checks=checks,
      CPU_seconds=time.monotonic()-began,logical_named_source_metadata_bytes=logical,source_pins=list(pins.values()),
      rendered_training_source_sha256=hashlib.sha256(body.encode()).hexdigest(),unprofiled_source_sha256=hashlib.sha256(original.encode()).hexdigest(),
      controller_source_sha256=hashlib.sha256(c.controller_source().encode()).hexdigest(),actual_full_compiled_controller_standin_executed=True,
      actual_owned_manual_hook_and_real_flag_region_executed=True,actual_NEW_AP_admission_executed=False,old_source_suites_replayed=False,
      tensor_reference_trace_payload_bytes=0,framework_imports=0,GPU_calls=0,all_qualification_held=True,
      standins=['CUDA/manual mm operands and result math','fake torch/native/FSDP modules for actual retained install','virtual files/no tensor bytes','controller Popen/NVML/leases/checkpoint/allocation monitoring; no physical work'],
      reused_original6_source_proof=json.loads((H/(P+'proof-original6-v1.json')).read_text())['checks_count'])


if __name__=='__main__':
    result=run();output=H/(P+'profile-proof-v1.json')
    with output.open('x') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('passed','checks_count','CPU_seconds','logical_named_source_metadata_bytes')}));signal.alarm(0)
