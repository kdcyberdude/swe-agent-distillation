"""Bounded stdlib source proof; no framework, actor, kernel or GPU execution."""
import argparse
import ast
import builtins
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType, ModuleType, SimpleNamespace as S
from contextlib import redirect_stdout

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-private-expand-actor-resume-20261011-'
ROOT=HERE.parents[2]
LIMIT=64*2**20
READS={}
TOTAL=0
GATES=[]
NEGATIVES=[]


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):
    global TOTAL
    path=Path(path);size=path.stat().st_size
    require(size<=16*2**20 and TOTAL+size<=LIMIT,'Declared source/metadata limit')
    raw=path.read_bytes();TOTAL+=len(raw)
    READS[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return raw


def load(path):
    raw=read(path);m=ModuleType('_source_'+Path(path).stem);m.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(m));return m


def fail(label,callback):
    try:callback()
    except (ValueError,KeyError,AssertionError,AttributeError,RuntimeError) as e:
        NEGATIVES.append(dict(label=label,error=type(e).__name__,message=str(e)));return
    raise AssertionError('Negative admitted: '+label)


def entry_default_off(path):
    raw=read(path);old=sys.argv;sys.argv=[str(path)]
    try:
        with redirect_stdout(io.StringIO()) as output:exec(compile(raw,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
        return json.loads(output.getvalue())
    finally:sys.argv=old


def constructor_chain(binding,gpu_worker_source):
    tree=ast.parse(gpu_worker_source)
    method=next(n for cls in tree.body if isinstance(cls,ast.ClassDef) and cls.name=='Worker'
        for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='init_device')
    original_import=builtins.__import__
    def case(enabled,ctor_failure=False):
        events=[]
        class Runner:
            def __init__(self,config,device):
                events.extend(['classic_constructor','profile_cudagraph_memory_collaborator','capture_model_collaborator'])
                if ctor_failure:raise RuntimeError('strict constructor collaborator failure')
        original_ctor=Runner.__init__;installed=[]
        original_install=binding.install
        def install(native,punica,**kw):
            require(kw==dict(enabled=True,capability=(12,0)),'Actual arm install argument contract')
            events.append('immutable_install_collaborator');record=dict(status='installed',library=object())
            installed.append(record);return record
        binding.install=install
        def capability():
            require('set_device_index' in events and 'distributed_init' in events,'Capability only after actual source device/distributed initialization')
            events.append('post_device_capability');return (12,0)
        def imports(name,*args,**kwargs):
            if name=='vllm.v1.worker.gpu_model_runner':return S(GPUModelRunner=Runner)
            raise AssertionError('Unexpected installed init_device import: '+name)
        torch=S(device=lambda d:d,accelerator=S(device_count=lambda:1,
            set_device_index=lambda d:events.append('set_device_index'),empty_cache=lambda:events.append('empty_cache')))
        ns=dict(instrument=lambda **kw:lambda fn:fn,torch=torch,os=S(environ={}),current_platform=S(logical_device_id_to_visible_device_id=lambda i:i,
            check_if_supports_dtype=lambda d:None,dist_backend='nccl'),
            init_worker_distributed_environment=lambda *a:events.append('distributed_init'),set_random_seed=lambda s:events.append('seed'),
            gc=S(collect=lambda:None),MemorySnapshot=lambda **kw:S(),request_memory=lambda *a:1,
            logger=S(debug=lambda *a:None,info_once=lambda *a:None),format_gib=lambda n:n,
            init_workspace_manager=lambda *a:events.append('workspace_init'),_num_workspace_lanes=lambda *a:1,
            report_usage_stats=lambda c:events.append('usage'),__builtins__={**vars(builtins),'__import__':imports})
        exec(compile(ast.Module(body=[method],type_ignores=[]),'installed_gpu_worker_init_device_exact_AST','exec'),ns)
        parallel=S(distributed_executor_backend='mp',data_parallel_backend='mp',nnodes_within_dp=1,data_parallel_rank_local=0,
            data_parallel_index=0,pipeline_parallel_size=1,tensor_parallel_size=1,assigned_physical_gpu_ids=None,enable_dbo=False)
        obj=S(device_config=S(device_type='cuda'),parallel_config=parallel,local_rank=0,model_config=S(dtype='bf16',seed=731731),
            vllm_config=S(parallel_config=parallel,is_mm_encoder_only=False),rank=0,distributed_init_method='ram://',
            use_v2_model_runner=False,cache_config=S())
        try:
            result=binding.arm_before_capture(Runner,object(),object(),enabled=enabled,capability_read=capability)
            require(result is (original_ctor if enabled else None),'Arm return/default-off')
            if ctor_failure:fail('actual_init_device_ctor_failure',lambda:ns['init_device'](obj))
            else:ns['init_device'](obj)
            require(Runner.__init__ is original_ctor,'Frozen arm restores original constructor even failure')
            if enabled:
                require(events.index('distributed_init')<events.index('post_device_capability')<events.index('immutable_install_collaborator')
                    <events.index('classic_constructor')<events.index('profile_cudagraph_memory_collaborator')<events.index('capture_model_collaborator'),
                    'Actual installed init_device ordering plus strict constructor collaborators')
                require(len(installed)==1 and installed[0]['library'] is not None,'Lifetime record retained')
                if not ctor_failure:require(obj.model_runner._e2b_expand_binding is installed[0],'Runner stores actual arm result')
            else:require(not installed and 'post_device_capability' not in events,'Native control never arms/registers')
            return events
        finally:binding.install=original_install
    result=dict(candidate=case(True),native=case(False),failure=case(True,True))
    fail('candidate_capability_reader_required',lambda:binding.arm_before_capture(type('Runner',(),{}),None,None,enabled=True))
    return result


def root_gate(worker,original,retained):
    records={}
    def record(name,value):
        raw=json.dumps(value,sort_keys=True).encode();path=str(HERE/(PREFIX+'RAM-'+name+'.json'));records[path]=raw
        return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    original_ref=record('original',original)
    current=copy.deepcopy(original);current['graphics_session']={**original['graphics_session'],'boot_id':'current-ram-boot','pid':12345}
    for checkpoint in (current['checkpoint_identity'],current['actor']['checkpoint_identity']):checkpoint['stat'][0]=66307
    current_ref=record('current',current)
    prep=dict(source_sha256={str(HERE/(PREFIX+'runtime-v1.py')):READS[str(HERE/(PREFIX+'runtime-v1.py'))]['sha256']},
        retained_original_packet=original_ref,retained_graph_plan={k:retained[k] for k in ('actual_eight_request_readout','retained_HTTP_request','retained_tokenize')})
    prep_raw=json.dumps(prep,sort_keys=True).encode();records[str(worker.PREPARATION)]=prep_raw
    prep_ref=dict(path=str(worker.PREPARATION),bytes=len(prep_raw),sha256=hashlib.sha256(prep_raw).hexdigest())
    authority=dict(schema='e2b_private_expand_current_boot_root_authority_v1',root_authorized_once=True,source_review_passed=True,
        boot_id='current-ram-boot',source_preparation=prep_ref,actor_packet=current_ref,graphics_session=current['graphics_session'],
        current_checkpoint_and_adapter_authority_complete=True,current_GPU0_lease_and_owner_admission_complete=True,allowed_external_owners=[],
        checkpoint_identity=current['checkpoint_identity'],full_checkpoint_sha256=current['full_checkpoint_sha256'],
        adapter=dict(path=current['initial_adapter']['path'],sha256=current['identity']['adapter_sha256']),software_source_sha256=prep['source_sha256'])
    authority_ref=record('authority',authority)
    plan=dict(schema='e2b_private_registered_expand_actor_pair_plan_v1',dispatch_admitted=True,default_off=False,arms=['native','candidate'],
        source_preparation=prep_ref,gpus=[0],current_root_authority=authority_ref,original_eight_request_packet=current_ref,
        graphics_session=current['graphics_session'],allowed_external_owners=[],source_sha256={**prep['source_sha256'],str(worker.PREPARATION):prep_ref['sha256']},**prep['retained_graph_plan'])
    class RAMPath:
        def __init__(self,p):self.p=Path(p)
        def __str__(self):return str(self.p)
        def __eq__(self,o):return str(self)==str(o)
        def is_absolute(self):return self.p.is_absolute()
        def resolve(self):return self
        def is_symlink(self):return False
        def stat(self):return S(st_size=len(records[str(self)]) if str(self) in records else self.p.stat().st_size)
        def read_bytes(self):return records[str(self)] if str(self) in records else read(self.p)
        def read_text(self):
            require(str(self)=='/proc/sys/kernel/random/boot_id','Only explicit boot metadata backend');return 'current-ram-boot'
    meta=FunctionType(worker.metadata.__code__,{**worker.metadata.__globals__,'Path':RAMPath})
    gate=FunctionType(worker.current_gate.__code__,{**worker.current_gate.__globals__,'metadata':meta,'Path':RAMPath,
        'os':S(environ={'CUDA_VISIBLE_DEVICES':worker.UUID})})
    require(gate(plan,prep,prep_ref)=='current-ram-boot','Actual current-root gate with SHA-checked RAM metadata')
    for key in ('root_authorized_once','source_review_passed','current_checkpoint_and_adapter_authority_complete','current_GPU0_lease_and_owner_admission_complete'):
        bad=copy.deepcopy(authority);bad[key]=False;bad_plan=copy.deepcopy(plan);bad_plan['current_root_authority']=record('bad-'+key,bad)
        fail('root_'+key,lambda p=bad_plan:gate(p,prep,prep_ref))
    bad=copy.deepcopy(authority);bad['boot_id']='historical';bad_plan=copy.deepcopy(plan);bad_plan['current_root_authority']=record('historical',bad)
    fail('historical_boot_authority',lambda:gate(bad_plan,prep,prep_ref))
    for key in ('checkpoint_identity','full_checkpoint_sha256','adapter','software_source_sha256','allowed_external_owners'):
        bad=copy.deepcopy(authority);bad[key]=None;bad_plan=copy.deepcopy(plan);bad_plan['current_root_authority']=record('wrong-'+key,bad)
        fail('wrong_current_authority_'+key,lambda p=bad_plan:gate(p,prep,prep_ref))
    for key in ('seeds','rollout_budget','actor_overrides','identity','initial_adapter','actor_extra_environment','source_sha256'):
        bad=copy.deepcopy(current)
        if key=='seeds':bad[key][0]+=1
        elif key=='actor_overrides':bad[key].append('--unsafe')
        elif key=='actor_extra_environment':bad[key]['VLLM_USE_V2_MODEL_RUNNER']='1'
        else:bad[key]={**bad[key],'unearned':True}
        fail('packet_unearned_'+key,lambda b=bad:worker.packet_rebind(b,original))
    for key in ('actual_eight_request_readout','retained_HTTP_request','retained_tokenize'):
        bad=copy.deepcopy(plan);bad[key]={'path':'/wrong','sha256':'0'*64};fail('retained_'+key,lambda b=bad:gate(b,prep,prep_ref))
    bad=copy.deepcopy(plan);bad['source_sha256'].pop(str(worker.PREPARATION));fail('missing_preparation_pin',lambda:gate(bad,prep,prep_ref))
    return dict(records=len(records),actual_class_code=True,backend='strict serialized SHA/size checked RAM metadata and actual owned source',
        source_archive_model_reads=0,source_plan_future_root_authority_held=True)


def owner_controls(worker):
    plan=dict(graphics_session=None,allowed_external_owners=[],current_root_boot_id='current-ram-boot')
    empty={'gpus':[{'owners':[]}]};worker.current_graphics_gate(plan,lambda p:(_ for _ in ()).throw(AssertionError('No COMFY lookup')))
    worker.current_external_owners(plan,empty,{},lambda p:None,lambda:{'rows':[]})
    identity=dict(pid=123,start_ticks=456,UID=1000,boot_id='current-ram-boot',argv_sha256='7'*64,cwd='/',exe='/usr/lib/xorg/Xorg')
    row=dict(gpu=0,pid=123,type='G',identity=identity,compute_uuids=[])
    plan['allowed_external_owners']=[row];snapshot={'gpus':[{'owners':[{'pid':123,'type':'G'}]}]}
    worker.current_external_owners(plan,snapshot,{},lambda p:identity,lambda:{'rows':[]})
    fail('unlisted_external_graphics',lambda:worker.current_external_owners({**plan,'allowed_external_owners':[]},snapshot,{},lambda p:identity,lambda:{'rows':[]}))
    fail('changed_external_PID_identity',lambda:worker.current_external_owners(plan,snapshot,{},lambda p:{**identity,'start_ticks':457},lambda:{'rows':[]}))
    fail('graphics_with_GPU0_compute',lambda:worker.current_external_owners(plan,snapshot,{},lambda p:identity,lambda:{'rows':[dict(pid=123,uuid=worker.UUID)]}))
    fail('unlisted_GPU0_compute_even_empty_owner_snapshot',lambda:worker.current_external_owners({**plan,'allowed_external_owners':[]},empty,{},lambda p:identity,lambda:{'rows':[dict(pid=999,uuid=worker.UUID)]}))
    fail('graphics_changed_to_compute_owner',lambda:worker.current_external_owners(plan,{'gpus':[{'owners':[{'pid':123,'type':'C'}]}]}, {},lambda p:identity,lambda:{'rows':[]}))
    bad={**row,'compute_uuids':['GPU-de4ab831-1ea8-9d1b-1077-336952bb134c']}
    fail('Xorg_not_faked_as_COMFY_GPU6_compute',lambda:worker.current_external_owners({**plan,'allowed_external_owners':[bad]},snapshot,{},lambda p:identity,lambda:{'rows':[dict(pid=123,uuid=bad['compute_uuids'][0])]}))
    worker.current_external_owners(plan,{'gpus':[{'owners':[{'pid':123,'type':'G'},{'pid':456,'type':'C'}]}]}, {456:{}},lambda p:identity,
        lambda:{'rows':[dict(pid=456,uuid=worker.UUID)]})
    return dict(empty_current_set=True,truthful_exact_Xorg_no_compute=True,owned_descendant_compute=True,foreign_compute_and_changed_identity_rejected=True,
        original_COMFY_excluded_GPU6_verifier_unchanged=True)


def bootstrap_controls(runtime_raw,worker):
    tree=ast.parse(runtime_raw)
    nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) or isinstance(n,ast.FunctionDef)
        or isinstance(n,ast.Assign)]
    ns=dict(__name__='_source_runtime',__file__=str(worker.RUNTIME))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual_runtime_bootstrap_definitions','exec'),ns)
    events=[]
    class Runner:
        def __init__(self,*a):events.append('constructor')
    original=Runner.__init__
    graph=S(__file__=str(ns['GRAPH']),GraphActorWitness=object)
    runner=S(__file__=str(ns['INSTALLED']/'v1/worker/gpu_model_runner.py'),GPUModelRunner=Runner)
    native=S(__file__=str(ns['INSTALLED']/'lora/ops/triton_ops/lora_expand_op.py'))
    punica=S(__file__=str(ns['INSTALLED']/'lora/punica_wrapper/punica_gpu.py'))
    modules={'e2b_decode_graph_actor_runtime_v2_resume_20261008':graph,'vllm.v1.worker.gpu_model_runner':runner,
        'vllm.lora.ops.triton_ops.lora_expand_op':native,'vllm.lora.punica_wrapper.punica_gpu':punica}
    planpath=HERE/(PREFIX+'RAM-arm.json')
    plan=dict(schema='e2b_decode_graph_actor_plan_v1',private_expand_schema='e2b_private_registered_expand_arm_v1',dispatch_admitted=True,
        default_off=False,expand_arm='candidate',graph_arm='graph',current_root_boot_id='current-ram-boot',source_sha256={
            str(worker.RUNTIME):READS[str(worker.RUNTIME)]['sha256'],**{str(ns['INSTALLED']/p):d for p,d in ns['BACKENDS'].items()}})
    raw=json.dumps(plan).encode()
    class RAMPath:
        def __init__(self,p):self.p=Path(p)
        def __str__(self):return str(self.p)
        def __truediv__(self,x):return RAMPath(self.p/x)
        def __eq__(self,x):return str(self)==str(x)
        def is_absolute(self):return self.p.is_absolute()
        def resolve(self):return self
        def is_symlink(self):return False
        def stat(self):return S(st_size=len(raw))
        def read_bytes(self):return raw if self.p==planpath else read(self.p)
        def read_text(self):require(str(self)=='/proc/sys/kernel/random/boot_id','Only boot metadata');return 'current-ram-boot'
    ns['Path']=RAMPath
    ns['os']=S(environ={'VLLM_USE_V2_MODEL_RUNNER':'0','E2B_PRIVATE_EXPAND_PLAN':str(planpath),'E2B_PRIVATE_EXPAND_ARM':'candidate',
        'E2B_DECODE_GRAPH_ARM':'graph','CUDA_VISIBLE_DEVICES':worker.UUID})
    ns['importlib']=S(import_module=lambda name:modules[name])
    original_import=builtins.__import__
    def imports(name,*a,**kw):
        if name=='torch':return S(cuda=S(get_device_capability=lambda d:(_ for _ in ()).throw(AssertionError('Capability called before init_device'))))
        return original_import(name,*a,**kw)
    ns['__builtins__']={**vars(builtins),'__import__':imports}
    ns['bootstrap']=FunctionType(ns['bootstrap'].__code__,ns)
    try:
        require(ns['bootstrap']() is object and Runner.__init__ is not original and not events,
            'Actual runtime bootstrap only arms exact loaded classic class; no early capability/registration/constructor')
        armed=Runner.__init__;Runner.__init__=original
        runner.__file__='/wrong'
        fail('loaded_classic_origin_mismatch',ns['bootstrap']);runner.__file__=str(ns['INSTALLED']/'v1/worker/gpu_model_runner.py')
        ns['os'].environ['E2B_PRIVATE_EXPAND_ARM']='native';plan['expand_arm']='native';raw=json.dumps(plan).encode()
        require(ns['bootstrap']() is object and Runner.__init__ is original and ns['_BINDING']._ACTIVE is None,'Actual native bootstrap no registration')
    finally:Runner.__init__=original
    return dict(actual_runtime_body=True,actual_frozen_arm=True,framework_modules='strict source-matching module collaborators',
        capability_calls_before_device=0,constructors_executed=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');args=p.parse_args()
    if not args.write:print(json.dumps(dict(default_off=True,GPU_calls=0)));return
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 empty CUDA source proof')
    begun=time.monotonic()
    audited=dict(project_read_calls=0,project_logical_bytes=0,project_reads={},owned_output_writes=0)
    output_path=HERE/(PREFIX+'proof-v1.json')
    def audit(event,args):
        if event=='import':require(args[0].split('.')[0] not in ('torch','vllm','triton','numpy'),'No actual framework import')
        if event in ('subprocess.Popen','os.system','os.posix_spawn'):raise AssertionError('No actor/service/queue process')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).absolute();mode=args[1] or '';flags=args[2]
        write=any(s in mode for s in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if write:
            require(path==output_path,'All reserved/foreign writes denied');audited['owned_output_writes']+=1;return
        require(not str(path).startswith('/dev/nvidia'),'No GPU device file')
        if not path.is_relative_to(ROOT):return
        require(not path.is_relative_to(ROOT/'models') and not path.is_relative_to(ROOT/'benchmarks/results')
            and path.suffix in ('.py','.pyc','.json'),'Only source/compact preparation metadata')
        size=path.stat().st_size
        require(size<=16*2**20 and audited['project_logical_bytes']+size<=LIMIT,'All project opens bounded before read')
        audited['project_logical_bytes']+=size;audited['project_read_calls']+=1
        audited['project_reads'][str(path)]=dict(bytes=size,calls=audited['project_reads'].get(str(path),{}).get('calls',0)+1)
    sys.addaudithook(audit)
    old_import=builtins.__import__
    def imports(name,*a,**kw):
        require(name.split('.')[0] not in ('torch','vllm','triton','numpy'),'No framework import');return old_import(name,*a,**kw)
    builtins.__import__=imports;sys.path.insert(0,str(HERE))
    try:
        worker=load(HERE/(PREFIX+'worker-v1.py'))
        runtime_raw=read(HERE/(PREFIX+'runtime-v1.py'))
        require(entry_default_off(HERE/(PREFIX+'worker-v1.py'))['framework_imports']==0,'Physical worker default-off')
        require(entry_default_off(HERE/(PREFIX+'runtime-v1.py'))['GPU_calls']==0,'Physical extension default-off')
        GATES.append('both_physical_default_off_entries_zero_framework_actor_calls')
        graph=worker.graph_provider();code,provenance=worker.fork_source(graph)
        require(len(provenance['private_seams'])==6 and provenance['other_model_head_sampler_normalizer_RNG_commits_unchanged'],'Whole graph fork inverse')
        compile(code,'actual_private_graph_source','exec')
        GATES.append('whole_prior_graph_fork_inverse_only_environment_metadata_and_three_exact_owner_set_seams')
        binding=load(worker.HERE/'e2b-grpo-inference-fused-gemv-lora-resume-20261011-expand-binding-v1.py')
        gpu_worker=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py'
        ordering=constructor_chain(binding,read(gpu_worker).decode());GATES.append('actual_installed_init_device_AST_before_arm_constructor_profile_capture_collaborators')
        GATES.append('actual_frozen_arm_success_failure_native_constructor_restoration')
        tree=ast.parse(runtime_raw);bootstrap=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='bootstrap')
        ns=dict(os=S(environ={'VLLM_USE_V2_MODEL_RUNNER':'1'}),require=require)
        exec(compile(ast.Module(body=[bootstrap],type_ignores=[]),'actual_bootstrap_first_guard','exec'),ns)
        fail('V2_before_any_source_or_framework_import',ns['bootstrap']);GATES.append('explicit_classic_before_any_bootstrap_source_or_framework')
        bootstrap_result=bootstrap_controls(runtime_raw,worker);GATES.append('actual_runtime_bootstrap_exact_backend_origins_arms_without_early_device_calls')
        wrapper_source=read(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/worker_base.py').decode()
        require(wrapper_source.index('worker_extension_cls = resolve_obj_by_qualname(')<wrapper_source.index('self.worker = worker_class(**kwargs)'),
            'Exact installed extension import precedes worker construction')
        GATES.append('installed_worker_wrapper_extension_resolution_before_worker_construction')
        retained=json.loads(read(HERE/'e2b-decode-graph-actor-resume-20261008-preparation-v2.json'))
        original=json.loads(read(HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'))
        root_controls=root_gate(worker,original,retained);GATES.append('real_current_authority_gate_RAM_pins_and_only_mount_graphics_packet_rebind')
        owners=owner_controls(worker);GATES.append('exact_current_external_owner_set_empty_graphics_descendant_and_foreign_compute_controls')
        packet=copy.deepcopy(original)
        argv=worker.actor_command(graph,packet);old=graph.actor_command(packet,'graph');index=old.index('--worker-extension-cls')+1
        restored=list(argv);restored[index]=old[index];require(restored==old,'One argv extension inverse')
        require('--enforce-eager' not in argv and argv.count('--compilation-config')==1,'Same graph1 command/config')
        GATES.append('actual_original_actor_command_one_extension_inverse_graph1_unchanged')
        runtime_tree=ast.parse(runtime_raw)
        require('class PrivateExpandGraphWitness(_Original)' in runtime_raw.decode() and runtime_raw.decode().count('result = super().')==2,'Both original witness functions execute first')
        GATES.append('original_head_and_distribution_guards_execute_before_added_binding_witness')
        row=dict(arm='native',installed=False,actual_classic_constructor_seen=True,immutable_until_process_exit=True,eligible_calls=0,native_fallback_calls=0,
            binding_sha256=worker.GRAPH_SHA,runtime_sha256=READS[str(HERE/(PREFIX+'runtime-v1.py'))]['sha256'])
        fail('wrong_binding_source',lambda:worker.check_binding(row,'native'))
        row['binding_sha256']=binding.BINDING_SHA if hasattr(binding,'BINDING_SHA') else '4c623eb61005377688eeacf90df2ab4714abac2d57eb14918ca208e590e6b26c'
        worker.check_binding(row,'native');row.update(arm='candidate',installed=True,operator=binding.NAMESPACE+'::'+binding.OP)
        fail('candidate_without_eligible_capture',lambda:worker.check_binding(row,'candidate',True));row['eligible_calls']=1;worker.check_binding(row,'candidate',True)
        GATES.append('actual_binding_witness_rejects_wrong_pin_and_unobserved_eligible_operation')
        registered_path=HERE/'e2b-grpo-inference-root-registered-resume-20261011-readout-v1.json'
        registered=json.loads(read(registered_path));require(READS[str(registered_path)]['sha256']=='3bd4a993ee6864161ed777b30b39e3cf9c59624b51971fdd8c2c5bad82a4ed40'
            and registered['passed'] is True and len(registered['cases'])==6 and all(r['native_candidate_bitwise_equal'] and r['reference_errors']['candidate']['outliers']==0 for r in registered['cases']),
            'Reuse exact six-shape actual registered evidence; no numeric rerun')
        GATES.append('retained_registered_six_shape_numerical_evidence_exact_pin_reused')
        require('torch' not in sys.modules and 'vllm' not in sys.modules and 'triton' not in sys.modules,'No framework module')
        report=dict(schema='e2b_private_expand_actor_source_proof_v1',passed=True,source_only=True,gates=GATES,negative_controls=NEGATIVES,
            constructor_order=ordering,bootstrap=bootstrap_result,root_gate=root_controls,external_owners=owners,private_fork=provenance,registered_operation_readout=READS[str(registered_path)],
            source_reads=READS,source_metadata_bytes=TOTAL,all_project_open_audit=audited,seconds=time.monotonic()-begun,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            CPU=[45],math_threads=1,CUDA_VISIBLE_DEVICES='',framework_GPU_actor_service_queue_calls=0,model_header_tensor_trace_archive_payload_bytes=0,
            full_classic_constructor_executed=False,actual_kernel_registration_executed=False,actual_actor_inputs=False,
            runtime_fit_numerical_performance_quality_wholecycle_qualified=False,
            scope='Actual installed init_device source plus strict constructor/install/kernel-free collaborators. Full compiler/profile/capture remain actual fresh-actor gates.')
        path=output_path;path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,gates=len(GATES),negative_controls=len(NEGATIVES),seconds=report['seconds'],source_metadata_bytes=TOTAL,peak_RSS_KiB=report['peak_RSS_KiB'])))
    finally:builtins.__import__=old_import


if __name__=='__main__':main()
