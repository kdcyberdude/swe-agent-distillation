"""Focused original6 source/real callback contracts; no framework or tensor values."""
import ast
import builtins
from contextlib import contextmanager,redirect_stdout
import copy
import dis
import hashlib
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
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def run():
    began=time.monotonic();checks={};pins={}
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks[name]=True
    def pin(path):
        path=Path(path);b=path.read_bytes();pins[str(path)]=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
        return pins[str(path)]
    def reject(name,action):
        try:action()
        except ValueError:check(name,True)
        else:raise AssertionError(name)
    check("CPU46_math1_noCUDA",os.sched_getaffinity(0)=={46} and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("OMP_NUM_THREADS")=="1")
    sys.path.insert(0,str(HERE))
    w=load(HERE/(PREFIX+"worker-original6-v1.py"),"actual_new_original6_worker")
    c=load(HERE/(PREFIX+"controller-original6-v1.py"),"actual_new_original6_controller")
    i=load(w.INSTALLER,"actual_new_original6_installer")
    coreproof=json.loads((HERE/(PREFIX+"proof-v1.json")).read_text())
    shortproof=json.loads((HERE/(PREFIX+"proof-short-v1.json")).read_text())
    check("earned54_and45_source_proofs_reused_not_replayed",coreproof["passed"] and coreproof["checks_count"]==54 and shortproof["passed"] and shortproof["checks_count"]==45)
    pre=json.loads(w.base.PREP.read_text());earned=json.loads(w.base.AP.read_text())
    selected=Path(pre["selected_worker_snapshot"]).read_text();oldbody=w.base.training_source(selected,"candidate");body=w.training_source(selected,"candidate")
    inverse=body
    for before,after in reversed(w.BODY_SEAMS):inverse=inverse.replace(after,before,1)
    check("whole_training_inverse_only_repeat6_startup_and_all_step_callback",inverse==oldbody and hashlib.sha256(oldbody.encode()).hexdigest()=="7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b")
    check("body_no_objective_Adam_clipping_FSDP_changes",body.count('_strict_training_step(repetition, batch_index, schedule.hashes[batch_index], initial_adapter_sha256, data["global_target_tokens"])')==1)
    check("binding_private_functions_share_corrected_namespace",w.prepared.binding.make_scope_module.__globals__ is w.prepared.binding_namespace
        and w.prepared.binding.LayerProtocol.phase.__globals__ is w.prepared.binding_namespace)
    for target in (w.worker,w.worker.worker,w.raw):
        check("private_loader_"+target.__name__,target.load is w.prepared.private_load)
    actual=i._namespace
    check("actual_NEW_installer_same_candidate_module_pin",actual['candidate'].__file__==str(HERE/(PREFIX+"candidate-v1.py")))
    # Execute the new installer region/step/finish contracts. Math ledgers are
    # explicit stand-ins derived from unchanged operation count proofs.
    state=NS(det=False,warn=False)
    matmul=NS(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)
    class Function:pass
    torch=NS(are_deterministic_algorithms_enabled=lambda:state.det,is_deterministic_algorithms_warn_only_enabled=lambda:state.warn,
        use_deterministic_algorithms=lambda enabled,warn_only=False:(setattr(state,'det',enabled),setattr(state,'warn',warn_only)),
        backends=NS(cuda=NS(matmul=matmul)),autograd=NS(Function=Function,function=NS(once_differentiable=lambda fn:fn)))
    native=NS(NAME="native",tiled_attention_forward=lambda *a:None,_ReleasedInputsBackward=NS(backward=lambda *a:None))
    class Registry(dict):
        def register(self,name,value):self[name]=value
    registry=Registry(native=native.tiled_attention_forward)
    env=os.environ.get("CUBLAS_WORKSPACE_CONFIG");os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    owner=i.build(native,torch,registry,0,"candidate",root_admitted=True)
    expected={"forward":{"local":100,"global":20},"backward":{"local":50,"global":10}}
    for step in range(7):
        if step:
            owner.set_step(step,step-1,i.BATCH_SHA[step-1],"b"*64,i.BATCH_TARGETS[step-1])
        for phase,counts in expected.items():
            for kind,count in counts.items():
                for _ in range(count):
                    with owner.region(phase,1024 if kind=="local" else None):pass
    reject("seventh_productive_marker_rejected",lambda:owner.set_step(7,0,i.BATCH_SHA[0],"b"*64,417))
    owner.core.ledger.update(forward_mm=70560,backward_mm=154560,FP32_output_mm=225120,BF16_input_mm=225120,
        analytic_one_key_rows=13440,KV_group_adds=30240,outer_KV_adds=23520)
    record=owner.finish(True)
    check("actual7pass1260region_finish_registry_native_flags",record['completed'] and record['regions_restored']==1260 and record['registry_restored'] and record['native_class_unchanged'] and i.flags(torch)==[False]*5)
    bad=i.build(native,torch,registry,0,"candidate",root_admitted=True)
    reject("premature_step_without_warmup_rejected",lambda:bad.set_step(1,0,i.BATCH_SHA[0],"b"*64,417))
    bad.calls[0]=copy.deepcopy(expected)
    reject("wrong_batch_target_rejected",lambda:bad.set_step(1,0,i.BATCH_SHA[0],"b"*64,432))
    reject("wrong_global_batch_digest_rejected",lambda:bad.set_step(1,0,"a"*64,"b"*64,417))
    bad.set_step(1,0,i.BATCH_SHA[0],"b"*64,417);bad.calls[1]=copy.deepcopy(expected)
    reject("changed_initial220_rejected",lambda:bad.set_step(2,1,i.BATCH_SHA[1],"c"*64,432));bad.finish(False)
    if env is None:os.environ.pop("CUBLAS_WORKSPACE_CONFIG",None)
    else:os.environ["CUBLAS_WORKSPACE_CONFIG"]=env
    # Actual private LayerProtocol.phase and close: scalar owner/stream facts.
    klass=w.prepared.binding.LayerProtocol;p=object.__new__(klass)
    p.owner=NS(begin_phase=lambda phase:None,visits=list(range(840)),visit_index=60,gather_calls_started=827,gather_calls_returned=827)
    p.phases=[];p.current_phase=None;p.restores=[];p.layer_calls=840;p.private_VJP_calls=4900
    p.device_sync_started=p.device_sync_returned=1654;p.Work_waits_started=p.Work_waits_returned=0;p.prepared_alias_verified=True
    for rep in range(7):
        for phase in ("forward","backward"):p.phase(phase,rep,0 if rep==0 else rep-1)
    reject("extra_phase_rejected",lambda:p.phase("forward",7,0))
    protocol=p.close(True)
    check("actual_original6_layer_phase_close840_4900_827",protocol['completed'] and not protocol['cleanup_errors'] and len(protocol['phases'])==14 and protocol['methods_and_private_class_restored'])
    # Real private raw step/cleanup callback, preserving all earned body/cleanup.
    raw=w.raw;oldwrite,oldinner=raw.write,raw._original_raw_route_context;outputs=[]
    @contextmanager
    def inner(*args):yield
    raw.write=lambda path,value:outputs.append((str(path),value));raw._original_raw_route_context=inner
    raw.ACTIVE.update(mode="candidate");raw.STRICT_SCOPES.append(NS(finish=lambda completed:record,set_step=lambda *args:outputs.append(('step',args))))
    try:
        for rep in range(1,7):w.strict_training_step(rep,rep-1,i.BATCH_SHA[rep-1],"b"*64,i.BATCH_TARGETS[rep-1])
        check("actual_shared_step_callback_all6",len(outputs)==6)
        with raw.raw_route_context(None,HERE,0,"candidate",{}):pass
        receipt=outputs[-1][1]
        check("actual_cleanup_original6_receipt1260_225120",receipt['completed_original6_export'] and receipt['training_updates_expected']==6
            and receipt['manual_attention_scopes']==[record] and receipt['all_owned_class_and_flags_restored']
            and outputs[-1][0].endswith('centered-attention-original6-backward-rank0.json'))
    finally:raw.write=oldwrite;raw._original_raw_route_context=oldinner;raw.ACTIVE.clear();raw.STRICT_SCOPES.clear()
    # Execute actual startup storage guard, with original admitted UUID/plan shape.
    storage_globals=w.layer_shard_storage_guard.__globals__;active=storage_globals['ACTIVE'];original_active=dict(active)
    plan=copy.deepcopy(pre);plan.update(default_off=False,dispatch_allowed=True,endpoint_updates={'candidate':6},root_source_admission={'source_review_passed':True,'all_qualification_held':True})
    plan['layer_sharded_binding'].update(root_admitted=True,source_review_passed=True)
    active.update(scope=NS(storage_guard=lambda value:None),mode='candidate',rank=0,plan=plan)
    saved_env={k:os.environ.get(k) for k in ('WORLD_SIZE','LOCAL_RANK','CUDA_VISIBLE_DEVICES')}
    os.environ.update(WORLD_SIZE='6',LOCAL_RANK='0',CUDA_VISIBLE_DEVICES=','.join(plan['GPU_UUIDs']))
    try:
        w.layer_shard_storage_guard('gpu');check('actual_repeat6_storage_guard',True)
        plan['endpoint_updates']={'candidate':1};reject('old_endpoint1_rejected',lambda:w.layer_shard_storage_guard('gpu'))
    finally:
        active.clear();active.update(original_active)
        for k,v in saved_env.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
    # Actual nested factory reaches default-off main without imports/leases.
    plan['endpoint_updates']={'candidate':6};captured=[];g=w.run.__globals__;missing=object()
    saved={k:g.get(k,missing) for k in ('admission','read','write','ctypes','exec')};argv=list(sys.argv);rank=os.environ.get('LOCAL_RANK')
    def capture_exec(code,namespace):
        builtins.exec(code,namespace)
        if 'main' in namespace:captured.append(namespace)
    g.update(admission=lambda path:plan,read=lambda path:{'token':'scalar-proof'},write=lambda *args:None,
        ctypes=NS(CDLL=lambda *args:NS(prctl=lambda *args:0)),exec=capture_exec)
    os.environ['LOCAL_RANK']='0';sys.argv=[str(w.ENTRY)]
    try:
        with redirect_stdout(io.StringIO()):w.run('candidate',HERE)
    finally:
        for k,v in saved.items():
            if v is missing:g.pop(k,None)
            else:g[k]=v
        sys.argv=argv
        if rank is None:os.environ.pop('LOCAL_RANK',None)
        else:os.environ['LOCAL_RANK']=rank
    ns=captured[-1];ns['admission']=w.admission
    check('actual_factory_NEW_AP_endpoint_callbacks',ns['ADMITTED']==w.AP and ns['ENDPOINTS']=={'candidate':6}
        and ns['_strict_training_step'] is w.strict_training_step and ns['_raw_route_context'] is w.raw_route_context
        and ns['_layer_shard_storage_guard'] is w.layer_shard_storage_guard)
    cns={**vars(c.prior.prior.prior.prior.prior.prior.grouped.original),'__file__':str(Path(c.__file__)),'PREP':w.PREP,'AP':w.AP,'admission':w.admission}
    builtins.exec(compile(c.controller_source(),str(c.__file__)+':actual_count_namespace','exec'),cns)
    for name,fn in [('run',w.run),('lease',w.queued_leases),('main',ns['main']),('controller',cns['controller']),
                    ('step',w.strict_training_step),('cleanup',inspect.unwrap(w.raw.raw_route_context)),('storage',w.layer_shard_storage_guard),
                    ('LayerProtocol.phase',w.prepared.binding.LayerProtocol.phase),('LayerProtocol.close',w.prepared.binding.LayerProtocol.close)]:
        missing_globals={x.argval for x in dis.get_instructions(fn) if x.opname=='LOAD_GLOBAL'}-set(fn.__globals__)-set(vars(builtins))
        check('actual_used_globals_'+name,not missing_globals)
    check('actual_run_lease_shared_namespace',w.run.__globals__ is w.queued_leases.__globals__ and w.run.__globals__['AP']==w.AP and w.run.__globals__['admission'] is w.admission)
    check('actual_controller_NEW_AP_namespace',cns['controller'].__globals__['AP']==w.AP and cns['admission'] is w.admission)
    # Protected API predicates on actual prior plan, with held finite dependency.
    prep=copy.deepcopy(pre);prep.update(endpoint_updates={'candidate':6},original6_prerequisites={'centered_Adam1_metadata':{},'centered_Adam1_finite':None},expected_original6_counts={})
    prep['worker_arguments_by_arm']['candidate'][prep['worker_arguments_by_arm']['candidate'].index('--repeats')+1]='6'
    prep['inner_mlp_replay'].update(required_outer_layer_entries=840,required_total_private_VJP_calls=4900)
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,root_source_admission={})
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention'):plan[key].update(root_admitted=True,source_review_passed=True)
    review={'source_review_passed':True,'all_qualification_held':True,'original6_prerequisites':plan['original6_prerequisites']}
    w.validate_plan(prep,plan,earned,review);check('actual_original6_protected_API_predicates',True)
    altered=copy.deepcopy(plan);altered['worker_arguments_by_arm']['candidate'][-1]='--changed-objective'
    reject('changed_original_workload_argv_rejected',lambda:w.validate_plan(prep,altered,earned,review))
    # Execute the complete new API with concrete inline review shape. Source
    # SHA and old pristine admission are stand-ins, not actual admission.
    runtime=json.loads((HERE/(PREFIX+'runtime-readout-v1.json')).read_text())
    runtime_ref=pin(HERE/(PREFIX+'runtime-readout-v1.json'))
    finite_ref={'path':str(HERE/(PREFIX+'future-actual-finite.json')),'bytes':1,'sha256':'f'*64}
    prep['original6_prerequisites']={'centered_Adam1_metadata':runtime_ref,'centered_Adam1_finite':finite_ref}
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention'):plan[key].update(root_admitted=True,source_review_passed=True)
    review.update(path=str(HERE/(PREFIX+'future-original6-root-review.json')),sha256='e'*64,
        reviewed_source_sha256={str(path):pin(path)['sha256'] for path in
            (w.ENTRY,HERE/(PREFIX+'controller-original6-v1.py'),w.INSTALLER,HERE/(PREFIX+'candidate-v1.py'))},
        original6_prerequisites=plan['original6_prerequisites'])
    plan['root_source_admission']=review
    plan['source_sha256']={**prep['source_sha256'],str(w.PREP):'d'*64,review['path']:review['sha256']}
    finite={'tensor_integrity_passed':True,'job_label':earned['job_label'],'logical_payload_bytes':351104240,
        'single_full_payload_pass':True,'metadata_closure':runtime_ref,'actual_productive_updates':1,
        'all1320_Adam_step_scalars_exactly1':True,'all_Adam_second_moments_nonnegative':True,
        'terminal_matches_ordered_six_local_parameter_shards':True,'qualification':runtime['qualification']}
    saved_read,saved_sha,saved_load,saved_pinned=w.read,w.sha,w.load,w.base.pinned
    digest_map={**plan['source_sha256'],**review['reviewed_source_sha256']}
    w.read=lambda path:prep if Path(path)==w.PREP else plan
    w.sha=lambda path:digest_map[str(path)]
    w.load=lambda path,name:NS(AP=w.base.AP,admission=lambda path:earned) if Path(path)==w.PRIOR else saved_load(path,name)
    w.base.pinned=lambda ref,label:runtime if ref==runtime_ref else finite
    try:
        check('actual_full_NEW_API_inline_schema_finite_guard',w.admission(w.AP) is plan)
        finite['job_label']='different-learner';reject('foreign_finite_terminal_rejected',lambda:w.admission(w.AP));finite['job_label']=earned['job_label']
        finite['actual_productive_updates']=6;reject('wrong_Adam_endpoint_rejected',lambda:w.admission(w.AP));finite['actual_productive_updates']=1
        finite['qualification']['pilot']=True;reject('quality_inheritance_rejected',lambda:w.admission(w.AP));finite['qualification']['pilot']=False
    finally:w.read,w.sha,w.load,w.base.pinned=saved_read,saved_sha,saved_load,saved_pinned
    check('no_framework_payload_GPU',not set(sys.modules)&{'torch','triton','numpy','transformers','safetensors'})
    for f in ('worker-original6-v1.py','controller-original6-v1.py','installer-original6-v1.py','candidate-v1.py','proof-v1.json','proof-short-v1.json'):
        pin(HERE/(PREFIX+f))
    pin(w.base.PREP);pin(w.base.AP);pin(Path(pre['selected_worker_snapshot']));pin(w.BINDING1);pin(w.BINDING2);pin(w.MLP_INSTALLER)
    logical=sum(x['bytes'] for x in pins.values());check('named_source_metadata_under32MiB',logical<32*2**20)
    return dict(schema='centered_BF16_original6_worker_source_proof_v1',passed=True,checks=checks,checks_count=len(checks),
        CPU_seconds=time.monotonic()-began,logical_named_source_metadata_bytes=logical,process_VmHWM_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_pins=list(pins.values()),executed_training_source_sha256=hashlib.sha256(body.encode()).hexdigest(),
        old_training_source_sha256=hashlib.sha256(oldbody.encode()).hexdigest(),same_centered_arithmetic_core=True,
        new_actual_finite_prerequisite_unknown=True,actual_NEW_or_historical_admission_executed=False,
        development_failure_retained='Initial focused protected-plan test rejected the new root review because root_source_admission was missing from explicit namespace exceptions; fixed in unfrozen draft and actual guard retested.',
        standins=['CUDA math ledger/operands','scalar LayerProtocol owner/stream facts','factory parent I/O/ctypes/no leases','NEW API hash loop/pristine admission plus future finite fields are stand-ins; no actual admission'],
        framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,old_source_suites_replayed=False,all_qualification_held=True)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(90)
    result=run();output=HERE/(PREFIX+'proof-original6-v1.json')
    with output.open('x') as f:f.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('passed','checks_count','CPU_seconds','logical_named_source_metadata_bytes','process_VmHWM_KiB')}))
