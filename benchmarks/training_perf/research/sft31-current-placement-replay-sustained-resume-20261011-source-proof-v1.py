"""Bounded source-only actual-N/cyclic cache preparation proof; no actual data."""
import ast,builtins,hashlib,importlib.util,inspect,io,json,linecache,math,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,SimpleNamespace as NS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-placement-replay-sustained-resume-20261011-'
OUTPUT=HERE/(PREFIX+'source-proof-v1.json');PREPARATION=HERE/(PREFIX+'prepare-sustained-v1.json')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def ref(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def function(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)
def reject(call):
    try:call()
    except (ValueError,AssertionError,KeyError):return
    raise AssertionError('Invalid sustained record accepted')
def rows(worker,policy,n,rank):
    result=[]
    for step in range(n+1):
        index=0 if step==0 else (step-1)%6;b=policy['batches'][index];w=worker._placement.witness(policy,index,rank)
        result.append(dict(placement_witness=w,input_tokens=w['input_tokens'],target_tokens=w['target_tokens'],repetition=step,
            optimizer_step=1 if step==0 else step,warmup=step==0,profiled=False,batch_index=index,
            batch_sha256=b['unchanged_global_batch_sha256'],global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens'],
            useful_model_training_flops_estimate=1000))
    return result
def controller_fixture(controller,plan,n):
    """Execute the entire selected-policy/cache checker using declared RAM records."""
    worker=controller.worker;policy=controller.policy;c=worker.counts(n);cc=worker.cache_counts(n)
    directory=Path('/NEVER_CREATED_SUSTAINED_FIXTURE');records={};captured=[]
    reports=[dict(rank=r,rows=rows(worker,policy,n,r),sustained=dict(updates=n,controls=n+1,combined_counts=c)) for r in range(6)]
    work=6000*n
    records['result.json']=dict(per_rank=reports,measured_loop=dict(updates=n,seconds=600.5,
        useful_model_training_flops_estimate_total=work,estimated_mfu_pct_of_nominal_dense_bf16=100*work/600.5/1124100000000000,
        board_energy=dict(seconds=600.5)))
    ledger=list(range(c['raw_gathers']))
    for rank,report in enumerate(reports):
        cache=dict(hits=cc['hits'],misses=cc['misses'],actual_equal_checks=cc['actual_equal_checks'],roles=cc['roles'],
            peak_bytes=11333468160,bytes=0,input_bytes=0,unconsumed_retired=0,blocked=False,failures=[])
        record=dict(issue_ledger=ledger,completed=True,cleanup_errors=[],slots_released=True,retention_required=False,
            async_started=c['async_gathers'],async_returned=c['async_gathers'],Work_wait_started=c['async_gathers'],Work_wait_returned=c['async_gathers'],
            represented_byte_checks_started=c['raw_gathers'],represented_byte_checks_returned=c['raw_gathers'],slot_errors=0,
            shared_FSDP_streams_verified=True,forward_only=True,cap_bytes_per_rank=worker.CAP)
        protocol=dict(private_VJP_calls=c['private_VJPs'],layer_forward_recompute_calls=c['outer_entries'],
            phases=[[s,p] for s in range(n+1) for p in ('forward','backward')],
            new_device_synchronizations_started=2*c['raw_gathers']+n+1,new_device_synchronizations_returned=2*c['raw_gathers']+n+1,
            FSDP_Work_waits_started=1,FSDP_Work_waits_returned=1,cleanup_errors=[],methods_and_private_class_restored=True,
            prepared_alias_subclass_guard_bound_at_install=True,gate_up_base_cache=cache)
        records[f'raw-resident-route-rank{rank}.json']=dict(rank=rank,completed=True,primary_failure_retained=False,actual_training_updates=n,
            stats=dict(two_buffer_prefetch=record,owned_raw_released=True,raw_peak_bytes=worker.CAP,
                raw_gathers_started=c['raw_gathers'],raw_gathers_returned=c['raw_gathers'],owner_layer_visits=c['outer_entries'],layer_protocol=protocol))
        volume=sum(controller.packed_volume(row['input_tokens']) for row in report['rows'])
        scope=dict(completed=True,manual_calls={str(s):dict(forward={'local':100,'global':20},backward={'local':50,'global':10}) for s in range(n+1)},
            regions_restored=c['manual_regions'],registry_restored=True,native_class_unchanged=True,no_P_retention=True,cleanup_errors=[],secondary_errors=[],
            manual_mm_ledger={k:c[k] for k in ('forward_mm','backward_mm','FP32_output_mm','BF16_input_mm','analytic_one_key_rows','KV_group_adds','outer_KV_adds')},
            packing_ledger=dict(forward_pack_calls=c['forward_pack_calls'],backward_pack_calls=c['backward_pack_calls'],forward_packed_elements=volume,backward_packed_elements=volume),
            fused_ledger=dict(launches=c['fused_launches'],elements=volume//2),incoming_fill=True,final_fill=True,
            fill_ledger=dict(entries=c['manual_regions'],completed=c['manual_regions'],restored=c['manual_regions'],incoming=[True]*c['manual_regions'],secondary_errors=[]))
        records[f'centered-attention-update1-backward-rank{rank}.json']=dict(rank=rank,training_updates_expected=n,completed_update1_export=True,
            all_owned_class_and_flags_restored=True,primary_failure_retained=False,cleanup_errors=[],manual_attention_scopes=[scope])
        records[f'GPU-accum-update1-grouped-binding-rank{rank}.json']=dict(stats=dict(reuse=dict(cached_pairs=cc['cached_grouped_pairs'],
            cached_equal_checks=cc['hits'],native_logical_slices_avoided=cc['native_logical_slices_avoided'],logical_slice_calls=cc['misses'],
            full_group_GEMMs=cc['full_group_GEMMs'],sibling_hits=cc['sibling_hits'],source_guard_failures=0,input_guard_misses=0,
            methods_restored=True,retained_cache_empty_after_close=True,new_VJP_arithmetic=False)))
    selected_worker=NS(**{**vars(worker),'read':lambda p:records[Path(p).name],
        'write':lambda p,data:captured.append(dict(path=str(p),data=data))})
    namespace={**controller.verify_combined.__globals__,'worker':selected_worker}
    namespace['verify_cache']=FunctionType(controller.verify_cache.__code__,namespace,'verify_cache')
    checker=FunctionType(controller.verify_combined.__code__,namespace,'verify_combined')
    checker(directory,plan);assert len(captured)==1 and captured[0]['data']['actual_productive_updates']==n
    negatives=0
    for record,keys,value in ((f'raw-resident-route-rank0.json',('stats','layer_protocol','gate_up_base_cache','bytes'),1),
        (f'raw-resident-route-rank0.json',('stats','layer_protocol','new_device_synchronizations_returned'),2*c['raw_gathers']),
        (f'centered-attention-update1-backward-rank0.json',('manual_attention_scopes',0,'packing_ledger','forward_packed_elements'),0),
        (f'centered-attention-update1-backward-rank0.json',('manual_attention_scopes',0,'fill_ledger','restored'),0),
        (f'GPU-accum-update1-grouped-binding-rank0.json',('stats','reuse','native_logical_slices_avoided'),0)):
        target=records[record]
        for key in keys[:-1]:target=target[key]
        saved=target[keys[-1]];target[keys[-1]]=value
        reject(lambda:checker(directory,plan));target[keys[-1]]=saved;negatives+=1
    assert len(captured)==1
    return dict(N=n,all_rank_rows=6*(n+1),raw_gathers=c['raw_gathers'],async_gathers=c['async_gathers'],
        private_VJPs=c['private_VJPs'],joins=2*c['raw_gathers']+n+1,slot_epochs=[89+88*n,30*(n+1)],
        cache_hits=cc['hits'],cap_bytes=cc['max_retained_bytes_per_rank'],negative_controls=negatives,
        entire_actual_controller_checked=True,synthetic_timing_not_performance_evidence=True)
def cache_cycles(worker):
    """Reuse retained scalar descriptor types; execute the unchanged actual cache."""
    path=HERE/'sft31-current-MLP-base-output-cache-resume-20261010-proof-v1.py';raw=path.read_text()
    nodes=[node for node in ast.parse(raw).body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in ('Scalar','Owner','identity')]
    scope=dict(SimpleNamespace=NS,math=math,device=NS(type='cuda',index=0),clone_failure=False,check=lambda _,value:worker.require(value,'Retained owner descriptor'))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+':retained_scalar_types_only','exec'),scope)
    Scalar,Owner,identity=scope['Scalar'],scope['Owner'],scope['identity'];candidate=worker._cache_binding.candidate
    def fresh():
        owner=Owner();owner.torch.equal=lambda a,b:a.value==b.value;owner.poison=lambda stage,error:None
        specs={role:dict(path='immutable-checkpoint',stem='model.language_model.layers.0.mlp.'+role,layer=0,shape=(2,5376),
            group_shape=(4,5376),group_stems=('model.language_model.layers.0.mlp.gate_proj','model.language_model.layers.0.mlp.up_proj'),output_slice=(0,2),checkpoint_stat=(1,2,3)) for role in candidate.ROLES}
        modules=[(NS(_actor_native_marlin_spec=spec),) for spec in specs.values()]
        cache=candidate.GateUpBaseCache(owner,modules,identity,enabled=True,replay_input_equivalence_admitted=True,layers=(0,),roles=candidate.ROLES,cap_bytes=20000)
        return owner,cache,specs
    owner,cache,specs=fresh();peak=0
    for step in range(513):
        value=step+1;cache.begin_cycle(step,step,str((step-1)%6)*64,1)
        with cache.chunk(0,0,1):
            original=[cache.get(Scalar(value,(1,1,5376)),spec) for spec in specs.values()]
        if step==0:reject(lambda:cache.begin_cycle(step+1,step+1,'a'*64,1))
        cache.begin_backward()
        with cache.chunk(0,0,1):
            replay=[cache.get(Scalar(value,(1,1,5376)),spec) for spec in specs.values()]
        assert all(a.value==b.value==2*value and a is not b for a,b in zip(original,replay))
        peak=max(peak,cache.bytes)
        cache.retire_after_existing_joins(None,FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=True)
        assert not cache.items and not cache.inputs and cache.bytes==cache.input_bytes==0
    assert cache.misses==cache.hits==1026 and cache.equal_checks==2052 and peak==10760
    _,bad,badspecs=fresh();bad.begin_cycle(0,0,'a'*64,1)
    with bad.chunk(0,0,1):
        for spec in badspecs.values():bad.get(Scalar(1,(1,1,5376)),spec)
    bad.begin_backward()
    with bad.chunk(0,0,1):reject(lambda:bad.get(Scalar(2,(1,1,5376)),next(iter(badspecs.values()))))
    assert bad.blocked_on_failed_join and bad.items and bad.inputs
    return dict(cycles=513,changing_inputs=True,empty_ledgers_between_steps=True,constant_peak_bytes=peak,
        cumulative_hits=cache.hits,actual_equal_checks=cache.equal_checks,wrong_replay_input_retained=True,
        descriptor_only_not_numerical_or_fit=True)
def physical_launch(worker,prep):
    """Reuse exact complete nested lease fixture, with declared RAM prerequisite evidence."""
    path=HERE/(worker.PRIOR_PREFIX+'source-proof-v1.py');raw=path.read_text()
    builder=function(raw,'physical_launch').replace("return namespace['launch'](worker,plan)",'return changed',1)
    namespace=dict(globals());exec(compile(builder,__file__+':retained_exact_joint_launch_builder','exec'),namespace)
    original=namespace['physical_launch'](worker,prep)
    screen=dict(schema='root_actual_sustained_integration_prerequisite_v2',passed=True,
        job_label=worker.read(worker.PREPS['integration'])['job_label'],actual_productive_updates=6,
        actual_original_batch_indices=list(range(6)),source_runtime_counts_and_cleanup_passed=True,finite_state_and_terminal_passed=True,
        executed_training_source_sha256=prep['source_check']['executed_training_source_sha256'],qualification=dict(quality=False,fit=False))
    screen_bytes=json.dumps(screen,sort_keys=True).encode()
    screen_ref=dict(path=str(HERE/(PREFIX+'NEVER_CREATED_RAM_ORIGINAL6_ROOT_GATE.json')),bytes=len(screen_bytes),sha256=hashlib.sha256(screen_bytes).hexdigest())
    changes=(("ap=worker.APS['integration'];prep_path=worker.PREPS['integration']","ap=worker.APS['sustained'];prep_path=worker.PREPS['sustained']"),
        ("current_MLP_prerequisites=prep['current_MLP_prerequisites'],combined_actual_prerequisites=prep['combined_actual_prerequisites'],",
         "integration_prerequisite=screen_ref,current_MLP_prerequisites=prep['current_MLP_prerequisites'],combined_actual_prerequisites=prep['combined_actual_prerequisites'],"),
        ("        path=Path(record['path']);key=str(path)\n        if key not in cached:\n            actual=ref(path);assert actual=={key:record[key] for key in ('path','bytes','sha256')};cached[key]=original_read(path)\n        return deepcopy(cached[key])",
         """        if record==screen_ref:
            assert hashlib.sha256(screen_bytes).hexdigest()==record['sha256'] and len(screen_bytes)==record['bytes']
            return deepcopy(screen)
        prior=prep['current_MLP_prerequisites'];combined=prep['combined_actual_prerequisites']
        if record==prior['runtime']:return dict(runtime_metadata_closure_passed=True,qualification=dict(quality=False))
        if record==prior['finite']:return dict(passed=True,tensor_integrity_passed=True,gates=dict(finite=True),job_label=earned['job_label'],actual_runtime_metadata_closure=prior['runtime'],qualification=dict(quality=False))
        if record==combined['runtime']:return dict(combined_source_and_runtime_closure_passed=True,runtime_metadata_closure_passed=True,packing_fusion_fill_all6_passed=True,P2_runtime_order_all6_passed=True,qualification=dict(quality=False))
        if record==combined['finite']:return dict(tensor_integrity_passed=True,actual_productive_updates=1,qualification=dict(quality=False))
        raise AssertionError('Undeclared prior fixture record '+str(record))"""))
    rendered=worker.change(original,changes,'retained physical sustained fixture')
    namespace={**globals(),'screen':screen,'screen_bytes':screen_bytes,'screen_ref':screen_ref}
    exec(compile(rendered,__file__+':actual_physical_sustained_admission_and_two_lease_bodies','exec'),namespace)
    result=namespace['launch'](worker,prep)
    result.update(prerequisite_scope='Strict declared historical RAM evidence; root actual source hashes/lease/prerequisite admission remains held',
        original6_label=screen['job_label'],sustained_label=prep['job_label'],actual_runtime_or_finite_reads=0)
    return result
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115))
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/sustained_Arm_A_unused_'+str(os.getpid());tempfile.tempdir='/tmp'
    reads={};cache={};declared=set();temporary=[];original_open=Path.open
    oldtemp=tempfile.TemporaryDirectory
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        resolved=path.resolve()
        if mode not in ('r','rb') or not resolved.is_relative_to(HERE) or resolved.suffix not in ('.py','.json','.md'):
            return original_open(path,mode,buffering,encoding,errors,newline)
        stat=resolved.stat();stamp=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if str(resolved) not in cache:
            with original_open(resolved,'rb') as stream:raw=stream.read()
            cache[str(resolved)]=(stamp,raw)
        else:previous,raw=cache[str(resolved)];assert previous==stamp,'Frozen source identity changed'
        return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'Reserved or actual output write forbidden';return
        if any(path.is_relative_to(t) for t in temporary):return
        if not path.is_relative_to(ROOT) or not path.is_file():return
        assert '/results/' not in str(path) and '/source_archive/' not in str(path) and '.trace.' not in path.name
        assert not any(s in path.name for s in ('reader-source-closure','reader-runtime-closure','reader-finite','learner-runtime-readout','learner-finite-readout'))
        if 'closed-observation' in path.name:assert path.name=='sft31-current-gate-up-base-cache-resume-20261010-closed-observation-v1.json'
        assert path.suffix in ('.py','.json','.md') and (path.is_relative_to(HERE) or str(path) in declared)
        size=path.stat().st_size;assert size<=16<<20;reads[str(path)]=reads.get(str(path),0)+size;assert sum(reads.values())<=64<<20
    sys.addaudithook(audit)
    prepare=load(HERE/(PREFIX+'prepare-v1.py'),'held_sustained_prepare');worker=prepare.worker
    plan=prepare.build();declared.update(plan['source_sha256'])
    assert plan['sustained_runtime']['mode']=='sustained' and plan['sustained_runtime']['productive_seconds_min']==600
    assert plan['sustained_runtime']['productive_seconds_max']==900 and plan['sustained_runtime']['max_updates']==512
    assert plan['budget']['rank_seconds']==940 and plan['budget']['queue_seconds']==1000
    controller=load(HERE/(PREFIX+'controller-v1.py'),'held_sustained_controller')
    checks=[controller_fixture(controller,plan,n) for n in (1,6,73,512)]
    policy=controller.policy;marker_negatives=0
    for step in (0,1,6,7,73,512):
        index=0 if step==0 else (step-1)%6
        for rank in range(6):
            w=worker._placement.witness(policy,index,rank);marker=(step,index,w['unchanged_global_batch_sha256'],w['input_tokens'])
            assert worker._candidate.marker(plan,rank,marker)==w
            reject(lambda rank=rank,marker=marker:worker._candidate.marker(plan,rank,(*marker[:3],marker[3]+1)));marker_negatives+=1
    reject(lambda:worker._candidate.marker(plan,0,(513,2,'a'*64,1400)))
    reject(lambda:worker._candidate.marker(plan,0,(7,6,'a'*64,1400)))
    protected_negatives=0
    for key in ('original_corpus','budget','checkpoint_identity','GPU_UUIDs','sustained_runtime','raw_resident','optimizer_contract'):
        if key not in plan:continue
        bad=deepcopy(plan);bad[key]=dict(mode='integration') if key=='sustained_runtime' else None
        reject(lambda:worker.validate_combined_transition(bad));protected_negatives+=1
    for key in ('combined_original6_source','combined_original6_runtime','combined_original6_finite_gate','ReadyV4_PREP'):
        bad=deepcopy(plan);bad['placement_prerequisites'][key]['sha256']='0'*64
        reject(lambda:worker.validate_combined_transition(bad));protected_negatives+=1
    bad=deepcopy(plan);bad['expected_cache_counts']=worker.cache_counts(6)
    reject(lambda:worker.validate_combined_transition(bad));protected_negatives+=1
    factories=[]
    def trace(frame,event,arg):
        if event=='call' and frame.f_code is worker._ready.build_route.__code__:factories.append(frame.f_code.co_filename)
        return trace
    sys.settrace(trace)
    try:route=worker.build_route(plan,None)
    finally:sys.settrace(None)
    assert len(factories)==1 and type(route.runtime) is worker.PlacementRuntime
    assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
    assert route.namespace['_placement_route'] is worker._placement
    assert all(callable(route.namespace[k]) for k in ('_gate_up_cache_marker','_gate_up_cache_terminal','_sustained_begin','_sustained_complete'))
    tensor=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    tensor_sha=hashlib.sha256(tensor.encode()).hexdigest();assert tensor_sha==plan['source_check']['executed_training_source_sha256']
    restored=worker._placement.inverse(tensor).replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
    assert hashlib.sha256(restored.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','retained_actual_main_source')
    main_source=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    compiler_sources=dict(outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),main=route.namespace['route_main_source'](main_source))
    for source in compiler_sources.values():
        ast.parse(source);assert '_placement_route=_placement_route' in source
        assert '_gate_up_cache_marker=_gate_up_cache_marker' in source and '_gate_up_cache_terminal=_gate_up_cache_terminal' in source
    lifecycle=cache_cycles(worker)
    physical=physical_launch(worker,plan)
    original_proof=worker.read(HERE/(worker.PRIOR_PREFIX+'source-proof-v1.json'))
    assert original_proof['passed'] and all(original_proof['gates'].values())
    previous=sys.argv
    try:
        for path in (worker.ENTRY,HERE/(PREFIX+'controller-v1.py')):
            sys.argv=[str(path)];exec(compile(path.read_text(),str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
    finally:sys.argv=previous
    # Every actually imported project source is in the held complete registry.
    missing=[p for p in reads if p.endswith('.py') and p not in plan['source_sha256']];assert not missing,missing
    assert not any(k.split('.')[0] in ('torch','triton','numpy','transformers','safetensors','pynvml') for k in sys.modules)
    gates=dict(exact_Ready_sustained_protected_ancestor=True,actual_N_1_6_73_512_entire_cache_controller=True,
        cyclic_selected_example_global_normalization_and_Adam_order=True,old_six_only_endpoint_rejected=True,
        original_combined_tensor_body_and_native_input_VJP_unchanged=True,one_Ready_joint_factory=True,
        both_actual_compiler_namespaces_bind_placement_cache_and_sustained=True,
        changing_Adam_inputs_513_fresh_cache_cycles_and_failed_equality_retention=True,
        physical_worker_controller_default_off_and_definitions_before_main=True,
        physical_sustained_admission_and_both_actual_nested_lease_bodies=True,
        unchanged_original_full_context_cleanup_and_finite_controls_reused=True,
        full_observed_imported_source_registry=True,all_actual_admission_fit_quality_and_dispatch_held=True)
    result=dict(schema='placement_replay_sustained_source_proof_v1',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_allowed=False,runtime_ready=False,framework_imports=0,GPU_calls=0,
        actual_job_archive_trace_tensor_reads=0,actual_admission_executed=False,qualification={k:False for k in ('fit','numerical','pilot_quality','broader_quality','controlled_gain','sustained_MFU','time_to_equivalent_quality')},
        executed_training_source_sha256=tensor_sha,original_tensor_inverse_sha256=hashlib.sha256(restored.encode()).hexdigest(),
        controller_actual_N_checks=checks,marker_negative_controls=marker_negatives+2,protected_negative_controls=protected_negatives,
        changing_input_cache_descriptor_checks=lifecycle,
        physical_source_entry=physical,
        compiler_sources={k:dict(bytes=len(v.encode()),sha256=hashlib.sha256(v.encode()).hexdigest()) for k,v in compiler_sources.items()},
        reused_original_combined_source_proof=ref(HERE/(worker.PRIOR_PREFIX+'source-proof-v1.json')),
        reused_scope='Original-six full joint Ready/MLP/P2/grouped contexts, fresh ctx/native VJP, terminal Work/device/stream failure retention and unchanged tensor. New tests cover cyclic marker/accounting/cache lifetime; no historical fixture rerun.',
        original6_prerequisite_identities={k:v for k,v in worker.placement_prerequisites().items() if k.startswith('combined_original6')},
        held=['Independent source review and complete published provider map','Root sustained integration prerequisite/ref admission/AP/MF','Actual-N readout with one terminal finite pass and same common productive clock','Current six exclusive UUID/leases/resource admission','Actual sustained fit/numerical/quality/gain/dispatch'],
        resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            logical_source_metadata_read_bytes=sum(reads.values()),source_read_cap_bytes=64<<20,single_read_cap_bytes=16<<20,
            source_cache_scope='Initially read real frozen bytes; subsequent Path reads reuse RAM with exact stat recheck',
            wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),created_utc=datetime.now(timezone.utc).isoformat())
    assert not OUTPUT.exists() and not PREPARATION.exists()
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');Path.open=original_open
    proof_ref=ref(OUTPUT);final=prepare.build(proof=proof_ref)
    PREPARATION.write_text(json.dumps(final,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for suffix in ('candidate-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md','source-proof-v1.json','prepare-sustained-v1.json'):(HERE/(PREFIX+suffix)).chmod(0o444)
    print(json.dumps(dict(passed=True,gates=len(gates),source_proof=proof_ref,PREP=ref(PREPARATION),resources=result['resources'])))
if __name__=='__main__':main()
