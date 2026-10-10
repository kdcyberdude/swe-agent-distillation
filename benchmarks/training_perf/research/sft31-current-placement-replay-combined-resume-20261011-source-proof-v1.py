"""Bounded source/descriptor proof of the joint factory, selected lengths and lifetime."""
import ast,builtins,hashlib,importlib.util,inspect,io,json,linecache,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-placement-replay-combined-resume-20261011-'
OUTPUT=HERE/(PREFIX+'source-proof-v1.json')
PREPARATION=HERE/(PREFIX+'prepare-integration-v1.json')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def ref(path):
    path=Path(path).resolve();raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('Invalid joint source contract accepted')
def function(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)

def physical_launch(worker,plan):
    path=HERE/(worker.CAC+'integration-proof-v3.py');raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='29f7188b544ef8e6506edf19dc8cdfcb96226010119d7647ec9c5d4cba648653'
    original=function(raw.decode(),'launch')
    changes=(('gate_up_cache_prerequisites=worker._cache_refs,reviewed_source_sha256=dict(prep[\'source_sha256\']))',
              'gate_up_cache_prerequisites=worker._cache_refs,placement_prerequisites=prep[\'placement_prerequisites\'],reviewed_source_sha256=dict(prep[\'source_sha256\']))'),
        ("'two_buffer_prefetch','gate_up_base_cache'","'two_buffer_prefetch','gate_up_base_cache','hardware_aware_placement'"),
        ("nested.append(frame.f_code.co_filename)","nested.append(frame.f_code.co_filename)\n                assert frame.f_globals['__file__']==str(worker.ENTRY),('entry',frame.f_globals['__file__'],str(worker.ENTRY))\n                assert frame.f_globals['_placement_route'] is physical['_placement']\n                assert isinstance(frame.f_globals['_sustained_runtime'],physical['PlacementRuntime'])\n                assert all(callable(frame.f_globals[key]) for key in ('_gate_up_cache_marker','_gate_up_cache_terminal','_sustained_begin','_sustained_complete'))"))
    changed=worker.seams.change(original,changes);inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    namespace=dict(globals());exec(compile(changed,__file__+':strict_original_physical_lease_fixture_joint_callbacks','exec'),namespace)
    return namespace['launch'](worker,plan)

def joint_context(worker,admitted):
    component=load(HERE/(worker.CAC+'proof-v2.py'),'frozen_cache_fixture_builder')
    integration=load(HERE/(worker.CAC+'integration-proof-v2.py'),'frozen_full_MLP_fixture_builder')
    ready=load(HERE/(worker.OLD+'proof-v4.py'),'frozen_actual_ready_callbacks')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','joint_CPU_descriptor_primitives')
    original=load(worker._cache_binding.OWNER,'joint_exact_owner_descriptor')
    geometry=worker.read(HERE/'sft31-packed-layer-owner-full-v1-plan.json')
    nested=integration.full_mlp_fixture(component,ready,worker,fake)
    source=inspect.getsource(nested)
    changes=(("batch_tokens = selected_batch['per_rank'][1]['input_tokens']",
        "batch_tokens = worker._placement.witness(worker._placement.prior.load_policy(),batch_index,1)['input_tokens']"),
        ("route.namespace['_sustained_complete'](0,{'optimizer_step':1})",
         "route.namespace['_sustained_complete'](0,{'optimizer_step':1,'batch_index':0,'placement_witness':worker._placement.witness(worker._placement.prior.load_policy(),0,1)})"),
        ('route.namespace[\'_sustained_complete\'](repetition,dict(optimizer_step=repetition,repetition=repetition,',
         'route.namespace[\'_sustained_complete\'](repetition,dict(placement_witness=worker._placement.witness(worker._placement.prior.load_policy(),(repetition-1)%6,1),optimizer_step=repetition,repetition=repetition,'))
    changed=worker.seams.change(source,changes);inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==source
    filename=__file__+':same_full_MLP_context_selected_policy_only'
    linecache.cache[filename]=(len(changed),None,changed.splitlines(keepends=True),filename)
    scope=dict(nested.__globals__);exec(compile(changed,filename,'exec'),scope)
    callback=scope['nested']
    checks={kind:callback(worker,admitted,kind,fake,geometry,original) for kind in ('success','terminal_Work_failure')}
    success=checks['success'];group=success['grouped_receipts'][-1]['stats']['reuse']
    assert group['cached_pairs']==840 and group['cached_equal_checks']==1680 and group['native_logical_slices_avoided']==1680
    assert group['logical_slice_calls']==1680 and group['full_group_GEMMs']==group['sibling_hits']==840
    assert group['methods_restored'] and group['retained_cache_empty_after_close'] and not group['new_VJP_arithmetic']
    assert checks['terminal_Work_failure']['failed_terminal_retains_cache_and_raw']
    return checks

def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115))
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_PYC'));temporary=[];reads={};declared=set()
    # Frozen source-only RAM reuse: each cached open rechecks the exact stat identity.
    # Hashes remain computed from real initially read bytes; no receipt digests are substituted.
    original_open=Path.open;source_cache={};cache_served=[0]
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        resolved=path.resolve()
        if mode not in ('r','rb') or not resolved.is_relative_to(HERE) or resolved.suffix not in ('.py','.json','.md'):
            return original_open(path,mode,buffering,encoding,errors,newline)
        stat=resolved.stat();identity=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if str(resolved) not in source_cache:
            with original_open(resolved,'rb') as stream:raw=stream.read()
            source_cache[str(resolved)]=(identity,raw)
        else:
            previous,raw=source_cache[str(resolved)];assert previous==identity,'Frozen source changed during proof'
            cache_served[0]+=len(raw)
        return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf-8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    oldtemp=tempfile.TemporaryDirectory
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary;tempfile.tempdir='/tmp'
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','triton','numpy','transformers','safetensors')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'Reserved/actual output write forbidden';return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT):return
        if not path.is_file():return
        assert '/results/' not in str(path) and '/source_archive/' not in str(path) and '.trace.' not in path.name
        assert not any(part in path.name for part in ('actual-runtime-closure','actual-finite-closure','reader-source-closure','reader-runtime-closure','reader-finite-gate'))
        assert path.suffix in ('.py','.json','.md') and (path.is_relative_to(HERE) or str(path) in declared)
        assert path.stat().st_size<=16<<20
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size
        assert sum(reads.values())<=32<<20,(sum(reads.values()),str(path),sorted(reads.items(),key=lambda p:-p[1])[:8])
    sys.addaudithook(audit)
    prepare=load(HERE/(PREFIX+'prepare-v1.py'),'joint_source_preparation');worker=prepare.worker
    plan=prepare.build();declared.update(plan['source_sha256'])
    factories=[]
    def trace(frame,event,arg):
        if event=='call' and frame.f_code is worker._ready.build_route.__code__:factories.append(frame.f_code.co_filename)
        return trace
    sys.settrace(trace)
    try:route=worker.build_route(plan,None)
    finally:sys.settrace(None)
    assert len(factories)==1 and type(route.runtime) is worker.PlacementRuntime
    assert worker._inverse==worker._original
    snapshot=Path(plan['selected_worker_snapshot']).read_text()
    tensor=route.namespace['training_source'](snapshot,'candidate')
    cache_only=worker._placement.inverse(tensor)
    original=cache_only.replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
    assert hashlib.sha256(original.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    ast.parse(tensor);reject(lambda:worker._placement.transform(tensor))
    binding_original,binding_changed,changes=route.combined_binding_source
    inverse=binding_changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==binding_original
    assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
    policy=worker._placement.prior.load_policy();negative_markers=0
    for repetition in range(7):
        index=0 if repetition==0 else repetition-1
        for rank in range(6):
            witness=worker._placement.witness(policy,index,rank);value=(repetition,index,witness['unchanged_global_batch_sha256'],witness['input_tokens'])
            assert worker._candidate.marker(plan,rank,value)==witness
            reject(lambda rank=rank,value=value:worker._candidate.marker(plan,rank,(*value[:3],value[3]+1)));negative_markers+=1
    old_length_negative=None
    for index in range(6):
        for rank in range(6):
            old=plan['original_corpus']['batches'][index]['per_rank'][rank]['input_tokens']
            new=worker._placement.witness(policy,index,rank)['input_tokens']
            if old!=new:
                reject(lambda:worker._candidate.marker(plan,rank,(index+1,index,policy['batches'][index]['unchanged_global_batch_sha256'],old)))
                old_length_negative=dict(batch=index,rank=rank,old=old,selected=new);break
        if old_length_negative:break
    assert old_length_negative
    negatives=0
    for key in ('original_corpus','budget','checkpoint_identity','GPU_UUIDs','sustained_runtime','raw_resident'):
        if key not in plan:continue
        bad=deepcopy(plan);bad[key]=dict(mode='invalid') if key=='sustained_runtime' else None
        reject(lambda:worker.validate_combined_transition(bad));negatives+=1
    for key,field,value in (('hardware_aware_placement','orders',None),('hardware_aware_placement','numerical_cohort','old'),
        ('gate_up_base_cache','cap_bytes_per_rank',11333468161),('gate_up_base_cache','represented_input_equality',False),
        ('gate_up_base_cache','original_native_input_VJP',False),('gate_up_base_cache','roles',['down_proj'])):
        bad=deepcopy(plan);bad[key][field]=value;reject(lambda:worker.validate_combined_transition(bad));negatives+=1
    for key in plan['placement_prerequisites']:
        bad=deepcopy(plan);bad['placement_prerequisites'][key]['sha256']='0'*64
        reject(lambda:worker.validate_combined_transition(bad));negatives+=1
    bad=deepcopy(plan);bad['declared_earned_field_changes'].remove('hardware_aware_placement')
    reject(lambda:worker.validate_combined_transition(bad));negatives+=1
    admitted=deepcopy(plan);admitted.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','hardware_aware_placement','gate_up_base_cache'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    worker.validate_combined_transition(admitted,review=dict(placement_prerequisites=plan['placement_prerequisites'],gate_up_cache_prerequisites=worker._cache_refs,reviewed_source_sha256=plan['source_sha256']))
    physical=physical_launch(worker,plan)
    checks=joint_context(worker,admitted)
    previous=sys.argv
    try:
        sys.argv=[str(worker.ENTRY)]
        exec(compile(worker.ENTRY.read_text(),str(worker.ENTRY),'exec'),dict(__name__='__main__',__file__=str(worker.ENTRY)))
    finally:sys.argv=previous
    controller=load(HERE/(PREFIX+'controller-v1.py'),'joint_selected_policy_controller')
    assert controller._inverse==controller._original and controller.worker.ENTRY==worker.ENTRY
    rows=[]
    for rank in range(6):
        rank_rows=[]
        for step in range(7):
            index=0 if step==0 else step-1;w=worker._placement.witness(policy,index,rank);b=policy['batches'][index]
            rank_rows.append(dict(placement_witness=w,input_tokens=w['input_tokens'],target_tokens=w['target_tokens'],repetition=step,
                optimizer_step=1 if step==0 else step,warmup=step==0,profiled=False,batch_index=index,batch_sha256=b['unchanged_global_batch_sha256'],
                global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens']))
        report=dict(rank=rank,rows=rank_rows);rows.append(report)
        assert controller.selected_lengths(report,rank,plan,policy)==[r['input_tokens'] for r in rank_rows]
        for step in range(7):
            bad=deepcopy(report);bad['rows'][step]['placement_witness']['rank']=(rank+1)%6
            reject(lambda:controller.selected_lengths(bad,rank,plan,policy))
    assert sum(b['global_input_tokens'] for b in policy['batches'])==58910 and sum(b['global_target_tokens'] for b in policy['batches'])==2365
    for text in ('torch.manual_seed(7)','reset = not args.trajectory or repetition <= 1','optimizer = torch.optim.AdamW(parameters, lr=1e-5)',
        'loss = -logprobs.sum() * world / data["global_target_tokens"]','optimizer.step()'):
        assert tensor.count(text)==original.count(text)>0
    observed=sorted(p for p in reads if p.endswith('.py'))
    missing=[p for p in observed if p not in plan['source_sha256']];assert not missing,missing
    for suffix in ('integration-proof-v2.json','integration-proof-v3.json'):
        retained=worker.read(HERE/(worker.CAC+suffix));assert retained['passed'] and all(retained['gates'].values())
    assert not any(name in sys.modules for name in ('torch','triton','numpy','transformers','safetensors'))
    gates=dict(single_actual_Ready_factory=True,whole_worker_and_binding_inverses=True,cache_then_four_selection_two_witness_tensor_inverse=True,
        jointly_bound_actual_both_compiler_namespaces_and_current_entry=True,actual_physical_full_admission_and_both_nested_leases=True,
        all42_selected_marker_and_wrong_old_rank_lengths=True,all42_controller_selected_lengths_and_wrong_witness_reject=True,
        actual_joint_full_MLP_normal_ready_source_counts_and_restoration=True,actual_failed_terminal_retains_cache_inputs_outputs_and_raw=True,
        unchanged_native_input_VJP_grouped_witness_source_and_down_arithmetic=True,exact_five_earned_fields_and_unrelated_protected_negatives=True,
        complete_observed_imported_registry=True,unchanged_initializer_checkpoint_Adam_batch_normalization=True,
        physical_defaultoff_and_all_reserved_output_writes_forbidden=True,historical_closure_refs_no_payload_or_runtime_reread=True)
    compact_context={kind:{key:value for key,value in record.items() if key not in ('actual_raw_scope_stats','grouped_receipts','metadata_receipts')}
        for kind,record in checks.items()}
    compact_context['success']['grouped_reuse_counts']=checks['success']['grouped_receipts'][-1]['stats']['reuse']
    result=dict(schema='fixed_placement_exact_input_replay_Arm_A_source_proof_v1',passed=True,gates=gates,source_only=True,default_off=True,
        dispatch_allowed=False,framework_imports=0,GPU_calls=0,actual_runtime_reads=0,actual_archive_reads=0,actual_state_trace_reads=0,
        actual_queue_lock_calls=0,actual_admission_executed=False,actual_BF16_arrays=False,actual_autograd=False,actual_CUDA_joins=False,
        original_tensor_sha256=hashlib.sha256(original.encode()).hexdigest(),executed_training_source_sha256=hashlib.sha256(tensor.encode()).hexdigest(),
        numerical_cohort=worker._placement.COHORT,expected_cache_counts=worker.cache_counts(6),raw_gathers=827,async_gathers=413,sync_gathers=414,protocol_joins=1661,
        marker_negative_controls=negative_markers,wrong_old_rank_length=old_length_negative,protected_negative_controls=negatives,
        controller_wrong_witness_controls=42,physical_main=physical,joint_context=compact_context,
        reused_unchanged_cache_component_and_native_input_VJP_proof=ref(HERE/(worker.CAC+'integration-proof-v2.json')),
        reused_Ready_context_proof=ref(HERE/(worker.OLD+'proof-v4.json')),
        reviewed_source_sha256=plan['source_sha256'],observed_imported_sources=observed,unregistered_imported_sources=missing,
        qualification={key:False for key in ('fit','numerical','pilot','training_quality','comparable','performance','sustained')},
        remaining_holds=['Independent source review','Complete provider root admission','Separately reviewed original-six combined reader','Fresh exclusive fit/count/finite original-six','Reduction cohort numerical and matched control','Quality/comparable/600s qualification'],
        resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=120,source_metadata_cap=32<<20,
            source_metadata_bytes=sum(reads.values()),source_cache_bytes_served=cache_served[0],
            source_cache_scope='Real frozen bytes read once with exact stat-identity recheck; repeated source-only reads/hashes use those bytes in RAM',
            wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        completed_utc=datetime.now(timezone.utc).isoformat())
    assert not OUTPUT.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    final=prepare.build(proof=ref(OUTPUT));assert not PREPARATION.exists();PREPARATION.write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,gates=len(gates),source_metadata_bytes=result['resources']['source_metadata_bytes'],wall_seconds=result['resources']['wall_seconds'])))
if __name__=='__main__':main()
