"""Focused current compiler, actual entry/lease and exact placement source proof."""
import argparse,ast,builtins,hashlib,importlib.util,inspect,json,os,resource,sys,tempfile,time,types
from copy import deepcopy
from datetime import datetime,timezone
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-hardware-aware-placement-current-resume-20261011-'
OUTPUT=HERE/(PREFIX+'proof-v1.json');PREPARATION=HERE/(PREFIX+'prepare-integration-v1.json')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def ref(path):
    raw=Path(path).read_bytes();return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def reject(callback):
    try:callback()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Placement negative accepted')
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/placement_source_only_never_created_'+str(os.getpid())
    tempfile.tempdir='/tmp'
    temporary=[];prior_temporary=tempfile.TemporaryDirectory
    class DeclaredTemporary(prior_temporary):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=DeclaredTemporary
    reads={};declared=set();writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary);writes.append(str(path));return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT):return
        if not path.exists():return
        assert '/results/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
        assert path.suffix in ('.py','.json','.md') and (path.is_relative_to(HERE) or str(path) in declared)
        if path.is_file():reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    prep=load(HERE/(PREFIX+'prepare-v1.py'),'current_placement_held_prepare');worker=prep.worker;plan=prep.build();declared.update(plan['source_sha256'])
    route=worker.build_route(plan,None);snapshot=Path(plan['selected_worker_snapshot']).read_text()
    changed=route.namespace['training_source'](snapshot,'candidate')
    prior_tensor=worker._placement.inverse(changed)
    original_hash=hashlib.sha256(prior_tensor.encode()).hexdigest()
    prior_plan=worker.read(worker.PRIOR_PREP)
    control=plan['root_binding']['fresh_matching_control']
    assert control['default_off'] and not control['dispatch_allowed'] and control['assignment']=='original'
    assert control['executed_training_source_sha256']==prior_plan['source_check']['executed_training_source_sha256']
    assert control['GPU_UUIDs']==plan['GPU_UUIDs'] and control['budget']==plan['budget']
    assert control['original_global_batch_sha256']==[b['sha256'] for b in plan['original_corpus']['batches']]
    assert control['productive_updates']==6 and control['productive_batch_indices']==list(range(6))
    assert control['metric_boundary']==plan['sustained_runtime']['metric_boundary'] and control['same_interval_board_energy_required']
    assert not control['instrumented_V6_comparison_allowed'] and control['comparable_gain_held']
    assert original_hash==prior_plan['source_check']['executed_training_source_sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    assert worker._inverse==worker._original and worker._placement.inverse(changed)==prior_tensor
    ast.parse(changed);reject(lambda:worker._placement.transform(changed))
    assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
    assert route.runtime.__class__ is worker.PlacementRuntime
    # Execute each exact new namespace-update statement with minimal strict private dictionaries.
    for name,target in (('raw_outer_source','globals_'),('route_main_source','namespace')):
        bound=route.namespace[name];assert bound.__defaults__[2]==target and bound.__defaults__[1].startswith(target+'.update(_sustained_runtime=')
        namespace={target:{},'_placement_route':worker._placement}
        statement=target+'.update(_placement_route=_placement_route)'
        exec(compile(statement,'<actual_private_placement_namespace_update>','exec'),namespace)
        assert namespace[target]['_placement_route'] is worker._placement
    policy=worker._placement.prior.load_policy()
    for index,batch in enumerate(policy['batches']):
        assert sorted(batch['order_by_rank'])==list(range(6))
        witnesses=[worker._placement.witness(policy,index,rank) for rank in range(6)]
        assert sorted(w['original_example_index'] for w in witnesses)==list(range(6))
        assert sum(w['target_tokens'] for w in witnesses)==batch['global_target_tokens']
        assert sum(w['input_tokens'] for w in witnesses)==batch['global_input_tokens']
        for rank,witness in enumerate(witnesses):
            example=batch['examples'][batch['order_by_rank'][rank]]
            assert all(witness[k]==example[k] for k in ('instance_id','input_tokens','target_tokens','loss_start','input_ids_sha256','supervised_positions_sha256','unchanged_example_sha256'))
            assert Fraction(6,batch['global_target_tokens'])*Fraction(1,6)==Fraction(1,batch['global_target_tokens'])
    assert sum(b['global_target_tokens'] for b in policy['batches'])==2365 and sum(b['global_input_tokens'] for b in policy['batches'])==58910
    for text in ('torch.manual_seed(7)','reset = not args.trajectory or repetition <= 1','optimizer = torch.optim.AdamW(parameters, lr=1e-5)',
        'loss = -logprobs.sum() * world / data["global_target_tokens"]','optimizer.step()'):
        assert changed.count(text)==prior_tensor.count(text)>0
    # Reuse the frozen exact physical-main/full-admission/real nested queued-leases seam.
    path=HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-proof-v3.py'
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='29f7188b544ef8e6506edf19dc8cdfcb96226010119d7647ec9c5d4cba648653'
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    original_launch=ast.get_source_segment(raw.decode(),node)
    seams=(('gate_up_cache_prerequisites=worker._cache_refs','placement_prerequisites=prep[\'placement_prerequisites\']'),
        ("'two_buffer_prefetch','gate_up_base_cache'","'two_buffer_prefetch','hardware_aware_placement'"))
    launch_source=original_launch
    for before,after in seams:assert launch_source.count(before)==1;launch_source=launch_source.replace(before,after,1)
    assert launch_source.count("nested.append(frame.f_code.co_filename)")==1
    launch_source=launch_source.replace("nested.append(frame.f_code.co_filename)",
        "nested.append(frame.f_code.co_filename)\n                assert frame.f_globals['_placement_route'].__file__==str(worker._place_path)",1)
    inverse=launch_source.replace("nested.append(frame.f_code.co_filename)\n                assert frame.f_globals['_placement_route'].__file__==str(worker._place_path)","nested.append(frame.f_code.co_filename)",1)
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original_launch
    scope=dict(globals());scope.update(NS=types.SimpleNamespace,ref=ref,load=load)
    exec(compile(launch_source,'<frozen_actual_physical_lease_proof_placement_names_inverse>','exec'),scope)
    positive=scope['launch'](worker,plan)
    # An admitted source-only map exactly equals the map published below, not a richer hidden provider fixture.
    published=dict(plan['source_sha256'])
    for path in (str(worker.ENTRY),str(HERE/(PREFIX+'controller-v1.py')),str(worker._place_path),str(worker._placement.ROUTE),str(worker._placement.prior.POLICY)):
        assert published[path]==ref(path)['sha256']
    negatives=0
    for name in ('original_corpus','budget','checkpoint_identity','GPU_UUIDs'):
        bad=deepcopy(plan);bad[name]=None;reject(lambda bad=bad:worker.validate_placement_transition(bad));negatives+=1
    for change in ('orders','numerical_cohort','policy'):
        bad=deepcopy(plan);bad['hardware_aware_placement'][change]=None;reject(lambda bad=bad:worker.validate_placement_transition(bad));negatives+=1
    bad=deepcopy(plan);bad['declared_earned_field_changes'].remove('hardware_aware_placement');reject(lambda:worker.validate_placement_transition(bad));negatives+=1
    # Exact witness precondition of actual complete method rejects a wrong rank/example before its unchanged parent body.
    witness=worker._placement.witness(policy,0,0)
    reject(lambda:route.runtime.complete(0,dict(batch_index=0,placement_witness={**witness,'rank':1})));negatives+=1
    # Rank is normally established only by real Ready; synthetic rank here tests only the newly added witness guard.
    route.runtime.rank=0
    reject(lambda:route.runtime.complete(0,dict(batch_index=0,placement_witness={**witness,'original_example_index':0})));negatives+=1
    previous=sys.argv
    try:
        sys.argv=[str(worker.ENTRY)];default=dict(__name__='__main__',__file__=str(worker.ENTRY));exec(compile(worker.ENTRY.read_text(),str(worker.ENTRY),'exec'),default)
    finally:sys.argv=previous
    # Controller source identity is independently imported with argv sanitized.
    controller=load(HERE/(PREFIX+'controller-v1.py'),'source_only_placement_controller')
    assert controller.inverse==controller.original and controller.worker.ENTRY==worker.ENTRY
    retained=worker.read(HERE/(worker.OLD+'proof-v4.json'));retained_review=worker.read(HERE/(worker.OLD+'independent-review-v4.json'))
    assert retained['passed'] and retained_review['source_review_passed']
    gates=dict(exact_current_ReadyV4_tensor_and_worker_whole_inverse=True,both_private_compiler_namespaces_bound=True,
        current_worker_identity_and_queued_namespace=True,actual_physical_main_full_admission_and_real_nested_leases=True,
        exact_published_mandatory_provider_map=True,unchanged_intact_batches_token_suffix_and_total_normalization=True,
        all36_rank_placement_witnesses_and_bijections=True,unchanged_seed_initializer_reset_Adam_checkpoint_arithmetic=True,
        explicit_placement_contract_and_new_reduction_cohort=True,protected_field_and_wrong_witness_negatives=True,
        exact_controller_identity_inverse_defaultoff=True,prior_Ready_normal_context_and_cleanup_evidence_reused=True)
    assert not any(n in sys.modules for n in ('torch','triton','numpy','transformers','safetensors'))
    observed_sources=sorted(path for path in reads if path.endswith('.py'))
    missing_sources=[path for path in observed_sources if path not in published]
    assert not missing_sources, missing_sources
    gates['all_observed_imported_source_paths_in_actual_preparation_registry']=True
    gates['fresh_matching_unprofiled_control_held_contract_exact']=True
    result=dict(schema='current_ReadyV4_fixed_placement_source_proof_v1',passed=True,gates=gates,negative_controls=negatives,
        source_only=True,default_off=True,dispatch_allowed=False,framework_imports=0,GPU_calls=0,actual_artifact_reads=0,actual_token_document_reads=0,
        actual_archive_reads=0,actual_queue_calls=0,actual_lock_calls=0,retained_tensor_bytes_read=0,actual_admission_executed=False,
        exact_current_source_inverse_sha256=original_hash,executed_training_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        numerical_cohort=worker._placement.COHORT,all_qualification_held=True,full_fit_unknown=True,comparable_gain_held=True,
        physical_main=positive,reviewed_source_sha256=published,observed_imported_source_paths=observed_sources,unregistered_observed_source_paths=missing_sources,
        reused_placement_proof=ref(HERE/(worker._placement.OLD+'training-route-proof-v1.json')),
        reused_Ready_proof=ref(HERE/(worker.OLD+'proof-v4.json')),reused_Ready_review=ref(HERE/(worker.OLD+'independent-review-v4.json')),
        compiler_scope='Exact current tensor source and private injected update statements; physical nested lease path exercises both actual source generators. No framework/model/runtime evidence.',
        remaining_holds=['Independent source review','Complete-provider root helper/admission and current UUID leases','Changed-assignment reader with all-rank witnesses',
            'Actual original-six source/runtime/fit/finite and reduction cohort checks','Fresh matched unprofiled ReadyV4 control before comparable timing promotion'],
        resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        created_utc=datetime.now(timezone.utc).isoformat())
    assert not OUTPUT.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    final=prep.build(proof=ref(OUTPUT));final['source_preparation_verification'].update(source_only=True,all_qualification_held=True)
    assert not PREPARATION.exists();PREPARATION.write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,gates=len(gates),proof=ref(OUTPUT),preparation=ref(PREPARATION),resources=result['resources'])))
if __name__=='__main__':main()
