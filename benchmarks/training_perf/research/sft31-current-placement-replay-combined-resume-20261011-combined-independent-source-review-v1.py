"""Independent Arm A composition review; frozen cache/placement controls reused."""
import ast,hashlib,importlib.util,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-replay-combined-resume-20261011-'
OUTPUT=H/(P+'combined-independent-source-review-v1.json');GUIDE=H/(P+'combined-independent-source-review-v1.md')
PINS={
 'candidate-v1.py':(4268,'4ee0bf86771064f74d911e8eb923b937648873096362c0740ebe1f854fbe295c'),
 'worker-v1.py':(10858,'60549f9ed712e888d4d6865cb33f67160d3008c48d4b2e91b9693ea948bc2cd5'),
 'controller-v1.py':(2789,'348a89b3376bafe9779e0ebaa108ccb0d0fa40e98708266a57350629918503fa'),
 'prepare-v1.py':(6078,'25ab87968998233f67d50dff28609b565d86927087d2d87ee11b3c7d2ec2a2fb'),
 'source-proof-v1.py':(19419,'40e085c29b5228e0a65943ae02bd9f0ff41e24c8493f8143310b15b209cea75f'),
 'source-proof-v1.json':(182942,'c1366d82062f649ea1cb310c121a404685ad2572c15d9de7ec56c43acc7e19bf'),
 'prepare-integration-v1.json':(217867,'5aeec6a54b2085cccdac5d6d8a89776134271274ea86342cd661d6d425f10900'),
 'guide-v1.md':(2553,'bf419bac1035525ddb4e4cd0139f56c0dd522ff8960422e7ea36b7d8c89f6317')}
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError,TypeError):return True
    raise AssertionError('Invalid combined source contract accepted')
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115));sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/ArmA_review_no_pyc_'+str(os.getpid());tempfile.tempdir='/tmp'
    temporary=[];oldtemp=tempfile.TemporaryDirectory;reads={};declared=set();source_cache={};RAM_served=[0];original_open=Path.open
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        resolved=path.resolve()
        if mode not in ('r','rb') or not resolved.is_relative_to(H) or resolved.suffix not in ('.py','.json','.md'):
            return original_open(path,mode,buffering,encoding,errors,newline)
        st=resolved.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if str(resolved) not in source_cache:
            with original_open(resolved,'rb') as stream:raw=stream.read()
            source_cache[str(resolved)]=(identity,raw)
        else:
            previous,raw=source_cache[str(resolved)];assert previous==identity;RAM_served[0]+=len(raw)
        return io.BytesIO(raw) if mode=='rb' else io.StringIO(raw.decode('utf-8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,GUIDE) or any(path.is_relative_to(t) for t in temporary),'No actual/reserved writes';return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.is_file():return
        assert '/results/' not in str(path) and '/sources/' not in str(path) and '/source_archive/' not in str(path)
        assert not any(word in path.name for word in ('actual-runtime-closure','actual-finite-closure','reader-source-closure','reader-runtime-closure','reader-finite-gate','reader-finite-closure'))
        assert path.suffix in ('.py','.json','.md') and (path.is_relative_to(H) or str(path) in declared)
        assert path.stat().st_size<=16<<20;reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    refs={}
    for suffix,(size,digest) in PINS.items():
        path=H/(P+suffix);refs[suffix]=pin(path);assert refs[suffix]['bytes']==size and refs[suffix]['sha256']==digest and path.stat().st_mode&0o222==0
    plan=json.loads((H/(P+'prepare-integration-v1.json')).read_bytes());proof=json.loads((H/(P+'source-proof-v1.json')).read_bytes())
    declared.update(plan['source_sha256']);assert len(declared)==657 and proof['passed'] and all(proof['gates'].values())
    worker=load(H/(P+'worker-v1.py'),'independent_joint_worker');controller=load(H/(P+'controller-v1.py'),'independent_joint_controller')
    assert worker._inverse==worker._original and controller._inverse==controller._original
    assert worker.NEW_FIELDS==worker.PLACE_FIELDS|worker.CACHE_FIELDS and len(worker.NEW_FIELDS)==5
    assert set(worker.EARNED_FIELD_CHANGES)-set(worker._ready.EARNED_FIELD_CHANGES)==worker.NEW_FIELDS
    assert set(plan['declared_earned_field_changes'])==set(worker.EARNED_FIELD_CHANGES)
    worker.validate_combined_transition(plan)
    factories=[]
    def trace(frame,event,arg):
        if event=='call' and frame.f_code is worker._ready.build_route.__code__:factories.append(frame.f_code.co_filename)
        return trace
    sys.settrace(trace)
    try:route=worker.build_route(plan,None)
    finally:sys.settrace(None)
    assert len(factories)==1 and type(route.runtime) is worker.PlacementRuntime
    original,changed,changes=route.combined_binding_source;inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original and len(changes)==3
    # Exact cache clone/equality/native-VJP/retirement body is unchanged; only factory and selected marker differ.
    cache_ref=pin(H/(worker.CAC+'binding-v2.py'));assert cache_ref['sha256']=='090740647121081ea42918d317423d9bc335a8a4f5227fbdc43af6457b526bcb'
    lifetime=worker.read(H/(worker.CAC+'independent-cache-review-v2.json'))
    learner=worker.read(H/(worker.CAC+'independent-learner-review-v4-complete-provider-map-v1.json'))
    placement_review=worker.read(H/(worker.PLACEMENT+'independent-review-v1.json'))
    assert all(r['source_review_passed'] and not r['blockers'] for r in (lifetime,learner,placement_review))
    success=proof['joint_context']['success'];failure=proof['joint_context']['terminal_Work_failure']
    assert success['actual_normal_ready_executed'] and success['actual_installed_full_MLP_grouped_callback']
    assert success['MLP60_grouped_and_instance_methods_outer_checkpoints_attention_alias_restored'] and success['factory_loader_ACTIVE_STRICT_SCOPES_MLP_INSTALL_restored']
    assert failure['failed_terminal_retains_cache_and_raw'] and not success['actual_native_math_executed']
    snapshot=Path(plan['selected_worker_snapshot']).read_text();tensor=route.namespace['training_source'](snapshot,'candidate')
    cache_only=worker._placement.inverse(tensor)
    original_tensor=cache_only.replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
    assert hashlib.sha256(original_tensor.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    assert hashlib.sha256(tensor.encode()).hexdigest()==proof['executed_training_source_sha256']==plan['source_check']['executed_training_source_sha256']
    for text in ('torch.manual_seed(7)','reset = not args.trajectory or repetition <= 1','optimizer = torch.optim.AdamW(parameters, lr=1e-5)','loss = -logprobs.sum() * world / data["global_target_tokens"]','optimizer.step()'):
        assert tensor.count(text)==original_tensor.count(text)>0
    assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
    frozen=load(H/(P+'source-proof-v1.py'),'frozen_joint_physical_fixture');physical=frozen.physical_launch(worker,plan)
    assert physical['full_actual_admissions']==3 and len(physical['actual_nested_lease_wrappers'])==2 and physical['pre_model_stop']
    policy=worker._placement.prior.load_policy();negative=[];selected=[]
    for rank in range(6):
        rows=[]
        for repetition in range(7):
            index=0 if repetition==0 else repetition-1;w=worker._placement.witness(policy,index,rank);b=policy['batches'][index]
            marker=(repetition,index,b['unchanged_global_batch_sha256'],w['input_tokens']);assert worker._candidate.marker(plan,rank,marker)==w
            rejects(lambda rank=rank,marker=marker:worker._candidate.marker(plan,rank,(*marker[:3],marker[-1]+1)));negative.append('selected_marker:'+str(rank)+':'+str(repetition))
            rows.append(dict(placement_witness=w,input_tokens=w['input_tokens'],target_tokens=w['target_tokens'],repetition=repetition,optimizer_step=max(1,repetition),warmup=repetition==0,profiled=False,batch_index=index,batch_sha256=b['unchanged_global_batch_sha256'],global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens']))
        report=dict(rank=rank,rows=rows);lengths=controller.selected_lengths(report,rank,plan,policy);assert lengths==[r['input_tokens'] for r in rows];selected.append(lengths)
        bad=deepcopy(report);bad['rows'][2]['placement_witness']['rank']=(rank+1)%6;rejects(lambda:controller.selected_lengths(bad,rank,plan,policy));negative.append('controller_witness:'+str(rank))
    assert controller.BEFORE not in controller._source and controller._source.count(controller.AFTER)==1
    assert controller.verify_cache.__code__.co_code==controller._cache.verify_cache.__code__.co_code
    for key in worker.NEW_FIELDS:
        bad=deepcopy(plan);bad['declared_earned_field_changes'].remove(key);rejects(lambda:worker.validate_combined_transition(bad));negative.append('missing_earned:'+key)
    for key in ('original_corpus','GPU_UUIDs','checkpoint_identity','budget','sustained_runtime'):
        bad=deepcopy(plan);bad[key]=None;rejects(lambda:worker.validate_combined_transition(bad));negative.append('unrelated_protected:'+key)
    for key in plan['placement_prerequisites']:
        bad=deepcopy(plan);bad['placement_prerequisites'][key]['sha256']='0'*64;rejects(lambda:worker.validate_combined_transition(bad));negative.append('prerequisite:'+key)
    mandatory=[str(H/(P+'worker-v1.py')),str(H/(P+'controller-v1.py'))]+[str(H/name) for name in
        ('sft31-current-attention-fused-pack-training-resume-20261010-installer-v1.py','sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py','sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py','sft31-current-P2P-two-buffer-prefetch-resume-20261010-binding-v1.py','sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py','sft31-current-ten-minute-sustained-resume-20261010-worker-v3.py','sft31-current-ten-minute-sustained-resume-20261010-installer-v1.py','sft31-current-ten-minute-sustained-resume-20261010-candidate-v1.py')]
    assert all(name in plan['source_sha256'] for name in mandatory)
    observed=[name for name in reads if name.endswith('.py') and name!=str(Path(__file__))]
    assert all(name in plan['source_sha256'] for name in observed if name!=str(H/(worker.CAC+'independent-cache-review-v2.json')))
    assert all(plan['source_sha256'][name]==hashlib.sha256(source_cache[name][1]).hexdigest() for name in observed if name in source_cache)
    assert plan['expected_cache_counts']==worker.cache_counts(6) and (proof['raw_gathers'],proof['async_gathers'],proof['sync_gathers'],proof['protocol_joins'])==(827,413,414,1661)
    assert not any(name in sys.modules for name in ('torch','numpy','triton','transformers','safetensors'))
    gates=dict(eight_frozen_packet_pins_and_complete657_published_map=True,single_actual_Ready_factory=True,whole_worker_controller_cache_binding_and_c1f_tensor_inverses=True,
        actual_both_compiler_globals_current_self_identity_and_full_admissions=True,exact_cache_lifetime_equality_native_VJP_body_unchanged_prior_controls_reused=True,
        all42_policy_markers_and_controller_selected_lengths=True,global_batches_normalization_seed_reset_Adam_unchanged=True,
        exact_five_earned_fields_and_unrelated_protected_guards=True,exact_historical_source_runtime_refs_no_artifact_reads=True,
        complete_observed_imported_and_ten_mandatory_provider_map=True,originalsix_cache_raw_counts_and_quality_held=True)
    record=dict(schema='independent_fixed_placement_exact_replay_combination_source_review_v1',source_review_passed=True,blockers=[],gates=gates,negative_controls=negative,
        packet=refs,reviewed_source_sha256=plan['source_sha256'],mandatory_provider_paths=mandatory,observed_imported_sources=observed,
        original_tensor_sha256=hashlib.sha256(original_tensor.encode()).hexdigest(),executed_training_source_sha256=hashlib.sha256(tensor.encode()).hexdigest(),selected_lengths=selected,
        physical_main=physical,reused_independent_cache_review=pin(H/(worker.CAC+'independent-cache-review-v2.json')),reused_independent_cache_learner_review=pin(H/(worker.CAC+'independent-learner-review-v4-complete-provider-map-v1.json')),
        reused_independent_placement_review=pin(H/(worker.PLACEMENT+'independent-review-v1.json')),actual_GPU_calls=0,framework_imports=0,actual_artifact_reads=0,actual_admission_executed=False,actual_native_BF16_math=False,
        scope='Physical source predicate/ordering fixture uses declared strict metadata/hash/lease collaborators through actual functions. No real queue, model, runtime/archive/state/trace or payload reads. Frozen seven-cycle cache context proof is reused through exact binding inverse; no numerical or fit claim.',
        qualification={k:False for k in ('fit','numerical','pilot','quality','comparable','performance','sustained')},remaining_holds=['Independent exact helper/root actual source admission','Separately reviewed combined original-six runtime reader','Fresh exclusive fit/count/finite screen','Reduction-cohort numerical and matched control/quality/sustained qualification'],
        created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=120,source_metadata_cap=32<<20,source_metadata_bytes=sum(reads.values()),RAM_source_bytes_served=RAM_served[0],wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    assert not OUTPUT.exists() and not GUIDE.exists();OUTPUT.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    GUIDE.write_text('Arm A independent source review PASS '+str(len(gates))+' gates/'+str(len(negative))+' negative controls. One Ready factory and actual two compiler/lease namespaces are bound; exact cache and controller inverses retain native VJP/cache lifetime/equality and earn only selected policy lengths. All42 witnesses preserve six global batches, normalization, seed/reset/Adam and distinct reduction cohort. The published map contains all657 PREP sources and the mandatory ten provider keys.\n\nSource/metadata descriptor controls only; no actual GPU/framework/payload/archive/runtime/queue calls. Existing cache seven-cycle and failed-join controls are reused by exact source inverse. Actual root admission, combined reader, fresh fit/finite, numerical, matched performance and quality remain held.\n')
    print(json.dumps(dict(source_review_passed=True,gates=len(gates),negative_controls=len(negative),resources=record['resources'])))
if __name__=='__main__':main()
