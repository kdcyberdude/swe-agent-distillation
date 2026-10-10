"""Focused V6 identity/cap successor proof; every permit artifact is strict RAM metadata."""
from datetime import datetime,timezone
import ast
import contextlib,copy,hashlib,io,json,os,resource,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
SOURCE=H/(PREFIX+'actual-reader-v3.py')
PROOF=H/(PREFIX+'actual-reader-proof-v3.json')
PREPARATION=H/(PREFIX+'actual-reader-preparation-v3.json')

def pin(path):
    raw=Path(path).read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def reject(callback):
    try:callback()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Unqualified V6 decoder permit accepted')

def permit_fixture(reader,source_sha,admitted,prep,change=None):
    """Real JSON SHA/size checks and exact pinned V6 metadata, with no external writes."""
    values={};calls=[]
    def add(name,value):
        raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        ref=dict(path='/strict_RAM/'+name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        values[ref['path']]=(ref,raw);return ref
    for key,ref in reader.ADMITTED_REFS.items():
        values[ref['path']]=(ref,admitted[key][1])
    prep_ref=prep[0];values[prep_ref['path']]=prep
    refs=reader.ADMITTED_REFS
    c0=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
    if change=='failed_C0':c0['exit_code']=1
    receipt=add('C0',c0)
    source=add('source',dict(schema='root_actual_training_source_archive_closure_v1',passed=True,
        current_and_archived_sources_closed=True,AP=refs['GPU_AP'],MF=refs['GPU_MF'],executed_training_source_sha256=reader.PROFILE_TENSOR_SHA))
    runtime=add('runtime',dict(runtime_metadata_closure_passed=True,source_runtime_counts_and_cleanup_passed=True,
        combined_source_and_runtime_closure_passed=True,actual_productive_updates=6,GPU_AP=refs['GPU_AP'],GPU_MF=refs['GPU_MF'],
        actual_source_archive=source,measured_loop=dict(profiling_diagnostic=True,comparable_with_unprofiled=False),actual_evidence=dict(C0=receipt)))
    support=dict(schema='combined_profile_original6_runtime_support_v1',passed=True,controller_sha256=reader.CONTROLLER_SHA,
        GPU_AP=refs['GPU_AP'],GPU_MF=refs['GPU_MF'],actual_source_runtime=runtime,profiled_rows_by_rank=[[False,True,False,False,False,False,False]]*6,
        all6_UUID_card_descriptor_inputshape_joined=True,counts=dict(raw_gathers=827,async_gathers=413,training_protocol_joins=1654,private_VJPs=4900),
        all6_cleanup_and_actual_sparse_calibration_passed=True,metadata_stage=True,raw_trace_independent_hash=False)
    if change=='fake_raw_hash':support['raw_trace_independent_hash']=True
    if change=='not_metadata_stage':support['metadata_stage']=False
    support=add('support',support)
    cost=dict(root_authorized=True,CPU_affinity=[46],CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=24<<30,
        wall_hard_seconds=300,total_logical_bytes_cap=6240<<20,exclusive_trace_reader=True)
    if change=='old_RAM':cost['RAM_hard_bytes']=4<<30
    if change=='old_total':cost['total_logical_bytes_cap']=448<<20
    if change=='old_CPU':cost['CPU_affinity']=[43]
    if change=='wall_overrun':cost['wall_hard_seconds']=301
    cost=add('cost',cost)
    lease=add('lease',dict(leases_released=True,GPU_UUIDs=admitted['GPU_AP'][0]['GPU_UUIDs'],actual_C0=receipt,
        job_label=admitted['GPU_AP'][0]['job_label'],reader_cost=cost,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        observed_monotonic_ns=time.monotonic_ns()))
    review=add('reader_review',dict(source_review_passed=True,reviewed_source_sha256={str(SOURCE):source_sha}))
    permit=dict(schema='combined_profile_root_reader_permit_v2',root_authorized_after_C0=True,leases_released=True,
        job_label=admitted['GPU_AP'][0]['job_label'],PREP=prep_ref,**refs,actual_source_archive=source,actual_source_runtime=runtime,
        diagnostic_runtime_support=support,actual_C0=receipt,reader_review=review,root_cost=cost,lease_release=lease,
        reader_sha256=source_sha,ranks=[dict(rank=r) for r in range(6)],
        output=str(reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/admitted['GPU_AP'][0]['job_label']))
    if change=='old_job':permit['job_label']=permit['job_label'].removesuffix('6')+'4'
    class RAMRead:
        def read(self,reference,cap,kind='metadata'):
            ref,raw=values[reference['path']]
            assert reference==ref and len(raw)==ref['bytes']<=cap and hashlib.sha256(raw).hexdigest()==ref['sha256']
            calls.append((reference['path'],kind));assert kind=='metadata'
            return json.loads(raw)
    return permit,RAMRead(),calls

def host_ROI_controls(reader,plan):
    def x(name,cat,start,duration,tid=1,pid=77,extra=None):
        args={} if extra is None else dict(extra)
        if cat in ('kernel','gpu_memcpy','gpu_memset'):args['device']=0
        return dict(name=name,cat=cat,ph='X',ts=start,dur=duration,pid=pid,tid=tid,args=args)
    names=[f'combined/rank0/Adam1/{name}/{ordinal}' for ordinal,name in enumerate(('native_frozen_forward','raw_P2P/_issue'))]
    ledger=dict(schema='fresh_combined_profile_rank_v2',rank=0,GPU_UUID=plan['GPU_UUIDs'][0],device=dict(rank=0,name='synthetic-card'),
        completed=True,methods_restored=True,failures=[],diagnostic_only=True,comparable_with_unprofiled=False,
        calls=[dict(label=name,source=dict(path=str(H/(PREFIX+'worker-v6.py')),line=1,code_sha256='a'*64),
            properties=dict(phase='forward',stem='model.layers.0.mlp.gate_proj'),inputs=[]) for name in names])
    # Calibration CPU wrapper may finish before asynchronous work; it is no GPU-time denominator.
    calibration=dict(traceEvents=[x('combined_sparse_calibration','user_annotation',0,1,pid=999),
        x('combined_sparse_calibration','gpu_user_annotation',2,8),x('matmul','kernel',3,5)])
    calibrated=reader.calibration(calibration,0)
    baseline=dict(traceEvents=[x('SFT31/complete_update','user_annotation',0,100,pid=999),
        x(names[0],'gpu_user_annotation',10,30),x(names[1],'gpu_user_annotation',20,40,tid=2),
        x('native_marlin','kernel',10,20),x('nccl_raw','kernel',20,40,tid=2),x('copy','gpu_memcpy',75,10,tid=2)])
    def decode(value):return reader.decode(value,ledger,calibrated,0,plan['source_sha256'])
    results=[]
    for count in (0,2,1):
        trace=copy.deepcopy(baseline)
        if count>=1:trace['traceEvents'].append(x('SFT31/complete_update','gpu_user_annotation',5,40))
        if count==2:trace['traceEvents'].append(x('SFT31/complete_update','gpu_user_annotation',15,55,tid=2))
        result=decode(trace)
        assert result['ROI_ns']==result['host_complete_update_ns']==100000 and result['profiled_update_ROI_ns']==[0,100000]
        assert result['device_busy_union_ns']==60000 and result['device_idle_ns']==40000
        assert result['compute_union_ns']==20000 and result['transfer_union_ns']==50000 and result['compute_transfer_overlap_ns']==10000
        assert sum(result['disjoint_cells_ns'].values())==100000 and result['GPU_complete_update_annotation_count']==count
        assert result['source_family_device_union_ns']['native_frozen_forward/forward/gate_proj']==20000
        assert result['source_family_device_union_ns']['raw_P2P/_issue']==40000
        assert result['CPU_duration_assigned_to_device_activity'] is False and result['GPU_complete_update_annotation_required'] is False
        results.append(dict(top_GPU_annotations=count,ROI_ns=result['ROI_ns'],device_busy_union_ns=result['device_busy_union_ns']))
    for name in ('missing_host','duplicate_host','outside_host','wrong_device'):
        bad=copy.deepcopy(baseline)
        if name=='missing_host':bad['traceEvents'].pop(0)
        if name=='duplicate_host':bad['traceEvents'].append(copy.deepcopy(baseline['traceEvents'][0]))
        if name=='outside_host':bad['traceEvents'][4]['dur']=81
        if name=='wrong_device':bad['traceEvents'][4]['args']['device']=1
        reject(lambda bad=bad:decode(bad))
    no_causal=copy.deepcopy(baseline);no_causal['traceEvents'][3]['tid']=3
    assert decode(no_causal)['unclassified_device_events']['kernel']==1
    exact=copy.deepcopy(baseline);exact['traceEvents'].pop(1)
    exact['traceEvents'] += [x(names[0],'user_annotation',5,35,pid=999,extra={'External id':8}),
        x('cudaLaunchKernel','cuda_runtime',9,1,pid=999,extra={'External id':8,'correlation':123})]
    next(e for e in exact['traceEvents'] if e['name']=='native_marlin')['args']['correlation']=123
    assert decode(exact)['attribution_event_counts']['exact_GPU_launch_correlation']==1
    conflict=copy.deepcopy(baseline)
    conflict['traceEvents'] += [x(names[1],'user_annotation',5,35,pid=999,extra={'External id':8}),
        x('cudaLaunchKernel','cuda_runtime',9,1,pid=999,extra={'External id':8,'correlation':123})]
    next(e for e in conflict['traceEvents'] if e['name']=='native_marlin')['args']['correlation']=123
    assert decode(conflict)['unclassified_device_events']['kernel']==1
    # Exact frozen producer source generator puts gradient/Adam/final-sync before export,
    # under the same complete_update context; admitted tensor SHA is the unchanged source pin.
    path=H/'sft31_host_layout_critical_profile_resume_20261008_worker_v3.py';raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==plan['source_sha256'][str(path)]
    fork=next(n for n in ast.parse(raw) .body if isinstance(n,ast.FunctionDef) and n.name=='fork_source')
    body=ast.get_source_segment(raw.decode(),fork)
    assert 'torch.profiler.record_function("SFT31/complete_update")' in body
    assert 'SFT31/final_sync' in body and 'dist.barrier()' in body and 'torch.cuda.synchronize()' in body
    assert "begin, end = '        gradient_start = time.perf_counter()\\n', '        stop = energy.snapshot()\\n'" in body
    assert "source[:a]+''.join('    '+line if line.strip() else line for line in tail.splitlines(True))+source[b:]" in body
    return dict(realistic_cases=results,negative_controls=4,causal_ambiguity_controls=3,
        bracket_generator=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
        unchanged_admitted_profiled_training_source_sha256=reader.PROFILE_TENSOR_SHA,
        scope='Host completed update elapsed ROI; compute/transfer/busy unions consist only of captured device intervals')

def main():
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(59,59))
    sys.dont_write_bytecode=True;started=time.monotonic();reads=[];writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','pynvml','transformers','safetensors')
        if event in ('os.rename','os.remove','os.mkdir','os.rmdir'):raise AssertionError('No external mutation')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert path in (PROOF,PREPARATION);writes.append(str(path));return
        assert '/gpu_queue/jobs/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
        assert path.suffix not in ('.safetensors','.pt','.pth','.npy','.npz')
        if path.is_file() and path.is_relative_to(H.parents[2]):
            size=path.stat().st_size;assert size<=1<<20
            reads.append((str(path),size));assert sum(n for _,n in reads)<=32<<20
    sys.addaudithook(audit)
    ns=dict(__name__='held_V6_decoder_source_proof',__file__=str(SOURCE));exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),ns)
    reader=types.SimpleNamespace(**ns);source_ref=pin(SOURCE)
    assert reader._inverse3==reader._original3
    assert (reader.TRACE_CAP,reader.TOTAL_CAP,reader.EVENT_CAP,reader.COMPANION_CAP,reader.CALIBRATION_CAP,reader.METADATA_CAP,reader.REPORT_CAP,reader.CALL_CAP)==(1024<<20,6240<<20,4000000,4<<20,256<<10,32<<20,4<<20,16384)
    worst_case=6*(reader.TRACE_CAP+reader.COMPANION_CAP+reader.CALIBRATION_CAP)+reader.METADATA_CAP
    assert worst_case==int(6201.5*(1<<20)) and worst_case<reader.TOTAL_CAP
    admitted={}
    for key,ref in reader.ADMITTED_REFS.items():
        raw=Path(ref['path']).read_bytes();assert len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256'];admitted[key]=(json.loads(raw),raw)
    prep_path=H/(PREFIX+'prepare-integration-v6.json');prep_ref=pin(prep_path);prep_raw=prep_path.read_bytes()
    assert prep_ref['sha256']==reader.PREP_SHA
    prep=(prep_ref,prep_raw);AP=admitted['GPU_AP'][0]
    assert len(AP['source_sha256'])==661 and AP['source_check']['executed_training_source_sha256']==reader.PROFILE_TENSOR_SHA
    assert AP['combined_profile']['trace_cap_bytes_per_rank']==reader.TRACE_CAP and AP['combined_profile']['artifact_cap_bytes_per_rank']==1088<<20
    assert AP['combined_profile']['controller_output_cap_bytes']==8<<30
    gates=dict(whole_frozen_decoder2_identity_cap_inverse=True,actual_V6_661_source_AP_MF_PREP_admission_pins=True,
        explicit_6240MiB_4M_events_24GiB_300s_envelope_no_fullfit_claim=True,unchanged_source_correlation_partition_one_open_hash_identity_JSON_guards=True)
    host_controls=host_ROI_controls(reader,AP)
    gates['source_bound_whole_host_ROI_nested_two_stream_and_absent_GPU_top_range_controls']=True
    gates['clock_device_calibration_outside_host_and_exact_causal_unknown_controls']=True
    permit,ram,calls=permit_fixture(reader,source_ref['sha256'],admitted,prep)
    plan,support=reader.permit_gates(permit,ram)
    assert plan==AP and support['metadata_stage'] and support['raw_trace_independent_hash'] is False and len(calls)==12
    negatives=('failed_C0','fake_raw_hash','not_metadata_stage','old_RAM','old_total','old_CPU','wall_overrun','old_job')
    for name in negatives:
        bad,adapter,accesses=permit_fixture(reader,source_ref['sha256'],admitted,prep,name)
        reject(lambda bad=bad,adapter=adapter:reader.permit_gates(bad,adapter))
        if name=='old_job':assert not accesses
    gates['actual_full_permit_body_strict_RAM_metadata_8_changed_scope_negatives']=True
    bad,adapter,accesses=permit_fixture(reader,source_ref['sha256'],admitted,prep);bad['output']='/different/output'
    reject(lambda:reader.run(bad,adapter));assert not accesses
    gates['canonical_V6_job_output_before_any_artifact_or_permit_provider_read']=True
    class NoOpen:
        def open(self,*args,**kwargs):raise AssertionError('Aggregate guard must precede open')
    budget=reader.ReadBudget();budget.total=reader.TOTAL_CAP
    reject(lambda:budget._read(NoOpen(),types.SimpleNamespace(st_dev=1,st_ino=1,st_size=1),None,'raw_trace'))
    assert not budget.reads and not budget.identities
    class TooMany(list):
        def __len__(self):return reader.EVENT_CAP+1
    reject(lambda:reader.events(dict(traceEvents=TooMany())))
    assert reader.events(dict(traceEvents=[]))==([], {})
    gates['actual_aggregate_preopen_and_4M_event_overflow_guards_no_bulk_fixture']=True
    previous=sys.argv
    try:
        sys.argv=[str(SOURCE)];capture=io.StringIO()
        with contextlib.redirect_stdout(capture):reader.main()
        assert json.loads(capture.getvalue())['default_off']
        sys.argv=[str(SOURCE),'--read','--permit',str(H/(PREFIX+'reader-root-permit-v3.json')),'--report',str(H/(PREFIX+'reader-result-v3.json'))]
        reject(reader.main)
    finally:sys.argv=previous
    assert not writes
    gates['physical_main_defaultoff_and_CPU45_pre_read_guard_reserved_writes_zero']=True
    refs={name:pin(H/(PREFIX+name)) for name in ('actual-reader-v3.py','actual-reader-proof-v3.py','actual-reader-guide-v3.md',
        'actual-reader-v2.py','actual-reader-proof-v2.json','actual-reader-independent-review-v2.json','diagnostic-runtime-support-v3.py',
        'diagnostic-runtime-support-proof-v3.json','diagnostic-runtime-support-preparation-v3.json')}
    result=dict(schema='combined_profile_decoder_source_proof_v3',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        gates=gates,negative_controls=len(negatives)+8,admitted_refs=reader.ADMITTED_REFS,owned_references=refs,host_ROI_controls=host_controls,
        native_semantics_evidence=dict(URL='https://raw.githubusercontent.com/pytorch/kineto/main/libkineto/src/GenericActivityProfiler.cpp',
            bytes=28601,sha256='e48dcf27de81445f0edf5a082a4dd4046512f23de0f65a33b5fc35a403c4aa4c',
            observed_UTC='2026-10-10T17:51:32.288150Z',observer='CPU44 independent reviewer primary-source metadata',
            scope='Upstream source per-stream/innermost user-correlation semantics; exact installed native binary provenance unclaimed'),
        actual_permit_fixture_scope='Exact current V6 admission metadata plus strict SHA-checked synthetic success C0/source/runtime/support/review/cost/lease; no actual postrun evidence',
        retained_V2_controls_reused='PASS14/43 and PASS8/11 unchanged JSON, source-correlation, file-identity, budget, schema and export controls; old single-top-GPU-ROI expectation explicitly superseded by focused host-ROI controls',
        worst_case_trace_phase_bytes=worst_case,total_logical_bytes_cap=reader.TOTAL_CAP,events_per_trace_cap=reader.EVENT_CAP,
        metadata_stage=True,raw_trace_independent_hash=False,actual_trace_reads=0,actual_runtime_archive_reads=0,actual_GPU_correlation_earned=False,
        actual_runtime_support_passed=False,framework_imports=0,GPU_calls=0,finite_payload_bytes=0,reserved_actual_output_writes=0,
        actual_invocation_authorized=False,qualification_promoted=False,full_capture_fit_unknown=True,full_parse_RAM_wall_fit_unknown=True,
        resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            source_metadata_bytes=sum(n for _,n in reads),source_metadata_cap=32<<20,max_single_cap=1<<20,
            wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),created_utc=datetime.now(timezone.utc).isoformat())
    with PROOF.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    cost=dict(root_authorized=False,CPU_affinity=[46],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=24<<30,wall_hard_seconds=300,
        CPU_hard_seconds=290,total_logical_bytes_cap=reader.TOTAL_CAP,exclusive_trace_reader=True,trace_bytes_per_rank_cap=reader.TRACE_CAP,
        events_per_trace_cap=reader.EVENT_CAP,companion_bytes_per_rank_cap=reader.COMPANION_CAP,calibration_bytes_per_rank_cap=reader.CALIBRATION_CAP,
        metadata_bytes_cap=reader.METADATA_CAP,permit_bytes_cap=1<<20,report_bytes_cap=reader.REPORT_CAP,owned_calls_per_rank_cap=reader.CALL_CAP,
        source_archive_phase_source_bytes_cap=128<<20,source_archive_phase_metadata_bytes_cap=32<<20,finite_payload_bytes=0)
    skeleton={key:value for key,value in permit.items() if key in ('schema','job_label','PREP','GPU_AP','GPU_MF','GPU_source_admission','source_review','reader_sha256','output')}
    skeleton.update(root_authorized_after_C0=False,leases_released=False,
        **{key:dict(path='ROOT_TO_BIND_REAL_'+key,bytes=None,sha256=None) for key in ('actual_source_archive','actual_source_runtime','diagnostic_runtime_support','actual_C0','reader_review','root_cost','lease_release')})
    skeleton['ranks']=[dict(rank=r,**{key:dict(path=str(Path(permit['output'])/'worker'/'candidate'/relative),bytes=None,sha256=None)
        for key,relative in (('trace',f'combined-route-profile/rank{r}/Adam1.trace.json'),('companion',f'combined-route-profile/rank{r}/ledger.json'),('calibration',f'rank{r}.sparse-calibration.json'))}) for r in range(6)]
    preparation=dict(schema='held_combined_profile_decoder_preparation_v3',source_preparation_passed=True,passed=True,source_only=True,default_off=True,
        dispatch_allowed=False,no_actual_invocation_authorized_by_packet=True,reader=source_ref,source_only_proof=pin(PROOF),proof_source=refs['actual-reader-proof-v3.py'],
        guide=refs['actual-reader-guide-v3.md'],owned_references=refs,admitted_refs=reader.ADMITTED_REFS,future_cost=cost,
        future_root_permit=str(H/(PREFIX+'reader-root-permit-v3.json')),future_root_permit_skeleton=skeleton,
        future_outputs=dict(report=str(H/(PREFIX+'reader-result-v3.json')),failure=str(H/(PREFIX+'reader-result-v3.failure.json'))),
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1',
            'PYTHONDONTWRITEBYTECODE=1','prlimit','--as=25769803776','--','timeout','300','/usr/bin/python3',str(SOURCE),'--read','--permit',str(H/(PREFIX+'reader-root-permit-v3.json')),'--report',str(H/(PREFIX+'reader-result-v3.json'))],
        future_support_required_fields=dict(metadata_stage=True,raw_trace_independent_hash=False),future_support_provider=str(H/(PREFIX+'diagnostic-runtime-support-v3.py')),
        ROI_scope='Whole source-bound host-bracketed completed update with actual GPU interval unions; no global top GPU annotation required',
        source_semantic_changes=reader._semantic_changes3,clock_checks='Actual sparse calibrated GPU lane; CPU/GPU Chrome ts/dur common trace domain and every device interval contained in completed host final-sync bracket',
        root_must_bind=['Independent exact reader SHA review','Successful exact V6 C0','Actual current/archive source closure','Actual metadata runtime/support closure',
            'Actual six rank trace+companion+calibration bytes/SHA','Fresh sameboot released six UUID leases bound to cost and C0','Explicit root-authorized exclusive CPU46 cost'],
        metadata_stage=True,raw_trace_independent_hash=False,actual_trace_reads=0,actual_GPU_correlation_earned=False,actual_runtime_support_passed=False,
        full_parse_RAM_wall_fit_unknown=True,qualification_promoted=False,created_utc=datetime.now(timezone.utc).isoformat())
    with PREPARATION.open('x') as f:json.dump(preparation,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(passed=True,gates=len(gates),negative_controls=result['negative_controls'],proof=pin(PROOF),preparation=pin(PREPARATION),resources=result['resources'])))

if __name__=='__main__':main()
