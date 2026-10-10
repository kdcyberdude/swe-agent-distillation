"""Focused V6 identity/cap composition; no actual runtime/archive/trace reads."""
import ast
from datetime import datetime,timezone
import hashlib,io,json,os,resource,sys,time,types
from pathlib import Path
H=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
SOURCE=H/(PREFIX+'diagnostic-runtime-support-v4.py')
PROOF=H/(PREFIX+'diagnostic-runtime-support-proof-v4.json')
PREPARATION=H/(PREFIX+'diagnostic-runtime-support-preparation-v4.json')

def pin(path):
    raw=Path(path).read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def reject(callback):
    try:callback()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Invalid V6 identity/cap accepted')

def reuse_metadata_controls(support,AP,MF,review):
    receipt=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
    raw_receipt=json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()
    current=dict(path=str(H.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'/AP['job_label']/'receipt.json'),bytes=len(raw_receipt),sha256=hashlib.sha256(raw_receipt).hexdigest())
    registry=hashlib.sha256(json.dumps(MF['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def fixture(change=None):
        manifest=json.loads(json.dumps(MF))
        if change=='controller':manifest['source_sha256'][str(H/(PREFIX+'controller-v6.py'))]='0'*64
        value=dict(schema='root_actual_training_source_archive_closure_v1',passed=True,current_and_archived_sources_closed=True,
            AP=review['GPU_AP'],MF=review['GPU_MF'],source_registry_sha256=registry,source_count=662,
            executed_training_source_sha256=support.TENSOR_SHA,actual_receipt=current,current_source_bytes=47123527,archived_source_bytes=47087005,historical_logical_bytes=94210532)
        if change=='registry':value['source_registry_sha256']='0'*64
        if change=='tensor':value['executed_training_source_sha256']='0'*64
        if change=='count':value['source_count']=661
        if change=='AP':value['AP']={**value['AP'],'sha256':'0'*64}
        if change=='MF':value['MF']={**value['MF'],'sha256':'0'*64}
        if change=='controller':value['source_registry_sha256']=hashlib.sha256(json.dumps(manifest['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if change=='C0':value['actual_receipt']={**current,'sha256':'0'*64}
        raw=json.dumps(value,sort_keys=True,separators=(',',':')).encode()
        ref=dict(path='/strict_RAM/reused_source3',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());calls=[]
        class Meta:
            source_pass=types.SimpleNamespace(bytes=1 if change=='archive_pass' else 0)
            pins={current['path']:current}
            def pinned(self,reference):
                assert reference==ref and reference['bytes']==len(raw) and hashlib.sha256(raw).hexdigest()==reference['sha256'];calls.append('source_metadata');return json.loads(raw)
        namespace={**support.reused_source_close.__globals__,'REUSED_SOURCE':ref,'REUSED_C0_SHA':current['sha256']}
        callback=types.FunctionType(support.reused_source_close.__code__,namespace,'exact_reuse_source_body')
        bound={**review,'reused_source_archive':ref}
        if change=='SHA':bound['reused_source_archive']={**ref,'sha256':'0'*64}
        if change=='missing':del bound['reused_source_archive']
        return lambda:callback(bound,Meta(),AP,manifest,H.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'/AP['job_label'],receipt),calls
    positive,calls=fixture();result=positive();assert calls==['source_metadata']
    assert result['source_archive_bytes_this_invocation']==0 and result['historical_logical_bytes']==94210532 and result['historical_source_archive_measurement_preserved']
    for name in ('SHA','missing','registry','tensor','count','AP','MF','C0','controller','archive_pass'):
        callback,calls=fixture(name);reject(callback)
        if name in ('SHA','missing'):assert not calls
    assert support.REUSED_SOURCE==dict(path=str(H/(PREFIX+'diagnostic-source-closure-v3.json')),bytes=374768,sha256='e514fd1a19516b8c14e57269891c796b7b0dad0bb52248979d273a9fe72eba78')
    assert support.REUSED_C0_SHA=='f56bfadb85f48644cb02002f353af5214667de2bf0588d1e8dd8c08aa67ff2ff'
    return dict(negative_controls=10,actual_receipt_bytes_read=0,exact_body_strict_synthetic_SHA_identity_collaborators=True,historical_source_bytes_preserved=94210532)

def main():
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(59,59))
    sys.dont_write_bytecode=True;start=time.monotonic();reads=[];writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','pynvml','transformers','safetensors')
        if event in ('os.rename','os.remove','os.mkdir','os.rmdir'):raise AssertionError('No mutation outside owned output creation')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert path in (PROOF,PREPARATION);writes.append(str(path));return
        assert '/gpu_queue/jobs/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
        assert path.name not in (PREFIX+'diagnostic-source-closure-v3.json',PREFIX+'diagnostic-runtime-support-failure-v3.json')
        assert path.suffix not in ('.safetensors','.pt','.pth','.npy','.npz')
        if path.is_file() and path.is_relative_to(H.parents[2]):
            size=path.stat().st_size;assert size<=1<<20
            reads.append((str(path),size));assert sum(n for _,n in reads)<=32<<20
    sys.addaudithook(audit)
    ns=dict(__name__='held_V6_support_source_proof',__file__=str(SOURCE))
    exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),ns)
    support=types.SimpleNamespace(**ns)
    assert support._inverse4==support._original4 and support._inverse3==support._original3 and support._inverse2==support._original2
    reader,runtime,helpers,sourceclose,controller,worker=support.load()
    assert not hasattr(reader,'main') and not hasattr(helpers,'finite_pass') and not hasattr(worker,'sha')
    assert (worker.TRACE_CAP,worker.ARTIFACT_CAP,worker.CALL_CAP)==(1024<<20,1088<<20,16384)
    assert support.COST['raw_trace_bytes']==support.COST['finite_payload_bytes']==0
    meta=runtime.Metadata();support.prepared_workload(meta,reader)
    AP=meta.pinned(support.ADMITTED_REFS['GPU_AP']);MF=meta.pinned(support.ADMITTED_REFS['GPU_MF'])
    reviewed=meta.pinned(support.ADMITTED_REFS['source_review'])
    review=dict(**support.ADMITTED_REFS,source_review_passed=True,root_authorized_after_C0=True,leases_released=True,
        cost=support.COST,job_label=reader.JOB_LABEL,reader=pin(SOURCE),lease_provider=support.LEASE,state_descriptor_provider=support.STATE,reused_source_archive=support.REUSED_SOURCE)
    support.review_gate(review,reader,meta);support.source_admission_gate(meta,AP,MF,reviewed,review)
    assert len(AP['source_sha256'])==661 and reader.JOB_LABEL.endswith('_v6')
    assert AP['combined_profile']['trace_cap_bytes_per_rank']==1024<<20 and AP['combined_profile']['artifact_cap_bytes_per_rank']==1088<<20
    assert AP['combined_profile']['controller_output_cap_bytes']==8<<30
    # Rendering needs the exact frozen source-tools provider; the metadata worker deliberately omits seams/SHA.
    producer_globals=controller['controller_source'].__globals__
    saved_worker=producer_globals['worker']
    try:
        producer_globals['worker']=reader.profile_worker
        rendered_controller=controller['controller_source'](AP)
    finally:
        producer_globals['worker']=saved_worker
    assert producer_globals['worker'] is worker
    assert rendered_controller.count("<=8*2**30,'Bounded8GiB retained original6 diagnostic artifacts'")==1
    assert rendered_controller.count("<=8*2**30,'Bounded8GiB final original6 diagnostic artifacts'")==1
    assert "<=1*2**30,'Bounded1GiB" not in rendered_controller
    gates=dict(whole_frozen_support2_identity_cap_inverse=True,actual_V6_661_source_AP_MF_helper_protected_PREP_binding=True,
        exact_1GiB_1088_caps_no_raw_SHA_or_finite_interface=True,actual_rendered_both_whole_worker_8GiB_guards=True)
    bad=dict(review);bad['GPU_AP']={**review['GPU_AP'],'sha256':'0'*64}
    reject(lambda:support.review_gate(bad,reader,meta))
    for name in ('worker-v6.py','controller-v6.py'):
        bad=json.loads(json.dumps(reviewed));del bad['reviewed_source_sha256'][str(H/(PREFIX+name))]
        reject(lambda bad=bad:support.source_admission_gate(meta,AP,MF,bad,review))
    old_path=H/(PREFIX+'diagnostic-runtime-support-v3.py')
    old_ns=dict(__name__='private_retained_support3',__file__=str(old_path))
    exec(compile(old_path.read_text(),str(old_path),'exec'),old_ns)
    old_reader,*_=old_ns['load']()
    before="artifacts<=2**30,'1GiB final artifacts'";after="artifacts<=8*2**30,'8GiB final diagnostic artifacts'"
    assert reader._profile_runtime_source.count(after)==1
    assert reader._profile_runtime_source.replace(after,before,1)==old_reader._profile_runtime_source
    actual_close=next(n for n in ast.parse(reader._profile_runtime_source).body if isinstance(n,ast.FunctionDef) and n.name=='close')
    target=actual_close.body[-3:-1]
    assert isinstance(target[0],ast.Assign) and ast.unparse(target[0].targets[0])=='artifacts'
    assert isinstance(target[1],ast.Expr) and target[1].value.args[-1].value=='8GiB final diagnostic artifacts'
    cap_ns=dict(require=support.require)
    function=ast.FunctionDef(name='exact_actual_runtime_final_cap',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='job')],vararg=None,kwonlyargs=[],kw_defaults=[],kwarg=None,defaults=[]),
        body=target+[ast.Return(value=ast.Name(id='artifacts',ctx=ast.Load()))],decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'<actual_composed_runtime_close_final_stat_predicate>','exec'),cap_ns)
    class File:
        def __init__(self,size):self.size=size
        def is_file(self):return True
        def stat(self):return types.SimpleNamespace(st_size=self.size)
    class Job:
        def __init__(self,sizes):self.sizes=sizes
        def __truediv__(self,name):assert name=='worker';return self
        def rglob(self,name):assert name=='*';return [File(size) for size in self.sizes]
    realistic=[400<<20]*6+[60<<20]*6+[256<<10]*6
    assert 1<<30<sum(realistic)<8<<30 and cap_ns['exact_actual_runtime_final_cap'](Job(realistic))==sum(realistic)
    assert cap_ns['exact_actual_runtime_final_cap'](Job([1<<30]*6+[1<<30]*2))==8<<30
    reject(lambda:cap_ns['exact_actual_runtime_final_cap'](Job([1<<30]*8+[1])))
    gates['actual_composed_runtime_final_stat_predicate_1GiB_to_8GiB_full_source_inverse']=True
    gates['realistic_2761MiB_and_exact8GiB_pass_8GiB_plus1_reject_without_artifact_reads']=True
    reuse_controls=reuse_metadata_controls(support,AP,MF,review)
    gates['actual_source_reuse_function_strict_RAM_SHA_AP_MF_registry_tensor_C0_zero_archive']=True
    # Same actual V2 success seam, only the late-cap sentinel reflects the approved larger bound.
    source=(H/(PREFIX+'diagnostic-runtime-support-proof-v2.py')).read_bytes()
    assert hashlib.sha256(source).hexdigest()=='8df6d78f8572cebf8b06a90eb0b435447134407ddb10b9f1571421f2594ca148'
    tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='success_path_controls')
    original=ast.get_source_segment(source.decode(),node)
    assert original.count('64*2**20+1')==1
    changed=original.replace('64*2**20+1','1024*2**20+1',1)
    assert changed.replace('1024*2**20+1','64*2**20+1',1)==original
    archive_node=next(n for n in ast.walk(ast.parse(changed)) if isinstance(n,ast.FunctionDef) and n.name=='archive')
    archive_original=ast.get_source_segment(changed,archive_node)
    archive_new="""def archive(root,metadata,plan,manifest,job,receipt):
        assert root==review and plan==AP and manifest==meta.pinned(review['GPU_MF']) and str(job)==str(reader.JOB)
        current=metadata.pins[str((job/'receipt.json').resolve())]
        value=dict(schema='root_actual_training_source_archive_closure_v1',passed=True,current_and_archived_sources_closed=True,
            AP=root['GPU_AP'],MF=root['GPU_MF'],source_registry_sha256=hashlib.sha256(json.dumps(manifest['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            source_count=len(manifest['source_sha256']),executed_training_source_sha256=support.TENSOR_SHA,actual_receipt=current)
        raw=json.dumps(value,sort_keys=True,separators=(',',':')).encode()
        ref=dict(path='/strict_RAM/source3',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        class ReuseMeta:
            def __init__(self):self.pins=metadata.pins;self.source_pass=metadata.source_pass
            def pinned(self,reference):
                assert reference==ref and len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256']
                return json.loads(raw)
        namespace={**support.reused_source_close.__globals__,'REUSED_SOURCE':ref,'REUSED_C0_SHA':current['sha256']}
        callback=types.FunctionType(support.reused_source_close.__code__,namespace,'actual_reuse_source_body')
        closed=callback({**root,'reused_source_archive':ref},ReuseMeta(),plan,manifest,Path(str(job)),receipt)
        assert closed['source_archive_bytes_this_invocation']==0 and closed['historical_source_archive_measurement_preserved']
        return closed"""
    # The extracted function is indented; keep its outer indentation in the replacement.
    lines=changed.splitlines(keepends=True);offset=sum(len(line) for line in lines[:archive_node.lineno-1])+archive_node.col_offset
    assert changed[offset:offset+len(archive_original)]==archive_original
    replacement='\n'.join((' ' * archive_node.col_offset+line) if i else line for i,line in enumerate(archive_new.splitlines()))
    changed=changed[:offset]+replacement+changed[offset+len(archive_original):]
    fixture=dict(ast=ast,json=json,hashlib=hashlib,Path=Path,types=types)

    exec(compile(changed,'<frozen_V2_success_path_approved_cap_inverse>','exec'),fixture)
    controls={}
    fixture['success_path_controls'](support,reader,runtime,helpers,sourceclose,controller,worker,meta,review,AP,controls)
    assert len(controls)==3 and all(controls.values())
    gates.update(actual_full_verify_combined_outer_close_1GiB_stat_success_and_failure=True,
        exact_only_SHA_predicate_metadata_inverse_callbacks_finally_restored=True)
    close_node=next(n for n in ast.parse(reader._composed_source).body if isinstance(n,ast.FunctionDef) and n.name=='close')
    close_ns=dict(vars(reader));exec(compile(ast.Module(body=[close_node],type_ignores=[]),'<actual_failed_C0_before_phase>','exec'),close_ns)
    class FailedC0:
        pins=meta.pins
        def pinned(self,ref):return meta.pinned(ref)
        def read(self,path,expected=None):
            if str(path)==str(reader.JOB/'receipt.json'):return dict(exit_code=1,reason='completed',timed_out=False,resource_violation=None)
            return meta.read(path,expected)
    phases=[]
    reject(lambda:close_ns['close'](runtime,helpers,lambda *_:phases.append('archive'),controller,worker,FailedC0(),review))
    assert not phases
    gates['failed_C0_cannot_earn_V6_actual_source_runtime_support']=True
    previous=sys.argv
    try:
        sys.argv=[str(SOURCE)];capture=io.StringIO();stdout=sys.stdout
        try:sys.stdout=capture;support.main()
        finally:sys.stdout=stdout
        assert json.loads(capture.getvalue())['default_off']
        sys.argv=[str(SOURCE),'--run','--root-review',str(support.ROOT_REVIEW)]
        reject(support.main)
    finally:sys.argv=previous
    gates['physical_main_defaultoff_CPU45_guard_zero_actual_output']=True
    assert not writes and not any(n in sys.modules for n in ('torch','numpy','triton','safetensors','transformers'))
    refs={name:pin(H/(PREFIX+name)) for name in ('diagnostic-runtime-support-v4.py','diagnostic-runtime-support-proof-v4.py',
        'diagnostic-runtime-support-guide-v4.md','diagnostic-runtime-support-v2.py','diagnostic-runtime-support-proof-v2.json',
        'diagnostic-runtime-support-independent-review-v2.json')}
    independent=meta.pinned(reviewed['independent_review'])
    result=dict(schema='combined_profile_diagnostic_runtime_support_source_proof_v4',passed=True,source_only=True,default_off=True,
        dispatch_allowed=False,actual_invocations=0,gates=gates,negative_controls=5+reuse_controls['negative_controls']+1,admitted_refs=support.ADMITTED_REFS,
        owned_references=refs,reviewed_source_sha256=independent['reviewed_source_sha256'],metadata_stage=True,raw_trace_independent_hash=False,
        original_six_only_Adam1_counts=support.COUNTS,profile_mask=support.MASK,
        retained_V2_controls_reused='PASS12/39 independent controls; unchanged scalar/descriptor/tensor/lease/JSON/export guards',
        future_cost=support.COST,actual_runtime_support_passed=False,actual_job_runtime_archive_reads=0,raw_trace_bytes_read=0,
        finite_payload_bytes_read=0,framework_imports=0,GPU_calls=0,reserved_actual_output_writes=0,qualification_promoted=False,
        full_capture_fit_unknown=True,source_provider_bytes=reader._provider_bytes,prepared_metadata_bytes=meta.bytes,reused_source_archive=support.REUSED_SOURCE,
        reuse_controls=reuse_controls,source_archive_bytes_read=0,
        actual_cap_scope='Exact last stat/require AST nodes of actual composed close; earlier predicates retained from actual V3 path reaching1GiB failure, not a new71-predicate synthetic close',
        retained_actual_support3_failure=dict(bytes=223,sha256='c763b25174c354347a098f0282a989676368b3ea73b6cc3ee3e295242d8fe97b'),
        resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            source_metadata_bytes=sum(n for _,n in reads),source_metadata_cap=32<<20,max_single_cap=1<<20,
            wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        created_utc=datetime.now(timezone.utc).isoformat())
    with PROOF.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    preparation=dict(schema='combined_profile_diagnostic_runtime_support_preparation_v4',passed=True,source_only=True,default_off=True,
        dispatch_allowed=False,actual_reader_execution_held=True,reader=refs['diagnostic-runtime-support-v4.py'],proof=pin(PROOF),
        proof_source=refs['diagnostic-runtime-support-proof-v4.py'],guide=refs['diagnostic-runtime-support-guide-v4.md'],
        admitted_refs=support.ADMITTED_REFS,reused_source_archive=support.REUSED_SOURCE,expected_actual_archive_bytes=0,future_cost=support.COST,future_root_review=str(support.ROOT_REVIEW),
        future_outputs={key:str(getattr(support,key.upper())) for key in ('source','runtime','support','failure')},
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
            'prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3',str(SOURCE),'--run','--root-review',str(support.ROOT_REVIEW)],
        metadata_stage=True,raw_trace_independent_hash=False,raw_trace_bytes=0,finite_payload_passes=0,qualification_promoted=False,
        remaining_holds=['Independent V4 source review','Successful exact V6 C0/released leases/root cost and permit',
            'Actual source/archive/runtime/descriptor/calibration/cleanup metadata','Separate decoder actual raw SHA/CUDA correlation'],
        full_capture_fit_unknown=True,created_utc=datetime.now(timezone.utc).isoformat())
    preparation['future_root_review_required_keys']=sorted({'GPU_AP','GPU_MF','GPU_source_admission','source_review',
        'source_review_passed','root_authorized_after_C0','leases_released','cost','job_label','reader','lease_provider','state_descriptor_provider','reused_source_archive'})
    preparation['future_root_review_skeleton']=dict(**support.ADMITTED_REFS,source_review_passed=False,root_authorized_after_C0=False,
        leases_released=False,cost=support.COST,job_label=reader.JOB_LABEL,reader=refs['diagnostic-runtime-support-v4.py'],
        lease_provider=support.LEASE,state_descriptor_provider=support.STATE,reused_source_archive=support.REUSED_SOURCE,
        independent_support_review=dict(path=str(H/(PREFIX+'diagnostic-runtime-support-independent-review-v4.json')),bytes=None,sha256=None),
        root_cost_receipt=dict(path='ROOT_TO_BIND_REAL_EXCLUSIVE_COST',bytes=None,sha256=None),
        lease_release=dict(path='ROOT_TO_BIND_REAL_RELEASED_LEASE',bytes=None,sha256=None),
        actual_C0=dict(path='ROOT_TO_BIND_REAL_SUCCESSFUL_V6_C0',bytes=None,sha256=None))
    preparation['root_must_bind']=['Independent exact support SHA review','Successful V6 C0 and fresh all-six released UUID leases',
        'Root-authorized bounded CPU46 cost; no finite/raw trace allowance','The thirteen-key skeleton plus actual evidence placeholders; no synthetic proof evidence']
    preparation['future_command'].insert(preparation['future_command'].index('prlimit'),'NUMEXPR_NUM_THREADS=1')
    preparation['future_command'].insert(preparation['future_command'].index('prlimit'),'PYTHONDONTWRITEBYTECODE=1')
    with PREPARATION.open('x') as f:json.dump(preparation,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(passed=True,gates=len(gates),proof=pin(PROOF),preparation=pin(PREPARATION),resources=result['resources'])))

if __name__=='__main__':main()
