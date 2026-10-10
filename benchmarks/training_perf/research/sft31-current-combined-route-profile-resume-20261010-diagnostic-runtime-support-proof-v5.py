"""Support5 focused real-Metadata reuse/accounting proof; no actual artifact reads."""
import ast,hashlib,io,json,os,resource,sys,time,types
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
SOURCE=H/(PREFIX+'diagnostic-runtime-support-v5.py')
PROOF=H/(PREFIX+'diagnostic-runtime-support-proof-v5.json')
PREPARATION=H/(PREFIX+'diagnostic-runtime-support-preparation-v5.json')
def pin(path):
    data=Path(path).read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def reject(callback,exception=(ValueError,KeyError,AssertionError)):
    try:callback()
    except exception:return
    raise AssertionError('Invalid real-Metadata reuse accepted')
def main():
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(59,59))
    sys.dont_write_bytecode=True;start=time.monotonic();reads=[];writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','pynvml','transformers','safetensors')
        if event in ('os.rename','os.remove','os.mkdir','os.rmdir'):raise AssertionError('No external mutations')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (PROOF,PREPARATION);writes.append(str(path));return
        assert '/gpu_queue/jobs/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
        assert path.name not in (PREFIX+'diagnostic-source-closure-v3.json',PREFIX+'diagnostic-runtime-support-failure-v3.json',PREFIX+'diagnostic-runtime-support-failure-v4.json')
        assert path.suffix not in ('.safetensors','.pt','.pth','.npy','.npz')
        if path.is_file() and path.is_relative_to(H.parents[2]):
            size=path.stat().st_size;assert size<=1<<20;reads.append((str(path),size));assert sum(n for _,n in reads)<=32<<20
    sys.addaudithook(audit)
    ns=dict(__name__='source_only_support5_proof',__file__=str(SOURCE));exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),ns)
    support=types.SimpleNamespace(**ns)
    assert support._inverse5==support._original5 and support._inverse4==support._original4
    archive_calls=[]
    def original_archive_trap(*args):archive_calls.append(args);raise AssertionError('Original archive helper called')
    load_globals=support._load5.__globals__;base_loader=load_globals['_load4']
    def trapped_original_loader():
        reader,runtime,helpers,sourceclose,controller,worker=base_loader()
        return reader,runtime,helpers,original_archive_trap,controller,worker
    load_globals['_load4']=trapped_original_loader
    try:reader,runtime,helpers,sourceclose,controller,worker=support.load()
    finally:load_globals['_load4']=base_loader
    assert sourceclose is support.reused_source_close and not archive_calls
    original=reader._prior_composed_source;inverse=reader._composed_source
    for before,after in reversed(support._OUTER_CHANGES5):assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
    assert inverse==original and 'source_pass' not in reader._composed_source
    assert vars(runtime.Metadata()).keys()=={'values','pins','bytes'}
    assert "artifacts<=8*2**30,'8GiB final diagnostic artifacts'" in reader._profile_runtime_source
    assert (worker.TRACE_CAP,worker.ARTIFACT_CAP,worker.CALL_CAP)==(1024<<20,1088<<20,16384)
    real=runtime.Metadata();support.prepared_workload(real,reader)
    AP=real.pinned(support.ADMITTED_REFS['GPU_AP']);MF=real.pinned(support.ADMITTED_REFS['GPU_MF'])
    reviewed=real.pinned(support.ADMITTED_REFS['source_review'])
    review=dict(**support.ADMITTED_REFS,source_review_passed=True,root_authorized_after_C0=True,leases_released=True,
        cost=support.COST,job_label=reader.JOB_LABEL,reader=pin(SOURCE),lease_provider=support.LEASE,state_descriptor_provider=support.STATE,reused_source_archive=support.REUSED_SOURCE)
    support.review_gate(review,reader,real);support.source_admission_gate(real,AP,MF,reviewed,review)
    assert len(AP['source_sha256'])==661 and len(MF['source_sha256'])==662
    receipt=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
    job=reader.JOB
    c0_path=str((job/'receipt.json').resolve())
    source_path=str(H/(PREFIX+'strict-RAM-source3.json'))
    registry=hashlib.sha256(json.dumps(MF['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    c0_raw=encode(receipt);c0_ref=dict(path=c0_path,bytes=len(c0_raw),sha256=hashlib.sha256(c0_raw).hexdigest())
    archive=dict(schema='root_actual_training_source_archive_closure_v1',passed=True,current_and_archived_sources_closed=True,
        AP=review['GPU_AP'],MF=review['GPU_MF'],source_registry_sha256=registry,source_count=662,
        executed_training_source_sha256=support.TENSOR_SHA,actual_receipt=c0_ref,current_source_bytes=47123527,
        archived_source_bytes=47087005,historical_logical_bytes=94210532)
    ram={};opened=[]
    class RAMPath:
        def __init__(self,path):self.path=Path(str(path))
        def __str__(self):return str(self.path)
        def resolve(self):return self
        @property
        def name(self):return self.path.name
        @property
        def suffix(self):return self.path.suffix
        def is_relative_to(self,root):return self.path.is_relative_to(root)
        def stat(self):return types.SimpleNamespace(st_dev=101,st_ino=202 if str(self)==source_path else 203,st_size=len(ram[str(self)]),st_mtime_ns=404)
        def read_bytes(self):opened.append(str(self));return ram[str(self)]
    original_method=runtime.Metadata.read
    original_inner=dict(zip(original_method.__code__.co_freevars,original_method.__closure__))['original_read'].cell_contents
    inner=types.FunctionType(original_inner.__code__,{**original_inner.__globals__,'Path':RAMPath},original_inner.__name__,original_inner.__defaults__,original_inner.__closure__)
    wrapped=types.FunctionType(original_method.__code__,{**original_method.__globals__,'Path':RAMPath},original_method.__name__,original_method.__defaults__,(types.CellType(inner),))
    assert wrapped.__code__ is original_method.__code__ and inner.__code__ is original_inner.__code__
    old_source=support._original5
    old_node=next(n for n in ast.parse(old_source).body if isinstance(n,ast.FunctionDef) and n.name=='reused_source_close')
    old_ns={**support.reused_source_close.__globals__};exec(compile(ast.Module(body=[old_node],type_ignores=[]),'<frozen4_actual_reuse_body>','exec'),old_ns)
    def fixture(change=None,old=False):
        manifest=json.loads(json.dumps(MF));value=json.loads(json.dumps(archive));active_receipt=dict(receipt)
        if change=='controller':manifest['source_sha256'][str(H/(PREFIX+'controller-v6.py'))]='0'*64;value['source_registry_sha256']=hashlib.sha256(encode(manifest['source_sha256'])).hexdigest()
        if change=='registry':value['source_registry_sha256']='0'*64
        if change=='count':value['source_count']=661
        if change=='tensor':value['executed_training_source_sha256']='0'*64
        if change in ('AP','MF'):value[change]={**value[change],'sha256':'0'*64}
        if change=='C0':value['actual_receipt']={**c0_ref,'sha256':'0'*64}
        if change=='failed_C0':active_receipt['exit_code']=1
        raw=encode(value);ref=dict(path=source_path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        ram.clear();ram.update({c0_path:c0_raw,source_path:raw});opened.clear()
        metadata=runtime.Metadata();assert vars(metadata).keys()=={'values','pins','bytes'}
        metadata.read(c0_path,c0_ref)
        callback_base=old_ns['reused_source_close'] if old else support.reused_source_close
        globals_copy={**callback_base.__globals__,'REUSED_SOURCE':ref,'REUSED_C0_SHA':c0_ref['sha256']}
        callback=types.FunctionType(callback_base.__code__,globals_copy,callback_base.__name__,callback_base.__defaults__,callback_base.__closure__)
        bound={**review,'reused_source_archive':ref}
        if change=='missing':del bound['reused_source_archive']
        if change=='wrong_ref':bound['reused_source_archive']={**ref,'sha256':'0'*64}
        if change=='wrong_bytes':ram[source_path]=raw+b' '
        return lambda:callback(bound,metadata,AP,manifest,job,active_receipt),metadata,bound,ref
    runtime.Metadata.read=wrapped
    try:
        old_callback,old_meta,*_=fixture(old=True);reject(old_callback,(AttributeError,))
        assert not hasattr(old_meta,'source_pass') and len(opened)==2
        callback,metadata,bound,ref=fixture();result=callback()
        assert opened==[c0_path,source_path] and metadata.bytes==sum(len(ram[p]) for p in opened)
        assert result['source_archive_bytes_this_invocation']==0 and result['historical_logical_bytes']==94210532
        assert result['historical_source_archive_measurement_preserved'] and not hasattr(metadata,'source_pass')
        ram_bytes=metadata.bytes
        # Execute the exact actual outer-close source callback/accounting and report nodes.
        close=next(n for n in ast.parse(reader._composed_source).body if isinstance(n,ast.FunctionDef) and n.name=='close')
        begin=next(i for i,n in enumerate(close.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='archive')
        report=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='result.update')
        nodes=close.body[begin:begin+4]+[report]
        account_globals={**vars(reader),'meta':metadata,'review':bound,'plan':AP,'manifest':MF,'JOB':job,'receipt':receipt,
            'source_close':lambda *_:callback(),'result':{},'archive_pin':ref,'original_source_archive_helper':original_archive_trap}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<exact_actual_outer_close_reuse_accounting>','exec'),account_globals)
        assert metadata.source_bytes==0 and account_globals['result']['source_registry_or_archive_rehash_bytes']==0
        assert opened==[c0_path,source_path] and not archive_calls
        for name in ('missing','wrong_ref','wrong_bytes','registry','count','tensor','AP','MF','C0','controller','failed_C0'):
            callback,metadata,bound,ref=fixture(name);reject(callback)
            if name in ('missing','wrong_ref'):assert opened==[c0_path]
        # The retained loader structurally discards its original archive callback.
        load4=ast.parse(support._original5)
        load_node=next(n for n in load4.body if isinstance(n,ast.FunctionDef) and n.name=='load')
        assert isinstance(load_node.body[-1],ast.Return) and [n.id for n in load_node.body[-1].value.elts]==['reader','runtime','helpers','reused_source_close','controller','worker']
        assert ast.unparse(load_node.body[0].value)=='_load4()'
        assert 'source_close' not in {n.id for n in ast.walk(ast.Module(body=load_node.body[1:],type_ignores=[])) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
    finally:runtime.Metadata.read=original_method
    assert runtime.Metadata.read is original_method
    previous=sys.argv
    try:
        sys.argv=[str(SOURCE)];capture=io.StringIO();stdout=sys.stdout
        try:sys.stdout=capture;support.main()
        finally:sys.stdout=stdout
        assert json.loads(capture.getvalue())['default_off']
        sys.argv=[str(SOURCE),'--run','--root-review',str(support.ROOT_REVIEW)];reject(support.main)
    finally:sys.argv=previous
    assert not writes
    gates=dict(whole_frozen4_callback_identity_inverse=True,whole_actual_outer_accounting_inverse_no_source_pass=True,
        real_Metadata_wrapped_read_pinned_SHA_contract_RAM_backend=True,old4_real_Metadata_missing_attribute_reproduced=True,
        actual_reuse_positive_exact_SHA_AP_MF_registry_tensor_C0=True,actual_outer_accounting_and_report_zero_archive=True,
        original_archive_helper_unreachable_zero_calls=True,negative_identity_and_actual_SHA_checks=True,
        unchanged_8GiB_and_V6_producer_provider_contract=True,default_off_CPU45_guard_zero_outputs=True)
    refs={name:pin(H/(PREFIX+name)) for name in ('diagnostic-runtime-support-v5.py','diagnostic-runtime-support-proof-v5.py','diagnostic-runtime-support-guide-v5.md',
        'diagnostic-runtime-support-v4.py','diagnostic-runtime-support-proof-v4.json','diagnostic-runtime-support-independent-review-v4.json')}
    published=real.pinned(reviewed['independent_review'])['reviewed_source_sha256']
    result=dict(schema='combined_profile_diagnostic_runtime_support_source_proof_v5',passed=True,source_only=True,default_off=True,
        dispatch_allowed=False,actual_invocations=0,gates=gates,negative_controls=12,admitted_refs=support.ADMITTED_REFS,owned_references=refs,
        reviewed_source_sha256=published,metadata_stage=True,raw_trace_independent_hash=False,future_cost=support.COST,
        reused_source_archive=support.REUSED_SOURCE,real_Metadata_RAM_bytes=ram_bytes,real_Metadata_code_preserved=True,
        real_Metadata_initial_attributes=['values','pins','bytes'],outer_accounting_scope='Exact four archive/accounting nodes plus result.update from actual composed close; remaining predicates reused from frozen4 and actual4 reaching callback.',
        original_source_archive_calls=0,source_archive_bytes_read=0,actual_job_runtime_archive_reads=0,raw_trace_bytes_read=0,finite_payload_bytes_read=0,
        framework_imports=0,GPU_calls=0,reserved_actual_output_writes=0,qualification_promoted=False,actual_runtime_support_passed=False,
        retained_failure4=dict(bytes=255,sha256='97fd1876dc3668a7fcab52c006566c4bc69bbaf558840658fa2834614abf9b2c'),
        retained_V4_controls_reused='8GiB cap/runtime/callback restoration and protected V6 provider/control/math source unchanged',
        resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            source_metadata_bytes=sum(n for _,n in reads),source_metadata_cap=32<<20,max_single_cap=1<<20,
            wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),created_utc=datetime.now(timezone.utc).isoformat())
    with PROOF.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    prior=json.loads((H/(PREFIX+'diagnostic-runtime-support-preparation-v4.json')).read_text())
    prep=dict(prior);prep.update(schema='combined_profile_diagnostic_runtime_support_preparation_v5',reader=refs['diagnostic-runtime-support-v5.py'],proof=pin(PROOF),
        proof_source=refs['diagnostic-runtime-support-proof-v5.py'],guide=refs['diagnostic-runtime-support-guide-v5.md'],
        future_root_review=str(support.ROOT_REVIEW),future_outputs={key:str(getattr(support,key.upper())) for key in ('source','runtime','support','failure')},created_utc=datetime.now(timezone.utc).isoformat())
    prep['future_command']=[s.replace('diagnostic-runtime-support-v4.py','diagnostic-runtime-support-v5.py').replace('root-actual-diagnostic-support-review-v4.json','root-actual-diagnostic-support-review-v5.json') for s in prior['future_command']]
    prep['remaining_holds'][0]='Independent V5 source review'
    prep['future_root_review_skeleton']={**prior['future_root_review_skeleton'],'reader':prep['reader'],
        'independent_support_review':dict(path=str(H/(PREFIX+'diagnostic-runtime-support-independent-review-v5.json')),bytes=None,sha256=None)}
    with PREPARATION.open('x') as f:json.dump(prep,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(passed=True,gates=len(gates),proof=pin(PROOF),preparation=pin(PREPARATION),resources=result['resources'])))
if __name__=='__main__':main()
