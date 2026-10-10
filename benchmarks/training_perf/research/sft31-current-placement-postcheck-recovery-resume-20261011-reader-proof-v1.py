"""Focused source-only proof; exact pin predicates use declared RAM metadata."""
import ast,builtins,contextlib,hashlib,importlib.util,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace,FunctionType,MethodType
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-postcheck-recovery-resume-20261011-'
OUTPUT=H/(P+'reader-proof-v1.json');PREPARATION=H/(P+'reader-preparation-v1.json')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return True
    raise AssertionError('Unsafe recovery source control accepted')
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59))
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/recovery_reader_no_pyc_'+str(os.getpid());tempfile.tempdir='/tmp'
    temporary=[];original_temp=tempfile.TemporaryDirectory
    class Temporary(original_temp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary;reads={};writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'All reserved actual writes blocked';writes.append(str(path));return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert (path.is_relative_to(H) or path==H.parent/'gpu_queue.py') and path.suffix in ('.py','.json','.md'),'No actual artifact/archive/state/trace reads'
        assert not any(x in path.name for x in ('reader-result','reader-source-closure','reader-runtime-closure','reader-finite-','reader-failure'))
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    wrapper=load(H/(P+'reader-v1.py'),'held_exact_recovery_reader');reader,provider=wrapper.load();base=reader._placement_base
    sources=[];original_compile=reader.compile
    def capture(source,filename,*args,**kwargs):sources.append((filename,source));return original_compile(source,filename,*args,**kwargs)
    reader.compile=capture;runtime,helpers,sourceclose,controller,worker=reader.bind()
    assert '_recovered_C0' in vars(runtime) and worker is controller['verify_combined'].__globals__['worker']
    prior=json.loads((H/(wrapper.OLD+'reader-preparation-v1.json')).read_bytes())
    finite=next(s for f,s in sources if f.endswith(':whole_Adam6_finite_inverse'));assert hashlib.sha256(finite.encode()).hexdigest()==prior['unchanged_finite_source_sha256']
    assert reader.training_counts(6)==prior['expected_counts'] and reader.COST==prior['future_cost']
    record=json.loads(Path(wrapper.RECOVERY['path']).read_bytes());independent=json.loads(Path(wrapper.INDEPENDENT['path']).read_bytes())
    plan=json.loads(Path(base.GPU_AP['path']).read_bytes());manifest=json.loads(Path(base.GPU_MF['path']).read_bytes())
    assert pin(Path(base.GPU_AP['path']))==base.GPU_AP and pin(Path(base.GPU_MF['path']))==base.GPU_MF
    validator=load(Path(wrapper.VALIDATOR['path']),'frozen_failure_validator_fixture');placement_module,policy,_=base.placement_provider()
    contract={key:True for key in base.REQUIRED_KEYS|wrapper.EXTRA_KEYS}
    contract.update(GPU_AP=base.GPU_AP,GPU_MF=base.GPU_MF,GPU_source_admission=base.GPU_SOURCE_ADMISSION,
        lease_provider=base.LEASE,state_descriptor_provider=base.STATE,root_admission_helper=base.ROOT_HELPER,
        postcheck_recovery=wrapper.RECOVERY,postcheck_recovery_review=wrapper.INDEPENDENT,queue_source_provider=wrapper.QUEUE,
        recovery_resource_scope=wrapper.RESOURCE_SCOPE,cost=reader.COST,job_label=reader.JOB_LABEL,reader=pin(H/(P+'reader-v1.py')))
    child_command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(H/(wrapper.OLD+'worker-v1.py')),
        '--run','--plan',str(validator.AP),'--mode','candidate','--output',str(validator.ACTIVE)]
    outer=dict(label=validator.LABEL,exit_code=1,reason='completed',timed_out=False,wall_seconds=65.637549830,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(H/(wrapper.OLD+'controller-v1.py')),'--run','--plan',str(validator.AP),'--output',str(validator.JOB/'worker')])
    child=dict(exit_code=0,mode='candidate',plan_SHA256=validator.AP_SHA,command=child_command,whole_child_wall_seconds=64.)
    declared={wrapper.RECOVERY['path']:record,wrapper.INDEPENDENT['path']:independent,
        str(validator.JOB/'receipt.json'):outer,str(validator.ACTIVE/'receipt.json'):child}
    calls=[]
    def pinned(self,ref):
        calls.append(ref);assert ref['path'] in declared or ref in (base.LEASE,base.STATE,base.ROOT_HELPER,wrapper.QUEUE)
        if ref['path'] in declared:
            expected=wrapper.RECOVERY if ref['path']==wrapper.RECOVERY['path'] else wrapper.INDEPENDENT if ref['path']==wrapper.INDEPENDENT['path'] else record['evidence'][ref['path']]
            assert ref==expected;return deepcopy(declared[ref['path']])
        return {}
    # Real Metadata constructor/field contract; only pinned I/O is a declared SHA-map collaborator.
    meta=runtime.Metadata();assert set(vars(meta))=={'values','pins','bytes'};meta.pinned=MethodType(pinned,meta)
    missing=[]
    for key in contract:
        if key not in base.REQUIRED_KEYS|wrapper.EXTRA_KEYS:continue
        before=len(calls);rejects(lambda key=key:reader._root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert len(calls)==before;missing.append(key)
    reader._root_review_contract(contract,meta)
    negatives=[]
    for key in ('postcheck_recovery','postcheck_recovery_review','queue_source_provider'):
        bad=deepcopy(contract);bad[key]['sha256']='0'*64;rejects(lambda:reader._root_review_contract(bad,meta));negatives.append(key)
    for key in ('exact_failed_outer_postcheck_recovery_authorized','sampled_resource_recovery_authorized','recovery_resource_scope'):
        bad=deepcopy(contract);bad[key]=False;rejects(lambda:reader._root_review_contract(bad,meta));negatives.append(key)
    # Runtime log reader itself hashes real synthetic bytes and charges real Metadata before read.
    with tempfile.TemporaryDirectory(prefix='exact_recovery_log_') as directory:
        path=Path(directory)/'log.txt';path.write_text('synthetic fixture only\n');ref=pin(path);m=runtime.Metadata()
        assert wrapper.log_metadata(m,ref,reader.COST,reader._provider_bytes)==path.read_text() and m.bytes==ref['bytes']
        assert wrapper.log_metadata(m,ref,reader.COST,reader._provider_bytes)==path.read_text() and m.bytes==ref['bytes']
        bad={**ref,'sha256':'0'*64};rejects(lambda:wrapper.log_metadata(runtime.Metadata(),bad,reader.COST,reader._provider_bytes))
        costs={**reader.COST,'metadata_source_bytes':reader._provider_bytes+ref['bytes']-1};rejects(lambda:wrapper.log_metadata(runtime.Metadata(),ref,costs,reader._provider_bytes))
    actual_log_reader=wrapper.log_metadata
    def declared_log(meta,ref,*_):assert ref==record['evidence'][str(validator.JOB/'log.txt')];return 'Declared historical error text\nValueError: Exact varying-length packing volume and every fill restoration\n'
    wrapper.log_metadata=declared_log
    try:
        rec,observed,observed_child=wrapper.failure_gate(meta,contract,plan,manifest,validator,reader);assert rec==record and observed==outer and observed_child==child
        assert wrapper.recovered_C0(outer,child,meta,plan,manifest,contract,validator,reader)
        for key,value in [('exit_code',0),('timed_out',True),('reason','ram_limit'),('resource_violation',{})]:
            bad=deepcopy(outer);bad[key]=value if key!='resource_violation' else {'gpus':{}}
            declared[str(validator.JOB/'receipt.json')]=bad;rejects(lambda:wrapper.failure_gate(meta,contract,plan,manifest,validator,reader));negatives.append('outer_'+key)
        declared[str(validator.JOB/'receipt.json')]=outer
        declared[str(validator.ACTIVE/'receipt.json')]={**child,'exit_code':1};rejects(lambda:wrapper.failure_gate(meta,contract,plan,manifest,validator,reader));declared[str(validator.ACTIVE/'receipt.json')]=child
        # Missing-parent lookup is a pure RAM-path adapter; no actual job stat is performed.
        class MissingPath(type(Path())):
            def exists(self):assert str(self)==str(validator.JOB/'worker/result.json');return False
        fixture_validator=SimpleNamespace(**vars(validator));fixture_validator.JOB=MissingPath(str(validator.JOB))
        summary=wrapper.parent_summary(meta,contract,plan,manifest,outer,child,{'measured_loop':{'updates':6}},fixture_validator,reader)
        assert wrapper.summary_gate(summary,6) and wrapper.resources(summary,child,outer,plan,meta,contract)
        for key,value in [('peak_tree_RSS_bytes',1),('peak_board_increment_MiB',{}),('sensor_coverage',1),('fit_qualified',True)]:
            bad={**summary,key:value};rejects(lambda:wrapper.resources(bad,child,outer,plan,meta,contract));negatives.append('resource_'+key)
        rejects(lambda:wrapper.resources(summary,{**child,'whole_child_wall_seconds':plan['budget']['child_seconds']+1},outer,plan,meta,contract))
        rejects(lambda:wrapper.resources(summary,child,{**outer,'wall_seconds':plan['budget']['controller_seconds']+1},plan,meta,contract))
        # Actual compiled outer/source-close/runtime gate ASTs: exact pinned recovery succeeds; unearned failure rejects.
        for source,message in [(reader._composed_source,'Actual successful C0 before current/archive phase'),
            (reader._recovery_source_close_source,'Successful actual C0 required before postrun source closure'),
            (reader._placement_runtime_source,'Actual bounded C0 before success readout')]:
            node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                and any(isinstance(a,ast.Constant) and a.value==message for a in n.value.args))
            scope=dict(require=wrapper.require,receipt=outer,child=child,meta=meta,plan=plan,manifest=manifest,review=contract,
                _recovered_C0=lambda receipt,child,meta,plan,manifest,review:wrapper.recovered_C0(receipt,child,meta,plan,manifest,review,validator,reader))
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual_three_C0_predicates>','exec'),scope)
            rejects(lambda:exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual_three_C0_predicates>','exec'),{**scope,'receipt':{**outer,'exit_code':0}}))
    finally:wrapper.log_metadata=actual_log_reader
    lengths=[]
    for rank in range(6):
        rows=[]
        for step in range(7):
            index=max(0,step-1);e=policy['batches'][index]['examples'][policy['batches'][index]['order_by_rank'][rank]]
            rows.append(dict(repetition=step,optimizer_step=max(1,step),warmup=step==0,profiled=False,batch_index=index,
                batch_sha256=policy['batches'][index]['unchanged_global_batch_sha256'],global_input_tokens=policy['batches'][index]['global_input_tokens'],
                global_target_tokens=policy['batches'][index]['global_target_tokens'],input_tokens=e['input_tokens'],target_tokens=e['target_tokens'],
                placement_witness=placement_module.witness(policy,index,rank)))
        report=dict(rank=rank,rows=rows);selected=validator.selected_lengths(report,rank,plan,policy);assert selected==record['per_rank'][rank]['selected_warm_and_Adam_lengths'];lengths.append(selected)
        assert sum(controller['packed_volume'](t) for t in selected)==record['per_rank'][rank]['selected_expected_volume']
        bad=deepcopy(report);bad['rows'][1]['input_tokens']+=1;rejects(lambda:validator.selected_lengths(bad,rank,plan,policy))
    # Captured full verifier callbacks are restored on success AND failure; existing full verifier earned by CPU43/44 proof.
    worker.read=lambda _:None;worker.write=lambda *_:None;original_callbacks=(worker.read,worker.write)
    def emit(active,plan):worker.write(active/'all-rank-combined-closure.json',record['corrected_closure_in_memory'])
    assert wrapper.verify_recovered({'verify_combined':emit},worker,meta,plan,validator,policy)==record['corrected_closure_in_memory']
    assert (worker.read,worker.write)==original_callbacks
    def fail(*_):raise ValueError('synthetic_late_validator_failure')
    rejects(lambda:wrapper.verify_recovered({'verify_combined':fail},worker,meta,plan,validator,policy));assert (worker.read,worker.write)==original_callbacks
    # Reuse isolated physical-entry and tiny-before-bulky controls, changing their source-only labels/callback only.
    oldproof=(H/(wrapper.OLD+'reader-proof-v1.py')).read_text();physical=ast.get_source_segment(oldproof,definition(oldproof,'physical_entry'))
    physical=base.change(physical,[("def checked(review,meta):wrapper.root_review_contract(review,meta);seen.append('complete12keys')",
        "def checked(review,meta):reader._root_review_contract(review,meta);seen.append('complete18keys')"),
        ("['review','pin','pin','pin','complete12keys','pin','before_close']","['review','pin','pin','pin','pin','pin','pin','complete18keys','pin','before_close']")])
    scope={**globals()};exec(compile(physical,'<retained_physical_entry_inverse>','exec'),scope);entry=scope['physical_entry'](wrapper,reader,provider,contract)
    path=H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-proof-v7.py'
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='d12a5e64262c04508267cc33ab6c675a7bec0e248aece41ed617f7d61dfb26ef'
    export=ast.get_source_segment(raw.decode(),definition(raw.decode(),'export_controls'))
    export=base.change(export,[('actual-finite-gate-v7.json','reader-finite-gate-v1.json'),('actual-finite-closure-v7.json','reader-finite-closure-v1.json'),('actual-reader-failure-v7.json','reader-failure-v1.json')])
    scope={**globals(),'failure_source':lambda w,p:w.failure_source(p,reader._placement_base)};exec(compile(export,'<retained_export_controls_names_only_inverse>','exec'),scope)
    exported=scope['export_controls'](wrapper,reader,provider)
    previous=sys.argv;sys.argv=['source_only']
    try:
        buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer):exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py'))))
        assert json.loads(buffer.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
    finally:sys.argv=previous
    assert not any(n in sys.modules for n in ('torch','numpy','triton','transformers','safetensors'))
    gates=dict(exact_prior_reader_inverse_and_GPU_AP_MF_identity=True,actual_three_C0_predicates_require_one_specific_recovery=True,
        complete18_upfront_root_keys_and_published_independent_validator_pin=True,all42_policy_lengths_and_both_packed_fused_volume_unchanged_verifier=True,
        absent_parent_RAM_descriptor_and_truthful_narrow_resource_scope=True,real_Metadata_log_accounting_stable_SHA_before_read=True,
        full_verifier_export_matches_recovery_and_callbacks_finally_restored=True,canonical_TPv5_math_initial_state_counts_cleanup_source_archive_inherited=True,
        unchanged_single_Adam6_finite_source=True,physical_entry_defaultoff_and_all_reserved_writes_isolated=True,tiny_before_bulky_export_failure_retention=True)
    skeleton={**contract,'source_review_passed':None,'root_authorized_after_C0':None,'leases_released':None}
    names={key:str(getattr(reader,key)) for key in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')}
    result=dict(schema='held_exact_placement_postcheck_recovery_reader_source_preparation_v1',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        gates=gates,blockers=[],reader=pin(H/(P+'reader-v1.py')),proof=pin(Path(__file__)),guide=pin(H/(P+'reader-guide-v1.md')),
        prior_reader=wrapper.BASE,postcheck_recovery=wrapper.RECOVERY,postcheck_recovery_review=wrapper.INDEPENDENT,validator=wrapper.VALIDATOR,queue_source_provider=wrapper.QUEUE,
        GPU_AP=base.GPU_AP,GPU_MF=base.GPU_MF,GPU_source_admission=base.GPU_SOURCE_ADMISSION,root_admission_helper=base.ROOT_HELPER,
        numerical_cohort=base.COHORT,original_outer_exit_code=1,child_exit_code=0,original_receipt_and_missing_parent_files_immutable=True,
        resource_scope=wrapper.RESOURCE_SCOPE,peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False,
        synthetic_scope='Declared retained-record SHA-map collaborators for exact pin predicates; actual runtime.Metadata constructor and synthetic log SHA bytes; no actual artifact hash/parse claim',
        missing_key_controls=missing,negative_controls=negatives,selected_lengths=lengths,expected_counts=reader.training_counts(6),
        unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),physical_entry=entry,export_controls=exported,
        future_cost=reader.COST,future_outputs=names,future_root_review_skeleton=skeleton,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','timeout','60s','prlimit','--as=4294967296','--','/usr/bin/python3','-B',str(H/(P+'reader-v1.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        remaining_holds=['Independent recovery reader review and explicit root permit/narrow resource acknowledgement','Actual source/archive, all-rank runtime/state/lease closure','Exactly one separately permitted finite pass','Numerical new-cohort, fresh unprofiled matched control and broader quality'],
        actual_job_reads=0,actual_archive_reads=0,actual_runtime_closure_calls=0,actual_finite_calls=0,tensor_payload_bytes=0,GPU_calls=0,framework_imports=0,
        created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    assert not OUTPUT.exists() and not PREPARATION.exists();body=json.dumps(result,indent=2,allow_nan=False)+'\n';OUTPUT.write_text(body);PREPARATION.write_text(body)
    print(json.dumps(dict(passed=True,gates=len(gates),resources=result['resources'])))
if __name__=='__main__':main()
