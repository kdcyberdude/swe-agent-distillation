"""Narrow V1 pre-phase path rejection and V2 routing proof; no actual readout."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,signal,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,ModuleType,SimpleNamespace,MethodType
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=H/(P+'reader-proof-v2.json');PREPARATION=H/(P+'reader-preparation-v2.json')
def load(path,name):
    m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return True
    raise AssertionError('Unsafe entry recovery accepted')
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
def failure_source(w,p):return w.failure_source(p)
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);signal.alarm(60);sys.dont_write_bytecode=True
    tempfile.tempdir='/tmp';sys.pycache_prefix='/tmp/MC_reader2_no_pyc_'+str(os.getpid())
    temporary=[];oldtemp=tempfile.TemporaryDirectory;reads={};writes=[]
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    allowed_actual={str(H/(P+'reader-failure-v1.json')),str(H/(P+'reader-root-review-v1.json'))}
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'All actual/reserved writes blocked';writes.append(str(path));return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md'),'No job/archive/runtime/state/trace reads'
        assert str(path) in allowed_actual or not any(word in path.name for word in ('reader-failure','reader-root-review','reader-source-closure','reader-runtime-closure','reader-finite-'))
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=16<<20
    sys.addaudithook(audit)
    wrapper=load(H/(P+'reader-v2.py'),'held_MC_entry_recovery');reader,provider=wrapper.load();base=reader._matching_base
    captured=[];original_compile=getattr(reader,'compile',builtins.compile)
    def capture(source,filename,*args,**kwargs):captured.append((filename,source));return original_compile(source,filename,*args,**kwargs)
    reader.compile=capture;runtime,helpers,_,controller,worker=reader.bind()
    prior_preparation=json.loads((H/(P+'reader-preparation-v1.json')).read_bytes())
    finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'))
    assert hashlib.sha256(finite.encode()).hexdigest()==prior_preparation['unchanged_finite_source_sha256']
    assert reader.COST==prior_preparation['future_cost'] and reader.training_counts(6)==prior_preparation['expected_counts']
    assert all(getattr(reader,key)==H/(P+'reader-'+suffix+'-v2.json') for key,suffix in
        (('ROOT_REVIEW','root-review'),('SOURCE','source-closure'),('OUTPUT','runtime-closure'),('FINITE_GATE','finite-gate'),('FINITE','finite-closure')))
    assert pin(Path(wrapper.FAILURE1['path']))==wrapper.FAILURE1 and pin(Path(wrapper.PERMIT1['path']))==wrapper.PERMIT1
    failure=json.loads(Path(wrapper.FAILURE1['path']).read_bytes());prior=json.loads(Path(wrapper.PERMIT1['path']).read_bytes())
    contract={**prior,'reader':pin(H/(P+'reader-v2.py')),'entry_preflight_failure':wrapper.FAILURE1,
        'prior_root_runtime_review':wrapper.PERMIT1,'entry_preflight_recovery_authorized':True}
    old_path=wrapper.Path;existing=set();io_calls=[]
    class RAMPath(type(Path())):
        def exists(self):
            if str(self) in wrapper.OLD_OUTPUTS:return str(self) in existing
            return super().exists()
    wrapper.Path=RAMPath
    class Meta:
        def __init__(self):self.calls=[]
        def pinned(self,ref):
            self.calls.append(ref)
            if ref==wrapper.FAILURE1:return deepcopy(failure)
            if ref==wrapper.PERMIT1:return deepcopy(prior)
            assert ref in (base.LEASE,base.STATE,base.ROOT_HELPER);return {}
    negative=[]
    try:
        wrapper.entry_recovery(contract,Meta(),base)
        for key in base.REQUIRED_KEYS|wrapper.RECOVERY_KEYS:
            meta=Meta();rejects(lambda key=key:wrapper.entry_recovery({k:v for k,v in contract.items() if k!=key},meta,base));assert not meta.calls;negative.append('missing:'+key)
        for key in ('entry_preflight_failure','prior_root_runtime_review'):
            bad=deepcopy(contract);bad[key]['sha256']='0'*64;meta=Meta();rejects(lambda:wrapper.entry_recovery(bad,meta,base));assert not meta.calls;negative.append('pin:'+key)
        for key,value in [('exception','another_failure'),('exception_type','RuntimeError'),('retained_finite_gate',{'sha256':'0'*64}),('passed',True),('GPU_calls',1)]:
            original=failure[key];failure[key]=value;rejects(lambda:wrapper.entry_recovery(contract,Meta(),base));failure[key]=original;negative.append('failure:'+key)
        for path in wrapper.OLD_OUTPUTS:
            existing.add(path);rejects(lambda:wrapper.entry_recovery(contract,Meta(),base));existing.clear();negative.append('old_output:'+Path(path).name)
        bad={**contract,'entry_preflight_recovery_authorized':False};rejects(lambda:wrapper.entry_recovery(bad,Meta(),base));negative.append('unauthorized')
        original=prior['cost'];prior['cost']={**original,'finite_payload_bytes':0};rejects(lambda:wrapper.entry_recovery(contract,Meta(),base));prior['cost']=original;negative.append('cost')
        # Execute actual main code: the exact relative-path error precedes bind, source, runtime and finite.
        with tempfile.TemporaryDirectory(prefix='MC2_first_entry_') as directory:
            root=Path(directory);calls=[]
            namespace={**vars(reader),'ROOT_REVIEW':root/'review.json',**{k:root/k for k in ('SOURCE','OUTPUT','FINITE_GATE','FINITE')},
                'os':SimpleNamespace(sched_getaffinity=lambda _:{46},environ=os.environ)}
            def before_bind():calls.append('bind');raise AssertionError('bind_must_not_run_for_relative_path')
            namespace['bind']=before_bind;actual_main=FunctionType(reader.main.__code__,namespace,argdefs=reader.main.__defaults__)
            previous=sys.argv;sys.argv=['source_fixture','--run','--leases-released','--root-review','relative-review.json']
            try:
                try:actual_main()
                except ValueError as error:assert str(error)==failure['exception']
                else:raise AssertionError('Relative path unexpectedly admitted')
                assert not calls and not any((root/k).exists() for k in ('SOURCE','OUTPUT','FINITE_GATE','FINITE'))
            finally:sys.argv=previous
        # Retain physical wrapper output isolation and full 15-key guard through preclose sentinel.
        source=(H/'sft31-current-hardware-aware-placement-current-resume-20261011-reader-proof-v1.py').read_text()
        physical=ast.get_source_segment(source,definition(source,'physical_entry'))
        physical=base.change(physical,[("path=H/(P+'reader-v1.py')","path=H/(P+'reader-v2.py')"),
            ("def checked(review,meta):wrapper.root_review_contract(review,meta);seen.append('complete12keys')","def checked(review,meta):reader._root_review_contract(review,meta);seen.append('complete15keys')"),
            ("def pinned(self,ref):seen.append('pin');return {}","def pinned(self,ref):seen.append('pin');return deepcopy(failure if ref==wrapper.FAILURE1 else prior if ref==wrapper.PERMIT1 else {})"),
            ("['review','pin','pin','pin','complete12keys','pin','before_close']","['review','pin','pin','pin','pin','pin','complete15keys','pin','before_close']")])
        scope=dict(globals(),failure=failure,prior=prior);exec(compile(physical,'<retained_MC2_physical_entry_inverse>','exec'),scope)
        entry=scope['physical_entry'](wrapper,reader,provider,contract)
    finally:wrapper.Path=old_path
    raw=(H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-proof-v7.py').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='d12a5e64262c04508267cc33ab6c675a7bec0e248aece41ed617f7d61dfb26ef'
    export=ast.get_source_segment(raw.decode(),definition(raw.decode(),'export_controls'))
    export=base.change(export,[('actual-finite-gate-v7.json','reader-finite-gate-v2.json'),('actual-finite-closure-v7.json','reader-finite-closure-v2.json'),('actual-reader-failure-v7.json','reader-failure-v2.json')])
    scope=dict(globals());exec(compile(export,'<unchanged_MC2_export_names_inverse>','exec'),scope);exported=scope['export_controls'](wrapper,reader,provider)
    previous=sys.argv;sys.argv=['source_only']
    try:
        output=io.StringIO()
        with contextlib.redirect_stdout(output):exec(compile((H/(P+'reader-v2.py')).read_bytes(),'physical_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v2.py'))))
        assert json.loads(output.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
    finally:sys.argv=previous
    assert not any(n in sys.modules for n in ('torch','numpy','triton','transformers','safetensors'))
    gates=dict(exact_frozen_V1_and_only_five_output_identity_seams=True,retained_exact_failure_and_permit_SHA=True,
        relative_first_entry_guard_executes_before_bind_all_actual_phases_zero=True,complete15_upfront_keys_and_exact_failure_only=True,
        every_old_output_including_tiny_gate_rejects=True,original_GPU_source_assignment_runtime_counts_cost_preserved=True,
        unchanged_one_Adam6_finite_source=True,physical_main_guard_and_temp_only_failure=True,tiny_before_bulky_controls_reused=True,default_off_and_reserved_writes_blocked=True)
    names={key:str(getattr(reader,key)) for key in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')}
    record=dict(schema='held_exact_MC_prephase_entry_recovery_reader_preparation_v2',passed=True,source_only=True,dispatch_allowed=False,
        gates=gates,blockers=[],reader=pin(H/(P+'reader-v2.py')),proof=pin(Path(__file__)),guide=pin(H/(P+'reader-guide-v2.md')),
        prior_reader=wrapper.BASE,prior_failure=wrapper.FAILURE1,prior_root_runtime_review=wrapper.PERMIT1,
        old_actual_phases_proven_zero=True,old_four_outputs_must_remain_absent=list(wrapper.OLD_OUTPUTS),negative_controls=negative,
        GPU_AP=base.GPU_AP,GPU_MF=base.GPU_MF,GPU_source_admission=base.GPU_SOURCE_ADMISSION,root_admission_helper=base.ROOT_HELPER,
        assignment='original',executed_training_source_sha256=base.ORIGINAL_TRAINING_SHA,expected_counts=reader.training_counts(6),
        unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),physical_entry=entry,export_controls=exported,
        future_cost=reader.COST,future_outputs=names,future_failure=str(H/(P+'reader-failure-v2.json')),
        future_root_review_skeleton={**contract,'source_review_passed':None,'root_authorized_after_C0':None,'leases_released':None,'independent_reader_review':None},
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','timeout','60s','prlimit','--as=4294967296','--','/usr/bin/python3','-B',str(H/(P+'reader-v2.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        scope='Source-only exact known first-guard exception; metadata adapters declare retained pins. No actual source/runtime/finite invocation or claim from payload_unknown field.',
        actual_source_archive_reads=0,actual_runtime_reads=0,actual_state_payload_bytes=0,actual_finite_calls=0,GPU_calls=0,framework_imports=0,
        qualification={k:False for k in ('numerical','pilot','broader','controlled_gain')},remaining_holds=['Independent V2 review/root permit','Fresh released UUID leases','Actual source/archive/runtime and exactly one finite pass','Matched timing/numerical/quality'],
        created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=45,RAM_hard_bytes=512<<20,wall_hard_seconds=60,source_metadata_bytes=sum(reads.values()),source_metadata_cap=16<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    assert not OUTPUT.exists() and not PREPARATION.exists();body=json.dumps(record,indent=2,allow_nan=False)+'\n';OUTPUT.write_text(body);PREPARATION.write_text(body)
    print(json.dumps(dict(passed=True,gates=len(gates),resources=record['resources'])))
if __name__=='__main__':main()
