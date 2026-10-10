"""Focused source-only MC reader identity/provider/finite/export preparation."""
import ast,builtins,contextlib,hashlib,io,json,os,resource,signal,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace,FunctionType,ModuleType
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-placement-matching-control-resume-20261011-'
OUTPUT=H/(P+'reader-proof-v1.json');PREPARATION=H/(P+'reader-preparation-v1.json')
def load(path,name):
    module=ModuleType(name);module.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(module));return module
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return True
    raise AssertionError('Unsafe source control accepted')
def failure_source(wrapper,provider):return wrapper.failure_source(provider)
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);signal.alarm(90);sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/matching_reader_never_created_'+str(os.getpid());tempfile.tempdir='/tmp'
    temporary=[];original_temp=tempfile.TemporaryDirectory
    class Temporary(original_temp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary;reads={};writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'All reserved output writes denied';writes.append(str(path));return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md'),'No job/archive/model/state/token/trace reads'
        assert not any(word in path.name for word in ('actual-source-closure','actual-runtime-closure','actual-finite-closure','actual-finite-gate','reader-failure','reader-source-closure','reader-runtime-closure','reader-finite-closure','reader-finite-gate'))
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    wrapper=load(H/(P+'reader-v1.py'),'held_matching_control_reader');reader,provider=wrapper.load()
    captured=[];original_compile=getattr(reader,'compile',builtins.compile)
    def capture(source,filename,*args,**kwargs):captured.append((filename,source));return original_compile(source,filename,*args,**kwargs)
    reader.compile=capture;runtime,helpers,_,controller,worker=reader.bind()
    finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'))
    runtime_source=next(s for f,s in captured if f.endswith(':whole_TP_runtime_inverse'))
    prior=json.loads((H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-preparation-v6.json').read_bytes())
    assert hashlib.sha256(finite.encode()).hexdigest()==prior['unchanged_finite_source_sha256']
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in runtime_source
    assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in runtime_source
    assert "actual['parameter_names']==prior_result['per_rank'][rank]['parameter_names']" in runtime_source
    assert "'softmax','assignment','example_order'" in runtime_source
    assert 'placement_witness' not in runtime_source and 'recovery' not in runtime_source
    class SourceMeta:
        def read(self,path,expected=None):
            raw=path.read_bytes()
            if expected is not None:assert hashlib.sha256(raw).hexdigest()==expected['sha256']
            return json.loads(raw)
        def pinned(self,ref):assert pin(Path(ref['path']))==ref;return self.read(Path(ref['path']))
    current=wrapper.prepared_workload(SourceMeta());previous=SourceMeta().pinned(wrapper.PRIOR_PREP)
    plan=SourceMeta().pinned(wrapper.GPU_AP);manifest=SourceMeta().pinned(wrapper.GPU_MF)
    root_source=SourceMeta().pinned(wrapper.ROOT_SOURCE);admission=SourceMeta().pinned(wrapper.GPU_SOURCE_ADMISSION)
    assert pin(Path(wrapper.ROOT_HELPER['path']))==wrapper.ROOT_HELPER
    contract={key:True for key in wrapper.REQUIRED_KEYS};contract.update(cost=reader.COST,job_label=reader.JOB_LABEL,
        reader=pin(H/(P+'reader-v1.py')),lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,root_admission_helper=wrapper.ROOT_HELPER,
        GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION)
    class ContractMeta:
        def __init__(self):self.calls=[]
        def pinned(self,ref):self.calls.append(ref);return {}
    missing=[]
    for key in wrapper.REQUIRED_KEYS:
        meta=ContractMeta();rejects(lambda key=key:wrapper.root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert not meta.calls;missing.append(key)
    wrapper.root_review_contract(contract,ContractMeta());wrongpins=[]
    for key in ('GPU_AP','GPU_MF','GPU_source_admission','lease_provider','state_descriptor_provider','root_admission_helper'):
        bad=deepcopy(contract);bad[key]['sha256']='0'*64;m=ContractMeta();rejects(lambda:wrapper.root_review_contract(bad,m));assert not m.calls;wrongpins.append(key)
    bad=deepcopy(contract);bad['job_label']='sft31_current_hardware_aware_placement_original6_resume_20261011_v1';m=ContractMeta();rejects(lambda:wrapper.root_review_contract(bad,m));assert not m.calls
    class RAMSourceMeta:
        def __init__(self,changed=None):self.changed=changed
        def read(self,path,expected=None):assert str(path)==wrapper.PRIOR_PREP['path'] and expected['sha256']==wrapper.PRIOR_PREP['sha256'];return deepcopy(previous)
        def pinned(self,ref):
            if ref==wrapper.PREP:return deepcopy(self.changed or current)
            assert ref==wrapper.GPU_SOURCE_ADMISSION;return deepcopy(admission)
    wrapper.source_admission_gate(RAMSourceMeta(),contract,plan,manifest,root_source)
    mandatory=[P+'worker-v1.py',P+'controller-v1.py',
        'sft31-current-attention-fused-pack-training-resume-20261010-installer-v1.py',
        'sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py',
        'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-binding-v1.py',
        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py',
        wrapper.TP+'worker-v3.py',wrapper.TP+'installer-v1.py',wrapper.TP+'candidate-v1.py']
    for name in mandatory:
        bad=deepcopy(root_source);bad['reviewed_source_sha256'].pop(str(H/name));rejects(lambda:wrapper.source_admission_gate(RAMSourceMeta(),contract,plan,manifest,bad))
    changed=deepcopy(current);changed['original_corpus']['batches'][0]['global_target_tokens']+=1;rejects(lambda:wrapper.prepared_workload(RAMSourceMeta(changed)))
    changed=deepcopy(current);changed['source_check']['executed_training_source_sha256']='0'*64;rejects(lambda:wrapper.prepared_workload(RAMSourceMeta(changed)))
    tree=ast.parse(runtime_source);close=definition(runtime_source,'close')
    assignment_guard=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(a,ast.Constant) and a.value=='Same current arithmetic/LoRA/layout/assignment and precision objective' for a in n.value.args))
    code=compile(ast.Module(body=[assignment_guard],type_ignores=[]),'<unchanged_actual_original_assignment_guard>','exec')
    fields=('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax','assignment','example_order')
    reference={k:k for k in fields};namespace={'require':wrapper.require,'result':dict(reference),'prior_result':reference}
    exec(code,namespace)
    for key in fields:namespace['result']={**reference,key:None};rejects(lambda:exec(code,namespace))
    # Reuse unchanged export-tail and full physical entry fixtures under current names.
    path=H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-proof-v7.py'
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='d12a5e64262c04508267cc33ab6c675a7bec0e248aece41ed617f7d61dfb26ef'
    export=ast.get_source_segment(raw.decode(),definition(raw.decode(),'export_controls'))
    export=wrapper.change(export,[('actual-finite-gate-v7.json','reader-finite-gate-v1.json'),('actual-finite-closure-v7.json','reader-finite-closure-v1.json'),('actual-reader-failure-v7.json','reader-failure-v1.json')])
    scope=dict(globals());exec(compile(export,'<unchanged_finite_export_controls_name_inverse>','exec'),scope)
    exported=scope['export_controls'](wrapper,reader,provider)
    path=H/'sft31-current-hardware-aware-placement-current-resume-20261011-reader-proof-v1.py';raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='648b5b921115645666eaf36ed2e7a2476de3c914e8019e13038cc83274b06678'
    entry_source=ast.get_source_segment(raw.decode(),definition(raw.decode(),'physical_entry'))
    scope=dict(globals());exec(compile(entry_source,'<unchanged_physical_entry_MC_names>','exec'),scope)
    entry=scope['physical_entry'](wrapper,reader,provider,contract)
    previous_argv=sys.argv;sys.argv=['source_only']
    try:
        buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer):exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_MC_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py'))))
        assert json.loads(buffer.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
    finally:sys.argv=previous_argv
    counts=reader.training_counts(6);assert (counts['raw_gathers'],counts['async_gathers'],counts['synchronous_gathers'],counts['private_VJPs'])==(827,413,414,4900)
    names={key:str(getattr(reader,key)) for key in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')}
    assert all(Path(value).name.startswith(P+'reader-') for value in names.values())
    assert reader.COST==prior['future_cost'] and not any(n in sys.modules for n in ('torch','numpy','triton','transformers','safetensors'))
    gates=dict(exact_frozen_ReadyV4_and_canonical_TPv5_composition=True,full_original_assignment_and_rank_state_guards_retained=True,
        only_fresh_control_identity_and_protected_math_corpus_unchanged=True,current_actual_AP_MF_source_helper_pins=True,
        complete12_root_keys_before_actual_phase=True,wrong_job_and6_provider_pins_rejected_before_access=True,
        ten_inherited_current_provider_omissions_rejected=True,original_counts_and_source_runtime_C0_lease_contracts_inherited=True,
        exactly_one_Adam6_finite_source_unchanged=True,actual_physical_entry_and_sanitized_default_off=True,
        tiny_gate_order_and_failure_retention_reserved_outputs_isolated=True,no_actual_job_archive_state_trace_framework_GPU_reads=True)
    record=dict(schema='held_fresh_original_assignment_matching_control_reader_preparation_v1',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        gates=gates,reader=pin(H/(P+'reader-v1.py')),proof=pin(Path(__file__)),guide=pin(H/(P+'reader-guide-v1.md')),
        GPU_PREP=wrapper.PREP,GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION,
        root_source_review=wrapper.ROOT_SOURCE,root_admission_helper=wrapper.ROOT_HELPER,frozen_Ready_reader=pin(wrapper.BASE),
        canonical_TPv5=pin(H/(wrapper.TP+'runtime-reader-v5.py')),unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),
        expected_counts=counts,assignment='original',executed_training_source_sha256=wrapper.ORIGINAL_TRAINING_SHA,
        missing_root_key_controls=sorted(missing),wrong_provider_pin_controls=wrongpins,omitted_provider_controls=mandatory,unchanged_arithmetic_assignment_field_controls=list(fields),
        physical_entry=entry,export_controls=exported,future_cost=reader.COST,future_root_review=str(reader.ROOT_REVIEW),future_outputs=names,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','timeout','60s','prlimit','--as=4294967296','--','/usr/bin/python3','-B',str(H/(P+'reader-v1.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        future_root_review_skeleton={key:(contract[key] if key not in ('source_review_passed','root_authorized_after_C0','leases_released') else None) for key in sorted(wrapper.REQUIRED_KEYS)},
        remaining_holds=['Independent reader source review/root CPU46 actual permit','Successful C0 and released six UUID leases','Fresh source/archive/all-rank runtime and one Adam6 finite payload pass','Matched performance/energy accounting; numerical/pilot/broader quality'],
        actual_job_reads=0,actual_runtime_reads=0,actual_archive_reads=0,actual_finite_passes=0,tensor_payload_bytes=0,GPU_calls=0,framework_imports=0,
        qualification={key:False for key in ('numerical','pilot','broader_quality','controlled_gain','sustained_MFU','hardware_limit','time_to_equivalent_quality')},
        comparable_gain_held=True,created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU_affinity=[44],math_threads=1,CUDA_VISIBLE_DEVICES='',AS_bytes=512<<20,wall_hard_seconds=90,source_metadata_bytes=sum(reads.values()),source_metadata_cap=32<<20,wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    body=(json.dumps(record,indent=2,allow_nan=False)+'\n').encode();assert len(body)<=32<<10
    assert not OUTPUT.exists() and not PREPARATION.exists()
    OUTPUT.write_bytes(body);PREPARATION.write_bytes(body)
    for path in (H/(P+'reader-v1.py'),Path(__file__),OUTPUT,PREPARATION,H/(P+'reader-guide-v1.md')):path.chmod(0o444)
    print(json.dumps(dict(passed=True,gates=len(gates),resources=record['resources'],outputs=[pin(path) for path in (H/(P+'reader-v1.py'),Path(__file__),OUTPUT,PREPARATION,H/(P+'reader-guide-v1.md'))])))
if __name__=='__main__':main()
