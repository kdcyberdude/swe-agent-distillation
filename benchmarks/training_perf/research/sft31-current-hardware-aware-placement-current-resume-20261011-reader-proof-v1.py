"""Bounded source-only placement result/42 rows/provider contract/output proof."""
import ast,builtins,contextlib,hashlib,importlib.util,io,json,os,resource,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace,FunctionType
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-hardware-aware-placement-current-resume-20261011-'
OUTPUT=H/(P+'reader-proof-v1.json');PREPARATION=H/(P+'reader-preparation-v1.json')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
def rejects(call):
    try:call()
    except (ValueError,KeyError,AssertionError):return True
    raise AssertionError('Unsafe source control accepted')
def physical_entry(wrapper,reader,provider,contract):
    path=H/(P+'reader-v1.py')
    with tempfile.TemporaryDirectory(prefix='placement_reader_source_entry_') as directory:
        root=Path(directory);seen=[];review_path=root/'review.json'
        class Meta:
            def read(self,path):assert path==review_path;seen.append('review');return contract
            def pinned(self,ref):seen.append('pin');return {}
        namespace={**vars(reader),'ROOT_REVIEW':review_path,
            **{key:root/key for key in ('SOURCE','OUTPUT','FINITE_GATE','FINITE')},
            'os':SimpleNamespace(sched_getaffinity=lambda _:{46},environ=os.environ),
            'resource':SimpleNamespace(RLIMIT_AS=0,setrlimit=lambda *_:None),
            'signal':SimpleNamespace(SIGALRM=0,signal=lambda *_:None,alarm=lambda *_:None),
            'bind':lambda:(SimpleNamespace(Metadata=Meta),None,None,None,None)}
        def checked(review,meta):wrapper.root_review_contract(review,meta);seen.append('complete12keys')
        def stop(*_):seen.append('before_close');raise ValueError('source_only_pre_close_sentinel')
        namespace['_root_review_contract'],namespace['close']=checked,stop
        namespace['main']=FunctionType(reader.main.__code__,namespace,argdefs=reader.main.__defaults__)
        def execution(code,globals,locals=None):
            builtins.exec(code,globals,locals)
            if code.co_filename.endswith(':whole_retained_failure_wrapper_inverse'):
                globals['H'],globals['FAILURE']=root,root/'failure.json'
                globals['load']=lambda:SimpleNamespace(main=namespace['main'])
        physical=dict(__name__='__main__',__file__=str(path),exec=execution)
        previous=sys.argv;sys.argv=[str(path),'--run','--leases-released','--root-review',str(review_path)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):rejects(lambda:exec(compile(path.read_bytes(),str(path),'exec'),physical))
        finally:sys.argv=previous
        failed=json.loads((root/'failure.json').read_bytes())
        assert seen==['review','pin','pin','pin','complete12keys','pin','before_close'],seen
        assert failed['exception']=='source_only_pre_close_sentinel'
        return dict(physical_main=True,actual_complete_review_guard=True,phase_calls=0,temp_failure_only=True)
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59))
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/placement_reader_never_created_'+str(os.getpid());tempfile.tempdir='/tmp'
    temporary=[];original_temp=tempfile.TemporaryDirectory
    class Temporary(original_temp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    reads={};writes=[]
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,PREPARATION) or any(path.is_relative_to(t) for t in temporary),'All reserved output writes denied';writes.append(str(path));return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md'),'No actual job/archive/model/trace/tensor reads'
        assert not any(word in path.name for word in ('actual-source-closure','actual-runtime-closure','actual-finite','reader-failure','reader-source-closure','reader-runtime-closure','reader-finite'))
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    wrapper=load(H/(P+'reader-v1.py'),'held_placement_reader');reader,provider=wrapper.load()
    captured=[];original_compile=reader.compile
    def capture(source,filename,*args,**kwargs):captured.append((filename,source));return original_compile(source,filename,*args,**kwargs)
    reader.compile=capture;runtime,helpers,_,controller,worker=reader.bind()
    finite=next(s for f,s in captured if f.endswith(':whole_Adam6_finite_inverse'))
    legacy_preparation=json.loads((H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-preparation-v6.json').read_bytes())
    assert hashlib.sha256(finite.encode()).hexdigest()==legacy_preparation['unchanged_finite_source_sha256']
    current=json.loads(Path(wrapper.PREP['path']).read_bytes());prior=json.loads(Path(wrapper.PRIOR_PREP['path']).read_bytes())
    class SourceMeta:
        def read(self,path,expected=None):
            raw=path.read_bytes()
            if expected is not None:assert hashlib.sha256(raw).hexdigest()==expected['sha256']
            return json.loads(raw)
        def pinned(self,ref):assert pin(Path(ref['path']))==ref;return self.read(Path(ref['path']))
    assert wrapper.prepared_workload(SourceMeta())==current and pin(Path(wrapper.ROOT_HELPER['path']))==wrapper.ROOT_HELPER
    module,policy,_=wrapper.placement_provider()
    admitted=SourceMeta().pinned(wrapper.GPU_AP);manifest=SourceMeta().pinned(wrapper.GPU_MF)
    root_source=SourceMeta().pinned(wrapper.ROOT_SOURCE);admission=SourceMeta().pinned(wrapper.GPU_SOURCE_ADMISSION)
    contract={key:True for key in wrapper.REQUIRED_KEYS};contract.update(cost=reader.COST,job_label=reader.JOB_LABEL,
        reader=pin(H/(P+'reader-v1.py')),lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,root_admission_helper=wrapper.ROOT_HELPER)
    contract.update(GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION)
    class ContractMeta:
        def __init__(self):self.calls=[]
        def pinned(self,ref):self.calls.append(ref);return {}
    missing=[]
    for key in wrapper.REQUIRED_KEYS:
        meta=ContractMeta();rejects(lambda key=key:wrapper.root_review_contract({k:v for k,v in contract.items() if k!=key},meta));assert not meta.calls;missing.append(key)
    wrapper.root_review_contract(contract,ContractMeta())
    for key in ('lease_provider','state_descriptor_provider','root_admission_helper'):
        bad=deepcopy(contract);bad[key]['sha256']='0'*64;rejects(lambda:wrapper.root_review_contract(bad,ContractMeta()))
    class RAMSourceMeta:
        def read(self,path,expected=None):
            if str(path)==wrapper.PRIOR_PREP['path']:assert expected['sha256']==wrapper.PRIOR_PREP['sha256'];return deepcopy(prior)
            raise AssertionError('Unrelated RAM metadata')
        def pinned(self,ref):
            if ref==wrapper.PREP:return deepcopy(current)
            assert ref==wrapper.GPU_SOURCE_ADMISSION;return deepcopy(admission)
    wrapper.source_admission_gate(RAMSourceMeta(),contract,admitted,manifest,root_source)
    provider_controls=[]
    for path in list(current['source_sha256'])[:10]+[str(H/(P+'worker-v1.py')),str(H/(P+'controller-v1.py')),str(H/(P+'candidate-v1.py'))]:
        bad=deepcopy(root_source);bad['reviewed_source_sha256'].pop(path)
        rejects(lambda:wrapper.source_admission_gate(RAMSourceMeta(),contract,admitted,manifest,bad));provider_controls.append(path)
    result={'assignment':'hardware_aware_fixed_policy','example_order':policy['batches'][0]['order_by_rank'],
        'placement_orders_by_batch':[b['order_by_rank'] for b in policy['batches']],
        'placement_policy_sha256':module.prior.POLICY_SHA256,'numerical_cohort':wrapper.COHORT}
    prior_result={'assignment':'original','example_order':list(range(6))}
    wrapper.placement_result(result,admitted,prior_result,module,policy)
    result_negatives=0
    for key in result:
        bad=deepcopy(result);bad[key]=None;rejects(lambda:wrapper.placement_result(bad,admitted,prior_result,module,policy));result_negatives+=1
    row_negatives=0;witnesses=[]
    for rank in range(6):
        rows=[]
        for rep in range(7):
            index=0 if rep==0 else rep-1;b=current['original_corpus']['batches'][index]
            row=dict(repetition=rep,optimizer_step=max(1,rep),warmup=rep==0,profiled=False,batch_index=index,batch_sha256=b['sha256'],
                global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens'],global_loss_contribution=1.,adapter_grad_norm=1.,
                nonzero_lora_a_gradient_count=0 if rep<=1 else 1,root_complete_nanoseconds=rep*10**9,root_complete_seconds=float(rep),
                placement_witness=module.witness(policy,index,rank))
            rows.append(row);witnesses.append(row['placement_witness'])
        assert runtime.trajectory({'rows':rows},admitted,6,rank)==rows
        for key in ('rank','original_example_index','instance_id','input_ids_sha256','supervised_positions_sha256','loss_start','numerical_cohort'):
            bad=deepcopy(rows);bad[1]['placement_witness'][key]=None
            rejects(lambda:runtime.trajectory({'rows':bad},admitted,6,rank));row_negatives+=1
    # Execute the actual replacement arithmetic/placement predicate, retaining unrelated fields.
    tree=ast.parse(reader._placement_runtime_source);close=definition(reader._placement_runtime_source,'close')
    index=next(i for i,n in enumerate(close.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(a,ast.Constant) and a.value=='Same current arithmetic/LoRA/layout and precision objective' for a in n.value.args))
    code=compile(ast.Module(body=close.body[index:index+2],type_ignores=[]),'<actual_placement_assignment_predicate>','exec')
    fields=('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax')
    reference={**prior_result,**{k:k for k in fields}};actual={**result,**{k:k for k in fields}}
    namespace={'require':wrapper.require,'result':actual,'prior_result':reference,'plan':admitted,
        '_placement_result':lambda a,p,c:wrapper.placement_result(a,p,c,module,policy)}
    original_runtime=next(s for f,s in captured if f.endswith(':whole_TP_runtime_inverse'))
    original_close=definition(original_runtime,'close')
    old_guard=next(n for n in original_close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(a,ast.Constant) and a.value=='Same current arithmetic/LoRA/layout/assignment and precision objective' for a in n.value.args))
    old_code=compile(ast.Module(body=[old_guard],type_ignores=[]),'<retained_incompatible_assignment_guard>','exec')
    rejects(lambda:exec(old_code,namespace))
    exec(code,namespace)
    for key in fields:
        namespace['result']={**actual,key:None};rejects(lambda:exec(code,namespace))
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in reader._placement_runtime_source
    assert "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in reader._placement_runtime_source
    assert "actual['parameter_names']==prior_result['per_rank'][rank]['parameter_names']" in reader._placement_runtime_source
    # Reuse exact source-only export-tail/failure controls, with output-name inverses only.
    path=H/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-proof-v7.py'
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='d12a5e64262c04508267cc33ab6c675a7bec0e248aece41ed617f7d61dfb26ef'
    export=ast.get_source_segment(raw.decode(),definition(raw.decode(),'export_controls'))
    seams=[('actual-finite-gate-v7.json','reader-finite-gate-v1.json'),('actual-finite-closure-v7.json','reader-finite-closure-v1.json'),('actual-reader-failure-v7.json','reader-failure-v1.json')]
    export=wrapper.change(export,seams)
    scope={**globals(),'failure_source':lambda w,p:w.failure_source(p)};exec(compile(export,'<unchanged_export_controls_name_inverse>','exec'),scope)
    exported=scope['export_controls'](wrapper,reader,provider)
    entry=physical_entry(wrapper,reader,provider,contract)
    previous=sys.argv;sys.argv=['source_only']
    try:
        buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer):exec(compile((H/(P+'reader-v1.py')).read_bytes(),'physical_default_off','exec'),dict(__name__='__main__',__file__=str(H/(P+'reader-v1.py'))))
        assert json.loads(buffer.getvalue())==dict(default_off=True,payload_bytes=0,GPU_calls=0)
    finally:sys.argv=previous
    assert not any(n in sys.modules for n in ('torch','numpy','triton','transformers','safetensors'))
    names={key:str(getattr(reader,key)) for key in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')}
    assert all(Path(x).name.startswith(P+'reader-') for x in names.values())
    counts=reader.training_counts(6);assert (counts['raw_gathers'],counts['async_gathers'],counts['synchronous_gathers'],counts['private_VJPs'])==(827,413,414,4900)
    gates=dict(exact_Ready_reader_and_canonical_TPv5_source_inverse=True,actual_provider_bind_and_runtime_callback_namespace=True,
        exact_policy_assignment_all_bijections_and_new_cohort=True,actual42_trajectory_rank_token_suffix_witnesses=True,
        unrelated_arithmetic_and_initializer_rank_state_guards_preserved=True,complete12_key_before_provider_contract=True,
        complete_published_provider_map_matches_actual_source_gate=True,original_counts_cleanup_UUID_memory_and_source_archive_guards_inherited=True,
        unchanged_single_pass_Adam6_finite_source=True,physical_main_before_phase_and_defaultoff=True,
        tiny_before_bulky_failure_retention_and_all_reserved_writes_isolated=True,explicit_held_actual_inputs_and_control_comparison=True)
    record=dict(schema='held_current_ReadyV4_placement_reader_source_preparation_v1',passed=True,source_only=True,
        default_off=True,dispatch_allowed=False,gates=gates,reader=pin(H/(P+'reader-v1.py')),proof=pin(Path(__file__)),guide=pin(H/(P+'reader-guide-v1.md')),
        GPU_PREP=wrapper.PREP,root_admission_helper=wrapper.ROOT_HELPER,canonical_TPv5=pin(H/(wrapper.TP+'runtime-reader-v5.py')),
        GPU_AP=wrapper.GPU_AP,GPU_MF=wrapper.GPU_MF,GPU_source_admission=wrapper.GPU_SOURCE_ADMISSION,root_source_review=wrapper.ROOT_SOURCE,
        actually_admitted_GPU_source_pins=616,actual_source_admission_passed=True,
        frozen_Ready_reader=pin(wrapper.BASE),unchanged_finite_source_sha256=hashlib.sha256(finite.encode()).hexdigest(),
        numerical_cohort=wrapper.COHORT,witness_count=len(witnesses),row_negative_controls=row_negatives,
        result_negative_controls=result_negatives,unrelated_field_negative_controls=len(fields),missing_root_key_controls=missing,
        omitted_provider_controls=provider_controls,physical_entry=entry,export_controls=exported,expected_counts=counts,
        future_cost=reader.COST,future_root_review=str(reader.ROOT_REVIEW),future_outputs=names,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
            'timeout','60s','prlimit','--as=4294967296','--','/usr/bin/python3','-B',str(H/(P+'reader-v1.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        future_root_review_skeleton={key:(wrapper.GPU_AP if key=='GPU_AP' else wrapper.GPU_MF if key=='GPU_MF' else wrapper.GPU_SOURCE_ADMISSION if key=='GPU_source_admission' else wrapper.LEASE if key=='lease_provider' else wrapper.STATE if key=='state_descriptor_provider' else wrapper.ROOT_HELPER if key=='root_admission_helper'
            else reader.COST if key=='cost' else reader.JOB_LABEL if key=='job_label' else pin(H/(P+'reader-v1.py')) if key=='reader' else None) for key in sorted(wrapper.REQUIRED_KEYS)},
        remaining_holds=['Independent reader source review and root bounded actual readout permit','Successful C0 and released six UUID leases',
            'Actual source/runtime/fit/finite and numerical new-cohort screen','Fresh unprofiled matching ReadyV4 control before speed/energy promotion'],
        actual_runtime_closure_calls=0,actual_archive_reads=0,actual_job_reads=0,actual_token_document_reads=0,actual_finite_calls=0,tensor_payload_bytes=0,GPU_calls=0,framework_imports=0,
        all_qualification_held=True,comparable_gain_held=True,created_utc=datetime.now(timezone.utc).isoformat(),
        resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=512<<20,wall_hard_seconds=60,source_metadata_cap=32<<20,
            source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    assert not OUTPUT.exists() and not PREPARATION.exists();body=json.dumps(record,indent=2,allow_nan=False)+'\n'
    OUTPUT.write_text(body);PREPARATION.write_text(body)
    print(json.dumps(dict(passed=True,gates=len(gates),proof=pin(OUTPUT),preparation=pin(PREPARATION),resources=record['resources'])))
if __name__=='__main__':main()
