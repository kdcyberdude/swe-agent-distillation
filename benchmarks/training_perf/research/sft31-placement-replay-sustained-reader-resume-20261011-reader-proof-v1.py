"""Bounded source/RAM controls only; every actual readout output is forbidden."""
import ast,builtins,contextlib,copy,functools,hashlib,importlib.util,importlib.machinery,inspect,io,json,math,os,resource,signal,sys,tempfile,time,types
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,SimpleNamespace,ModuleType
H=Path(__file__).resolve().parent
P='sft31-placement-replay-sustained-reader-resume-20261011-'
S='sft31-current-placement-replay-sustained-resume-20261011-'
SR='sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
OUTPUT=H/(P+'reader-proof-v1.json')
READS=0;REQUESTS=0;CACHE={};TEMP=None
REAL_BYTES=Path.read_bytes;REAL_TEXT=Path.read_text
def cached_bytes(path):
    global REQUESTS
    REQUESTS+=path.stat().st_size
    key=str(path.resolve());stat=path.stat();identity=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
    if key in CACHE:
        previous,raw=CACHE[key];assert previous==identity,'Stable source identity';return raw
    raw=REAL_BYTES(path);CACHE[key]=(identity,raw);return raw
def cached_text(path,*args,**kwargs):return cached_bytes(path).decode(kwargs.get('encoding') or 'utf-8')
def audit(event,args):
    global READS
    if event=='open' and isinstance(args[0],(str,bytes)):
        rawpath=Path(os.fsdecode(args[0]));mode=args[1];flags=args[2]
        if not rawpath.is_absolute() and flags & getattr(os,'O_DIRECTORY',0):return
        path=rawpath.absolute()
        write=(mode is not None and any(c in mode for c in 'wa+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write:
            assert path==OUTPUT or TEMP is not None and path.is_relative_to(TEMP),'Only proof/temp writes; all reserved outputs forbidden'
        elif path.is_relative_to(H):
            assert path.suffix in ('.py','.json') and path.stat().st_size<=16*2**20,'Source metadata file cap'
            assert not any(s in path.name for s in ('root-review-','source-closure-','runtime-closure-','finite-closure-','finite-gate-','closed-observation-')),'No actual artifacts'
            READS+=path.stat().st_size;assert READS<=64*2**20,'64MiB source/metadata cap'
        elif path.is_relative_to(H.parents[2]):raise AssertionError('No results/archive/model/state/trace reads')
    elif event in ('os.rename','os.remove','os.rmdir','os.mkdir','os.chmod'):
        if event=='os.rename':paths=args[:2]
        else:paths=args[:1]
        for raw in paths:
            if isinstance(raw,(str,bytes)):
                if not Path(os.fsdecode(raw)).is_absolute():continue
                path=Path(os.fsdecode(raw)).absolute();assert TEMP is not None and path.is_relative_to(TEMP),'Mutation restricted to declared temporary tree'
def load(path,name):
    module=ModuleType(name);module.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(module));return module
def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def definition(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
def rejects(fn):
    try:fn()
    except (ValueError,KeyError,AssertionError):return
    raise AssertionError('Corrupt/absent evidence accepted')
def extract(source,names):return '\n\n'.join(ast.get_source_segment(source,definition(source,n)) for n in names)
def gates(wrapper,reader,runtime,worker):
    prep=json.loads(Path(wrapper.PREP['path']).read_text());prior=json.loads(Path(wrapper.PRIOR_PREP['path']).read_text())
    label=wrapper.JOB_LABEL
    def pin(path,obj):
        raw=json.dumps(obj,sort_keys=True,separators=(',',':')).encode();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    review=dict(GPU_AP=dict(path=str(H/(S+'admitted-sustained-v1.json')),bytes=1,sha256='a'*64),
        GPU_MF=dict(path=str(H/(S+'queue-manifest-sustained-v1.json')),bytes=1,sha256='b'*64),
        GPU_source_admission=dict(path=str(H/(S+'root-actual-admission-v1.json')),bytes=1,sha256='c'*64),
        source_review_passed=True,root_authorized_after_C0=True,leases_released=True,cost=wrapper.COST,job_label=label,reader={},
        lease_provider=wrapper.LEASE,state_descriptor_provider=wrapper.STATE,root_admission_helper=wrapper.ROOT_HELPER,
        placement_prerequisites=prep['placement_prerequisites'],gate_up_cache_prerequisites=prep['gate_up_cache_prerequisites'],
        integration_prerequisite=dict(path=str(H/(S+'root-integration-prerequisite-v1.json')),bytes=1,sha256='d'*64))
    screen=dict(schema='root_actual_sustained_integration_prerequisite_v2',passed=True,
        job_label='sft31_current_placement_replay_combined_original6_resume_20261011_v1',actual_productive_updates=6,
        actual_original_batch_indices=list(range(6)),source_runtime_counts_and_cleanup_passed=True,finite_state_and_terminal_passed=True,
        executed_training_source_sha256=wrapper.TRAINING_SHA,qualification={'fit':False,'quality':False,'gain':False})
    admission=dict(passed=True,AP=review['GPU_AP'],MF=review['GPU_MF'],
        review=dict(path=str(H/(S+'root-source-review-v1.json')),bytes=1,sha256='e'*64),mode='sustained',
        actual_productive_updates_required=None,actual_productive_updates_max=512,productive_seconds_required_min=600,
        source_files=len(prep['source_sha256'])+2)
    plan=copy.deepcopy(prep);plan['source_sha256']={**prep['source_sha256'],wrapper.PREP['path']:wrapper.PREP['sha256'],admission['review']['path']:admission['review']['sha256']}
    keys=('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites')
    plan['root_source_admission']={k:prep[k] for k in keys}
    for k in ('hardware_aware_placement','gate_up_base_cache'):plan[k].update(root_admitted=True,source_review_passed=True)
    manifest={'source_sha256':{**plan['source_sha256'],review['GPU_AP']['path']:review['GPU_AP']['sha256']}}
    root={**{k:prep[k] for k in keys},'admission_helper':wrapper.ROOT_HELPER,'integration_prerequisite':review['integration_prerequisite'],
        'reviewed_source_sha256':copy.deepcopy(prep['source_sha256'])}
    class Meta:
        def __init__(self):self.calls=[]
        def pinned(self,r):
            self.calls.append(r['path'])
            if r==wrapper.PREP:return prep
            if r==review['GPU_source_admission']:return admission
            if r==review['integration_prerequisite']:return screen
            assert r in (wrapper.LEASE,wrapper.STATE,wrapper.ROOT_HELPER),'Only exact pinned source metadata collaborators';return {}
        def read(self,p,expected=None):assert str(p)==wrapper.PRIOR_PREP['path'] and expected['sha256']==wrapper.PRIOR_PREP['sha256'];return prior
    meta=Meta();wrapper.root_review_contract(review,meta);wrapper.source_admission_gate(meta,review,plan,manifest,root,reader)
    for key in sorted(wrapper.REQUIRED_KEYS):
        bad={k:v for k,v in review.items() if k!=key};m=Meta();rejects(lambda:wrapper.root_review_contract(bad,m));assert not m.calls
    for key in ('root_admission_helper','lease_provider','state_descriptor_provider','job_label','cost'):
        bad=copy.deepcopy(review);bad[key]={} if isinstance(bad[key],dict) else 'wrong';rejects(lambda:wrapper.root_review_contract(bad,Meta()))
    for key,value in (('mode','integration'),('actual_productive_updates_required',6),('actual_productive_updates_max',513),('productive_seconds_required_min',599),('source_files',1)):
        old=admission[key];admission[key]=value;rejects(lambda:wrapper.source_admission_gate(Meta(),review,plan,manifest,root,reader));admission[key]=old
    protected=0
    for key in ('original_corpus','checkpoint_identity','sustained_runtime','grouped_forward_reuse','softmax','precision','LoRA'):
        if key not in prep:continue
        old=prep[key];prep[key]={};rejects(lambda:wrapper.prepared_workload(Meta(),reader));prep[key]=old;protected+=1
    for key,value in (('passed',False),('actual_productive_updates',5),('finite_state_and_terminal_passed',False),('executed_training_source_sha256','0'*64)):
        old=screen[key];screen[key]=value;rejects(lambda:wrapper.source_admission_gate(Meta(),review,plan,manifest,root,reader));screen[key]=old
    # The actual full published map is tested, not a richer omitted-provider fixture.
    omissions=0
    for path in list(root['reviewed_source_sha256']):
        old=root['reviewed_source_sha256'].pop(path);rejects(lambda:wrapper.source_admission_gate(Meta(),review,plan,manifest,root,reader));root['reviewed_source_sha256'][path]=old;omissions+=1
    return dict(root_keys=len(wrapper.REQUIRED_KEYS),missing_keys_rejected_before_metadata_calls=True,provider_omissions=omissions,
        admission_corruptions=5,integration_corruptions=4,protected_workload_corruptions=protected,exact_Prep_AP_MF_registry=True,synthetic_metadata_only=True),prep,review
def trajectories(wrapper,reader,runtime,worker,controller,prep):
    source=Path(H/(S+'source-proof-v1.py')).read_text();ns=dict(worker=worker,Path=Path)
    exec(compile(extract(source,['rows']),'<retained_cyclic_row_fixture>','exec'),ns)
    policy=reader._policy;results={};negatives=0
    for N in (1,6,73,512):
        for rank in range(6):
            rows=ns['rows'](SimpleNamespace(_placement=reader._policy_module),policy,N,rank)
            for row in rows:
                row.update(global_loss_contribution=1.,adapter_grad_norm=1.,nonzero_lora_a_gradient_count=0 if row['repetition']<=1 else 1,
                    root_complete_nanoseconds=max(1,row['repetition'])*10**9,root_complete_seconds=max(1,row['repetition']))
            actual={'rows':rows,'rank':rank};runtime.trajectory(actual,prep,N,rank)
            assert controller['selected_lengths'](actual,rank,prep,policy)==[r['input_tokens'] for r in rows]
            for key in ('input_tokens','target_tokens'):
                old=rows[-1][key];rows[-1][key]=old+1;rejects(lambda:controller['selected_lengths'](actual,rank,prep,policy));rows[-1][key]=old;negatives+=1
            for key,value in (('batch_sha256','0'*64),('optimizer_step',N+1),('profiled',True),('root_complete_seconds',-1)):
                old=rows[-1][key];rows[-1][key]=value;rejects(lambda:runtime.trajectory(actual,prep,N,rank));rows[-1][key]=old;negatives+=1
        c=worker.counts(N);cc=worker.cache_counts(N)
        assert c['raw_gathers']==119+118*N and c['async_gathers']==59*(N+1) and c['private_VJPs']==700*(N+1)
        assert cc['hits']==cc['misses']==240*(N+1) and cc['actual_equal_checks']==480*(N+1)
        results[str(N)]=dict(all_rank_rows=6*(N+1),raw_gathers=c['raw_gathers'],async_gathers=c['async_gathers'],joins=2*c['raw_gathers']+N+1,
            slot_epochs=[89+88*N,30*(N+1)],cache_hits=cc['hits'],maximum_retained_bytes=cc['max_retained_bytes_per_rank'])
    return dict(actual_compiled_trajectory=True,N=results,corrupt_rows_rejected=negatives)
def export_checks(wrapper,reader,provider):
    source=Path(H/(SR+'proof-v1.py')).read_text();function=ast.get_source_segment(source,definition(source,'export_checks'))
    function=function.replace('def export_checks(wrapper, reader):','def export_checks(wrapper, reader, provider):',1)
    function=function.replace("frozen = load(wrapper.BASE, 'actual_frozen_compact_failure_control')","frozen = provider",1)
    function=function.replace("('actual-finite-gate-v3.json', 'actual-finite-gate-v1.json')","('actual-finite-gate-v4.json', 'finite-gate-v1.json')",1)
    function=function.replace("('scope_fixed_original6_reader_failure_v3', 'sustained_actualN_reader_failure_v1')","('ready_fixed_original6_reader_failure_v4', 'placement_replay_sustained_actualN_reader_failure_v1')",1)
    function=function.replace("'actual-finite-gate-v1.json'","'finite-gate-v1.json'")
    function=function.replace("prefix='source_only_sustained_gate_'","prefix='source_only_sustained_gate_', dir=TEMP")
    ns={**globals(),'PREFIX':P};exec(compile(function,'<retained_actualN_export_controls>','exec'),ns)
    return ns['export_checks'](wrapper,reader,provider)
def scalar_checks(wrapper,reader,helpers):
    source=Path(H/(SR+'proof-v1.py')).read_text();function=ast.get_source_segment(source,definition(source,'scalar_checks'))
    function=function.replace('Actual bounded N, common productive >=600s, dynamic ordered slot epochs all six','Actual N/600-900s common productive interval/dynamic epochs all six')
    function=function.replace("result = dict(mode='sustained'","result = dict(actual_productive_updates=N, mode='sustained'",1)
    ns=globals().copy();exec(compile(function,'<retained_actualN_scalar_controls>','exec'),ns)
    results,pin=ns['scalar_checks'](wrapper,reader,helpers)
    guard=next(n for n in definition(reader._composed_source,'close').body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(x,ast.Constant) and x.value=='Actual N/600-900s common productive interval/dynamic epochs all six' for x in n.value.args))
    code=compile(ast.Module(body=[guard],type_ignores=[]),'<actual_common_clock_guard>','exec')
    for seconds in (599.99,900.01):
        result=dict(mode='sustained',actual_productive_updates=6,measured_loop={'seconds':seconds},per_rank=[dict(actual_updates=6,layer={'slot_epochs_at_close':[617,210]})]*6)
        rejects(lambda:exec(code,dict(N=6,result=result,require=wrapper.require)))
    return dict(controls=results,provider=pin,before600_and_after900_rejected=True)
def physical(wrapper,reader,review):
    # Physical default-off sanitizes inherited argv. No root artifacts are opened.
    raw=Path(wrapper.__file__).read_bytes();previous=sys.argv
    try:
        sys.argv=['physical_defaultoff'];ns={'__name__':'__main__','__file__':wrapper.__file__}
        with contextlib.redirect_stdout(io.StringIO()) as out:exec(compile(raw,wrapper.__file__,'exec'),ns)
        assert json.loads(out.getvalue())['default_off'] is True
        sys.argv=['physical_cpu44','--run','--root-runtime-review',str(wrapper.ROOT_REVIEW)]
        rejects(lambda:exec(compile(raw,wrapper.__file__,'exec'),{'__name__':'__main__','__file__':wrapper.__file__}))
    finally:sys.argv=previous
    # Exact entry bytecode with only the output path in a declared temporary tree.
    permit=TEMP/'synthetic-root-review.json';permit.write_text(json.dumps(review))
    entry=FunctionType(reader._entry_contract.__code__,{**reader._entry_contract.__globals__,'ROOT_REVIEW':permit},closure=reader._entry_contract.__closure__)
    entry(permit)
    for key in sorted(wrapper.REQUIRED_KEYS):
        permit.write_text(json.dumps({k:v for k,v in review.items() if k!=key}));rejects(lambda:entry(permit))
    return dict(physical_defaultoff=True,CPU44_run_rejects_before_load=True,all_reserved_writes_forbidden=True,
        actual_entry_missing15_rejected=True,temporary_permit_only=True)
def clock_and_budgets(wrapper,reader,runtime,prep):
    close=definition(reader._placement_runtime_source,'close')
    start=next(i for i,n in enumerate(close.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='energy' for t in n.targets))
    end=next(i for i,n in enumerate(close.body) if i>start and isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='work' for t in n.targets))
    code=compile(ast.Module(body=close.body[start:end],type_ignores=[]),'<actual_nested_board_energy_clock>','exec')
    uuids=prep['GPU_UUIDs'];energy=dict(start_monotonic_ns=100,end_monotonic_ns=600500000100,seconds=600.5,max_gap_seconds=2.,
        per_gpu={u:dict(joules=10.,coverage_fraction=1.) for u in uuids},sample_counts={u:1 for u in uuids},joules=60.)
    scope=dict(result={'measured_loop':{'board_energy':energy}},start=100,end=600500000100,seconds=600.5,plan=prep,require=wrapper.require)
    exec(code,scope)
    for target,key,value in ((energy,'end_monotonic_ns',1),(energy['per_gpu'][uuids[0]],'coverage_fraction',.5),(energy,'joules',61.)):
        old=target[key];target[key]=value;rejects(lambda:exec(code,scope));target[key]=old
    # Execute the exact lower-level stat/cap AST nodes without opening a file.
    cls=next(n for n in ast.parse(reader._placement_runtime_source).body if isinstance(n,ast.ClassDef) and n.name=='Metadata')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='read')
    nodes=next(n for n in fn.body if isinstance(n,ast.If)).body[:3]
    caps=compile(ast.Module(body=nodes,type_ignores=[]),'<actual_metadata_stat_cap>','exec')
    class File:
        def __init__(self,name,size):self.name,self.size=name,size
        def stat(self):return SimpleNamespace(st_size=self.size)
        def resolve(self):return self
        def __str__(self):return '/RAM_ONLY/'+self.name
        def read_bytes(self):raise AssertionError('Pre-read cap must reject without open')
    cases=[(f'raw-resident-route-rank{i}.json',32*2**20) for i in range(6)]+[('raw-resident-route-rank6.json',4*2**20),('other.json',4*2**20),('result.json',96*2**20)]
    for name,cap in cases:
        exec(caps,dict(path=File(name,cap),COST=wrapper.COST,require=wrapper.require))
        rejects(lambda:exec(caps,dict(path=File(name,cap+1),COST=wrapper.COST,require=wrapper.require)))
    actual_read=runtime.Metadata.read
    ram_read=FunctionType(actual_read.__code__,{**actual_read.__globals__,'Path':lambda p:p},argdefs=actual_read.__defaults__,closure=actual_read.__closure__)
    meta=runtime.Metadata();meta.bytes=wrapper.COST['metadata_source_bytes']-reader._provider_bytes
    rejects(lambda:ram_read(meta,File('other.json',1)))
    meta=runtime.Metadata();meta.source_bytes=wrapper.COST['source_meta_bytes']-reader._provider_bytes
    rejects(lambda:ram_read(meta,File('other.json',1)))
    return dict(actual_nested_board_energy_guards=True,top_level_loop_clocks_not_required=True,clock_coverage_sum_corruptions_rejected=3,
        exact_raw6_32MiB_other4MiB_result96MiB_boundaries=len(cases),metadata_provider_and_aggregate_reject_before_read=True,
        real_Metadata_class=True,synthetic_RAM_stat_only=True)
def restoration(reader):
    def cell(value):return (lambda:value).__closure__[0]
    def failing(*args):
        worker=args[4];worker.read=lambda *_:None;worker.write=lambda *_:None
        raise ValueError('Injected late private callback failure')
    actual=reader.close;values=[cell(failing) if name=='core_close' else c for name,c in zip(actual.__code__.co_freevars,actual.__closure__)]
    checked=FunctionType(actual.__code__,actual.__globals__,argdefs=actual.__defaults__,closure=tuple(values))
    for existing in (False,True):
        original_read,original_write=object(),object();worker=SimpleNamespace()
        if existing:worker.read,worker.write=original_read,original_write
        rejects(lambda:checked(None,None,None,None,worker,None,None))
        if existing:assert worker.read is original_read and worker.write is original_write
        else:assert not hasattr(worker,'read') and not hasattr(worker,'write')
    return dict(actual_finally_bytecode=True,absent_callbacks_restored=True,preexisting_callbacks_restored=True,late_failure_propagated=True)
def main():
    global TEMP
    assert not sys.flags.optimize and os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('source proof120s')));signal.alarm(120)
    tempfile.tempdir='/tmp';started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix=P+'source-') as directory:
        TEMP=Path(directory);sys.pycache_prefix=str(TEMP/'pycache');sys.addaudithook(audit)
        Path.read_bytes=cached_bytes;Path.read_text=cached_text
        original_get_code=importlib.machinery.SourceFileLoader.get_code
        def source_code(loader,fullname):
            path=Path(loader.path);assert path.suffix=='.py';return compile(path.read_bytes(),str(path),'exec')
        importlib.machinery.SourceFileLoader.get_code=source_code
        wrapper=load(H/(P+'reader-v1.py'),'actualN_wrapper');reader,provider=wrapper.load()
        assert ref(Path(wrapper.ROOT_HELPER['path']))==wrapper.ROOT_HELPER
        captures={};original_compile=reader.compile
        def capture(source,filename,mode,**kwargs):
            if filename.endswith(':whole_Adam6_finite_inverse') or filename.endswith(':whole_P2_Adam6_ledger_inverse'):captures[filename.rsplit(':',1)[-1]]=source
            return original_compile(source,filename,mode,**kwargs)
        reader.compile=capture
        runtime,helpers,source_close,controller,worker=reader.bind()
        assert 'source_pass' not in vars(runtime.Metadata()) and runtime.P==S and runtime.COST==wrapper.COST
        g,prep,review=gates(wrapper,reader,runtime,worker)
        t=trajectories(wrapper,reader,runtime,worker,controller,prep)
        clock=clock_and_budgets(wrapper,reader,runtime,prep)
        callbacks=restoration(reader)
        scalar=scalar_checks(wrapper,reader,helpers)
        with contextlib.redirect_stdout(io.StringIO()):export=export_checks(wrapper,reader,provider)
        entry=physical(wrapper,reader,review)
        # Compare the dynamically composed canonical P2 parser/finite function to
        # the already reviewed actual-N reader. Identity schema is the only finite delta.
        prior_wrapper=load(H/(SR+'reader-v3.py'),'reviewed_dynamic_actualN_control');prior=prior_wrapper.load();pcaptures={};pcompile=getattr(prior,'compile',builtins.compile)
        def pcapture(source,filename,mode,**kwargs):
            if filename.endswith(':whole_Adam6_finite_inverse') or filename.endswith(':whole_P2_Adam6_ledger_inverse'):pcaptures[filename.rsplit(':',1)[-1]]=source
            return pcompile(source,filename,mode,**kwargs)
        prior.compile=pcapture;prior.bind()
        finite=captures['whole_Adam6_finite_inverse'];old=pcaptures['whole_Adam6_finite_inverse']
        assert finite.replace('placement_replay_sustained_actualN_single_pass_tensor_integrity_v1','combined_sustained_actualN_single_pass_tensor_integrity_v1')==old
        assert captures['whole_P2_Adam6_ledger_inverse']==pcaptures['whole_P2_Adam6_ledger_inverse']
        assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in reader._placement_runtime_source
        close=definition(reader._composed_source,'close');guard=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
            and any(isinstance(x,ast.Constant) and x.value=='Actual successful C0 before current/archive phase' for x in n.value.args))
        code=compile(ast.Module(body=[guard],type_ignores=[]),'<actual_C0_guard>','exec')
        rejects(lambda:exec(code,dict(receipt={'exit_code':1},require=wrapper.require)))
        assert not any(k in sys.modules for k in ('torch','triton','numpy','transformers','safetensors','vllm'))
        result=dict(schema='placement_replay_sustained_actualN_reader_source_proof_v1',passed=True,
            prepared_utc=datetime.now(timezone.utc).isoformat(),reader=ref(H/(P+'reader-v1.py')),source_PREP=wrapper.PREP,root_helper=wrapper.ROOT_HELPER,
            gates={'root_and_source_admission':g,'cyclic_trajectories_counts':t,'actualN_Adam_and_epochs':scalar,'tiny_before_bulky_export':export,
                'physical_entry_output_isolation':entry,'canonical_dynamic_P2_finite_source':dict(P2_exact=True,finite_whole_inverse_identity_only=True,
                    finite_sha256=hashlib.sha256(finite.encode()).hexdigest(),P2_sha256=hashlib.sha256(captures['whole_P2_Adam6_ledger_inverse'].encode()).hexdigest()),
                'nested_energy_clock_and_metadata_budgets':clock,'private_callback_finally':callbacks,'C0_failure_rejected_before_archive':True,'rank_specific_initial_shard_map_exact':True,'real_Metadata_contract':True},
            future_actual_cost=wrapper.COST,actual_phases=dict(GPU_calls=0,framework_imports=0,archive_payload_bytes=0,tensor_payload_bytes=0,trace_payload_bytes=0,actual_job_metadata_bytes=0),
            resource=dict(CPU=44,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,filesystem_source_metadata_read_bytes=READS,cached_source_data_request_bytes=REQUESTS,
                source_cap_bytes=64*2**20,source_cache_identity_rechecked=True),qualification={k:False for k in ('fit','numerical','pilot','broader_quality','training_quality','sustained_MFU','comparable_gain')},
            scope='Source/control preparation only. Reuses finite/P2 arithmetic and one-pass evidence; no actual retained job/archive/state read or sustained claim.')
        OUTPUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':True,'proof':ref(OUTPUT),'resource':result['resource']}))
        Path.read_bytes=REAL_BYTES;Path.read_text=REAL_TEXT;importlib.machinery.SourceFileLoader.get_code=original_get_code;signal.alarm(0)
if __name__=='__main__':main()
