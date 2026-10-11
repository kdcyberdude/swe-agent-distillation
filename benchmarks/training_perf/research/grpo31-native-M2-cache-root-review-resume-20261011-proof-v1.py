"""Independent narrow shared-KV source review; no actual actor/authority."""
import ast,copy,hashlib,io,json,math,os,resource,sys,time
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-M2-cache-root-review-resume-20261011-'
Q='grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
OLD='grpo31-native-M2-warmup-recovery-resume-20261011-'
CACHE={};READ=0;G=[];N=[];ORIGINAL=Path.read_bytes
def raw(path):
    global READ
    path=Path(path)
    if path in CACHE:return CACHE[path]
    assert path.is_absolute() and path==path.resolve() and not path.is_symlink()
    assert not path.is_relative_to(ROOT/'grpo_workstation_lab/experiments') and path.suffix in ('.py','.json','.md','.jinja')
    a=path.stat();assert 0<a.st_size<=32*2**20;b=ORIGINAL(path);z=path.stat()
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert len(b)==a.st_size and identity(a)==identity(z);READ+=len(b);assert READ<=64*2**20
    CACHE[path]=b;return b
def ref(path):
    b=raw(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(path):
    m=ModuleType('_cache_independent');m.__file__=str(path);exec(compile(raw(path),str(path),'exec'),vars(m));return m
def gate(name,value):assert value,name;G.append(name)
def reject(name,fn):
    try:fn()
    except (ValueError,AssertionError):N.append(name);return
    raise AssertionError(name)
def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2)
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind','os.rename','os.remove','os.mkdir'):raise AssertionError('No runtime action '+event)
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));mode,flags=args[1:]
            write=isinstance(mode,str) and any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if write:assert path==H/(P+'review-v1.json'),'Reserved output denied'
            else:
                assert not path.is_relative_to(ROOT/'grpo_workstation_lab/experiments') and path.suffix not in ('.so','.bin','.safetensors'),'Actual artifact/payload denied'
                if path.suffix=='.pyc':assert path.is_relative_to(Path('/usr/lib/python3.12')),'Only standard-library bytecode allowed; project/framework sources must use pinned .py'
    sys.addaudithook(audit);Path.read_bytes=raw
    prep_path=H/(Q+'dispatch-preparation-v1.json');prep=json.loads(raw(prep_path));source=prep['source_sha256']
    prior_path=H/'grpo31-native-M2-warmup-root-review-resume-20261011-review-v1.json';prior=json.loads(raw(prior_path))
    oldprep=json.loads(raw(H/(OLD+'dispatch-preparation-v1.json')))
    gate('Full456 map preserves all438 independently reviewed native/warmup providers',len(source)==prep['source_count']==456 and prior['source_review_passed'] and not prior['blockers'] and all(source[k]==v==prior['reviewed_source_sha256'][k] for k,v in oldprep['source_sha256'].items()))
    fresh=[];physical_size=0
    for k,v in source.items():
        path=ROOT/k;assert path==path.resolve() and not path.is_symlink();physical_size+=path.stat().st_size
        if k not in oldprep['source_sha256']:assert ref(path)['sha256']==v;fresh.append(k)
    gate('Only18 new sources freshly hashed; historical438 pins carried unchanged',len(fresh)==18 and physical_size<=64*2**20)
    private=json.loads(raw(H/(Q+'preparation-v1.json')));parentprep=json.loads(raw(H/(Q+'parent-preparation-v1.json')))
    gate('Private/parent453 source closures and accounting contract exact',all(len(d['source_sha256'])==453 and all(source[k]==v for k,v in d['source_sha256'].items()) for d in (private,parentprep)) and private['cache_accounting_contract']==parentprep['cache_accounting_contract']==prep['cache_metadata_source_contract'])
    runtime=load(H/(Q+'runtime-v1.py'));fixture=load(H/(Q+'proof-v1.py'));fixture.raw=raw;fixture.load=load
    fixture.allocator_control()
    gate('Actual installed CUDA allocator body allocates once for6 shared descriptors',len(fixture.G)==1 and len(fixture.N)==1)
    events=[];saved=dict(os.environ);os.environ['INVOCATION_ID']='a'*32;os.environ['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST']='/RAM/manifest.json'
    original_export=runtime.cache_export
    def export(path,row):
        value=json.loads(json.dumps(row,allow_nan=False));assert len(json.dumps(value).encode())<=65536;events.append((str(path),value))
    try:
        runtime.cache_export=export;r=fixture.runner();runtime.native_cache_witness(r)
        gate('Producer exports context then one allocation success at unchanged4.5GiB cap',len(events)==2 and events[0][1]['first_failed_predicate'] is None and events[1][1]['shared_backing_allocation_bytes']==4831838208 and events[1][1]['descriptor_size_sum_bytes']==6*4831838208)
        runtime.native_cache_witness(r);gate('Producer successful metadata callback is once only',len(events)==2)
        row=events[1][1]
        # Execute the complete actual downstream require statement, including
        # original PID/invocation/config guards; not just a fabricated predicate.
        newtree=ast.parse(runtime._post_after);oldtree=ast.parse(runtime._post_before)
        def statement(tree):
            matches=[n for n in tree.body[0].body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require' and 'allocated_KV_tensor_bytes' in ast.unparse(n)]
            assert len(matches)==1;return compile(ast.fix_missing_locations(ast.Module(body=matches,type_ignores=[])),'actual_postcheck_cache_require','exec')
        newcode=statement(newtree);oldcode=statement(oldtree)
        scope=dict(vars(runtime),cache=row,witness=dict(pid=row['pid']),owner=dict(invocation_id=row['invocation_id']))
        reject('Old complete downstream require overcounts valid shared backing',lambda:exec(oldcode,dict(scope)))
        exec(newcode,dict(scope))
        gate('Full original downstream guard accepts exactly same producer allocation',runtime._post_after.replace(runtime._after,runtime._before)==runtime._post_before)
        for name,mutate in [('postcheck wrongPID',lambda x:x.update(pid=-1)),('postcheck wronginvocation',lambda x:x.update(invocation_id='wrong')),('postcheck backing mismatch',lambda x:x.update(shared_backing_allocation_bytes=1)),('postcheck unpinned allocator',lambda x:x.update(installed_allocator_source_sha256={})),('postcheck falsepredicate',lambda x:x['predicates'].update(one_shared_backing_size=False))]:
            bad=copy.deepcopy(row);mutate(bad);reject(name,lambda:exec(newcode,dict(scope,cache=bad)))
        for name,mutate in [('size mismatch',lambda x:setattr(x.kv_cache_config.kv_cache_tensors[0],'size',1)),('overcap',lambda x:[setattr(t,'size',4831838209) for t in x.kv_cache_config.kv_cache_tensors]),('bool blocks',lambda x:setattr(x.kv_cache_config,'num_blocks',True)),('changed context',lambda x:setattr(x.vllm_config.model_config,'max_model_len',16384))]:
            events.clear();r=fixture.runner();mutate(r);reject(name,lambda:runtime.native_cache_witness(r))
            assert len(events)==1 and events[0][1]['first_failed_predicate'] is not None and not getattr(r,'_native_M2_cache_exported',False)
        gate('Malformed context and capacity fail after context export before success/assertion',True)
    finally:runtime.cache_export=original_export;os.environ.clear();os.environ.update(saved)
    oldruntime=load(H/(OLD+'runtime-v1.py'));tap=raw(runtime.TAP)
    wc=raw(runtime.warmup_candidate().WARMUP)
    gate('Warmup and native sampler generated bodies remain exact original',runtime.sampler_source(tap)==oldruntime.sampler_source(tap) and runtime.warmup_candidate().warmup_source(wc)==oldruntime.warmup_candidate().warmup_source(wc) and runtime._original_install.__globals__['native_cache_witness'] is runtime.native_cache_witness)
    author=json.loads(raw(H/(Q+'proof-v1.json')))
    gate('Author current source closure/pins join456 map, source-only holds retained',author['passed'] and not author['blockers'] and all(source[str(Path(k).relative_to(ROOT))]==v['sha256'] for k,v in author['source_pins'].items()))
    for name in ('assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','wrapper-v1.py'):
        before=raw(H/(OLD+name)).decode();after=raw(H/(Q+name)).decode()
        if name in ('worker-v1.py','site-v1.py'):after=after.replace(ref(H/(Q+'assembly-v1.py'))['sha256'],ref(H/(OLD+'assembly-v1.py'))['sha256'])
        if name=='wrapper-v1.py':after=after.replace(ref(H/(Q+'parent-v1.py'))['sha256'],ref(H/(OLD+'parent-v1.py'))['sha256'])
        assert after.replace(Q,OLD)==before
    helper=load(H/(Q+'helper-v1.py'));builder=helper.current()
    gate('Owned lifecycle identity inverses and two-authority current builder preserved',helper.PRIVATE_PREP==ref(H/(Q+'preparation-v1.json')) and helper.PARENT_PREP_SHA==ref(H/(Q+'parent-preparation-v1.json'))['sha256'] and builder.ASSEMBLY_SHA==ref(H/(Q+'assembly-v1.py'))['sha256'] and builder._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)','manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):','def build_current_manifest(admission_spec):')==builder._original_source)
    admit=load(H/(P+'admit-v1.py'));prior_admit=raw(H/'grpo31-native-M2-warmup-root-review-resume-20261011-admit-v1.py').decode()
    changes=[("P = 'grpo31-native-M2-warmup-root-review-resume-20261011-root-'","P = '"+P+"root-'"),("Q = '"+OLD+"'","Q = '"+Q+"'"),("IDENTITY = 'RESUMHEADPP1M2WARM11A'","IDENTITY = 'RESUMHEADPP1M2CACHE11A'"),('PORT = 18800','PORT = 18801'),("LABEL = 'grpo31_original_K6_first_two_native_M2_warmup_recovery_resume_20261011_gpu0_v1'","LABEL = 'grpo31_original_K6_first_two_native_M2_cache_metadata_recovery_resume_20261011_gpu0_v1'"),("PREP_SHA = '89cb910e34808114abe64aaea4fddb12ef683e05da14cf2a9734a226265c1473'","PREP_SHA = '20a6b16dbc5664e9eb9f21ba3f39e8f4c2105d264d0969beaa270c26b10149a3'"),("len(prep['source_sha256']) == 438","len(prep['source_sha256']) == 456"),('DEFAULT_OFF_NATIVE_M2_WARMUP_RECOVERY_ROOT_ADMISSION','DEFAULT_OFF_NATIVE_M2_CACHE_METADATA_RECOVERY_ROOT_ADMISSION')]
    inverse=raw(H/(P+'admit-v1.py')).decode()
    for a,b in reversed(changes):assert inverse.count(b)==1;inverse=inverse.replace(b,a)
    gate('Root helper wholeinverse only8 fresh identity/PREP/sourcecount aliases',inverse==prior_admit and admit.Q==Q and admit.PREP_SHA==ref(prep_path)['sha256'])
    root_tree=ast.parse(raw(H/(P+'admit-v1.py')));assemble=next(n for n in root_tree.body if isinstance(n,ast.FunctionDef) and n.name=='assemble')
    call=next(n for n in ast.walk(assemble) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dict' and any(k.arg=='label' for k in n.keywords))
    providers={**source,str(prep_path.relative_to(ROOT)):ref(prep_path)['sha256'],str((H/(P+'admit-v1.py')).relative_to(ROOT)):ref(H/(P+'admit-v1.py'))['sha256'],str((H/(P+'proof-v1.py')).relative_to(ROOT)):ref(H/(P+'proof-v1.py'))['sha256']}
    command=eval(compile(ast.Expression(call),'actual_root_queue_constructor','eval'),dict(H=H,Q=Q,LABEL=admit.LABEL,ROOT=ROOT,providers=providers,permit_ref=dict(path=str(H/(P+'root-parent-permit-v1.json')),sha256='a'*64)))
    queue_raw=raw(ROOT/'benchmarks/training_perf/gpu_queue.py').decode();validate=next(n for n in ast.parse(queue_raw).body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    ns=dict(Path=Path,ROOT=ROOT,SCRIPTS=ROOT/'benchmarks/training_perf',sys=sys,math=math)
    exec(compile(ast.Module(body=[validate],type_ignores=[]),'actual_queue_manifest_validator','exec'),ns)
    assert ns['validate'](command,verify_sources=False) is command
    for name,mutate in [('GPU6 excluded',lambda x:x.update(gpus=[6])),('missing entrypin',lambda x:x['source_sha256'].pop(x['command'][1]))]:
        bad=copy.deepcopy(command);mutate(bad);reject(name,lambda:ns['validate'](bad,verify_sources=False))
    gate('Actual rootqueue constructor and original queue source contract before execution',command['timeout_seconds']==300 and command['cpu_threads']==3 and command['worker_threads']==1 and command['max_ram_gib']==50)
    args=sys.argv;out=io.StringIO()
    try:
        sys.argv=[str(H/(P+'admit-v1.py'))]
        with redirect_stdout(out):
            try:exec(compile(raw(H/(P+'admit-v1.py')),str(H/(P+'admit-v1.py')),'exec'),dict(__file__=str(H/(P+'admit-v1.py')),__name__='__main__'))
            except SystemExit as e:assert e.code in (None,0)
    finally:sys.argv=args
    limits=private['future_root_resource_envelope']
    gate('Defaultoff and original180/280/300/90 limits remain literal',out.getvalue().startswith('DEFAULT_OFF') and limits==parentprep['future_root_resource_limits'] and tuple(limits[k] for k in ('child_wall_seconds','parent_wall_seconds','queue_wall_seconds','original_timeout_stop_seconds'))==(180,280,300,90))
    assert not any(n in sys.modules for n in ('torch','vllm','numpy','triton','transformers'))
    result=dict(schema='grpo31_native_M2_cache_metadata_independent_root_source_review_v1',passed=True,source_review_passed=True,independent=True,blockers=[],gates=G,negatives=N,
        reviewed_source_sha256=providers,source_count=len(providers),packet_source_count=456,source_preparation=ref(prep_path),admission_helper=ref(H/(P+'admit-v1.py')),proof_source=ref(H/(P+'proof-v1.py')),
        author_source_proof=ref(H/(Q+'proof-v1.json')),reused_warmup_independent_review=ref(prior_path),reused_warmup_gate_count=len(prior['gates']),reused_warmup_negative_count=len(prior['negatives']),
        fresh_source_hash_count=len(fresh),historical438_source_pins_carried_without_rehash=True,actual_allocator_calls=1,metadata_cap_bytes_each=65536,shared_backing_cap_bytes=4831838208,
        downstream_scope='Actual complete postcheck cache require statement and one-predicate whole-function inverse; previous native request/owner/q/RNG/finish bodies retained',
        queue_validation_scope='Actual root dict constructor + exact queue.validate with verify_sources=False; root fresh full-map hash remains mandatory before actual enqueue',
        root_full_registry_read_cost=dict(files=456,logical_bytes=physical_size,cap_bytes=64*2**20,model_and_library_payload_bytes=0),resource_limits=limits,
        runtime_native_cache_warmup_fit_HTTP_M2_numerical_quality_performance_wholecycle_held=True,actual_authority_framework_GPU_header_model_DSO_tensor_service_queue_lease_actions=0,
        future_root_review_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'review'],future_root_assemble_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'assemble'],
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_GiB=1,wall_seconds=time.monotonic()-start,source_metadata_bytes=READ,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    Path.read_bytes=ORIGINAL;p=H/(P+'review-v1.json');assert not p.exists();p.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=len(G),negatives=len(N),resource=result['resource'])))
if __name__=='__main__':main()
