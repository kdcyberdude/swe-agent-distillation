"""Independent exact M2 warmup review; source/RAM only, no runtime authority."""
import ast, hashlib, io, json, os, resource, sys, time
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-M2-warmup-root-review-resume-20261011-'
Q='grpo31-native-M2-warmup-recovery-resume-20261011-'
OLD='grpo31-native-M2-import-order-recovery-resume-20261011-'
CACHE={};READ=0;GATES=[];ORIGINAL_READ=Path.read_bytes

def raw(path):
    global READ
    path=Path(path)
    if path in CACHE:return CACHE[path]
    assert path.is_absolute() and path.resolve()==path and not path.is_symlink()
    assert not path.is_relative_to(ROOT/'grpo_workstation_lab/experiments')
    assert path.suffix in ('.py','.json','.md','.jinja')
    before=path.stat();assert 0<before.st_size<=32*2**20
    value=ORIGINAL_READ(path);after=path.stat()
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert len(value)==before.st_size and identity(before)==identity(after)
    READ+=len(value);assert READ<=64*2**20
    CACHE[path]=value;return value

def ref(path):
    b=raw(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def load(path):
    m=ModuleType('_independent_M2_warmup');m.__file__=str(path)
    exec(compile(raw(path),str(path),'exec'),vars(m));return m

def gate(name,value):assert value,name;GATES.append(name)

def entry(path):
    old=list(sys.argv);out=io.StringIO();mods=set(sys.modules)
    try:
        sys.argv=[str(path)]
        with redirect_stdout(out):
            try:exec(compile(raw(path),str(path),'exec'),dict(__file__=str(path),__name__='__main__'))
            except SystemExit as e:assert e.code in (None,0)
        assert 'DEFAULT_OFF' in out.getvalue()
        assert not any(n.split('.')[0] in ('torch','vllm','numpy','triton','transformers') for n in set(sys.modules)-mods)
        return out.getvalue().strip()
    finally:sys.argv=old

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind','os.rename','os.remove','os.mkdir'):
            raise AssertionError('No runtime/mutation action: '+event)
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));mode,flags=args[1:]
            writing=(isinstance(mode,str) and any(x in mode for x in ('w','a','x','+'))) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:assert path==H/(P+'review-v1.json'),'Reserved write denied'
            else:
                assert not path.is_relative_to(ROOT/'grpo_workstation_lab/experiments'),'Actual artifact read denied'
                assert path.suffix not in ('.so','.safetensors','.bin'),'Payload/DSO denied'
    sys.addaudithook(audit);Path.read_bytes=raw
    prep_path=H/(Q+'dispatch-preparation-v1.json');prep=json.loads(raw(prep_path));source=prep['source_sha256']
    oldprep=json.loads(raw(H/(OLD+'dispatch-preparation-v1.json')))
    prior=H/'grpo31-native-M2-recovery-root-review-resume-20261011-review-v1.json';prior_review=json.loads(raw(prior))
    gate('Exact438 map, retained421 map and prior independent source review',len(source)==prep['source_count']==438 and prior_review['source_review_passed'] and not prior_review['blockers'] and all(source[k]==v==prior_review['reviewed_source_sha256'][k] for k,v in oldprep['source_sha256'].items()))
    inherited=[];fresh=0;physical_size=0
    for k,v in source.items():
        p=ROOT/k;physical_size+=p.stat().st_size
        if p.is_relative_to(ROOT/'grpo_workstation_lab/experiments'):
            assert prior_review['reviewed_source_sha256'][k]==v;inherited.append(k)
        else:assert ref(p)['sha256']==v,k;fresh+=1
    private=json.loads(raw(H/(Q+'preparation-v1.json')));parentprep=json.loads(raw(H/(Q+'parent-preparation-v1.json')))
    gate('Full private/parent435 maps and observed author-source closure included',len(private['source_sha256'])==len(parentprep['source_sha256'])==435 and all(source[k]==v for d in (private,parentprep) for k,v in d['source_sha256'].items()))
    author=json.loads(raw(H/(Q+'proof-v1.json')))
    gate('Author pins all source consumers and retains only source qualification',author['passed'] and not author['blockers'] and all(source[str(Path(k).relative_to(ROOT))]==v['sha256'] for k,v in author['source_pins'].items()) and all(v is False for v in author['qualification'].values()))
    for n in ('assembly-v1.py','parent-v1.py'):
        assert raw(H/(Q+n)).decode().replace(Q,OLD)==raw(H/(OLD+n)).decode()
    gate('Whole assembly and parent inverses: names only over existing M2 resource/cleanup source',True)
    assembly_sha=ref(H/(Q+'assembly-v1.py'))['sha256'];parent_sha=ref(H/(Q+'parent-v1.py'))['sha256']
    for n,sha in (('worker-v1.py',assembly_sha),('site-v1.py',assembly_sha),('wrapper-v1.py',parent_sha)):
        ancestor_sha=ref(H/(OLD+('parent-v1.py' if n=='wrapper-v1.py' else 'assembly-v1.py')))['sha256']
        assert raw(H/(Q+n)).decode().replace(Q,OLD).replace(sha,ancestor_sha)==raw(H/(OLD+n)).decode()
    parent=load(H/(Q+'parent-v1.py'));wrapper=load(H/(Q+'wrapper-v1.py'));wrapper.private_run_tree(parent._compiled.encode())
    gate('Physical worker/site/wrapper pins and exact inherited lock inverse',parent._inverse==parent._original_compiled)
    helper=load(H/(Q+'helper-v1.py'));builder=helper.current()
    gate('Actual current builder two runtime-authority seams plus exact frozen aliases',helper.PRIVATE_PREP==ref(H/(Q+'preparation-v1.json')) and helper.PARENT_PREP_SHA==ref(H/(Q+'parent-preparation-v1.json'))['sha256'] and builder.ASSEMBLY_SHA==assembly_sha and builder._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)','manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):','def build_current_manifest(admission_spec):')==builder._original_source)
    runtime=load(H/(Q+'runtime-v1.py'));fixture=load(H/(Q+'proof-v1.py'));fixture.raw=raw;fixture.load=load
    sys.path.insert(0,str(ROOT/'grpo_workstation_lab/adapters'))
    pipeline=fixture.pipeline(runtime)
    gate('Actual installed warmup scheduler/factory/staged hooks/current-head/finish pipeline',pipeline['sampled']==[['_warmup_0_','_warmup_1_']]*3+[['_warmup_0_']])
    boot=load(H/(OLD+'proof-v1.py'));boot.raw=raw;boot.load=load;boot.P=Q
    positive=boot.bootstrap(True,repeat=True)
    gate('Full selected site imports: guard then classifier/resident/tap before dependent wrappers',positive['outcome']=='complete' and boot.bootstrap(True,preimport='vllm30_v2_natural4_warmup_v1')['outcome']=='Native M2 helper must install before native import/capture')
    gate('Native cgroup prerequisite rejects before private imports',boot.bootstrap(True,wrong_cgroup=True)['outcome']=='Actual owned service/cgroup required')
    contract=private['native_warmup_protocol'];limits=private['future_root_resource_envelope']
    gate('Both warmup finishes precede ACTING, independent failed-join maps retained',contract['external_ACTING_requires_successful_both_ID_drain'] and contract['finish_after_batches']==4 and 'failed warmup resident check retains pending' in fixture.NEG and 'failed finish retains both warmup maps' in fixture.GATES)
    gate('Literal original bodies/seeds/caps and bounded180/280/300/90 lifecycle retained',limits==parentprep['future_root_resource_limits'] and (limits['child_wall_seconds'],limits['parent_wall_seconds'],limits['queue_wall_seconds'],limits['original_timeout_stop_seconds'])==(180,280,300,90) and private['M2_runtime_admission_template']['seeds']==[2026092900,2026092901] and private['M2_runtime_admission_template']['POST_attempts_per_index']==1 and private['M2_runtime_admission_template']['POST_retries']==0)
    defaults={n:entry(H/(Q+n)) for n in ('assembly-v1.py','worker-v1.py','wrapper-v1.py','helper-v1.py')}
    defaults['root_assembly']=entry(H/(P+'admit-v1.py'))
    gate('Physical default-off entries perform no authority/framework/service actions',len(defaults)==5)
    admit=load(H/(P+'admit-v1.py'));previous=raw(H/'grpo31-native-M2-recovery-root-review-resume-20261011-admit-v1.py').decode()
    changes=[("P = 'grpo31-native-M2-recovery-root-review-resume-20261011-root-'","P = '"+P+"root-'"),("Q = '"+OLD+"'","Q = '"+Q+"'"),("IDENTITY = 'RESUMHEADPP1M2IMPORT11A'","IDENTITY = 'RESUMHEADPP1M2WARM11A'"),('PORT = 18799','PORT = 18800'),("LABEL = 'grpo31_original_K6_first_two_native_M2_import_order_recovery_resume_20261011_gpu0_v1'","LABEL = 'grpo31_original_K6_first_two_native_M2_warmup_recovery_resume_20261011_gpu0_v1'"),("PREP_SHA = '5516a99a761a194685d4f44a7c6a455bf0aab589a9466d9187f4b678ea061a84'","PREP_SHA = '89cb910e34808114abe64aaea4fddb12ef683e05da14cf2a9734a226265c1473'"),("len(prep['source_sha256']) == 421","len(prep['source_sha256']) == 438"),('DEFAULT_OFF_NATIVE_M2_IMPORT_ORDER_RECOVERY_ROOT_ADMISSION','DEFAULT_OFF_NATIVE_M2_WARMUP_RECOVERY_ROOT_ADMISSION')]
    inverse=raw(H/(P+'admit-v1.py')).decode()
    for a,b in reversed(changes):assert inverse.count(b)==1;inverse=inverse.replace(b,a)
    gate('Root-only assembly whole inverse except fresh identities/count/PREP; no new authority issued',inverse==previous and admit.Q==Q and admit.PREP_SHA==ref(prep_path)['sha256'])
    reviewed=dict(source);reviewed[str(prep_path.relative_to(ROOT))]=ref(prep_path)['sha256']
    for n in ('admit-v1.py','proof-v1.py'):p=H/(P+n);reviewed[str(p.relative_to(ROOT))]=ref(p)['sha256']
    out=dict(schema='grpo31_native_M2_warmup_independent_root_source_review_v1',source_review_passed=True,passed=True,independent=True,blockers=[],reviewed_source_sha256=reviewed,source_count=len(reviewed),packet_source_count=438,source_preparation=ref(prep_path),admission_helper=ref(H/(P+'admit-v1.py')),author_source_proof=ref(H/(Q+'proof-v1.json')),retained_independent_review=ref(prior),gates=GATES,negatives=fixture.NEG+boot.NEG,warmup_source_controls=fixture.GATES,pipeline=pipeline,bootstrap=positive,default_off=defaults,changed_actual_consumers=author['dependent_helper_contracts'],private_compiled_provenance=runtime.helper_provenance(),fresh_source_hash_count=fresh,inherited_metadata_pins_not_reopened=inherited,root_full_registry_read_cost=dict(files=438,logical_bytes=physical_size,cap_bytes=64*2**20,model_or_library_payload_bytes=0,header_max_bytes=266888,header_scope='Only root actual manifest assembly, never this review'),resource_limits=limits,actual_native_warmup_compile_fit_HTTP_density_RNG_M2_numeric_quality_performance_fullcycle_held=True,actual_payload_header_DSO_trace_archive_GPU_framework_service_queue_lease_actions=0,future_root_review_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'review'],future_root_assemble_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'assemble'],resource=dict(CPU=45,CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_GiB=1,wall_seconds=time.monotonic()-started,physical_source_metadata_bytes=READ,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    Path.read_bytes=ORIGINAL_READ;p=H/(P+'review-v1.json');assert not p.exists();p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,gates=len(GATES),negatives=len(out['negatives']),resource=out['resource'])))

if __name__=='__main__':main()
