"""Independent import-order review. Source and RAM fixtures only; no runtime actions."""
import ast, copy, hashlib, io, json, os, resource, sys, time
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-M2-recovery-root-review-resume-20261011-'
Q='grpo31-native-M2-import-order-recovery-resume-20261011-'
OLD='grpo31-original-K6-native-M2-actor-prep-resume-20261011-'
CACHE={};READ=0;WRITES=[]

def raw(path):
    global READ
    path=Path(path)
    if path in CACHE:return CACHE[path]
    assert path.resolve()==path and not path.is_symlink()
    before=path.stat();assert 0<before.st_size<=32*2**20
    assert not str(path).startswith(str(ROOT/'grpo_workstation_lab/experiments')+'/')
    assert path.suffix not in ('.so','.safetensors','.bin')
    data=path.read_bytes();after=path.stat()
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert len(data)==before.st_size and identity(before)==identity(after)
    READ+=len(data);assert READ<=64*2**20
    CACHE[path]=data;return data

def ref(path):
    b=raw(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def load(path):
    m=ModuleType('_M2_independent_source');m.__file__=str(path)
    exec(compile(raw(path),str(path),'exec'),vars(m));return m

def entry(path):
    prior=list(sys.argv);output=io.StringIO();before=set(sys.modules)
    try:
        sys.argv=[str(path)]
        with redirect_stdout(output):
            try:exec(compile(raw(path),str(path),'exec'),dict(__file__=str(path),__name__='__main__'))
            except SystemExit as e:assert e.code in (None,0)
        assert not any(x.split('.')[0] in ('torch','vllm','triton','numpy','transformers') for x in set(sys.modules)-before)
        assert 'DEFAULT_OFF' in output.getvalue();return output.getvalue().strip()
    finally:sys.argv=prior

def rejects(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('Expected rejection')

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind'):raise AssertionError('Runtime action forbidden: '+event)
        if event=='open':
            name,mode,flags=args
            if isinstance(name,(str,bytes,os.PathLike)):
                path=Path(os.fsdecode(name))
                writing=isinstance(mode,str) and any(x in mode for x in ('w','a','x','+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
                if writing:assert path==H/(P+'review-v1.json'),'Reserved output write forbidden'
                else:
                    assert not str(path).startswith(str(ROOT/'grpo_workstation_lab/experiments')+'/'),'Actual artifact open forbidden'
                    assert path.suffix not in ('.so','.safetensors','.bin'),'Payload/library open forbidden'
        if event in ('os.rename','os.remove','os.mkdir'):raise AssertionError('Filesystem mutation forbidden: '+event)
    sys.addaudithook(audit)
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    prep_path=H/(Q+'dispatch-preparation-v1.json');prep=json.loads(raw(prep_path))
    old_prep=json.loads(raw(H/(OLD+'dispatch-preparation-v1.json')))
    old_review=json.loads(raw(H/'grpo31-native-M2-root-resume-20261011-independent-review-v1.json'))
    assert old_review['source_review_passed'] and not old_review['blockers']
    source=prep['source_sha256'];assert len(source)==421 and prep['source_count']==421
    assert prep['source_proof_passed'] is True and prep['default_off'] is True and prep['dispatch_ready'] is False
    assert all(source[k]==v==old_review['reviewed_source_sha256'][k] for k,v in old_prep['source_sha256'].items())
    inherited_artifacts=[];fresh=0
    for k,v in source.items():
        p=ROOT/k
        if k.startswith('grpo_workstation_lab/experiments/'):
            assert old_review['reviewed_source_sha256'][k]==v
            inherited_artifacts.append(k)
        else:
            assert ref(p)['sha256']==v,k;fresh+=1
    for name in ('preparation-v1.json','parent-preparation-v1.json'):
        data=json.loads(raw(H/(Q+name)));assert len(data['source_sha256'])==418
        assert all(source[k]==v for k,v in data['source_sha256'].items())
    private=json.loads(raw(H/(Q+'preparation-v1.json')))
    parentprep=json.loads(raw(H/(Q+'parent-preparation-v1.json')))
    assert private['future_root_resource_envelope']==parentprep['future_root_resource_limits']
    assert private['future_root_resource_envelope']['child_wall_seconds']==180
    assert private['future_root_resource_envelope']['parent_wall_seconds']==280
    assert private['future_root_resource_envelope']['queue_wall_seconds']==300
    assert private['future_root_resource_envelope']['original_timeout_stop_seconds']==90
    for name in ('runtime-v1.py','parent-v1.py'):
        assert raw(H/(Q+name)).decode().replace(Q,OLD)==raw(H/(OLD+name)).decode()
    for name,sha in (('worker-v1.py','97e386cae3e75c8223665be5a0bf049f72e2a509b2d890bbaf59c3dd89d29730'),('site-v1.py','97e386cae3e75c8223665be5a0bf049f72e2a509b2d890bbaf59c3dd89d29730'),('wrapper-v1.py','b2701694fa131b09521d7900237158a77c61482733c375c8321ad1f228587403')):
        old=raw(H/(OLD+name)).decode();new=raw(H/(Q+name)).decode()
        old_digest=ref(H/(OLD+('parent-v1.py' if name=='wrapper-v1.py' else 'assembly-v1.py')))['sha256']
        assert new.replace(Q,OLD).replace(sha,old_digest)==old
    original=load(H/(OLD+'assembly-v1.py'));new=load(H/(Q+'assembly-v1.py'))
    tree=ast.parse(raw(H/(Q+'assembly-v1.py')))
    start=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='start_site')
    inv=copy.deepcopy(start);del inv.body[1]
    oldtree=ast.parse(raw(H/(OLD+'assembly-v1.py')))
    # Old start_site is inherited verbatim from the pinned entry-recovery assembly.
    oldstart=next(n for n in ast.parse(original._compiled).body if isinstance(n,ast.FunctionDef) and n.name=='start_site')
    assert ast.dump(inv,include_attributes=False)==ast.dump(oldstart,include_attributes=False)
    assert ast.unparse(start.body[0])=='_, d = manifest_gate(Path(path), runtime=True)'
    assert ast.unparse(start.body[1])=='runtime().install_native_helpers(_view())'
    activate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='private_activate')
    assert len(activate.body)==1 and ast.unparse(activate.body[0])=='_native_activation()'
    parent=load(H/(Q+'parent-v1.py'));wrapper=load(H/(Q+'wrapper-v1.py'))
    assert parent._inverse==parent._original_compiled
    wrapper.private_run_tree(parent._compiled.encode())
    helper=load(H/(Q+'helper-v1.py'));builder=helper.current()
    assert helper.PRIVATE_PREP==ref(H/(Q+'preparation-v1.json'))
    assert helper.PARENT_PREP_SHA==ref(H/(Q+'parent-preparation-v1.json'))['sha256']
    assert builder.ASSEMBLY==H/(Q+'assembly-v1.py') and builder.ASSEMBLY_SHA==ref(builder.ASSEMBLY)['sha256']
    assert builder._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)','manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):','def build_current_manifest(admission_spec):')==builder._original_source
    fixture=load(H/(Q+'proof-v1.py'));fixture.raw=raw;fixture.load=load
    sys.path.insert(0,str(ROOT/'grpo_workstation_lab/adapters'))
    history=fixture.bootstrap(False);positive=fixture.bootstrap(True,repeat=True)
    negatives=[]
    for name in ('vllm30_v2_capture_tap_v2','vllm30_v2_resident_hook_v5'):
        assert fixture.bootstrap(True,preimport=name)['outcome']=='Native M2 helper must install before native import/capture';negatives.append('preimport '+name)
    assert fixture.bootstrap(True,wrong_cgroup=True)['outcome']=='Actual owned service/cgroup required';negatives.append('wrong cgroup before helper installation/site imports')
    rejects(lambda:helper.build_current_manifest({}, {}, 'RESUMHEADPP1M2IMPORT11A',18799,ROOT/'wrong-manifest.json'));negatives.append('wrong fresh manifest path before authority access')
    defaults={n:entry(H/(Q+n)) for n in ('assembly-v1.py','worker-v1.py','wrapper-v1.py','helper-v1.py')}
    defaults['root_admit']=entry(H/(P+'admit-v1.py'))
    freshhelper=load(H/(P+'admit-v1.py'))
    assert freshhelper.Q==Q and freshhelper.PREP_SHA==ref(prep_path)['sha256']
    assert freshhelper.IDENTITY=='RESUMHEADPP1M2IMPORT11A' and freshhelper.PORT==18799
    assert freshhelper.LABEL=='grpo31_original_K6_first_two_native_M2_import_order_recovery_resume_20261011_gpu0_v1'
    assert freshhelper.P==P+'root-'
    oldhelper=raw(H/'grpo31-native-M2-root-resume-20261011-admit-v1.py').decode()
    newhelper=raw(H/(P+'admit-v1.py')).decode()
    changes=(
        ("P = 'grpo31-native-M2-root-resume-20261011-'", "P = '"+P+"root-'"),
        ("Q = '"+OLD+"'", "Q = '"+Q+"'"),
        ("IDENTITY = 'RESUMHEADPP1M2ORIGINAL11A'", "IDENTITY = 'RESUMHEADPP1M2IMPORT11A'"),
        ('PORT = 18798','PORT = 18799'),
        ("LABEL = 'grpo31_original_K6_first_two_native_M2_resume_20261011_gpu0_v1'", "LABEL = 'grpo31_original_K6_first_two_native_M2_import_order_recovery_resume_20261011_gpu0_v1'"),
        ("PREP_SHA = '818861007cc3e7ef09e8a6030213444c49b52e667d0b7264635275810cfd23e4'", "PREP_SHA = '5516a99a761a194685d4f44a7c6a455bf0aab589a9466d9187f4b678ea061a84'"),
        ("len(prep['source_sha256']) == 407", "len(prep['source_sha256']) == 421"),
        ("parser.add_argument('action',choices=('review','assemble'));args = parser.parse_args()", "parser.add_argument('action',nargs='?',choices=('review','assemble'));args = parser.parse_args()\n    if args.action is None:\n        print('DEFAULT_OFF_NATIVE_M2_IMPORT_ORDER_RECOVERY_ROOT_ADMISSION');raise SystemExit(0)"),
    )
    inverse=newhelper
    for before,after in reversed(changes):
        assert inverse.count(after)==1;inverse=inverse.replace(after,before)
    assert inverse==oldhelper
    assert not (ROOT/'grpo_workstation_lab/experiments'/freshhelper.IDENTITY).exists()
    for n in ('independent-review-v1.json','startup-authority-v1.json','runtime-authority-v1.json','parent-permit-v1.json','queue-manifest-v1.json'):
        assert not (H/(freshhelper.P+n)).exists()
    author=json.loads(raw(H/(Q+'proof-v1.json')));assert author['passed'] and len(author['gates'])==8
    reviewed=dict(source);reviewed[str(prep_path.relative_to(ROOT))]=ref(prep_path)['sha256']
    for name in ('admit-v1.py','proof-v1.py'):
        p=H/(P+name);reviewed[str(p.relative_to(ROOT))]=ref(p)['sha256']
    output=dict(schema='grpo31_native_M2_import_order_independent_root_source_review_v1',source_review_passed=True,passed=True,independent=True,blockers=[],reviewed_source_sha256=reviewed,
        source_preparation=ref(prep_path),source_count=len(reviewed),packet_source_count=421,fresh_source_hash_count=fresh,
        inherited_metadata_pins_not_reopened=inherited_artifacts,retained_original_review=ref(H/'grpo31-native-M2-root-resume-20261011-independent-review-v1.json'),
        admission_helper=ref(H/(P+'admit-v1.py')),author_source_proof=ref(H/(Q+'proof-v1.json')),
        gates=['Complete421 registry with exact407 predecessor-map preservation','Manifest/cgroup admission before helper installation before original site imports','Whole runtime/parent arithmetic/request/cleanup inverse','Exact worker/site/wrapper identity-only inverses','Actual original site bootstrap reproduces V1 collision','Repaired actual site/import body preserves native helper globals and single provenance export','Wrong cgroup/preimport/repeated installation fail closed','Exact current manifest builder inverse and all private/PREP aliases','Physical default-off CLI stops before authority/framework/locks','Fresh root helper literal ID/port/job/products and421 map count'],
        negatives=negatives+fixture.NEG,history=history,positive=positive,default_off=defaults,
        reused_scope='Unchanged M2 sampler/q/RNG/request/cleanup source controls retained from predecessor PASS13/19. Existing inherited same-FD queue lock proof retained; no live lock activity.',
        collaborator_scope=author['collaborator_scope'],runtime_HTTP_M2_fullgraph_fit_numerical_quality_gain_wholecycle_held=True,
        actual_payload_header_DSO_trace_archive_GPU_framework_service_queue_lease_actions=0,
        future_root_review_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'review'],future_root_assemble_command=['/usr/bin/python3',str(H/(P+'admit-v1.py')),'assemble'],
        resource=dict(CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_GiB=1,wall_seconds=time.monotonic()-started,source_bytes_read=READ,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    p=H/(P+'review-v1.json');assert not p.exists();p.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,gates=len(output['gates']),negatives=len(output['negatives']),resource=output['resource'])))

if __name__=='__main__':main()
