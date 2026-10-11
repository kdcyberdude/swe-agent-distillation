"""Independent graph2 assembly review; actual constructor/queue bodies, RAM inputs."""
import ast,copy,hashlib,io,json,math,os,resource,sys,time
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='e2b-grpo-native-M2-graph-root-review-resume-20261011-'
A='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
BASE='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
READ=0;CACHE={};ORIGINAL=Path.read_bytes;GATES=[];NEG=[]
def raw(path):
    global READ
    path=Path(path)
    if path in CACHE:return CACHE[path]
    assert path.resolve()==path and not path.is_symlink() and path.is_relative_to(ROOT)
    assert not path.is_relative_to(ROOT/'benchmarks/results') and not path.is_relative_to(ROOT/'grpo_workstation_lab/experiments')
    assert not path.is_relative_to(ROOT/'models') and path.suffix in ('.py','.json','.md')
    before=path.stat();assert 0<before.st_size<=32*2**20
    value=ORIGINAL(path);after=path.stat();identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert len(value)==before.st_size and identity(before)==identity(after)
    READ+=len(value);assert READ<=64*2**20;CACHE[path]=value;return value
def ref(path):
    b=raw(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(path):
    m=ModuleType('_independent_graph2');m.__file__=str(path);exec(compile(raw(path),str(path),'exec'),vars(m));return m
def gate(name,value):assert value,name;GATES.append(name)
def reject(name,fn):
    try:fn()
    except (ValueError,AssertionError):NEG.append(name);return
    raise AssertionError('Missing rejection: '+name)
def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    outputs={H/(P+n) for n in ('actor-review-v1.json','assembly-review-v1.json')}
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind','os.rename','os.remove','os.mkdir'):raise AssertionError('Runtime/mutation denied: '+event)
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]));mode,flags=args[1:]
            writing=(isinstance(mode,str) and any(x in mode for x in ('w','a','x','+'))) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:assert p in outputs,'Reserved write denied'
            else:
                assert not p.is_relative_to(ROOT/'benchmarks/results') and not p.is_relative_to(ROOT/'grpo_workstation_lab/experiments')
                assert not p.is_relative_to(ROOT/'models') and p.suffix not in ('.so','.safetensors','.bin'),'Model/payload/DSO denied'
    sys.addaudithook(audit);Path.read_bytes=raw
    actor_path=H/(G+'preparation-v1.json');actor=json.loads(raw(actor_path));actor_ref=ref(actor_path)
    prep_path=H/(A+'preparation-v1.json');prep=json.loads(raw(prep_path));source=prep['source_sha256']
    baseline=json.loads(raw(H/(BASE+'preparation-v2.json')));prior_path=H/'e2b-grpo-native-M2-passive-review-resume-20261011-actor-review-v1.json';prior=json.loads(raw(prior_path))
    gate('Complete179 assembly map, actor173 and immutable retained165 map',len(source)==prep['source_count']==179 and len(actor['source_sha256'])==173 and len(baseline['source_sha256'])==165 and prior['source_review_passed'] and not prior['blockers'] and all(source[k]==v for k,v in actor['source_sha256'].items()) and all(source[k]==v==prior['reviewed_source_sha256'][k] for k,v in baseline['source_sha256'].items()))
    inherited=[];hashed=[]
    for name,digest in source.items():
        path=Path(name);assert path.is_absolute() and path.resolve()==path and not path.is_symlink() and path.is_file()
        if path.is_relative_to(ROOT/'models') or path.is_relative_to(ROOT/'benchmarks/results'):
            assert prior['reviewed_source_sha256'][name]==digest;inherited.append(name)
        else:assert ref(path)['sha256']==digest,name;hashed.append(name)
    author=json.loads(raw(H/(A+'proof-v1.json')))
    gate('Frozen author proof source pins are complete and qualifications held',author['passed'] and not author['blockers'] and all(source[k]==v['sha256'] for k,v in author['source_pins'].items()) and all(v is False for v in author['qualifications'].values()))
    module=load(H/(A+'assemble-v1.py'));code,before,seams=module.source();inverse=code
    for a,b in reversed(seams):inverse=inverse.replace(b,a,1)
    gate('Whole graph authority inverse: only13 exact graph/cohort/owned identity seams',len(seams)==13 and inverse==before)
    fixture=load(H/(A+'proof-v1.py'));fixture.raw=raw;fixture.ref=ref
    calls=[]
    def diagnostic(q,r,w):
        assert q==dict(RAM_only='exact unchanged gate call sentinel') and w==dict(RAM_only='gate input')
        assert r['path']==str(H/(A+'RAM-diagnostic.json'));calls.append(r)
    module.controller=lambda:NS(diagnostic_gate=diagnostic)
    ns,args=fixture.fixture(module,actor,actor_ref)
    queue_source=raw(ROOT/'benchmarks/training_perf/gpu_queue.py').decode();tree=ast.parse(queue_source)
    validate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    queue_ns=dict(Path=Path,sys=sys,ROOT=ROOT,SCRIPTS=ROOT/'benchmarks/training_perf',math=math)
    exec(compile(ast.Module(body=[validate],type_ignores=[]),'gpu_queue.py:actual_validate_no_live_actions','exec'),queue_ns)
    products={}
    for schedule in ('serial','concurrent'):
        changed=copy.deepcopy(args);changed[4]['request_schedule']=schedule;ns['OUTPUTS'].clear();ns['OUTPUTS'].update(module.output_paths(schedule))
        result=ns['construct'](*changed);plan=result['plan'];manifest=result['manifest'];command=manifest['command']
        entry=Path(command[1]);expected=H/(G+'worker-v1.py')
        gate(schedule+' real canonical worker/current queue and argv contract',entry==entry.resolve()==expected and entry.is_file() and ref(entry)['sha256']==actor['source_sha256'][str(entry)] and command[2:5]==['--run','--plan',module.output_paths(schedule)['plan']] and command[-2:]==['--output','{output}'] and queue_ns['validate'](manifest,verify_sources=False) is manifest)
        gate(schedule+' exact actor174 map, original request/per-arm resource identities',plan['source_sha256']=={**actor['source_sha256'],actor_ref['path']:actor_ref['sha256']} and plan['native_M2_operands']==actor['operands'] and plan['budget']==actor['root_plan_skeleton']['budget'] and plan['request_schedule']==schedule and plan['graph_configuration']==module.GRAPH_CONFIG and manifest['label']=='e2b_grpo_original_K6_native_graph2_'+schedule+'_resume_20261011_gpu0_v1' and manifest['gpus']==[0] and manifest['cpu_threads']==3 and manifest['worker_threads']==1 and manifest['max_ram_gib']==50 and manifest['timeout_seconds']==500)
        products[schedule]=result
    gate('Disjoint canonical graph outputs and original diagnostic gate retained',len(calls)==2 and set(module.output_paths('serial').values()).isdisjoint(module.output_paths('concurrent').values()) and all(Path(p).resolve()==Path(p) for schedule in ('serial','concurrent') for p in module.output_paths(schedule).values()))
    wrong=copy.deepcopy(products['serial']);wrong['manifest']['command'][1]=str(H/(G+'worker-v0.py'));reject('nonexistent wrong worker before future queue launch',lambda:module.worker_binding(wrong))
    for field,value in [('graph_configuration',None),('graph_configuration',{**module.GRAPH_CONFIG,'cudagraph_capture_sizes':[1]}),('execution_cohort','native_eager_passive')]:
        wrong=copy.deepcopy(args);wrong[0]['root_plan_skeleton'][field]=value;reject('changed graph cohort '+field,lambda wrong=wrong:ns['construct'](*wrong))
    wrong=copy.deepcopy(args);wrong[1]['reviewed_source_sha256'].pop(str(H/(G+'worker-v1.py')));reject('missing actual actor worker map',lambda:ns['construct'](*wrong))
    wrong=copy.deepcopy(args);wrong[4]['observed_monotonic_ns']-=61*10**9;reject('stale root dispatch authority',lambda:ns['construct'](*wrong))
    wrong=copy.deepcopy(args);wrong[4]['compute_snapshot']['rows']=[dict(pid=1,uuid=args[4]['GPU0_UUID'])];reject('foreign current GPU0 compute owner',lambda:ns['construct'](*wrong))
    wrong=copy.deepcopy(products['serial']['manifest']);wrong['command'][1]=str(H/(G+'missing-worker.py'));reject('unpinned substituted entry in actual queue predicate',lambda:queue_ns['validate'](wrong,verify_sources=False))
    previous=list(sys.argv);out=io.StringIO()
    try:
        sys.argv=['graph2-default-off']
        with redirect_stdout(out):exec(compile(raw(H/(A+'assemble-v1.py')),str(H/(A+'assemble-v1.py')),'exec'),dict(__file__=str(H/(A+'assemble-v1.py')),__name__='__main__'))
        gate('Physical graph assembly default-off no products/framework',json.loads(out.getvalue())['default_off'] is True and not any(n.split('.')[0] in ('torch','vllm','triton','numpy') for n in sys.modules))
    finally:sys.argv=previous
    issue=load(H/(P+'issue-v1.py'));issue.source()
    gate('Root issuer exact11-seam prior passive pattern inverse and literal output paths',len(issue.source()[2])==11 and issue.namespace('serial')['P']==P+'serial-root-' and issue.namespace('concurrent')['P']==P+'concurrent-root-')
    default=io.StringIO();old=list(sys.argv)
    try:
        sys.argv=['root-default-off']
        with redirect_stdout(default):issue.main()
        gate('Physical root issuer default-off no sensing/authority', 'DEFAULT_OFF' in default.getvalue())
    finally:sys.argv=old
    resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_GiB=1,wall_seconds=time.monotonic()-started,physical_source_metadata_bytes=READ,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    actor_review=dict(schema='e2b_native_M2_graph2_retained_actor_source_binding_review_v1',source_review_passed=True,blockers=[],preparation=actor_ref,reviewed_source_sha256=actor['source_sha256'],source_count=173,reused_source_proof=ref(H/(G+'proof-v1.json')),reused_passive_independent_review=ref(prior_path),scope='Independent CPU43 graph assembly and canonical bindings; this agent authored the earlier graph-provider packet, whose frozen PASS8/15 source controls are reused, not relabeled as new independent actor math qualification.',actual_graph_replay_numeric_fit_quality_performance_cycle_held=True)
    reviewed=dict(source);reviewed[str(prep_path)]=ref(prep_path)['sha256']
    for n in ('issue-v1.py','proof-v1.py'):p=H/(P+n);reviewed[str(p)]=ref(p)['sha256']
    assembly_review=dict(schema='e2b_native_M2_graph2_independent_root_assembly_source_review_v1',source_review_passed=True,independent=True,blockers=[],preparation=actor_ref,assembly_preparation=ref(prep_path),reviewed_source_sha256=reviewed,source_count=len(reviewed),actor_source_count=173,assembly_source_count=179,gates=GATES,negatives=NEG,actor_binding_review_scope=actor_review['scope'],reused_actor_source_proof=actor_review['reused_source_proof'],author_source_proof=ref(H/(A+'proof-v1.json')),retained_model_and_historical_artifact_pins_not_reopened=inherited,fresh_source_hash_count=len(hashed),collaborator_scope='Actual complete pure constructor and gpu_queue.validate(verify_sources=False) executed with strict synthetic authority/owner/identity/diagnostic-call descriptors. Real canonical worker source was statted and hashed. Future authority/product files were not pretended to exist, source SHA checks for future records remain root-only after create-only assembly; actual unchanged diagnostic_gate must run on retained root-qualified metadata.',root_full_actor_source_hash_cost=dict(files=173,logical_bytes=sum(Path(k).stat().st_size for k in actor['source_sha256']),model_weight_or_header_or_DSO_bytes=0),outputs=prep['outputs'],root_issuer=ref(H/(P+'issue-v1.py')),resource=resources,actual_runtime_graph_replay_fit_numeric_performance_quality_fullcycle_held=True,actual_GPU_framework_model_tensor_DSO_archive_rawtrace_service_queue_lease_actions=0)
    Path.read_bytes=ORIGINAL
    for n,d in [('actor-review-v1.json',actor_review),('assembly-review-v1.json',assembly_review)]:
        p=H/(P+n);assert not p.exists();p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,gates=len(GATES),negatives=len(NEG),resource=resources)))

if __name__=='__main__':main()
