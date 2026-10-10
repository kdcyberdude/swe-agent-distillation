"""Focused ROOT helper RAM admission control; no external admission or dispatch."""
import ast, contextlib, hashlib, importlib.util, io, json, os, pathlib, resource, sys, time, types
from copy import deepcopy
from datetime import datetime, timezone

ROOT=pathlib.Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
P='sft31-current-hardware-aware-placement-current-resume-20261011-'
OUT={str(H/(P+f'independent-root-admission-review-v{v}.{s}')) for v in (1,2) for s in ('json','md')}
SOURCE_CAP=32*2**20
source_bytes=16*2**20  # Conservative charge for preceding bounded source-only inspections/imports.
opens=[]
def audit(event,args):
    global source_bytes
    if event=='import' and args[0].split('.')[0] in ('torch','triton','numpy','safetensors'):
        raise AssertionError('No framework imports')
    if event=='open':
        name=args[0]
        if not isinstance(name,(str,bytes,os.PathLike)):return
        p=pathlib.Path(name).absolute();mode=args[1];flags=args[2]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if writing:
            assert str(p) in OUT,'No reserved/external output writes: '+str(p)
        elif p.is_relative_to(ROOT):
            assert p.is_relative_to(H) or (p.suffix in ('.py','.pyc') and not p.is_relative_to(ROOT/'benchmarks/results')),'No actual result/job/trace/archive/state opens: '+str(p)
            assert p.suffix in ('.py','.pyc','.json','.md'),'Source/metadata only'
            if p.suffix=='.json':
                assert not any(k in p.name for k in ('learner-runtime','learner-finite','reader-runtime','runtime-support-result','reader-result','actual-reader-failure')),'No actual runtime/finite receipts'
            n=p.stat().st_size;assert n<=2**20 and source_bytes+n<=SOURCE_CAP
            source_bytes+=n;opens.append(str(p))
sys.addaudithook(audit)
assert set(os.sched_getaffinity(0))=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
started=time.monotonic()
def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def ref(path):
    p=pathlib.Path(path);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
w=load(H/(P+'worker-v1.py'),'independent_current_placement')
queue=load(ROOT/'benchmarks/training_perf/gpu_queue.py','independent_queue_schema_only')
prep_path=w.PREPS['integration'];prep_raw=prep_path.read_bytes();prep=json.loads(prep_raw)
packet_path=H/(P+'independent-review-v1.json');packet_raw=packet_path.read_bytes();packet=json.loads(packet_raw)
packet_pin=dict(path=str(packet_path),bytes=len(packet_raw),sha256=hashlib.sha256(packet_raw).hexdigest())
assert packet_pin['sha256']=='58faa13b2b08518f0bcf383b0f2409143f1c7b7f34095ace3497605783e9c6ef'
assert packet['source_review_passed'] and not packet['blockers'] and packet['placement_prerequisites']==prep['placement_prerequisites']
assert all(packet['reviewed_source_sha256'][p]==digest for p,digest in prep['source_sha256'].items())
pristine_raw=w.pristine.AP.read_bytes();pristine=json.loads(pristine_raw)
cb_path=H/(w.CB+'admitted-v1.json');cb_raw=cb_path.read_bytes();cb_plan=json.loads(cb_raw)
mandatory=[str(p) for p in (w.ENTRY,H/(P+'controller-v1.py'),w.INSTALLER,w.CENTERED,H/(w.GF+'candidate-v1.py'),w.BINDING,w.OWNER,H/(w.TP+'worker-v3.py'),H/(w.TP+'installer-v1.py'),H/(w.TP+'candidate-v1.py'))]
critical=mandatory+[str(w._place_path),str(w._placement.ROUTE),str(w._placement.prior.POLICY)]
critical_pins=[ref(p) for p in critical]
assert all(prep['source_sha256'][p['path']]==p['sha256'] for p in critical_pins)
helpers={v:load(H/(P+f'root-admit-v{v}.py'),f'exact_root_helper_{v}') for v in (1,2)}
helper_pins={v:ref(H/(P+f'root-admit-v{v}.py')) for v in (1,2)}
assert helper_pins[1]['sha256']=='bcdc9feb7017e5b18186f3c8f79565e5660e041ff11e2327c0f41373734e267d'
assert helper_pins[2]['sha256']=='faa93d9bd051c6f564a54dfa56c59d63b5819a7e860ba15c7392187a915f5a06'
published={**packet['reviewed_source_sha256'],packet_pin['path']:packet_pin['sha256'],**{p['path']:p['sha256'] for p in helper_pins.values()}}
originals=dict(read=w.read,write=w.write,sha=w.sha,load=w.load,pristine_admission=w.pristine.admission,pinned=w.pristine.worker.base.pinned_record)
def encoded(value):return (json.dumps(value,indent=2)+'\n').encode()
class RAMPath:
    def __init__(self,p):self.p=str(pathlib.Path(p).resolve())
    def resolve(self):return self
    def stat(self):return types.SimpleNamespace(st_size=len(memory[self.p])) if self.p in memory else pathlib.Path(self.p).stat()
    def __str__(self):return self.p
    def __fspath__(self):return self.p
    def __eq__(self,p):return self.p==str(p)
    def __hash__(self):return hash(self.p)
memory={};counters={};omitted=None;mutate=None
historical_refs={}
def historical(ref_value,value):historical_refs[ref_value['path']]=(deepcopy(ref_value),deepcopy(value))
prior=prep['current_MLP_prerequisites'];qual=dict(numerical=False,pilot=False,broader=False)
historical(prior['runtime'],dict(runtime_metadata_closure_passed=True,qualification=qual))
historical(prior['finite'],dict(passed=True,tensor_integrity_passed=True,gates=dict(finite=True),job_label=pristine['job_label'],actual_runtime_metadata_closure=prior['runtime'],qualification=qual))
combined=prep['combined_actual_prerequisites']
historical(combined['runtime'],dict(combined_source_and_runtime_closure_passed=True,runtime_metadata_closure_passed=True,packing_fusion_fill_all6_passed=True,P2_runtime_order_all6_passed=True,qualification=qual))
historical(combined['finite'],dict(tensor_integrity_passed=True,actual_productive_updates=1,qualification=qual))
def ram_read(path):
    p=str(pathlib.Path(path).resolve())
    if p in memory:return json.loads(memory[p])
    if p in historical_refs:return deepcopy(historical_refs[p][1])
    return originals['read'](path)
def ram_sha(path):
    p=str(pathlib.Path(path).resolve());counters['hash_calls']+=1
    if p in memory:return hashlib.sha256(memory[p]).hexdigest()
    if p in historical_refs:return historical_refs[p][0]['sha256']
    if p in published:return published[p]
    if p==str(prep_path):return hashlib.sha256(prep_raw).hexdigest()
    if p==str(w.pristine.AP):return hashlib.sha256(pristine_raw).hexdigest()
    if p==str(cb_path):return hashlib.sha256(cb_raw).hexdigest()
    return originals['sha'](path)
def ram_write(path,value):
    p=str(pathlib.Path(path).resolve())
    allowed={str(H/(P+n)) for n in ('root-source-review-v1.json','admitted-integration-v1.json','queue-manifest-integration-v1.json','root-actual-admission-v1.json')}
    assert p in allowed,'Unexpected ROOT RAM output'
    if p.endswith('root-source-review-v1.json') and omitted:value['reviewed_source_sha256'].pop(omitted)
    if p.endswith('admitted-integration-v1.json') and mutate:mutate(value)
    memory[p]=encoded(value);counters['writes'].append(p)
def cb_pinned(reference,label):
    key=reference['path'];assert key in historical_refs and reference==historical_refs[key][0]
    counters['prerequisite_calls']+=1;return deepcopy(historical_refs[key][1])
def cb_admission(path):
    assert str(path)==str(cb_path);counters['historical_admission_calls']+=1;return deepcopy(cb_plan)
CB=types.SimpleNamespace(AP=cb_path,admission=cb_admission,base=types.SimpleNamespace(pinned=cb_pinned))
def worker_load(path,name):
    assert str(path)==str(H/(w.CB+'worker-v1.py')) and name=='untouched_actual_combined_admission'
    return CB
def pristine_admission(path):
    assert str(path)==str(w.pristine.AP);counters['historical_admission_calls']+=1;return deepcopy(pristine)
pinned_globals={**originals['pinned'].__globals__,'sha':ram_sha,'read':ram_read}
actual_pinned=types.FunctionType(originals['pinned'].__code__,pinned_globals,originals['pinned'].__name__,originals['pinned'].__defaults__)
qglobals={**queue.validate.__globals__,'sha':ram_sha}
actual_validate=types.FunctionType(queue.validate.__code__,qglobals,queue.validate.__name__,queue.validate.__defaults__)
actual_validate.__kwdefaults__=queue.validate.__kwdefaults__
qproxy=types.SimpleNamespace(validate=actual_validate)
def helper_load(path,name):
    if str(path)==str(w.ENTRY):return w
    assert str(path)==str(ROOT/'benchmarks/training_perf/gpu_queue.py');return qproxy
def run(version,omit=None,mutation=None):
    global memory,counters,omitted,mutate
    memory={str(prep_path):prep_raw};counters={'hash_calls':0,'historical_admission_calls':0,'prerequisite_calls':0,'writes':[]};omitted=omit;mutate=mutation
    independent=H/(P+f'independent-root-admission-review-v{version}.json')
    memory[str(independent)]=encoded(dict(source_review_passed=True,blockers=[],gates=dict(synthetic=True),reviewed_source_sha256=deepcopy(published),placement_prerequisites=prep['placement_prerequisites']))
    w.read,w.write,w.sha,w.load=ram_read,ram_write,ram_sha,worker_load
    w.pristine.admission=pristine_admission;w.pristine.worker.base.pinned_record=actual_pinned
    h=helpers[version];g={**vars(h),'load':helper_load,'Path':RAMPath,'os':types.SimpleNamespace(sched_getaffinity=lambda _: {47},environ=os.environ),'resource':types.SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,setrlimit=lambda *a:None),'signal':types.SimpleNamespace(SIGALRM=14,signal=lambda *a:None,alarm=lambda *a:None)}
    exact_main=types.FunctionType(h.main.__code__,g,h.main.__name__,h.main.__defaults__)
    error=None
    try:
        with contextlib.redirect_stdout(io.StringIO()):exact_main()
    except Exception as e:error=dict(type=type(e).__name__,message=str(e))
    finally:
        w.read,w.write,w.sha,w.load=(originals[k] for k in ('read','write','sha','load'))
        w.pristine.admission=originals['pristine_admission'];w.pristine.worker.base.pinned_record=originals['pinned']
    return dict(error=error,counters=deepcopy(counters),records={p:json.loads(b) for p,b in memory.items() if p in counters['writes']})
first=run(1)
assert first['error'] and first['error']['message']=='AP exact protected registry' and len(first['counters']['writes'])==2
positive=run(2)
assert positive['error'] is None,positive
negative=[]
for path in mandatory:
    result=run(2,path)
    assert result['error'] and 'queue-manifest' not in ' '.join(result['counters']['writes'])
    negative.append(dict(provider=path,error=result['error'],MF_written=False))
extra=[]
for name,change in [('placement_root_optin',lambda p:p['hardware_aware_placement'].update(root_admitted=False)),('placement_prerequisite',lambda p:p['placement_prerequisites'].update(policy=None)),('extra_registry',lambda p:p['source_sha256'].update({'/unearned/source.py':'0'*64}))]:
    r=run(2,mutation=change);assert r['error'] and 'queue-manifest' not in ' '.join(r['counters']['writes']);extra.append(dict(name=name,error=r['error'],MF_written=False))
review=positive['records'][str(H/(P+'root-source-review-v1.json'))];admitted=positive['records'][str(w.APS['integration'])];manifest=positive['records'][str(H/(P+'queue-manifest-integration-v1.json'))]
assert review['reviewed_source_sha256']==published
assert admitted['source_sha256']=={**prep['source_sha256'],str(prep_path):hashlib.sha256(prep_raw).hexdigest(),review and admitted['root_source_admission']['path']:admitted['root_source_admission']['sha256']}
assert review['placement_prerequisites']==admitted['root_source_admission']['placement_prerequisites']==prep['placement_prerequisites']
assert admitted['hardware_aware_placement']['numerical_cohort']==w._placement.COHORT
assert admitted['root_binding']['fresh_matching_control']['default_off'] is True and admitted['root_binding']['fresh_matching_control']['comparable_gain_held'] is True
assert all(admitted[k] is False for k in ('numerical_qualified','training_quality_qualified','broader_quality_qualified','performance_qualified'))
assert manifest['source_sha256']=={**admitted['source_sha256'],str(w.APS['integration']):hashlib.sha256(encoded(admitted)).hexdigest()}
assert not any(k in sys.modules for k in ('torch','triton','numpy','safetensors'))
result=dict(schema='current_placement_ROOT_admission_source_control_v2',utc=datetime.now(timezone.utc).isoformat(),source_review_passed=True,gates=dict(exact_helper2_main_RAM_full_current_admission=True,actual_manifest_validator=True,exact_published_provider_union=True,ten_missing_published_union_providers_reject_before_MF=True,placement_prerequisite_and_optin_registry_negatives=True,exact_AP_registry=True,placement_new_reduction_cohort_and_matching_control_held=True,all_qualification_held=True,callbacks_restored=True,no_external_writes=True,no_framework_GPU_artifact_reads=True),blockers=[],reviewed_source_sha256=published,placement_prerequisites=prep['placement_prerequisites'],current_MLP_prerequisites=prep['current_MLP_prerequisites'],combined_actual_prerequisites=prep['combined_actual_prerequisites'],helper=helper_pins[2],PREP=ref(prep_path),critical_provider_pins=critical_pins,mandatory_ten=mandatory,positive=dict(exact_helper_bytecode=True,full_current_worker_admission=True,actual_manifest_validator=True,AP_source_registry=len(admitted['source_sha256']),MF_source_registry=len(manifest['source_sha256']),counters=positive['counters']),provider_omission_controls=negative,additional_negatives=extra,retained_helper1_failure=dict(helper=helper_pins[1],error=first['error'],counters=first['counters'],classification='First exact registry guard; no historical admission, MF, dispatch or actual artifacts.'),fixture_scope='Exact helper main and full current worker.admission/combined_admission/pinned-record/original manifest validate bytecode execute. Strict declared predecessor AP and four runtime/finite prerequisite metadata collaborators stand in for retained evidence without opening actual runtime/finite files. Source digests for declared frozen PREP registry are metadata collaborators; critical provider bytes are independently checked. RAM file/output/stat overlays and helper affinity/timers are synthetic; actual process remainsCPU44/512MiB. Omission controls delete one provider from the emitted complete union before AP creation, preserving honest RAM review hashes. Plain omission from independent input is repaired by the helper PREP union. No external source admission, fit, qualification or dispatch is earned.',resources=dict(CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_cap_bytes=512*2**20,wall_cap_seconds=60,source_cap_bytes=SOURCE_CAP,source_bytes_including_preflight_conservative=source_bytes,wall_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),actual_runtime_archive_trace_state_tensor_bytes=0,external_admission=False,GPU_calls=0)
for version in (1,2):
    d=deepcopy(result)
    if version==1:d.update(source_review_passed=False,blockers=['HelperV1 adds two AP source entries forbidden by exact worker registry'],gates=dict(exact_V1_failure_reproduced=True,no_MF_or_external_phase=True),helper=helper_pins[1],decision='HELD; V2 removes only forbidden extra AP pins and retains helper/independent provenance in root review.')
    else:d['decision']='Source PASS; actual root filesystem source admission and all GPU/runtime/fit/finite/quality/comparability phases remain held.'
    p=H/(P+f'independent-root-admission-review-v{version}.json');m=p.with_suffix('.md');assert not p.exists() and not m.exists()
    p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');m.write_text(f"Placement helperV{version} {'PASS' if d['source_review_passed'] else 'HELD'}.\n\n{d['decision']}\n\nExact helper main and current admission were exercised with RAM-only output/stat overlays, strict declared source/prerequisite collaborators and the original manifest validator. V1 rejects at the exact AP registry guard before MF; V2 admits the exact PREP+PREPpin+rootreviewpin registry. Ten emitted-union provider omissions and three placement/prerequisite/registry controls reject before MF. New reduction cohort, fresh matching control and all qualification remain held. No external source admission or actual runtime/finite/archive/trace/model/framework/GPU reads/runs were performed. Detailed fixture scope and resource limits: [{p.name}]({p}).\n")
    p.chmod(0o444);m.chmod(0o444)
    for x in (p,m):print(json.dumps(ref(x)))
print(json.dumps(dict(passed=True,V1=first['error'],V2_registry=len(admitted['source_sha256']),negatives=len(negative)+len(extra),resources=result['resources'])))
