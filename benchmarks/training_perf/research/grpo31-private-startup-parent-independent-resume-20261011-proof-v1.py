"""Independent source/RAM startup-parent review; no runtime authority or launch."""
import ast,contextlib,copy,hashlib,io,json,os,resource,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
from types import ModuleType,SimpleNamespace,FunctionType
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
P='grpo31-private-startup-parent-independent-resume-20261011-'
A='grpo31-private-startup-parent-resume-20261011-'
OUTPUT=H/(P+'proof-v1.json')
READ_BYTES=0
ALLOWED_JSON={OUTPUT}
def audit(event,args):
    global READ_BYTES
    if event in ('subprocess.Popen','os.system','socket.connect','socket.bind'):raise AssertionError('No actual process/service/network action')
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    path=Path(os.fsdecode(args[0])).absolute();mode=args[1];flags=args[2]
    writes=mode is not None and any(c in mode for c in 'wa+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
    if writes:assert path==OUTPUT,'All canonical parent/service/queue/state/proof outputs forbidden';return
    if path.is_relative_to(ROOT):
        assert path.suffix=='.py' and (path.is_relative_to(H) or path.is_relative_to(ROOT/'grpo_workstation_lab/orchestration')) or path in ALLOWED_JSON,'Source/declared earned metadata only'
        size=path.stat().st_size;assert size<=2**21,'Single source metadata2MiB'
        READ_BYTES+=size;assert READ_BYTES<=32*2**20,'Source metadata32MiB'
    elif str(path).startswith('/proc/'):raise AssertionError('No actual runtime/process reads')
def read_json(path,pin=None):
    raw=path.read_bytes()
    if pin:assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
    return json.loads(raw)
def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path,name):
    m=ModuleType(name);m.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m
def rejects(fn):
    try:fn()
    except (ValueError,KeyError,RuntimeError):return
    raise AssertionError('Bad root metadata accepted')
class HeaderHeld(Exception):pass
def preflight(parent,prep,pref,native,authority_review,published):
    records={};calls={'header':0,'runtime':0}
    def put(path,row):
        raw=json.dumps(row,sort_keys=True,separators=(',',':')).encode();records[path]=(raw,dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()));return records[path][1]
    # Published map fed to the run fixture is exactly the map emitted by review.
    review={'source_review_passed':True,'reviewed_source_sha256':published}
    iref=put('/RAM/independent-parent-review.json',review)
    nref=put(prep['native_library_hash']['path'],native);assert nref==prep['native_library_hash'] or native==read_json(Path(nref['path']),prep['native_library_hash'])
    # Real metadata bytes preserve the exact frozen earned receipt identity.
    for pin in (prep['native_library_hash'],prep['root_current_boot_authority_review']):records[pin['path']]=(Path(pin['path']).read_bytes(),pin)
    startup={'root_native_library':{k:native[k] for k in ('path','stat','sha256')}};sref=put('/RAM/startup-admission.json',startup)
    lease={'root_authorized_once':True,'GPU_indices':[0],'GPU_UUIDs':[parent.GPU_UUID],'ports':[9013],'child_CPU_affinity':list(range(8)),
        'exclusive_GPU0_queue_reservation_held_until_terminal':True};lref=put('/RAM/lease-authority.json',lease)
    out=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1INDEPENDENTRAM'
    req=dict(artifact_root=str(out),gpu_uuids=[parent.GPU_UUID],physical_gpu_indices=[0],ports=[9013],cpu_threads=8,host_ram_peak_gib_estimate=64,
        host_ram_reserve_gib=0,docker_slots=0,disk_free_min_gib=50,per_gpu_peak_vram_gib_estimate=27.85,per_gpu_reserve_gib=2,
        disk_output_quota_gib=16,timeout_seconds=4500,timeout_stop_seconds=90)
    manifest={'resource_request':req,'private_actor_startup':{'admission':sref},'source_sha256':{**published,str(parent.PREPARATION.relative_to(ROOT)):pref['sha256']}}
    mref=put(str(out/'manifest.json'),manifest)
    plan=dict(schema='grpo31_private_startup_parent_root_admission_v1',root_authorized_once=True,source_review_passed=True,parent_preparation=pref,
        resource_limits=prep['future_root_resource_limits'],child_CPU_affinity=list(range(8)),parent_CPU_affinity=44,
        exclusive_GPU0_queue_reservation_held_until_terminal=True,independent_parent_review=iref,startup_admission=sref,sealed_manifest=mref,
        root_current_boot_authority_review=prep['root_current_boot_authority_review'],native_library_hash=prep['native_library_hash'],lease_and_availability_authority=lref,port=9013)
    records[str(parent.PREPARATION)]=(Path(parent.PREPARATION).read_bytes(),pref)
    prefroot=put('/RAM/parent-permit.json',plan)
    def metadata(path,sha=None):
        raw,pin=records[str(path)];assert sha is None or hashlib.sha256(raw).hexdigest()==sha;return raw,pin
    old=SimpleNamespace(metadata=metadata,stat_identity=lambda p:native['stat'] if str(p)==native['path'] else (_ for _ in ()).throw(AssertionError('Unexpected library stat')))
    original_a=parent.authority()
    def header(path):
        assert str(path)==mref['path'];calls['header']+=1;raise HeaderHeld('Unchanged assembly manifest/header gate deliberately not executed')
    assembly=SimpleNamespace(manifest_gate=header)
    def selected(path,sha):
        if path==original_a.PRIOR and sha==original_a.PRIOR_SHA:return old
        if path==original_a.ASSEMBLY and sha==original_a.ASSEMBLY_SHA:return assembly
        raise AssertionError('Unexpected provider load')
    a=SimpleNamespace(**vars(original_a));a.load=selected
    class RAMPath(PurePosixPath):
        def read_text(self):assert str(self)=='/proc/sys/kernel/random/boot_id';return parent.BOOT+'\n'
    runtime=FunctionType(parent.run.__code__,{**parent.run.__globals__,'authority':lambda:a,'Path':RAMPath,'os':SimpleNamespace(sched_getaffinity=lambda _: {44})},argdefs=parent.run.__defaults__)
    def run(should_reach=False):
        before=calls['header']
        try:runtime(prefroot)
        except HeaderHeld:assert should_reach
        except (ValueError,KeyError):assert not should_reach
        else:raise AssertionError('Source-only fixture crossed held header gate')
        assert calls['header']==before+int(should_reach)
    run(True)
    omissions=0
    for path in list(published):
        bad=copy.deepcopy(review);bad['reviewed_source_sha256'].pop(path);raw=json.dumps(bad,sort_keys=True,separators=(',',':')).encode()
        records[iref['path']]=(raw,iref) # Actual run requires the old digest; rebuild all parent joins below.
        new=put(iref['path'],bad);plan['independent_parent_review']=new;prefroot=put('/RAM/parent-permit.json',plan);run();omissions+=1
    iref=put('/RAM/independent-parent-review.json',review);plan['independent_parent_review']=iref;prefroot=put('/RAM/parent-permit.json',plan)
    manifest_omissions=0
    for path in list(published):
        bad=copy.deepcopy(manifest);bad['source_sha256'].pop(path);mref=put(str(out/'manifest.json'),bad);plan['sealed_manifest']=mref;prefroot=put('/RAM/parent-permit.json',plan);run();manifest_omissions+=1
    mref=put(str(out/'manifest.json'),manifest);plan['sealed_manifest']=mref
    for key,value in (('root_authorized_once',False),('source_review_passed',False),('exclusive_GPU0_queue_reservation_held_until_terminal',False),('child_CPU_affinity',[44]*8)):
        saved=plan[key];plan[key]=value;prefroot=put('/RAM/parent-permit.json',plan);run();plan[key]=saved
    prefroot=put('/RAM/parent-permit.json',plan);run(True)
    assert calls['runtime']==0
    return dict(actual_run_bytecode=True,full_published_map_used=True,required_source_count=len(published),review_map_omissions=omissions,
        sealed_manifest_map_omissions=manifest_omissions,root_authority_and_CPU_negatives=4,header_gate_reached_but_not_executed=2,
        source_model_header_preflight_held=True,synthetic_metadata_and_library_stat=True,actual_library_stat_or_header_calls=0)
def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s independent source review')));signal.alarm(120)
    started=time.monotonic()
    prep_path=H/(A+'preparation-v1.json');ALLOWED_JSON.add(prep_path)
    prep=read_json(prep_path);ALLOWED_JSON.update(Path(prep[k]['path']) for k in ('native_library_hash','root_current_boot_authority_review'));ALLOWED_JSON.update(Path(pin['path']) for pin in prep['packet'].values())
    sys.addaudithook(audit)
    parent=load(H/(A+'parent-v1.py'),'independent_parent_source')
    for name,pin in prep['packet'].items():assert ref(Path(pin['path']))==pin and Path(pin['path']).stat().st_mode&0o222==0
    native=read_json(Path(prep['native_library_hash']['path']),prep['native_library_hash']);authority_row=read_json(Path(prep['root_current_boot_authority_review']['path']),prep['root_current_boot_authority_review'])
    assert native['passed'] and native['boot_id']==parent.BOOT and native['full_hash_passes']==1 and native['read_bytes']==native['stat'][2]
    assert authority_row['source_review_passed'] is True
    source=Path(H/(A+'proof-v1.py')).read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    # Exact author RAM fixture body, excluding its reserved output-write and print.
    node=copy.deepcopy(node);node.body=node.body[:-2]+[ast.Return(value=ast.Name(id='record',ctx=ast.Load()))]
    rendered=ast.unparse(ast.fix_missing_locations(node)).replace("== {45}","== {44}").replace('CPU_affinity=[45]','CPU_affinity=[44]')
    fixture=load(H/(A+'proof-v1.py'),'private_fixture_definition_only');exec(compile(rendered,'<independent_retained_RAM_fixture>','exec'),vars(fixture));ram=fixture.main()
    assert ram['passed'] and ram['negative_controls']==37
    published=copy.deepcopy(prep['source_sha256']);assert len(published)==prep['source_count']==292
    ptest=preflight(parent,prep,ref(prep_path),native,authority_row,published)
    prior=sys.argv;sys.argv=['physical_defaultoff']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:exec(compile(Path(parent.__file__).read_bytes(),parent.__file__,'exec'),{'__file__':parent.__file__,'__name__':'__main__'})
        assert json.loads(out.getvalue())['GPU_service_queue_actions']==0
    finally:sys.argv=prior
    assert not any(n in sys.modules for n in ('torch','triton','numpy','transformers','vllm','safetensors'))
    result=dict(schema='grpo31_private_startup_parent_independent_source_proof_v1',passed=True,created_utc=datetime.now(timezone.utc).isoformat(),
        parent=ref(Path(parent.__file__)),preparation=ref(prep_path),author_proof=prep['packet']['proof-v1.json'],
        reused_RAM_controls=ram,actual_parent_preflight=ptest,full_reviewed_source_sha256=published,
        actual_actions={'GPU':0,'service':0,'queue':0,'framework_imports':0,'model_header_library_tensor_trace_archive_payload_bytes':0},
        held=['Actual root source/model-header gate','Actual startup and native ownership/terminal proof','HTTP readiness','First M1 input/output numerical calibration','Full startup fit','Whole GRPO cycle and quality/performance'],
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_limit_seconds=120,wall_seconds=time.monotonic()-started,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read_bytes=READ_BYTES,source_metadata_cap_bytes=32*2**20,single_bytes=2**21))
    OUTPUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':True,'proof':ref(OUTPUT),'resource':result['resource']}));signal.alarm(0)
if __name__=='__main__':main()
