"""Independent private-file Linux lock composition; no live lab/service access."""
import ast, contextlib, copy, fcntl, hashlib, io, json, os, resource, signal, subprocess, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'grpo31-private-startup-parent-independent-resume-20261011-'
OUT = H / (P + 'lock-composition-v1.json')
FILES = [H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v1.py',
         H/'grpo31-root-bounded-startup-resume-20261011-assemble-v2.py',
         H/'grpo31-private-startup-parent-resume-20261011-parent-v1.py',
         ROOT/'benchmarks/training_perf/gpu_queue.py',
         ROOT/'grpo_workstation_lab/orchestration/lease_run.py',
         ROOT/'grpo_workstation_lab/orchestration/launch_context32k13_parent_v1.py']
READ_BYTES = 0
EXTRA = [H/'grpo31-root-bounded-startup-resume-20261011-assemble-v1.py',
         H/'grpo31-private-startup-parent-resume-20261011-preparation-v1.json',
         H/'grpo31-private-startup-parent-independent-resume-20261011-review-v1.json',
         H/'grpo31-current-boot-startup-authority-resume-20261011-preparation-v2.json',
         H/'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py']
def audit(event,args):
    global READ_BYTES
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    path=Path(os.fsdecode(args[0])).absolute(); mode=args[1]; flags=args[2]
    writes=mode is not None and any(c in mode for c in 'wa+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
    if path.is_relative_to(ROOT):
        if writes: assert path==OUT,'No live/canonical/root writes'; return
        assert path in FILES+EXTRA+[OUT], 'Declared frozen source/metadata only'
        if path!=OUT:
            size=path.stat().st_size; assert size<=2**21
            READ_BYTES+=size; assert READ_BYTES<=32*2**20
    elif str(path).startswith('/proc/'):
        assert str(path).startswith('/proc/self/fdinfo/'),'Only own private descriptor metadata'
def ref(path):
    raw = path.read_bytes(); assert len(raw) <= 2**21
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
def load(path):
    m = ModuleType('_private_lock_review'); m.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(m)); return m
def probe(path, mode, pass_fds=()):
    code = '''import fcntl,os,sys
f=os.open(sys.argv[1],os.O_RDWR)
try:
 fcntl.flock(f,(fcntl.LOCK_SH if sys.argv[2]=='SH' else fcntl.LOCK_EX)|fcntl.LOCK_NB)
 print('ACQUIRED')
except BlockingIOError: print('BLOCKED')
finally: os.close(f)
'''
    r = subprocess.run(['/usr/bin/python3','-B','-c',code,str(path),mode],
                       text=True,capture_output=True,timeout=5,pass_fds=pass_fds)
    assert r.returncode == 0 and not r.stderr
    return r.stdout.strip()
def reject(fn, kind=ValueError):
    try: fn()
    except kind: return
    raise AssertionError('Negative accepted')
def actual_bodies(parent, wrapper, fd):
    memory = {}; counters = dict(native_launch=0,snapshot=0,terminal=0,stop=0)
    class RAMPath(PurePosixPath):
        def read_bytes(self): return memory[str(self)]
        def read_text(self): return self.read_bytes().decode()
        def write_text(self, text): memory[str(self)] = text.encode(); return len(text)
        def mkdir(self, **kwargs): pass
    state = dict(leases=[],active_lab_jobs=[])
    manifest = dict(id='lock_fixture',command=['python','unchanged_actor.py'],resource_request=dict(
        artifact_root='/RAM/lock_fixture',gpu_uuids=[parent.GPU_UUID],physical_gpu_indices=[0],ports=[9013],
        cpu_threads=8,host_ram_peak_gib_estimate=64,host_ram_reserve_gib=0,docker_slots=0,
        disk_free_min_gib=50,disk_output_quota_gib=16,per_gpu_peak_vram_gib_estimate=27.85,
        per_gpu_reserve_gib=2,timeout_seconds=4500,timeout_stop_seconds=90))
    path=RAMPath('/RAM/lock_fixture/manifest.json'); memory[str(path)]=json.dumps(manifest).encode()
    memory['/proc/meminfo']=b'MemTotal: 268435456 kB\n'
    lease=ModuleType('_actual_original_lease'); lease.__file__=str(parent.LEASE)
    exec(compile(parent.lease_tree(),str(parent.LEASE),'exec'),vars(lease))
    lease.Path=RAMPath; lease.LOCK=wrapper.BorrowedLock(fd); lease.STATE=RAMPath('/RAM/state.json')
    memory[str(lease.STATE)]=json.dumps(state).encode()
    def atomic(path,row): memory[str(path)]=json.dumps(row).encode()
    def native(argv, **kwargs):
        current=json.loads(memory[str(lease.STATE)])
        assert current['active_lab_jobs'][0]['startup_reserved_or_unresolved'] is True
        assert probe(LAB_TMP,'EX')=='BLOCKED' and probe(LAB_TMP,'SH')=='BLOCKED'
        counters['native_launch']+=1
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    def snapshot(*args): counters['snapshot']+=1; return {'RAM-original-source':'fixture-only'}
    def call(argv):
        if argv[0]=='ss': return ''
        assert argv[0]=='nvidia-smi'
        return '32768' if '--query-gpu=memory.free' in argv else ''
    lease.atomic_json=atomic; lease.subprocess=SimpleNamespace(run=native)
    lease.call=call; lease.unit_state=lambda unit:('inactive','0')
    lease.snapshot_code=snapshot; lease.shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=128*2**30))
    lease.systemd_command=lambda _:['RAM-owned-bounded-systemd-command']
    lease.os=SimpleNamespace(cpu_count=lambda:64)
    with contextlib.redirect_stdout(io.StringIO()):lease.launch(path)
    assert counters['native_launch']==1 and counters['snapshot']==1
    def stop(*args): counters['stop']+=1
    def terminal(*args): counters['terminal']+=1; return {'terminal':True}
    own=SimpleNamespace(stop_owned=stop,terminal_owned=terminal,create=lambda p,row:atomic(p,row))
    owner=dict(unit='grpo-lab-lock_fixture.service',main_pid=0)
    parent.cleanup_function(lease,own,object())(owner,RAMPath('/RAM/lock_fixture'))
    final=json.loads(memory[str(lease.STATE)])
    assert final['active_lab_jobs']==[] and final['leases'][0]['startup_reserved_or_unresolved'] is False
    assert counters['stop']==counters['terminal']==1
    assert probe(LAB_TMP,'EX')=='BLOCKED' and probe(GPU_TMP,'EX')=='BLOCKED'
    return dict(actual_lease_launch_body=True,actual_terminal_cleanup_body=True,
        real_duplicated_description_locks=True,metadata_service_snapshot_collaborators='RAM-only',
        counters=counters,durable_reservation_before_RAM_launch=True,terminal_reconciliation=True)
def main():
    global LAB_TMP, GPU_TMP
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s'))); signal.alarm(120)
    begun=time.monotonic();sys.addaudithook(audit);refs=[ref(p) for p in FILES]
    assert refs[0]['sha256']=='8c22395821dda80399e936f505f245974b7784ee27a23c8e8cb0f20bac383472'
    assert refs[1]['sha256']=='5b9cd1e988eb858346343435ac97c60695eaaba7de9bb79f94506edba4441538'
    wrapper=load(FILES[0]); parent=load(FILES[2]); raw=FILES[2].read_bytes()
    tree=wrapper.private_run_tree(raw)
    run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    entries=[i for i,n in enumerate(run.body) if ast.unparse(n)=='lease.LOCK = _root_borrowed_lock']
    assert len(entries)==1
    inverse=copy.deepcopy(tree); next(n for n in inverse.body if isinstance(n,ast.FunctionDef) and n.name=='run').body.pop(entries[0])
    assert ast.dump(inverse,include_attributes=False)==ast.dump(ast.parse(raw),include_attributes=False)
    old=sys.argv; sys.argv=['private_defaultoff']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out: wrapper.main()
        assert json.loads(out.getvalue())['GPU_service_queue_actions']==0
    finally: sys.argv=old
    with tempfile.TemporaryDirectory(prefix='grpo31-independent-flock-') as directory:
        LAB_TMP=Path(directory)/'lab.lock'; GPU_TMP=Path(directory)/'GPU0.lock'
        LAB_TMP.touch(); GPU_TMP.touch()
        lab=os.open(LAB_TMP,os.O_RDWR); gpu=os.open(GPU_TMP,os.O_RDWR)
        try:
            fcntl.flock(lab,fcntl.LOCK_SH|fcntl.LOCK_NB); fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert wrapper.inherited(LAB_TMP,'READ')==lab and wrapper.inherited(GPU_TMP,'WRITE')==gpu
            assert probe(LAB_TMP,'EX')=='BLOCKED' and probe(GPU_TMP,'EX')=='BLOCKED'
            extra=os.open(LAB_TMP,os.O_RDWR); fcntl.flock(extra,fcntl.LOCK_SH|fcntl.LOCK_NB)
            reject(lambda:fcntl.flock(lab,fcntl.LOCK_EX|fcntl.LOCK_NB),BlockingIOError)
            assert probe(GPU_TMP,'EX')=='BLOCKED'
            os.close(extra); fcntl.flock(lab,fcntl.LOCK_SH|fcntl.LOCK_NB)
            fcntl.flock(lab,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert wrapper.inherited(LAB_TMP,'WRITE')==lab
            assert probe(LAB_TMP,'SH')==probe(LAB_TMP,'EX')=='BLOCKED'
            reject(lambda:wrapper.BorrowedLock(lab).open('w'))
            with wrapper.BorrowedLock(lab).open('a+') as handle: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert probe(LAB_TMP,'EX')=='BLOCKED'
            # Child has the queue's inherited description; its dup close cannot release daemon ownership.
            child="import fcntl,os,sys; f=os.fdopen(os.dup(int(sys.argv[1])),'a+'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); f.close()"
            subprocess.run(['/usr/bin/python3','-B','-c',child,str(lab)],pass_fds=(lab,gpu),check=True,timeout=5)
            assert probe(LAB_TMP,'EX')=='BLOCKED' and probe(GPU_TMP,'EX')=='BLOCKED'
            bodies=actual_bodies(parent,wrapper,lab)
            other=os.open(LAB_TMP,os.O_RDWR)
            reject(lambda:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB),BlockingIOError); os.close(other)
        finally: os.close(lab); os.close(gpu)
        assert probe(LAB_TMP,'EX')==probe(GPU_TMP,'EX')=='ACQUIRED'
    assembly=load(FILES[1]); old=sys.argv;sys.argv=['assembly_defaultoff']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out: assembly.main()
        assert json.loads(out.getvalue())['GPU_calls']==0
    finally:sys.argv=old
    old_assembly=EXTRA[0].read_text();new_assembly=FILES[1].read_text()
    assert old_assembly.count('exact parent permit\')))' )==1
    assert new_assembly==old_assembly.replace('exact parent permit\')))','exact parent permit\'))')
    prep=json.loads(EXTRA[1].read_bytes());prior_review=json.loads(EXTRA[2].read_bytes())
    authority=json.loads(EXTRA[3].read_bytes())
    assert prep['source_count']==len(prep['source_sha256'])==292
    assert prior_review['source_review_passed'] and prior_review['reviewed_source_sha256']==prep['source_sha256']
    skeleton=copy.deepcopy(authority['future_root_authority_skeleton'])
    assert skeleton['schema']=='grpo31_resident_decode_startup_admission_v1'
    assert skeleton['diagnostic_only'] and skeleton['policy_version']=='base' and skeleton['selected_layer']==5
    assert skeleton['root_runtime_limits']==dict(CPU_threads=8,RAM_GiB=64,outer_wall_seconds=300,TimeoutStopSec=90,
        disk_output_GiB=16,swap_allowed=False,GPU_indices=[0],exclude_GPU6=True)
    current=load(EXTRA[4]);base=dict(source_sha256={'old':'A'},objective={'original':True},command=['original'])
    union=current.current_source_union(base,{'new':'B','old':'A'})
    assert union==dict(source_sha256={'old':'A','new':'B'},objective={'original':True},command=['original'])
    reject(lambda:current.current_source_union(base,{'old':'wrong'}))
    assembly_checks=dict(minimal_syntax_successor=True,full_parent_review_map_exact292=True,
        actual_current_source_union_preserves_non_source_fields=True,source_union_conflict_rejected=True,
        root_original_header_build_not_executed=True,source_rehash_and_once_sealing_root_only=True,
        current_GPU_availability_false_and_dispatch_unauthorized=True)
    assert not any(n in sys.modules for n in ('torch','vllm','numpy','triton','transformers'))
    result=dict(schema='grpo31_private_queue_lock_composition_independent_v1',passed=True,
        source_review_passed=True,created_utc=datetime.now(timezone.utc).isoformat(),sources=refs,
        reviewed_source_sha256={str(Path(r['path']).relative_to(ROOT)):r['sha256'] for r in refs},
        real_private_Linux_flock_controls=['original_SH_blocks_distinct_EX','other_SH_rejects_NB_conversion',
            'GPU_EX_retained_on_conversion_failure','successful_same_description_EX_conversion',
            'new_SH_and_EX_blocked_for_whole_lifetime','dup_flock_and_close_preserve_EX',
            'inherited_child_dup_preserves_daemon_description','last_descriptor_close_releases'],
        exact_parent_AST_inverse=True,actual_original_bodies=bodies,
        assembly_checks=assembly_checks,
        assembly_source_scope='Default-off, exact skeleton/source-map and union checks, plus source inspection; actual source rehash/model-header assembly is root-only and not executed',
        limitations=['No actual startup, owned service, GPU, queue, header/library/model payload, or live lab lock action',
            'Original unresolved-lease readers remain unchanged; root must retain exclusion until terminal or manual reconciliation',
            'Borrowed-lock design serializes lab admission through terminal cleanup; no parallel queue GPU jobs during startup',
            'Closing a duplicate is safe; explicit LOCK_UN on any shared descriptor would unlock daemon ownership and is forbidden'],
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_limit_seconds=120,
            wall_seconds=time.monotonic()-begun,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_read_bytes=READ_BYTES,source_metadata_cap_bytes=32*2**20),blockers=[])
    with OUT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=True,report=ref(OUT),resource=result['resource'])));signal.alarm(0)
if __name__=='__main__':main()
