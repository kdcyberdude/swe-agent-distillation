"""Actual torchrun FD-boundary proof with stdlib rank stubs and temporary locks."""
import ast
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import e2b_sft_critical_path_profile_v2_resume_20261008 as worker
import e2b_sft_critical_path_profile_readout_v2_resume_20261008 as reader

STUB='''import copy,json,os,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from e2b_sft_critical_path_profile_lease_resume_20261008 import ancestor_lock_witness
p=Path(sys.argv[2]);began=time.monotonic()
while not p.exists() and time.monotonic()-began<5:time.sleep(.01)
packet=json.loads(p.read_text());launch=packet['launch'];wanted=packet['wanted'];checks=[]
value=ancestor_lock_witness(launch,launch['command'],wanted);checks.append('actual torchrun child verifies all seven ancestor FLOCKs')
child_paths=[]
for fd in Path('/proc/self/fd').iterdir():
    try:child_paths.append(os.readlink(fd))
    except FileNotFoundError:pass
assert not set(wanted)&set(child_paths);checks.append('actual rank subprocess has lost all seven inherited lease FDs')
def reject(label,changed,expected=None,modes=None):
    try:ancestor_lock_witness(changed,expected or changed['command'],modes or wanted)
    except ValueError:checks.append(label);return
    raise AssertionError('Unsafe launch accepted: '+label)
bad=copy.deepcopy(launch);bad['boot_id']='foreign-boot';reject('foreign boot rejected',bad)
bad=copy.deepcopy(launch);bad['pid']=os.getpid();reject('rank itself cannot stand in for launch ancestor',bad)
bad=copy.deepcopy(launch);bad['pid']=packet['proof_PID'];reject('unrelated process group ancestor rejected',bad)
bad=copy.deepcopy(launch);bad['command']=bad['command']+['foreign'];reject('live argv substitution rejected',bad)
bad=copy.deepcopy(launch);bad['started_utc']='2000-01-01T00:00:00+00:00';reject('recycled or stale launch epoch rejected',bad)
bad=copy.deepcopy(wanted);bad[next(iter(bad))]='WRITE';reject('wrong shared LAB lock mode rejected',launch,modes=bad)
bad=copy.deepcopy(wanted);bad[packet['unlocked']]='WRITE';reject('unlocked ancestor descriptor rejected',launch,modes=bad)
assert value['conflict_probes_blocked']==7 and value['duplicate_lease_acquisition'] is False
checks.append('all conflict probes fail without new reservation or duplicate retained locks')
assert not any(n.startswith(('torch','triton','transformers','numpy')) for n in sys.modules)
checks.append('actual rank stub imports no framework/model/CUDA')
print(json.dumps({'checks':checks,'witness':value,'framework_imports':0,'GPU_calls':0,'model_loads':0}))
'''


def tree_RSS(pid):
    rows={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            row=path.read_text().rsplit(')',1)[1].split()
            rows[int(path.parent.name)]=(int(row[1]),int(row[21])*os.sysconf('SC_PAGE_SIZE'))
        except (FileNotFoundError,ProcessLookupError):pass
    selected={pid}
    while True:
        more={child for child,(parent,_) in rows.items() if parent in selected}-selected
        if not more:break
        selected.update(more)
    return sum(rows[child][1] for child in selected if child in rows)


def main():
    began=time.monotonic();checks=[]
    old=(HERE/'e2b_sft_critical_path_profile_resume_20261008.py').read_text();new=Path(worker.__file__).read_text()
    inverse=new.replace('e2b-sft-critical-path-profile-resume-20261008-preparation-v2.json','e2b-sft-critical-path-profile-resume-20261008-preparation-v1.json')
    inverse=inverse.replace('e2b-sft-critical-path-profile-resume-20261008-admitted-plan-v3.json','e2b-sft-critical-path-profile-resume-20261008-admitted-plan-v2.json')
    inverse=inverse.replace('    from e2b_sft_critical_path_profile_lease_resume_20261008 import queued_ancestor_leases\n    lease_provenance=queued_ancestor_leases(args.output,plan,args.plan,__file__)\n',
        '    from e2b_actor_density_v1 import inherited_leases\n    inherited_leases(tuple(range(6)))\n')
    inverse=inverse.replace('            lease_provenance=lease_provenance,wall_seconds=time.monotonic()-began,diagnostic_timing=True,',
        '            wall_seconds=time.monotonic()-began,diagnostic_timing=True,')
    assert inverse==old;checks.append('worker inverse restores every original byte except four declared lease/path/witness seams')
    oldreader=ast.parse((HERE/'e2b_sft_critical_path_profile_readout_resume_20261008.py').read_text())
    newreader=ast.parse(Path(reader.__file__).read_text())
    oldfunctions={n.name:ast.dump(n,include_attributes=False) for n in oldreader.body if isinstance(n,ast.FunctionDef)}
    newfunctions={n.name:ast.dump(n,include_attributes=False) for n in newreader.body if isinstance(n,ast.FunctionDef)}
    for name in oldfunctions:
        if name not in ('admit','launch_contract'):assert oldfunctions[name]==newfunctions[name],name
    checks.append('all original numerical/trajectory/causal/parser functions AST unchanged')
    original=(ROOT/'benchmarks/training_perf/sft.py').read_text()
    assert worker.inverse_source(worker.fork_source(original))==original
    checks.append('original four profiling seams and complete SFT inverse remain byte exact')
    proof=json.loads((HERE/'e2b-sft-critical-path-profile-resume-20261008-CPU-proof-v1.json').read_text())
    assert proof['status']=='PASS' and proof['check_count']==31
    checks.append('original 31 inverse/interface/causal checks reused without rerun')
    peak=0
    with tempfile.TemporaryDirectory(prefix='e2b-profile-lease-proof-') as directory:
        temp=Path(directory);stub=temp/'rank_stub.py';stub.write_text(STUB);handles=[];wanted={}
        try:
            for index in range(7):
                path=temp/f'lease{index}.lock';handle=path.open('a');handles.append(handle)
                fcntl.flock(handle,fcntl.LOCK_SH if index==0 else fcntl.LOCK_EX)
                wanted[str(path)]='READ' if index==0 else 'WRITE'
            unlocked=temp/'unlocked.lock';unlocked_handle=unlocked.open('a');handles.append(unlocked_handle)
            packet=temp/'launch-packet.json'
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=1','--',str(stub),str(HERE),str(packet)]
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
            stdout=temp/'stdout.txt';stderr=temp/'stderr.txt'
            with stdout.open('w') as out,stderr.open('w') as err:
                child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=out,stderr=err,start_new_session=True,
                    pass_fds=tuple(h.fileno() for h in handles))
                launch=dict(pid=child.pid,command=command,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    started_utc=datetime.now(timezone.utc).isoformat())
                packet.write_text(json.dumps(dict(launch=launch,wanted=wanted,proof_PID=os.getpid(),unlocked=str(unlocked))))
                try:
                    while child.poll() is None:
                        peak=max(peak,tree_RSS(child.pid))
                        assert peak<=2*2**30,'Actual torchrun proof group RAM exceeds original2GiB'
                        assert time.monotonic()-began<90,'Bounded actual torchrun proof timeout'
                        time.sleep(.05)
                finally:
                    if child.poll() is None:os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=5)
            assert child.returncode==0,stderr.read_text()
            observed=json.loads(stdout.read_text().splitlines()[-1]);checks.extend(observed['checks'])
            assert observed['witness']['launch_PID']==child.pid and observed['witness']['rank_PID']!=child.pid
            checks.append('real installed torchrun launch remains exact rank ancestor after FD closure')
            raw_stdout=stdout.read_text();raw_stderr=stderr.read_text()
        finally:
            for handle in handles:handle.close()
    for module in (worker,reader):
        args=[sys.executable,module.__file__,'--plan',str(worker.PREP),'--output','/tmp/unused_critical_profile']
        if module is reader:args+=['--rank','1']
        result=json.loads(subprocess.run(args,capture_output=True,text=True,check=True,timeout=5).stdout)
        assert result==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,payload_reads=0)
        checks.append('real default-off CLI '+module.__name__)
    sources=[Path(worker.__file__),Path(reader.__file__),Path(__file__),HERE/'e2b_sft_critical_path_profile_lease_resume_20261008.py']
    value=dict(schema='e2b_sft_critical_path_profile_lease_CPU_proof_v1',status='PASS',checks=checks,check_count=len(checks),
        seconds=time.monotonic()-began,CPU_affinity=sorted(os.sched_getaffinity(0)),peak_torchrun_tree_RSS_bytes=peak,
        peak_proof_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        actual_torchrun_boundary=True,torchrun_parent_framework_import=True,rank_framework_imports=0,model_loads=0,GPU_calls=0,
        temporary_locks_only=True,real_GPU_leases_acquired=False,actual_trace_payloads_read=False,
        reused_original_CPU_proof=dict(path=str(HERE/'e2b-sft-critical-path-profile-resume-20261008-CPU-proof-v1.json'),
            sha256=hashlib.sha256((HERE/'e2b-sft-critical-path-profile-resume-20261008-CPU-proof-v1.json').read_bytes()).hexdigest()),
        torchrun_stdout=raw_stdout,torchrun_stderr=raw_stderr,
        coverage_limit='One real torchrun rank proves exact inherited FD-loss/ancestor ownership boundary. Original six-rank queue source/archive/CPU26 contract is checked by source and remains required at admitted capture; no model/CUDA or new numerical evidence.')
    output=HERE/'e2b-sft-critical-path-profile-resume-20261008-lease-CPU-proof-v2.json'
    with output.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=value['seconds'],peak_torchrun_tree_RSS_bytes=peak,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__':main()
