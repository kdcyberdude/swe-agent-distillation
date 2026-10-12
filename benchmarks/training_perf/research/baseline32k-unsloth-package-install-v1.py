"""Bounded hash-pinned CPU install into the earned isolated environment only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-unsloth-'
KEEPER = 'gemma-swe-unsloth-cpu-reference-v1'
RECEIPT = HERE/(PREFIX+'package-install-v1.json')
INTENT = HERE/(PREFIX+'package-install-intent-v1.json')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def run():
    assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert not RECEIPT.exists() and not INTENT.exists()
    proposal_path = HERE/(PREFIX+'persistent-container-proposal-v1.json')
    assert sha(proposal_path) == '5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230'
    proposal = json.loads(proposal_path.read_text())
    runtime_path = HERE/(PREFIX+'persistent-runtime-v1.json')
    runtime = json.loads(runtime_path.read_text())
    assert runtime['passed'] and runtime['GPU_actions'] == 0
    manifest_path = Path(proposal['evidence']['exact_lock_manifest']['path'])
    assert sha(manifest_path) == proposal['evidence']['exact_lock_manifest']['sha256']
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest['packages']) == 101 and 'vllm' not in manifest['packages']
    assert sha(manifest['lock']['path']) == runtime['lock_SHA256']
    assert sha('/home/kd/.local/bin/uv') == runtime['uv_binary_SHA256']
    inspected = json.loads(subprocess.check_output(['docker','inspect',KEEPER],text=True,timeout=10))[0]
    config = inspected['HostConfig']
    assert inspected['Id'] == runtime['container_id'] and inspected['State']['Running']
    assert inspected['Config']['Labels']['gemma-swe.unsloth-owner'] == 'baseline32k-persistent-runtime-v1'
    assert config['Runtime'] == 'runc' and config['ReadonlyRootfs'] and config['CpusetCpus'] == '44'
    assert config['Memory'] == config['MemorySwap'] == 16*2**30 and not config.get('DeviceRequests')
    assert not config.get('Devices') and {m['Destination']:m for m in inspected['Mounts']} == {m['Destination']:m for m in runtime['mounts']}
    queue = json.loads((HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/status.json').read_text())
    assert not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    assert available > 32*2**30
    result = dict(created_UTC=datetime.now(timezone.utc).isoformat(),passed=False,
        source_SHA256=sha(__file__),proposal_SHA256=sha(proposal_path),runtime_SHA256=sha(runtime_path),
        lock_SHA256=runtime['lock_SHA256'],expected_packages=manifest['packages'],
        keeper=KEEPER,container_id=inspected['Id'],host_MemAvailable_bytes=available,
        CPU=44,controller_CPU=46,memory_limit_bytes=16*2**30,shared_quota_bytes=12*2**30,
        deadline_seconds=900,compressed_download_header_estimate_bytes=2973763523,
        GPU_actions=0,framework_imports=0,model_dataset_downloads=0,
        scheduling='CPU44 installer; only disjoint CPU43/45 and explicitly admitted non-performance GPU correctness captures may overlap. Controlled performance jobs held until closure.',
        actual_network_bytes=None,scope='Dependency transport/installed metadata only; ABI, GPU readiness, training, convergence and MFU remain unknown.')
    write(INTENT,result)
    commands = proposal['concrete_preparation_commands_not_executed']
    # The in-container parent owns a process group and kills it at the one total deadline.
    code = '''import hashlib,importlib.metadata as m,json,os,signal,subprocess,threading,time
from pathlib import Path
began=time.monotonic();deadline=began+900;reports=[];passed=False
assert not list(Path('/dev').glob('nvidia*')) and os.sched_getaffinity(0)=={44}
assert Path('/sys/fs/cgroup/memory.max').read_text().strip()==str(16*2**30)
assert Path('/sys/fs/cgroup/memory.swap.max').read_text().strip()=='0'
v=os.statvfs('/env');assert v.f_blocks*v.f_frsize==12*2**30
assert not list(m.distributions())
commands=json.loads(os.environ['UNSLOTH_INSTALL_COMMANDS'])
for name,argv in commands:
    log=Path('/env/receipts/'+name+'.log')
    with log.open('xb') as stream:
        child=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        Path('/env/receipts/install-process-group.pid').write_text(str(child.pid))
        overflow=[]
        def pump():
            written=0
            for chunk in iter(lambda:child.stdout.read(65536),b''):
                if written+len(chunk)>4*2**20:
                    overflow.append(True);os.killpg(child.pid,signal.SIGKILL);break
                stream.write(chunk);written+=len(chunk)
        reader=threading.Thread(target=pump);reader.start()
        timed_out=False
        try:status=child.wait(timeout=max(.001,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(child.pid,signal.SIGKILL);status=child.wait(timeout=5)
        reader.join(timeout=5);assert not reader.is_alive()
    assert log.stat().st_size<=4*2**20
    reports.append(dict(name=name,exit_code=status,timed_out=timed_out,log_limit_exceeded=bool(overflow),bytes=log.stat().st_size,
        SHA256=hashlib.sha256(log.read_bytes()).hexdigest(),log=log.read_text(errors='replace')))
    if status:break
else:passed=True
installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}
v=os.statvfs('/env')
r=dict(passed=passed,commands=reports,installed_packages=installed,seconds=time.monotonic()-began,
    shared_used_bytes=(v.f_blocks-v.f_bfree)*v.f_frsize,memory_peak=Path('/sys/fs/cgroup/memory.peak').read_text().strip(),
    memory_events=Path('/sys/fs/cgroup/memory.events').read_text().strip(),GPU_devices=0)
Path('/env/receipts/install-process-group.pid').unlink(missing_ok=True)
print(json.dumps(r));raise SystemExit(0 if passed else 1)
'''
    argv = ['docker','exec','-e','UNSLOTH_INSTALL_COMMANDS='+json.dumps([
        ['sync',commands['exact_hash_pinned_sync'][3:]],['check',commands['metadata_only_check'][3:]]]),
        KEEPER,'/env/venv/bin/python','-c',code]
    began = time.monotonic()
    def interrupted(signum, frame):
        raise InterruptedError('Host controller signal '+str(signum))
    previous={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM)}
    failed=False
    try:
        child = subprocess.run(argv,capture_output=True,text=True,timeout=920)
        assert len(child.stdout)+len(child.stderr) <= 4*2**20
        result.update(exit_code=child.returncode,stderr=child.stderr,actual=json.loads(child.stdout))
        expected={k.lower().replace('_','-'):v for k,v in manifest['packages'].items()}
        result['passed'] = child.returncode == 0 and result['actual']['passed'] and result['actual']['installed_packages'] == expected
    except (AssertionError,ValueError,subprocess.TimeoutExpired,InterruptedError) as error:
        failed=True;result['error']=str(error) or type(error).__name__
    finally:
        for s,handler in previous.items():signal.signal(s,handler)
    if failed:
        # Only the process group published by this owned installer may be killed.
        cleanup="from pathlib import Path;import os,signal;p=Path('/env/receipts/install-process-group.pid');os.killpg(int(p.read_text()),signal.SIGKILL) if p.exists() else None"
        result.update(cleanup_exit_code=subprocess.run(
            ['docker','exec',KEEPER,'/usr/bin/python3','-c',cleanup],timeout=10,capture_output=True).returncode)
    result.update(seconds=time.monotonic()-began,finished_UTC=datetime.now(timezone.utc).isoformat())
    write(RECEIPT,result)
    print(json.dumps(dict(passed=result['passed'],seconds=result['seconds'],receipt=str(RECEIPT))))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:raise SystemExit(run())
    print('{"default_off":true,"GPU_actions":0,"package_downloads":0}')
