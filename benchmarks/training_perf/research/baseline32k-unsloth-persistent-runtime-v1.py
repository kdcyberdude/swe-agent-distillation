"""Create only the isolated empty CPU environment; no package or model downloads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
PROPOSAL = HERE/'baseline32k-unsloth-persistent-container-proposal-v1.json'
PROOF = HERE/'baseline32k-unsloth-shared-quota-proof-v1.json'
RECEIPT = HERE/'baseline32k-unsloth-persistent-runtime-v1.json'
INTENT = HERE/'baseline32k-unsloth-persistent-runtime-intent-v1.json'
VOLUME = 'gemma-swe-unsloth-env12-v1'
KEEPER = 'gemma-swe-unsloth-cpu-reference-v1'
LABEL = 'gemma-swe.unsloth-owner=baseline32k-persistent-runtime-v1'


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}
    assert not RECEIPT.exists() and not INTENT.exists()
    assert hashlib.sha256(PROPOSAL.read_bytes()).hexdigest() == '5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230'
    proof = json.loads(PROOF.read_text())
    assert proof['passed'] and proof['actual_ENOSPC'] and all(x['removed'] for x in proof['cleanup'])
    proposal = json.loads(PROPOSAL.read_text())
    commands = proposal['concrete_preparation_commands_not_executed']
    began = time.monotonic()
    calls, owned = [], []
    cleanup_deadline = None
    result = dict(created_UTC=datetime.now(timezone.utc).isoformat(),passed=False,
        source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        proposal_SHA256=hashlib.sha256(PROPOSAL.read_bytes()).hexdigest(),
        shared_quota_proof_SHA256=hashlib.sha256(PROOF.read_bytes()).hexdigest(),
        GPU_actions=0,network_requests=0,packages_installed=False,models_downloaded=False)

    def call(argv, *, cleanup=False):
        remaining = (cleanup_deadline if cleanup else began+60)-time.monotonic()
        if remaining <= 0:raise RuntimeError('Runtime deadline')
        value = subprocess.run(argv,text=True,capture_output=True,timeout=min(10,remaining))
        assert len(value.stdout)+len(value.stderr) < 65536
        calls.append(dict(argv=argv,exit_code=value.returncode,stdout=value.stdout,stderr=value.stderr))
        if value.returncode:raise RuntimeError(value.stderr.strip() or 'Command failed')
        return value.stdout

    try:
        assert VOLUME not in call(['docker','volume','ls','--format','{{.Name}}']).splitlines()
        assert KEEPER not in call(['docker','ps','-a','--format','{{.Names}}']).splitlines()
        queue = json.loads(call(['uv','run','--offline','--no-project','--python',
            str(HERE.parents[1]/'.venv/bin/python'),str(HERE.parent/'gpu_queue.py'),'status']))
        assert not queue['running'] and not queue['pending'] and not queue['sensing_error']
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
        assert available > 32*2**30
        image = commands['start_CPU_only_persistent_keeper'][-3]
        assert call(['docker','image','inspect','--format','{{.Id}}',image]).strip() == image
        uv = Path('/home/kd/.local/bin/uv')
        result.update(host_MemAvailable_bytes=available,uv_binary_SHA256=hashlib.sha256(uv.read_bytes()).hexdigest(),
            uv_binary_bytes=uv.stat().st_size,lock_SHA256=hashlib.sha256((HERE/'baseline32k-unsloth-isolated-lock-v1.requirements.lock.txt').read_bytes()).hexdigest(),
            keeper=KEEPER,volume=VOLUME,keeper_lifetime_seconds=10800,controller_CPU=46,keeper_CPU=44)
        assert result['lock_SHA256'] == '35feca9af25a874fa885f932064764df231f325bce65046ccae19c31d34d56c0'
        with INTENT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
        volume = list(commands['create_single_named_tmpfs_volume']);volume[3:3] = ['--label',LABEL]
        owned.append(('volume',VOLUME));call(volume)
        keeper = list(commands['start_CPU_only_persistent_keeper']);keeper[3:3] = ['--label',LABEL]
        owned.append(('container',KEEPER));call(keeper)
        call(commands['initialize_dirs'])
        call(commands['create_isolated_venv'])
        inspect = json.loads(call(['docker','inspect',KEEPER]))[0]
        config = inspect['HostConfig']
        assert config['Runtime'] == 'runc' and config['ReadonlyRootfs'] and config['Memory'] == config['MemorySwap'] == 16*2**30
        assert not config.get('DeviceRequests') and not config.get('Devices') and config['CpusetCpus'] == '44'
        assert all(not m['RW'] for m in inspect['Mounts'] if m['Type'] == 'bind')
        check = "from pathlib import Path;import json,os,importlib.metadata as m;v=os.statvfs('/env');r=dict(quota_bytes=v.f_blocks*v.f_frsize,memory_max=Path('/sys/fs/cgroup/memory.max').read_text().strip(),swap_max=Path('/sys/fs/cgroup/memory.swap.max').read_text().strip(),nvidia_devices=[str(p) for p in Path('/dev').glob('nvidia*')],distributions=[d.metadata['Name'] for d in m.distributions()]);assert r['quota_bytes']==12*2**30 and r['memory_max']==str(16*2**30) and r['swap_max']=='0' and not r['nvidia_devices'] and not r['distributions'];print(json.dumps(r))"
        result.update(runtime=json.loads(call(['docker','exec',KEEPER,'/env/venv/bin/python','-c',check])),
            mounts=inspect['Mounts'],container_id=inspect['Id'],passed=True,
            scope='Empty isolated CPU venv/quota only; no install, ABI, GPU readiness, training or quality qualification.')
    except (AssertionError,RuntimeError,subprocess.TimeoutExpired,ValueError) as error:
        result['error'] = str(error) or type(error).__name__
        result['cleanup'] = []
        cleanup_deadline = time.monotonic()+10
        for kind,name in reversed(owned):
            try:
                label = '{{index .Config.Labels "gemma-swe.unsloth-owner"}}' if kind == 'container' else '{{index .Labels "gemma-swe.unsloth-owner"}}'
                args = ['docker','inspect'] if kind == 'container' else ['docker','volume','inspect']
                assert call(args+['--format',label,name],cleanup=True).strip() == LABEL.split('=',1)[1]
                call(['docker','rm','-f',name] if kind == 'container' else ['docker','volume','rm',name],cleanup=True)
                result['cleanup'].append(dict(kind=kind,name=name,removed=True))
            except (AssertionError,RuntimeError,subprocess.TimeoutExpired):result['cleanup'].append(dict(kind=kind,name=name,removed=False))
    result.update(calls=calls,seconds=time.monotonic()-began,finished_UTC=datetime.now(timezone.utc).isoformat())
    with RECEIPT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(passed=result['passed'],seconds=result['seconds'],receipt=str(RECEIPT))))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run:raise SystemExit(run())
    print(json.dumps(dict(default_off=True,Docker_calls=0,GPU_calls=0)))
