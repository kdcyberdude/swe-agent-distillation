"""Bounded CPU-only shared tmpfs probe; no packages, models or GPU devices."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
IMAGE = 'sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'
VOLUME = 'gemma-swe-unsloth-shared-quota-proof-20261012'
KEEPER, CONSUMER = VOLUME+'-keeper', VOLUME+'-consumer'
RECEIPT = HERE/'baseline32k-unsloth-shared-quota-proof-v1.json'


def probe():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}
    assert not RECEIPT.exists()
    began = time.monotonic()
    calls, owned = [], []
    cleanup_until = None
    result = dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),passed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        CPU=46,GPU_devices_exposed=False,packages_installed=False,models_downloaded=False)

    def call(args, *, check=True, cleanup=False):
        remaining = (cleanup_until if cleanup else began+45)-time.monotonic()
        if remaining <= 0:
            raise RuntimeError('Shared cleanup deadline' if cleanup else 'Work deadline')
        budget = min(10, remaining)
        value = subprocess.run(['docker',*args],text=True,capture_output=True,timeout=budget)
        calls.append(dict(argv=['docker',*args],exit_code=value.returncode,
            stdout=value.stdout,stderr=value.stderr))
        if check and value.returncode:
            raise RuntimeError(value.stderr.strip() or 'Docker command failed')
        return value

    def container(name, command, *, detached=False, readonly=False):
        args = ['run','--pull','never','--name',name,'--runtime','runc','--network','none',
            '--read-only','--memory','64m','--memory-swap','64m','--pids-limit','32',
            '--cpuset-cpus','46','--cpus','1','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--log-driver','none','--env','NVIDIA_VISIBLE_DEVICES=void','--env','CUDA_VISIBLE_DEVICES=',
            '--env','PYTHONDONTWRITEBYTECODE=1','--mount',
            'type=volume,src='+VOLUME+',dst=/env'+(',readonly' if readonly else ''),
            '--entrypoint','/usr/bin/python3']
        if detached:args.append('-d')
        owned.append(('container',name))
        return call(args+[IMAGE,'-c',command])

    inspect = """import hashlib,json,os
from pathlib import Path
p=Path('/env/marker');v=os.statvfs('/env');s=p.stat()
assert v.f_blocks*v.f_frsize == 2**20
assert not list(Path('/dev').glob('nvidia*'))
assert Path('/sys/fs/cgroup/memory.max').read_text().strip() == str(64*2**20)
assert Path('/sys/fs/cgroup/memory.swap.max').read_text().strip() == '0'
print(json.dumps(dict(marker_SHA=hashlib.sha256(p.read_bytes()).hexdigest(),device=s.st_dev,
    inode=s.st_ino,quota_bytes=v.f_blocks*v.f_frsize,memory_max_bytes=64*2**20,swap_max_bytes=0)))
"""
    try:
        volumes = call(['volume','ls','--format','{{.Name}}']).stdout.splitlines()
        containers = call(['ps','-a','--format','{{.Names}}']).stdout.splitlines()
        assert VOLUME not in volumes and KEEPER not in containers and CONSUMER not in containers
        assert json.loads(call(['image','inspect',IMAGE]).stdout)[0]['Id'] == IMAGE
        owned.append(('volume',VOLUME))
        call(['volume','create','--driver','local','--opt','type=tmpfs','--opt','device=tmpfs',
            '--opt','o=size=1048576,mode=0700,nosuid,nodev,exec',VOLUME])
        container(KEEPER,"from pathlib import Path;import time;Path('/env/marker').write_bytes(b'shared-quota-v1');time.sleep(60)",detached=True)
        # Exec follows actual keeper startup; the loop is bounded within this call.
        wait = "from pathlib import Path;import time\nfor _ in range(100):\n if Path('/env/marker').exists():break\n time.sleep(.01)\nassert Path('/env/marker').exists()\n"
        a = json.loads(call(['exec',KEEPER,'/usr/bin/python3','-c',wait+inspect]).stdout)
        b = json.loads(container(CONSUMER,inspect,readonly=True).stdout)
        assert a == b
        call(['rm','-f',CONSUMER]);owned.remove(('container',CONSUMER))
        c = json.loads(call(['exec',KEEPER,'/usr/bin/python3','-c',inspect]).stdout)
        assert a == c
        bounded_write = """import errno
from pathlib import Path
try:
 with open('/env/bound','wb') as f:f.write(b'x'*(2*2**20));f.flush()
except OSError as e:assert e.errno == errno.ENOSPC
else:raise AssertionError('Shared tmpfs quota was not enforced')
finally:Path('/env/bound').unlink(missing_ok=True)
print('ENOSPC')
"""
        assert call(['exec',KEEPER,'/usr/bin/python3','-c',bounded_write]).stdout.strip() == 'ENOSPC'
        result.update(passed=True,shared_identity=a,consumer_removed_while_keeper_alive=True,
            actual_ENOSPC=True,volume=json.loads(call(['volume','inspect',VOLUME]).stdout)[0])
    except (AssertionError,RuntimeError,subprocess.TimeoutExpired,ValueError) as error:
        result['error'] = str(error) or type(error).__name__
    finally:
        cleanup = []
        cleanup_until = time.monotonic()+10
        for kind,name in reversed(owned):
            try:
                value=call((['rm','-f',name] if kind == 'container' else ['volume','rm',name]),check=False,cleanup=True)
                cleanup.append(dict(kind=kind,name=name,removed=value.returncode == 0))
            except (subprocess.TimeoutExpired,RuntimeError):cleanup.append(dict(kind=kind,name=name,removed=False))
        result.update(cleanup=cleanup,calls=calls,seconds=time.monotonic()-began,
            scope='Tiny named tmpfs sharing, lifetime and quota only; no install, ABI, model or training qualification.')
        result['passed'] &= all(row['removed'] for row in cleanup)
        with RECEIPT.open('x') as file:json.dump(result,file,indent=2);file.write('\n')
    return dict(passed=result['passed'],receipt=str(RECEIPT),seconds=result['seconds'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    print(json.dumps(probe() if parser.parse_args().run else dict(default_off=True,Docker_calls=0,GPU_calls=0)))
