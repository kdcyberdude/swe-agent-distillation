"""Bounded queue-owned Unsloth functional GRPO consumer; default off."""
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
PREP = HERE / 'baseline32k-unsloth-GRPO-functional-PREP-v2.json'
KEEPER = 'gemma-swe-unsloth-cpu-reference-v1'
NAME = 'gemma-swe-unsloth-grpo-functional-v2'
OWNER = 'baseline32k-unsloth-GRPO-functional-v2'


def run(output):
    began = time.monotonic()
    deadline = began + 590
    output.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, started_UTC=datetime.now(timezone.utc).isoformat(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  calls=[], model_dataset_download_bytes=0, GRPO_performance_quality_qualified=False)
    cid = None
    process = None

    def call(argv, limit=5):
        item = subprocess.run(argv, capture_output=True, text=True,
                              timeout=max(.01, min(limit, deadline - time.monotonic())))
        assert len(item.stdout.encode()) + len(item.stderr.encode()) <= 128*2**20
        result['calls'].append(dict(argv=argv, exit_code=item.returncode,
                                    stdout=item.stdout, stderr=item.stderr))
        assert item.returncode == 0, item.stderr[:4096]
        return item.stdout

    def stop(signum, *_):
        raise InterruptedError('Owned consumer interrupted: ' + str(signum))

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        plan = json.loads(PREP.read_text())
        assert plan['default_off'] and not plan['dispatch_allowed']
        for name, digest in plan['source_sha256'].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
        runtime = plan['root_only_runtime']
        assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 6
        inspected = json.loads(call(['docker', 'inspect', KEEPER]))[0]
        keeper_receipt = json.loads((HERE / 'baseline32k-unsloth-persistent-runtime-v1.json').read_text())
        assert inspected['Id'] == keeper_receipt['container_id'] and inspected['State']['Running']
        assert inspected['HostConfig']['Memory'] == inspected['HostConfig']['MemorySwap'] == 16 * 2**30
        assert not inspected['HostConfig'].get('DeviceRequests') and not inspected['HostConfig'].get('Devices')
        assert sorted(inspected['Mounts'], key=lambda x: x['Destination']) == sorted(keeper_receipt['mounts'], key=lambda x: x['Destination'])
        patch = json.loads((HERE / 'baseline32k-unsloth-TRL028-import-compat-actual-v2.json').read_text())
        assert patch['passed'] and patch['inside_receipt']['passed']
        pinned_patch = patch['inside_receipt']
        actual_hash = call(['docker', 'exec', KEEPER, '/usr/bin/python3', '-c',
                            'from pathlib import Path;import hashlib;print(hashlib.sha256(Path(' +
                            repr(pinned_patch['target']) + ').read_bytes()).hexdigest())']).strip()
        assert actual_hash == pinned_patch['patched_sha256']
        result['isolated_TRL_source_patch'] = pinned_patch
        assert NAME not in call(['docker', 'ps', '-a', '--format', '{{.Names}}']).splitlines()
        call(['docker', 'exec', KEEPER, '/usr/bin/python3', '-c',
              "from pathlib import Path;p=Path('/env/receipts/GRPO-functional-v2-work');"
              "assert not p.exists();p.mkdir();assert not Path('/env/receipts/GRPO-functional-v2.json').exists()"])
        command = ['docker', 'create', '--name', NAME, '--label', 'gemma-swe.unsloth-owner=' + OWNER,
                   '--pull', 'never', '--runtime', 'runc', '--gpus', 'device=' + runtime['GPU_UUID'],
                   '--network', 'none', '--read-only', '--memory', '48g', '--memory-swap', '48g',
                   '--cpuset-cpus', '44', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
                   '--log-driver', 'none', '--tmpfs', '/tmp:size=134217728,nosuid,nodev',
                   '--mount', 'type=volume,source=' + runtime['shared_volume'] + ',target=/env',
                   '--mount', 'type=bind,source=' + plan['worker']['path'] + ',target=/input/functional.py,readonly',
                   '--workdir', runtime['working_directory']]
        for key, value in runtime['environment'].items():
            command += ['-e', key + '=' + value]
        for mount in runtime['read_only_model_mounts']:
            host = Path(mount['host_path'])
            assert host.exists() and host.is_absolute()
            command += ['--mount', 'type=bind,source=' + str(host) + ',target=' + mount['container_path'] + ',readonly']
        command += ['-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility', inspected['Image'],
                    '/usr/bin/timeout', '--signal=TERM', '--kill-after=5s', '540s',
                    '/env/venv/bin/python', '-B', '/input/functional.py', '--inside']
        cid = call(command, 10).strip()
        assert len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
        result['owned_container_id'] = cid
        actual = json.loads(call(['docker', 'inspect', cid]))[0]
        assert actual['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
        assert actual['HostConfig']['Memory'] == actual['HostConfig']['MemorySwap'] == 48 * 2**30
        assert actual['HostConfig']['CpusetCpus'] == '44'
        result['device_requests'] = actual['HostConfig']['DeviceRequests']
        process = subprocess.Popen(['docker', 'start', '-a', cid], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
        stdout, stderr = process.communicate(timeout=max(.01, min(570, deadline - time.monotonic() - 10)))
        assert len(stdout) + len(stderr) <= 128*2**20
        result.update(exit_code=process.returncode, stdout=stdout.decode(errors='replace'),
                      stderr=stderr.decode(errors='replace'))
        result['container_state'] = json.loads(call(['docker', 'inspect', cid]))[0]['State']
        captured = call(['docker', 'exec', KEEPER, '/usr/bin/python3', '-c',
                         "from pathlib import Path;import sys;r=Path('/env/receipts/GRPO-functional-v2.json').read_bytes();"
                         "assert len(r)<=16*2**20;sys.stdout.buffer.write(r)"])
        result['inside_receipt'] = json.loads(captured)
        result['inside_receipt_sha256'] = hashlib.sha256(captured.encode()).hexdigest()
        footprint = call(['docker', 'exec', KEEPER, '/usr/bin/python3', '-c',
                          "from pathlib import Path;print(sum(p.stat().st_size for p in "
                          "Path('/env/receipts/GRPO-functional-v2-work').rglob('*') if p.is_file() and not p.is_symlink()))"])
        result['observed_new_cache_bytes'] = int(footprint)
        result['cache_limit_scope'] = 'Post-run owned regular-file check excluding read-only model symlinks, inside shared hard 12GiB quota; not a per-directory hard quota.'
        result['passed'] = (process.returncode == 0 and not result['container_state']['Running']
                            and result['container_state']['ExitCode'] == 0
                            and result['inside_receipt']['closed'] and result['inside_receipt']['passed']
                            and int(footprint) <= runtime['new_cache_budget_bytes'])
    except BaseException as error:
        result['error'] = type(error).__name__ + ': ' + str(error)[:4096]
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            try:
                process.wait(timeout=2)
            except BaseException as error:
                result['process_cleanup_error'] = type(error).__name__ + ': ' + str(error)[:4096]
                result['passed'] = False
        if cid is not None:
            try:
                owned = json.loads(call(['docker', 'inspect', cid]))[0]
                assert owned['Config']['Labels']['gemma-swe.unsloth-owner'] == OWNER
                call(['docker', 'rm', '-f', cid], 5)
                result['owned_consumer_removed'] = True
            except BaseException as error:
                result['cleanup_error'] = type(error).__name__ + ': ' + str(error)[:4096]
                result['passed'] = False
        result.update(seconds=time.monotonic() - began, closed_UTC=datetime.now(timezone.utc).isoformat())
        (output / 'functional-controller.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=result['passed'], output=str(output), seconds=result['seconds'])))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(run(args.output))
    print('{"default_off":true,"Docker_GPU_calls":0}')
