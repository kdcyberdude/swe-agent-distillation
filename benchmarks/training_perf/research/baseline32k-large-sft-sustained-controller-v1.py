"""Exclusive six-GPU, owner/lease-aware 600s baseline capture. Default off."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'baseline32k-large-sft-sustained-worker-v1.py'
BUILD = HERE / 'baseline32k-pm20-collector-v1-build'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0}')
        return
    spec = importlib.util.spec_from_file_location('baseline_worker', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    plan = worker.admission(worker.AP)
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    control = output / 'pm_sync'
    control.mkdir()
    worker.write(output / 'config.json',dict(token=uuid.uuid4().hex))
    worker.write(control / 'config.json',dict(token=uuid.uuid4().hex))
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    from telemetry import Sampler
    descriptors = base.inherited_leases(base.LAB, plan['GPU_UUIDs'])
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone',
               '--nproc-per-node=6', '--', str(WORKER), '--run', '--plan',
               str(worker.AP), '--output', str(output)]
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['GPU_UUIDs']
                   and not os.environ.get('PYTORCH_ALLOC_CONF') and not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
                   'Exact frozen baseline allocation and allocator')
    cores = sorted(os.sched_getaffinity(0))
    worker.require(len(cores) == 26, '24 trainer plus2 collector/controller CPU cores')
    trainer_cores, collector_cores = cores[:24], cores[24:]
    os.sched_setaffinity(0, collector_cores)
    parent = os.getpid()

    def child(affinity):
        os.sched_setaffinity(0, affinity)
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(1)

    def terminate(signum, frame):
        raise InterruptedError('Baseline controller terminated: ' + str(signum))
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
    initial = base.sample(base.LAB)
    graphics = {i: {o['pid'] for o in initial['gpus'][i]['owners'] if o['type'] == 'G'} for i in range(6)}
    for i in range(6):
        base.owner_gate(initial, i, graphics[i], set())
    began = time.monotonic()
    sampler = Sampler(output / 'telemetry.csv', plan['GPU_UUIDs'])
    collectors, handles = {}, []
    reason, peak_rss, last_owner_poll = 'completed', 0, 0.
    trainer = None
    record = dict(owners_before=initial, collectors={}, collector_cores=collector_cores,
                  trainer_cores=trainer_cores, timing='Profiled600s baseline; counter overhead unmeasured')
    try:
        log = (output / 'torchrun.log').open('x')
        handles.append(log)
        trainer = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, preexec_fn=lambda: child(trainer_cores))
        worker.write(output / 'launch.json', dict(command=command, plan_sha256=worker.sha(worker.AP),
                     controller_pid=os.getpid(), pid=trainer.pid))
        released = False
        while True:
            worker.require(time.monotonic() - began < plan['cost']['controller_seconds'], 'Declared controller time bound')
            boots = [worker.read(p) for p in output.glob('rank*.boot.json')]
            native_pids = {b['pid'] for b in boots} | {trainer.pid}
            rss = 0
            for pid in native_pids:
                path = Path('/proc') / str(pid) / 'status'
                if path.exists():
                    rss += next((int(line.split()[1]) * 1024 for line in path.read_text().splitlines() if line.startswith('VmRSS:')), 0)
            peak_rss = max(rss, peak_rss)
            worker.require(rss <= 128 * 2**30, '128GiB conservative aggregate trainer RSS bound')
            ready = list(control.glob('rank*.ready.json'))
            if len(ready) == 6 and not collectors:
                for i in range(6):
                    capture = output / 'pm' / f'gpu{i}'
                    capture.mkdir(parents=True)
                    fds = (descriptors[str(base.LAB / 'lease.lock')],
                           descriptors[str(base.LAB / 'gpu-leases' / (plan['GPU_UUIDs'][i] + '.lock'))])
                    stdout, stderr = (capture / 'capture.jsonl').open('x'), (capture / 'capture.stderr').open('x')
                    handles.extend([stdout, stderr])
                    collect = [str(BUILD / 'baseline32k-pm20-collector-v1'), '--collect',
                               'gb202' if i in (0, 1, 5) else 'ad102', str(i), *map(str, fds),
                               ','.join(map(str, sorted(graphics[i] | native_pids))), '1280', str(capture)]
                    env = dict(environment, CUDA_VISIBLE_DEVICES=plan['GPU_UUIDs'][i],
                               LD_LIBRARY_PATH=str(BUILD) + ':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64')
                    collectors[i] = subprocess.Popen(collect, env=env, stdout=stdout, stderr=stderr,
                        pass_fds=fds, start_new_session=True, preexec_fn=lambda: child(collector_cores))
                    record['collectors'][str(i)] = dict(pid=collectors[i].pid, command=collect)
            if collectors and not released:
                all_ready = True
                for i, process in collectors.items():
                    worker.require(process.poll() is None, 'Collector failed during paused setup')
                    rows = base.read_rows(output / 'pm' / f'gpu{i}/capture.jsonl')
                    all_ready = all_ready and any(r['type'] == 'ready' for r in rows)
                if all_ready:
                    token = worker.read(control / 'config.json')['token']
                    base.write(control / 'release.json', dict(token=token, status='ready'))
                    released = True
            if released:
                for process in collectors.values():
                    worker.require(process.poll() in (None, 0), 'Collector failed while recording baseline')
                if time.monotonic() - last_owner_poll >= 1:
                    snapshot = base.sample(base.LAB)
                    for i in range(6):
                        base.owner_gate(snapshot, i, graphics[i], native_pids, collectors[i].pid)
                    with (output / 'owners.jsonl').open('a') as owner_log:
                        owner_log.write(json.dumps(dict(monotonic_seconds=time.monotonic(), snapshot=snapshot))+'\n')
                    record['owners_latest'] = snapshot
                    last_owner_poll = time.monotonic()
            if (output / 'result.json').exists() and not record.get('collector_stop_sent'):
                for process in collectors.values():
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                record['collector_stop_sent'] = True
            if trainer.poll() is not None:
                worker.require(trainer.returncode == 0 and released, 'Trainer failed before600s completion')
                break
            time.sleep(.2)
        for process in collectors.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in collectors.values():
            process.wait(timeout=60)
            worker.require(process.returncode == 0, 'Counter finalization failed')
        results = [worker.read(output / f'rank{i}.json') for i in range(6)]
        count = [len(r['rows']) - 1 for r in results]
        worker.require(len(set(count)) == 1 and count[0] >= 2, 'Matching genuine continuous updates')
        for result in results:
            rows = result['rows']
            worker.require(rows[-1]['optimizer_step'] == count[0]
                           and rows[-1]['stop_monotonic_seconds'] - rows[1]['start_monotonic_seconds'] >= 600,
                           '600 productive seconds and real Adam update count on each rank')
        record.update(passed=True, updates=count[0], numerical_qualified=False, training_quality_qualified=False,
                      bandwidth_readout_qualified=False)
    except BaseException as error:
        reason = type(error).__name__ + ': ' + str(error)
        record.update(passed=False, error=reason)
        raise
    finally:
        for process in [*collectors.values(), trainer]:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        sampler.close()
        for handle in handles:
            handle.close()
        record.update(reason=reason, trainer_exit_code=trainer.returncode if trainer else None,
                      collector_exit_codes={str(i): p.returncode for i, p in collectors.items()},
                      peak_aggregate_trainer_rss_bytes=peak_rss, seconds=time.monotonic()-began)
        worker.write(output / 'summary.json', record)


if __name__ == '__main__':
    main()
