"""Default-off queued controller for the original complete-K6 learner stage."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'
WORKER = HERE / 'baseline32k-large-grpo-cycle-worker-v4.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"dispatch":false}')
        return
    spec = importlib.util.spec_from_file_location('native_group_worker', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    plan = worker.admission(worker.AP)
    worker.require(args.output is not None, 'Queue-owned output required')
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    token = uuid.uuid4().hex
    worker.write(output / 'config.json', {'token': token, 'controller_pid': os.getpid()})
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone',
               '--nproc-per-node=6', '--', str(WORKER), '--run', '--plan',
               str(worker.AP), '--output', str(output)]
    environment = os.environ.copy()
    worker.require(environment.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['GPU_UUIDs'],
                   'Queue must own the exact six GPU UUIDs')
    worker.require(not environment.get('PYTORCH_ALLOC_CONF') and
                   not environment.get('PYTORCH_CUDA_ALLOC_CONF'), 'Default allocator required')
    environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    began = time.monotonic()
    controller_pid = os.getpid()
    cores = sorted(os.sched_getaffinity(0))
    worker.require(len(cores) == 26, 'Actual24CPU learner plus2CPU passive observation roles')
    outer_as = resource.getrlimit(resource.RLIMIT_AS)
    worker.require(all(value == resource.RLIM_INFINITY or value >= 32*2**30 for value in outer_as),
                   'Passive CUDA observers require the uncapped leased controller address space')
    sys_path = str(HERE.parent)
    import sys
    sys.path.insert(0, str(HERE)); sys.path.insert(0, sys_path)
    import e2b_actor_density_v1 as owner
    from e2b_owner_snapshot_v2 import process_identity
    fds = owner.inherited_leases(list(range(6)))
    fd_paths = {os.readlink('/proc/self/fd/' + str(fd)): fd for fd in fds}
    descriptors = {'global': fd_paths[str(owner.LAB / 'lease.lock')],
        **{u: fd_paths[str(owner.LAB / 'gpu-leases' / (u + '.lock'))] for u in plan['GPU_UUIDs']}}
    baseline = owner.sample(owner.LAB); graphics = {}
    for gpu in range(6):
        for row in baseline['gpus'][gpu]['owners']:
            worker.require(row['type'] == 'G', 'No inherited foreign CUDA owners before learner')
            graphics[row['pid']] = process_identity(row['pid'])
    worker.write(output / 'initial-owner-snapshot.json', dict(snapshot=baseline, declared_graphics=graphics))
    observer_processes, observer_logs = [], []
    def gate(records):
        allowed = set(owner.tree(os.getpid())) | {os.getpid()}
        for pid, identity in graphics.items():
            worker.require(process_identity(pid) == identity, 'Declared graphics identity changed')
            allowed.add(pid)
        for row in records:
            fields = (Path('/proc') / str(row['pid']) / 'stat').read_text().rsplit(')', 1)[1].split()
            worker.require(int(fields[19]) == row['proc_start_ticks'] and int(fields[1]) == process.pid
                and row['token'] == token, 'Actual six rank PID/start/torchrun/token witness')
            allowed.add(row['pid'])
        return allowed
    def observer_spawn(command, cpus, label, env, *, pass_fds):
        path = output / (label + '.log'); log = path.open('x'); observer_logs.append(log)
        def child():
            worker.require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
                and os.getppid() == controller_pid, 'Exact passive observer parent death')
            os.sched_setaffinity(0, set(cpus))
        observed = subprocess.Popen(command, env={**environment, **env}, stdout=log, stderr=subprocess.STDOUT,
            pass_fds=pass_fds, start_new_session=True, preexec_fn=child)
        observer_processes.append(observed)
        return observed, path
    counter_module = worker.load(HERE / 'baseline32k-large-grpo-cycle-counters-v2.py', 'original_real_learner_counters')
    counters = counter_module.create(output, plan['GPU_UUIDs'], descriptors, observer_spawn, gate,
        CPU_cores=cores[24:26], max_seconds=3300, enabled=True)
    from telemetry import Sampler
    os.sched_setaffinity(0, {cores[25]})
    sampler = Sampler(output / 'telemetry.csv', plan['GPU_UUIDs'])
    os.sched_setaffinity(0, set(cores))
    def terminate(signum, frame):
        raise InterruptedError('Queue terminated native controller: ' + str(signum))
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    def parent_death():
        worker.require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
                       and os.getppid() == controller_pid, 'Exact bounded torchrun parent death')
        os.sched_setaffinity(0, set(cores[:24]))
    with (output / 'torchrun.log').open('x') as log:
        process = subprocess.Popen(command, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=parent_death)
        worker.write(output / 'launch.json', dict(command=command, plan_sha256=worker.sha(worker.AP),
                     controller_pid=os.getpid(), pid=process.pid))
        reason = 'completed'
        try:
            # Every worker closes admission and blocks before any CUDA import.
            deadline = time.monotonic() + 120
            records = None
            while time.monotonic() < deadline:
                worker.require(process.poll() is None, 'Learner rank startup failed before counter barrier')
                try:
                    actual = [worker.read(output / f'rank{i}.boot.json') for i in range(6)]
                    leases = [worker.read(output / f'rank{i}.leases.json') for i in range(6)]
                except (FileNotFoundError, json.JSONDecodeError):
                    time.sleep(.05)
                    continue
                records = actual
                break
            worker.require(records is not None and len(leases) == 6,
                           'All six actual rank admissions must close before observer launch')
            ready = counters.start_phase('learner-audit-update-export-reload', records)
            worker.write(output / 'actual-six-rank-counter-ready.closed.json', dict(counter_ready=True, token=token,
                root_controller_pid=controller_pid, actual_worker_identities=records, actual_counter_ready=ready))
            os.link(output / 'actual-six-rank-counter-ready.closed.json', output / 'actual-six-rank-counter-ready.json')
            while process.poll() is None:
                if time.monotonic() - began >= plan['cost']['controller_seconds']:
                    reason = 'timeout'
                    break
                # Aggregate RSS includes shared mmap pages conservatively.
                rss = 0
                for boot in output.glob('rank*.boot.json'):
                    record = worker.read(boot)
                    status = Path('/proc') / str(record['pid']) / 'status'
                    if status.exists():
                        for line in status.read_text().splitlines():
                            if line.startswith('VmRSS:'):
                                rss += int(line.split()[1]) * 1024
                if rss > plan['cost']['host_max_ram_gib'] * 2**30:
                    reason = 'host_RSS_limit'
                    break
                time.sleep(.2)
        finally:
            counter_error = None
            try:
                counters.close()
            except BaseException as error:
                counter_error = str(error)
            sampler.close()
            for observer in observer_processes:
                if observer.poll() is None:
                    os.killpg(observer.pid, signal.SIGKILL); observer.wait(timeout=10)
            for observer_log in observer_logs:
                observer_log.close()
            if counter_error is not None and reason == 'completed':
                reason = 'counter_failure: ' + counter_error
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    results = [worker.read(output / f'rank{i}.result.json')
               for i in range(6) if (output / f'rank{i}.result.json').exists()]
    passed = reason == 'completed' and process.returncode == 0 and len(results) == 6
    worker.write(output / 'summary.json', dict(passed=passed, reason=reason,
                 exit_code=process.returncode, completed_ranks=len(results),
                 learner_stage_completed=passed, actual_six_rank_counter_barrier=True,
                 outer_RLIMIT_AS=outer_as,
                 physical_bandwidth_scope='All six exclusively leased cards across real learner audit/update/export/reload. Passive counter startup and interval-edge bytes remain unknown.',
                 board_scope='All six exclusively leased cards across actual learner stage wall time.', learner_optimizer_steps=max((row['optimizer_steps'] for row in results), default=0), numerical_qualified=False, quality_qualified=False, complete_cycle_qualified=False))
    worker.require(passed, 'Original complete-K6 learner stage did not close on all six ranks')


if __name__ == '__main__':
    main()
