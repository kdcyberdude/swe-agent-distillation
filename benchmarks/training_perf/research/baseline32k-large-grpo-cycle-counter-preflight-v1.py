"""Actual leased counter startup screen; no actor, episode or learner work."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREP = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-PREP-v1.json'
AP = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-admitted-v1.json'


def run(output, plan_path):
    import e2b_actor_density_v1 as owner
    from e2b_owner_snapshot_v2 import process_identity
    plan, prep = json.loads(plan_path.read_text()), json.loads(PREP.read_text())
    owner.require(plan_path == AP and prep['default_off'] is True
        and set(plan) == set(prep) | {'root_source_admission'}
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and all(plan[key] == value for key, value in prep.items()
                if key not in ('default_off', 'dispatch_allowed', 'source_sha256')),
        'Exact root-held counter-only admission')
    review = plan['root_source_admission']
    owner.require(set(review) == {'path', 'sha256'} and owner.sha(review['path']) == review['sha256'],
                  'Actual root source review required')
    owner.require(all(plan['source_sha256'].get(path) == digest
        for path, digest in prep['source_sha256'].items()), 'Prepared source closure preserved')
    output = output.resolve()
    queued = json.loads((output.parent / 'job.json').read_text())
    deadline = time.monotonic() + 3
    while not (output.parent / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    launch = json.loads((output.parent / 'launch.json').read_text())
    sources = {**plan['source_sha256'], str(AP): owner.sha(AP)}
    owner.require(queued['gpus'] == launch['gpus'] == list(range(6))
        and launch['pid'] == os.getpid()
        and launch['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and launch['job_sha256'] == owner.sha(output.parent / 'job.json')
        and queued['source_sha256'] == launch['source_sha256'] == sources
        and queued['command'] == plan['command'] and queued['timeout_seconds'] == 480
        and queued['cpu_threads'] == 2 and queued['max_ram_gib'] == 4
        and queued['max_gpu_memory_mib'] == {str(i): 2048 for i in range(6)}
        and queued['environment'] == {} and queued['kind'] == 'diagnostic'
        and queued['diagnostic_timing'] is True and queued['root_authorized_once'] is True
        and queued['dispatch_allowed'] is True, 'Actual queued six-card counter owner/resource witness')
    for path, digest in sources.items():
        owner.require(owner.sha(path) == digest, 'Actual admitted source changed: ' + path)
    owner.require(os.environ['CUDA_VISIBLE_DEVICES'].split(',') == list(owner.UUIDS[:6]),
                  'Actual six-card UUID environment, excluding GPU6')
    outer_as = resource.getrlimit(resource.RLIMIT_AS)
    owner.require(all(value == resource.RLIM_INFINITY or value >= 32*2**30 for value in outer_as),
                  'Actual observer parent must be outside the original collector4GiB AS limit')
    fds = owner.inherited_leases(list(range(6)))
    descriptors = {os.readlink('/proc/self/fd/' + str(fd)): fd for fd in fds}
    descriptors = {'global': descriptors[str(owner.LAB / 'lease.lock')],
        **{uuid: descriptors[str(owner.LAB / 'gpu-leases' / (uuid + '.lock'))] for uuid in owner.UUIDS[:6]}}
    cores = sorted(os.sched_getaffinity(0))
    owner.require(len(cores) == 2, 'Actual two-CPU passive observer allocation')
    output.mkdir(mode=0o700)
    baseline = owner.sample(owner.LAB)
    graphics = {}
    for gpu in range(6):
        for row in baseline['gpus'][gpu]['owners']:
            owner.require(row['type'] == 'G', 'Counter-only screen cannot inherit foreign compute owners')
            graphics[row['pid']] = process_identity(row['pid'])
    owner.write(output / 'initial-owner-snapshot.json', dict(snapshot=baseline, declared_graphics=graphics))

    def ownership_gate(records):
        owner.require(records == [], 'This screen has no actor or learner worker owners')
        allowed = set(owner.tree(os.getpid())) | {os.getpid()}
        for pid, identity in graphics.items():
            owner.require(process_identity(pid) == identity, 'Declared graphics owner identity changed')
            allowed.add(pid)
        return allowed

    processes, logs = [], []
    def spawn(command, cpus, label, environment, *, pass_fds):
        path = output / (label + '.log')
        log = path.open('x'); logs.append(log)
        parent = os.getpid()
        def child():
            owner.require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
                and os.getppid() == parent, 'Counter exact parent-death binding')
            os.sched_setaffinity(0, set(cpus))
        process = subprocess.Popen(command, env={**os.environ, **environment}, stdout=log,
            stderr=subprocess.STDOUT, pass_fds=pass_fds, start_new_session=True, preexec_fn=child)
        processes.append(process)
        return process, path

    path = HERE / 'baseline32k-large-grpo-cycle-counters-v2.py'
    spec = importlib.util.spec_from_file_location('actual_counter_preflight', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    counters = module.create(output, list(owner.UUIDS[:6]), descriptors, spawn, ownership_gate,
        CPU_cores=cores, max_seconds=3300, enabled=True)
    began = time.monotonic(); error = None; cleanup_errors = []; ready = None
    try:
        ready = counters.start_phase('actual-uncapped-parent-preflight', [])
        sampling_began = time.monotonic()
        while time.monotonic()-sampling_began < 10:
            ownership_gate([])
            owner.require(all(process.poll() is None for process in processes), 'Counter ended before10s screen')
            time.sleep(.1)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        try:
            counters.close()
        except BaseException as exc:
            cleanup_errors.append(str(exc))
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=10)
        for log in logs:
            log.close()
        owner.write(output / 'result.json', dict(
            schema='baseline32k_large_grpo_actual_counter_only_preflight_v1', error=error,
            cleanup_errors=cleanup_errors, all_six_actual_counters_ready=ready is not None,
            preflight_passed=error is None and not cleanup_errors,
            wall_seconds=time.monotonic()-began, outer_RLIMIT_AS=outer_as,
            actual_uncapped_parent_counter_startup_succeeded=error is None and not cleanup_errors,
            isolated_AS_causal_comparison_performed=False,
            configured_counter_cap_seconds=3300, sampling_screen_seconds=10,
            actual_counter_PIDs=[process.pid for process in processes],
            actual_exclusive_reservation=list(range(6)), GPU6_excluded=True,
            optimizer_steps=0, complete_cycles=0, training_performance_qualified=False,
            scope='Counter process startup, single-UUID binding and passive10s capture only. No actor, Docker, episode, learner or training comparison. Original collector4GiB hard AS and CPP1GiB RSS caps remain unchanged.'))
    owner.require(error is None and not cleanup_errors, 'Actual counter-only startup preflight failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if args.run:
        sys.path.insert(0, str(HERE)); run(args.output, args.plan.resolve())
    else:
        print('{"default_off":true,"GPU_Docker_counter_processes":0,"training_performance_qualified":false}')
