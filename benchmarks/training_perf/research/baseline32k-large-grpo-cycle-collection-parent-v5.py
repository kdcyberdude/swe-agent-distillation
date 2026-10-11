"""Original fresh TRAIN8 collector under an actual exclusive six-card queue lease.

The four-card collector's job record is an explicit subphase projection of the
real six-card job. This phase earns outcomes and counters, never a full cycle.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'baseline32k-large-grpo-cycle-collection-PREP-v5.json'
AP = HERE / 'baseline32k-large-grpo-cycle-collection-admitted-v5.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(output, plan_path):
    import e2b_actor_density_v1 as owner
    from e2b_owner_snapshot_v2 import process_identity
    plan, prep = json.loads(plan_path.read_text()), json.loads(PREP.read_text())
    owner.require(plan_path == AP and prep['default_off'] is True
        and set(plan) == set(prep) | {'root_source_admission'}
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and all(plan[key] == value for key, value in prep.items()
                if key not in ('default_off', 'dispatch_allowed', 'source_sha256')),
        'Exact root-held original collector projection admission')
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
    expected_sources = {**plan['source_sha256'], str(AP): owner.sha(AP)}
    owner.require(queued['gpus'] == launch['gpus'] == list(range(6))
        and launch['pid'] == os.getpid() and launch['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and launch['job_sha256'] == owner.sha(output.parent / 'job.json')
        and queued['source_sha256'] == launch['source_sha256'] == expected_sources
        and queued['command'] == plan['command'] and queued['timeout_seconds'] == 3600
        and queued['cpu_threads'] == 26 and queued['max_ram_gib'] == 152
        and queued['max_gpu_memory_mib'] == plan['max_gpu_memory_mib']
        and queued['environment'] == {} and queued['kind'] == 'diagnostic'
        and queued['diagnostic_timing'] is True and queued['root_authorized_once'] is True
        and queued['dispatch_allowed'] is True, 'Actual queued six-card source/resource/owner witness')
    for path, digest in expected_sources.items():
        owner.require(owner.sha(path) == digest, 'Actual admitted source changed: ' + path)
    owner.require(os.environ['CUDA_VISIBLE_DEVICES'].split(',') == list(owner.UUIDS[:6]),
                  'Actual six-card UUID environment, excluding GPU6')
    fds = owner.inherited_leases(list(range(6)))
    descriptors = {os.readlink('/proc/self/fd/' + str(fd)): fd for fd in fds}
    descriptors = {'global': descriptors[str(owner.LAB / 'lease.lock')],
        **{uuid: descriptors[str(owner.LAB / 'gpu-leases' / (uuid + '.lock'))] for uuid in owner.UUIDS[:6]}}
    cores = sorted(os.sched_getaffinity(0))
    owner.require(len(cores) == 26, 'Actual26CPU outer allocation required')
    outer_as = resource.getrlimit(resource.RLIMIT_AS)
    owner.require(all(value == resource.RLIM_INFINITY or value >= 32*2**30 for value in outer_as),
                  'Outer GPU observer parent must not inherit the original collector4GiB AS limit')
    output.mkdir(mode=0o700)
    baseline = owner.sample(owner.LAB)
    graphics = {}
    for gpu in range(6):
        for row in baseline['gpus'][gpu]['owners']:
            owner.require(row['type'] == 'G', 'Fresh collector phase cannot inherit foreign compute owners')
            graphics[row['pid']] = process_identity(row['pid'])
    owner.write(output / 'initial-owner-snapshot.json', dict(snapshot=baseline, declared_graphics=graphics))
    actor_plan = Path(plan['original_collector_admitted_plan']['path'])
    owner.require(owner.sha(actor_plan) == plan['original_collector_admitted_plan']['sha256'],
                  'Actual original collector AP required')
    worker = __import__('baseline32k-large-grpo-cycle-task8-supervisor_v2-v4')
    namespace = worker.prepared(plan['epoch_index'])
    actor = json.loads(actor_plan.read_text())
    projection = output / 'collection-phase'
    projection.mkdir(mode=0o700)
    # Preserve every original collector admission field and real source pin.
    projected = dict(queued, gpus=[2, 3, 4, 5], cpu_threads=21, max_ram_gib=144,
        max_gpu_memory_mib={'2': 23000, '3': 23000, '4': 23000, '5': 30000},
        command=['/usr/bin/python3', str(Path(worker.__file__)), '--run', '--plan', str(actor_plan), '--output', '{output}'],
        source_sha256={**actor['source_sha256'], str(actor_plan): owner.sha(actor_plan)})
    owner.write(projection / 'job.json', projected)
    owner.write(projection / 'parent-projection.json', dict(
        schema='actual_queued_parent_original_collector_projection_v1', independently_queued=False,
        actual_parent_job=dict(path=str(output.parent / 'job.json'), sha256=owner.sha(output.parent / 'job.json')),
        actual_parent_launch=dict(path=str(output.parent / 'launch.json'), sha256=owner.sha(output.parent / 'launch.json')),
        actual_exclusive_reservation=list(range(6)), original_actor_allocation=[5],
        original_summary_allocation=[2, 3, 4], idle_reserved_GPUs=[0, 1],
        actual_inherited_descriptors=descriptors, projected_job_sha256=owner.sha(projection / 'job.json')))
    processes, logs = [], []
    p, _ = namespace['support']()

    def ownership_gate(records):
        allowed = set(owner.tree(os.getpid())) | {os.getpid()}
        for pid, identity in graphics.items():
            owner.require(process_identity(pid) == identity, 'Declared graphics owner identity changed')
            allowed.add(pid)
        for role in records:
            original_owner = role['original_service_owner']
            current = p.identity(p.Ops(), original_owner['unit'], original_owner['allowed_cmdlines'],
                                 invocation=original_owner['invocation_id'])
            owner.require(current['main_pid'] == original_owner['main_pid']
                and current['main_start_ticks'] == original_owner['main_start_ticks']
                and current['control_group'] == original_owner['control_group'], 'Current immutable service owner changed')
            members = p.Ops().cgroup_pids(current['control_group'])
            for row in role['workers']:
                fields = (Path('/proc') / str(row['pid']) / 'stat').read_text().rsplit(')', 1)[1].split()
                owner.require(row['pid'] in members and int(fields[19]) == row['start_ticks'],
                              'Actual resident worker PID/start/cgroup changed')
            allowed.update(members)
        return allowed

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

    counters = load(HERE / 'baseline32k-large-grpo-cycle-counters-v2.py', 'large_phase_counters').create(
        output, list(owner.UUIDS[:6]), descriptors, spawn, ownership_gate,
        CPU_cores=cores[21:23], max_seconds=3300, enabled=True)
    phases = []
    sys.path.insert(0, str(HERE.parent))
    # The original system interpreter supplies real pidfd operations.
    # Import only the pinned pure-Python NVML binding from the benchmark env.
    if importlib.util.find_spec("pynvml") is None:
        spec = importlib.util.spec_from_file_location("pynvml",
            ROOT / "benchmarks/.venv/lib/python3.12/site-packages/pynvml.py")
        nvml_module = importlib.util.module_from_spec(spec)
        sys.modules["pynvml"] = nvml_module
        spec.loader.exec_module(nvml_module)
    from telemetry import Sampler
    # The board observer has its own inherited CPU role, outside the original21.
    os.sched_setaffinity(0, {cores[25]})
    sampler = Sampler(output / 'telemetry.csv', list(owner.UUIDS[:6]))
    began = time.monotonic(); error = None; cleanup_errors = []
    handoff = output / 'actual-collector-handoff'
    handoff.mkdir(mode=0o700)
    token = uuid.uuid4().hex
    owner.write(handoff / 'config.json', dict(token=token, parent_pid=os.getpid()))
    original_command = [part.replace('{output}', str(projection / 'worker')) for part in projected['command']]
    child_environment = {**os.environ, 'BASELINE32K_LARGE_PARENT_HANDOFF': str(handoff),
        'BASELINE32K_LARGE_PARENT_TOKEN': token}
    collector = None
    try:
        root_pid = os.getpid()
        def collector_caps():
            owner.require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
                and os.getppid() == root_pid, 'Actual collector queue-parent death binding')
            os.sched_setaffinity(0, set(cores[:21]))
        with (output / 'original-collector.log').open('x') as collector_log:
            collector = subprocess.Popen(original_command, env=child_environment, stdout=collector_log,
                stderr=subprocess.STDOUT, pass_fds=fds, start_new_session=True, preexec_fn=collector_caps)
            identity = process_identity(collector.pid)
            owner.write(handoff / 'actual-child.json', dict(command=original_command, pid=collector.pid,
                current_identity=identity, actual_root_parent_pid=root_pid,
                inherited_lease_descriptors=fds, original_CPU_cores=cores[:21],
                original_hard_RLIMIT_AS_bytes=4*2**30,
                outer_RLIMIT_AS=outer_as))
            counter_started = False
            while collector.poll() is None:
                if time.monotonic()-began > 3550:
                    raise TimeoutError('Actual original collector hard envelope3550 exceeded')
                request_path = handoff / 'request.json'
                if request_path.exists() and not counter_started:
                    # The original child publishes its small request after full
                    # service validation; wait for that single write to close.
                    try:
                        request = json.loads(request_path.read_text())
                    except json.JSONDecodeError:
                        time.sleep(.05)
                        continue
                    owner.require(request['token'] == token and request['actual_collector_pid'] == collector.pid
                        and request['actual_collector_start_ticks'] == identity['start_ticks']
                        and request['actual_parent_pid'] == os.getpid()
                        and request['actual_collector_source'] == worker.__file__
                        and request['RLIMIT_AS'] == [4*2**30, 4*2**30]
                        and process_identity(collector.pid) == identity,
                        'Actual original child PID/start/source/4GiB resource binding required')
                    value = request['actual_service_binding']
                    ready = counters.start_phase('acting-and-summary', [value[name] for name in ('acting', 'summary')])
                    owner.write(output / 'actual-service-counter-binding.json', dict(binding=value, ready=ready,
                        actual_collector=request, outer_RLIMIT_AS=outer_as))
                    owner.write(handoff / 'ready.closed.json', dict(counter_ready=True, token=token,
                        actual_collector_pid=collector.pid, actual_collector_start_ticks=identity['start_ticks'],
                        actual_counter_ready=ready))
                    os.link(handoff / 'ready.closed.json', handoff / 'ready.json')
                    counter_started = True
                    phases.append(dict(phase='actual_original_episodes', start_monotonic_seconds=time.monotonic(),
                                       UTC=datetime.now(timezone.utc).isoformat()))
                time.sleep(.05)
            owner.require(collector.returncode == 0, 'Actual original collector child failed; retain its outputs')
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if collector is not None and collector.poll() is None:
            os.killpg(collector.pid, signal.SIGTERM)
            try:
                collector.wait(timeout=min(120, max(1, 3590-(time.monotonic()-began))))
            except subprocess.TimeoutExpired:
                os.killpg(collector.pid, signal.SIGKILL); collector.wait(timeout=10)
        try:
            counters.close()
        except BaseException as exc:
            cleanup_errors.append(str(exc))
        sampler.close()
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        for log in logs:
            log.close()
        owner.write(output / 'result.json', dict(
            schema='baseline32k_large_grpo_original_collection_phase_v1', error=error,
            cleanup_errors=cleanup_errors, collection_phase_completed=error is None and not cleanup_errors,
            wall_seconds=time.monotonic()-began, phases=phases,
            actual_exclusive_reservation=list(range(6)), actual_actor=[5], actual_summary=[2, 3, 4],
            original_result_path=str(projection / 'worker/result.json'),
            actual_collector_child_pid=None if collector is None else collector.pid,
            original_collector_RLIMIT_AS_bytes=4*2**30,
            observer_address_space_scope='Passive counters are direct outer-parent children, outside the original collector4GiB AS limit; original CPP1GiB RSS and all existing observer gates remain unchanged.',
            optimizer_steps=0, complete_cycles=0, complete_cycle_qualified=False,
            numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
            board_telemetry_scope='All six exclusively reserved cards, including original service startup, actual episodes and owned cleanup.',
            physical_counter_scope='All six cards during actual episode phase. Startup, full-prefill, owner-transition and interval-edge gaps remain unknown; whole-cycle bytes are a lower bound.',
            next_dependency='Actual original closed-prefix audit/CURRENT export, complete K6 proof and genuine resident learner update/export/reload. A prefix never qualifies a complete cycle.'))
    owner.require(error is None and not cleanup_errors, 'Original collection failed; retained outcomes are never rerolled')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if args.run:
        sys.path.insert(0, str(HERE)); run(args.output, args.plan.resolve())
    else:
        print('{"default_off":true,"GPU_Docker_counter_processes":0,"complete_cycle_qualified":false}')
