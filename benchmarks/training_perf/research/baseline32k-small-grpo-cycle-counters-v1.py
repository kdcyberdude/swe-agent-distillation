"""Phase-bound passive counters using the parent's existing owned spawn roles.

Counters affect the measured baseline; overhead is unknown. Uncaptured startup,
reload and interval-edge bytes remain unknown, yielding whole-cycle lower bounds.
"""
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
BUILD = HERE/'baseline32k-grpo-pm100-collector-v1-build'


def bind(runtime):
    scope = runtime.main.__globals__
    spawn, start_actor, wait = runtime.Parent.spawn, runtime.Parent.start_actor, runtime.Parent.wait
    run = runtime.Parent.run
    worker_phases = {}
    captures = {}
    serial = {0: 0, 2: 0}
    records = []
    active_parent = None

    def stop(parent, gpu):
        item = captures.pop(gpu, None)
        if item is None:
            return
        process, record = item
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        # No parent's wait(): that callback records productive learner phases.
        process.wait(timeout=45)
        record.update(exit_code=process.returncode, end_monotonic_seconds=time.monotonic())
        records.append(record)
        scope['require'](process.returncode == 0, 'Passive GRPO counter finalization failed')

    def start(parent, gpu, phase):
        stop(parent, gpu)
        index = serial[gpu]
        serial[gpu] += 1
        directory = parent.output/'pm'/f'gpu{gpu}-{index}'
        directory.mkdir(parents=True)
        descriptors = {os.readlink('/proc/self/fd/'+str(fd)): fd for fd in parent.fds}
        lab = scope['owner'].LAB
        uuid = scope['UUIDS'][gpu]
        allowed = set(scope['owner'].tree(os.getpid())) | {os.getpid()}
        allowed.update(row['pid'] for row in parent.baseline['gpus'][gpu]['owners'])
        command = [str(BUILD/'baseline32k-grpo-pm100-collector-v1'), '--collect',
            'gb202' if gpu == 0 else 'ad102', str(gpu),
            str(descriptors[str(lab/'lease.lock')]),
            str(descriptors[str(lab/'gpu-leases'/f'{uuid}.lock')]),
            ','.join(map(str, sorted(allowed))), '3300', str(directory)]
        label = f'pm{gpu}-{index}'
        process = spawn(parent, command, [12, 13], gpu, label,
            {'LD_LIBRARY_PATH': str(BUILD)+':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64'})
        os.link(parent.output/(label+'.log'), directory/'capture.jsonl')
        record = dict(gpu=gpu, phase=phase, pid=process.pid, command=command,
            start_monotonic_seconds=time.monotonic(), output=str(directory),
            admitted_CPU=[12, 13], period_ns=100000000,
            scope='Device-wide DRAM/PCIe bytes including owned observer and declared graphics; interval-edge/startup gaps unknown.')
        captures[gpu] = process, record
        began = time.monotonic()
        while True:
            scope['require'](process.poll() is None and time.monotonic()-began < 30, 'Passive counter setup failed')
            rows = (directory/'capture.jsonl').read_text().splitlines()
            if any('"type":"ready"' in row for row in rows):
                break
            parent.gate()
            time.sleep(.05)

    def actor(parent, *args, **kwargs):
        stop(parent, 0)
        value = start_actor(parent, *args, **kwargs)
        start(parent, 0, 'actor'+str(parent.actor_index-1))
        return value

    def dispatch(parent, command, cores, gpu, label, environment=None):
        barrier = parent.output/'pm'/(label+'-ready.json')
        if label in ('update', 'restore'):
            barrier.parent.mkdir(parents=True, exist_ok=True)
            environment = {**(environment or {}), 'BASELINE32K_GRPO_COUNTER_READY': str(barrier)}
        process = spawn(parent, command, cores, gpu, label, environment)
        if label in ('update', 'restore'):
            worker_phases[process.pid] = gpu
            start(parent, gpu, label)
            temporary = barrier.with_suffix('.pending')
            with temporary.open('x') as stream:
                json.dump(dict(ready=True, parent_pid=os.getpid(), learner_pid=process.pid, phase=label), stream)
            os.link(temporary, barrier)
            temporary.unlink()
        return process

    def waited(parent, process, seconds, label):
        try:
            return wait(parent, process, seconds, label)
        finally:
            if process.pid in worker_phases:
                stop(parent, worker_phases.pop(process.pid))

    def measured(parent):
        nonlocal active_parent
        active_parent = parent
        sys_path = str(HERE.parent)
        import sys
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        from telemetry import Sampler
        sampler = None
        # Original Parent creates the output and pins its CPU role first.
        original_energy = parent.start_board_energy
        def energy():
            nonlocal sampler
            original_energy()
            sampler = Sampler(parent.output/'telemetry.csv', [scope['UUIDS'][i] for i in (0, 2)])
        parent.start_board_energy = energy
        try:
            return run(parent)
        finally:
            errors = []
            for gpu in list(captures):
                try:
                    stop(parent, gpu)
                except Exception as error:
                    errors.append(str(error))
            if sampler is not None:
                sampler.close()
            if parent.output.exists():
                with (parent.output/'counter-closure.json').open('x') as stream:
                    json.dump(dict(records=records, errors=errors,
                        overhead_measured=False, allocation=[0, 2], GPU6_excluded=True,
                        allocated_dense_BF16_TF_s=374.7, full_hardware_dense_BF16_TF_s=1124.1,
                        whole_cycle_MFU=None, qualified_complete_cycle=False), stream, indent=2)
            if errors:
                raise RuntimeError('; '.join(errors))

    original_drain = scope['drain_owned']
    def drain(processes):
        errors = []
        for gpu in list(captures):
            try:
                stop(active_parent, gpu)
            except Exception as error:
                errors.append(str(error))
        result = original_drain(processes)
        if errors:
            raise RuntimeError('; '.join(errors))
        return result

    scope['drain_owned'] = drain

    runtime.Parent.spawn, runtime.Parent.start_actor, runtime.Parent.wait, runtime.Parent.run = dispatch, actor, waited, measured
    return runtime
