"""Bounded six-device PM capture on current AV SFT; no CUDA context in this controller."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pm_sft_pcie_controller_v1 as base
from e2b_sft_critical_path_av_cache_resume_20261008 import plan_contract
from e2b_selected_pm_rank_resume_20261008 import require

PREP = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-preparation-v1.json'
ADMITTED = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-admitted-plan-v2.json'
ENTRY = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008_rank.py'


def command(plan_path, output):
    return [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'torch.distributed.run', '--standalone',
            '--nnodes=1', '--nproc-per-node=6', '--', str(ENTRY), '--run', '--plan', str(plan_path), '--output', str(output)]


def admitted(plan, path, output):
    require(path.resolve() == ADMITTED, 'Exact prospective root plan path required')
    plan_contract(json.loads(PREP.read_text()), plan)
    require(plan['schema'] == 'e2b_selected_AV_all6_PM_preparation_v1'
            and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids']
            and len(os.sched_getaffinity(0)) == 26 and plan['uuids'] == list(base.UUIDS)
            and not output.exists(), 'Exclusive ordered original six-card/26CPU/fresh-output scope')
    for path, digest in {**plan['source_sha256'], **plan['external_runtime_sha256']}.items():
        require(base.sha(path) == digest, 'Frozen source/runtime changed: ' + path)
    directory = output.parent
    deadline = time.monotonic() + 3
    while not (directory / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    job, launch = [json.loads((directory / name).read_text()) for name in ('job.json', 'launch.json')]
    wanted_command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()), '--run', '--plan', str(ADMITTED), '--output', '{output}']
    require(directory == ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label']
            and job['label'] == plan['job_label'] and job['command'] == wanted_command
            and launch['command'] == [part.replace('{output}', str(output)) for part in wanted_command]
            and launch['pid'] == os.getpid() and launch['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            and launch['job_sha256'] == base.sha(directory / 'job.json')
            and job['gpus'] == launch['gpus'] == list(range(6)) and job['kind'] == 'diagnostic'
            and job['diagnostic_timing'] is True and job['environment'] == {} and job['dispatch_allowed'] is True
            and sorted(os.sched_getaffinity(0)) == launch['cores'], 'Actual queue-owned controller launch differs')
    closure = {**plan['source_sha256'], str(ADMITTED): base.sha(ADMITTED), str(PREP): base.sha(PREP)}
    require(job['source_sha256'] == launch['source_sha256'] == closure, 'Exact actual queue source closure required')
    for name, digest in closure.items():
        require(base.sha(directory / 'sources' / digest) == digest, 'Actual source archive differs: ' + name)
    for name, value in plan['resources'].items():
        require(job[name] == value, 'Actual queue resource differs: ' + name)
    return base.inherited_leases(base.LAB, plan['uuids']), launch


def resource_totals(controller_pid, collectors, collector_cores, native_pids, trainer_cores, plan):
    own = base.process_usage(controller_pid, set(collector_cores))
    collected = [base.process_usage(process.pid, set(collector_cores)) for process in collectors.values()
                 if process.returncode is None]
    native = [base.process_usage(pid, set(trainer_cores)) for pid in native_pids]
    rss = own[0] + sum(value[0] for value in collected)
    cpu = own[1] + sum(value[1] for value in collected) + sum(getattr(p, 'measured_cpu_seconds', 0.) for p in collectors.values())
    require(rss <= plan['PM']['collection_rss_bytes_max'] and cpu <= plan['PM']['collection_cpu_seconds_max']
            and sum(value[0] for value in native) <= plan['PM']['native_training_rss_bytes_max'], 'Observed controller/collector/native budget exceeded')
    return dict(collection_RSS_bytes=rss, collection_CPU_seconds=cpu, native_RSS_bytes=sum(v[0] for v in native))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"PM_calls":0}')
        return
    require(args.plan and args.output, 'Admitted plan and fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('All-six PM170s controller bound')))
    signal.alarm(170)
    plan = json.loads(args.plan.read_text())
    descriptors, launch = admitted(plan, args.plan, args.output)
    cores = sorted(os.sched_getaffinity(0))
    trainer_cores, collector_cores = cores[:24], cores[24:]
    os.sched_setaffinity(0, collector_cores)
    args.output.mkdir()
    control = args.output / 'pm_sync'
    control.mkdir(mode=0o700)
    pm = args.output / 'pm'
    pm.mkdir(mode=0o700)
    config = dict(token=secrets.token_hex(24), uuids=plan['uuids'], repetition=1,
        selected_plan=str(args.plan.resolve()), selected_plan_sha256=base.sha(args.plan),
        rank_adapter_sha256=base.sha(ENTRY), worker_sha256=plan['source_sha256'][plan['sft_worker']],
        output=str(args.output), controller_PID=os.getpid(), trainer_PID=None,
        trainer_cpu_cores=trainer_cores, collector_cpu_cores=collector_cores)
    # The rank startup waits for this config after Popen assigns its exact parent PID.
    trainer = None
    collectors = {}
    observers = {}
    record = dict(schema='e2b_selected_AV_all6_PM_controller_receipt_v1', status='started',
        plan_sha256=base.sha(args.plan), controller_PID=os.getpid(), boot_id=launch['boot_id'],
        inherited_lease_paths_fds=descriptors, trainer_cpu_cores=trainer_cores,
        collection_cpu_cores=collector_cores, original_SFT_source_forks=0, Kineto_enabled=False,
        sampling_seconds_max=plan['PM']['sampling_seconds_max'],
        trainer_timeout_seconds=150, collection_timeout_seconds=120,
        scope='Simultaneous all-six devicewide certainly-contained update1 intervals including observed graphics traffic; diagnostic timing')
    trainer_command = command(args.plan.resolve(), args.output)
    record['trainer_command'] = trainer_command
    ready_rows = None
    released = False
    last_owner_poll = 0.
    start_times = {}
    controller_pid = os.getpid()
    def interrupted(signum, frame):
        raise InterruptedError('All-six PM controller interrupted: ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        baseline = base.sample(base.LAB)
        graphics = {i: {owner['pid'] for owner in baseline['gpus'][i]['owners'] if owner['type'] == 'G'} for i in range(6)}
        for i in range(6):
            base.owner_gate(baseline, i, graphics[i], set())
        record['owners_before_training'] = baseline
        record['baseline_graphics_pids'] = {str(i): sorted(graphics[i]) for i in range(6)}
        with ExitStack() as stack:
            log = stack.enter_context((args.output / 'trainer.log').open('x'))
            trainer = subprocess.Popen(trainer_command, cwd=ROOT, env=os.environ, stdout=log,
                stderr=subprocess.STDOUT, pass_fds=tuple(descriptors.values()), start_new_session=True,
                preexec_fn=lambda: base.child_caps(set(trainer_cores), controller_pid))
            config['trainer_PID'] = trainer.pid
            base.write(control / 'config.json', config)
            record['trainer_PID'] = trainer.pid
            record['collectors'] = {}
            while True:
                base.reap(trainer)
                for process in collectors.values():
                    base.reap(process)
                require(time.monotonic() - began < 150, 'Native trainer/controller150s limit')
                native_pids = {trainer.pid} if trainer.returncode is None else set()
                for path in control.glob('rank*.boot.json'):
                    boot = json.loads(path.read_text())
                    try:
                        fields = Path(f"/proc/{boot['pid']}/stat").read_text().rsplit(')', 1)[1].split()
                        require(boot['token'] == config['token'], 'Rank boot token mismatch')
                        if int(fields[19]) == boot['proc_start_ticks'] and base.descendant(boot['pid'], trainer.pid):
                            native_pids.add(boot['pid'])
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                usage = resource_totals(os.getpid(), collectors, collector_cores, native_pids, trainer_cores, plan)
                for key, value in usage.items():
                    record['peak_' + key] = max(value, record.get('peak_' + key, 0))
                rows = base.rank_records(control, 'ready', config)
                if rows is not None and ready_rows is None:
                    require(len({row['pid'] for row in rows}) == 6 and all(row['world'] == 6
                        and row['uuid'] == plan['uuids'][i] and row['selected_plan_sha256'] == base.sha(args.plan)
                        and row['worker_sha256'] == config['worker_sha256'] and row['repetition'] == 1
                        and base.descendant(row['pid'], trainer.pid) and os.getpgid(row['pid']) == row['pgid']
                        for i, row in enumerate(rows)), 'Actual warmed rank ownership differs')
                    ready_rows = rows
                    record['native_training_ready'] = rows
                    record['native_training_pids'] = sorted(row['pid'] for row in rows)
                    before = base.sample(base.LAB)
                    record['paused_native_training_baseline'] = before
                    for i in range(6):
                        base.owner_gate(before, i, graphics[i], native_pids)
                        capture = pm / f'gpu{i}'
                        capture.mkdir(mode=0o700)
                        output = stack.enter_context((capture / 'capture.jsonl').open('x'))
                        errors = stack.enter_context((capture / 'capture.stderr').open('x'))
                        fds = (descriptors[str(base.LAB / 'lease.lock')],
                               descriptors[str(base.LAB / 'gpu-leases' / f'{plan["uuids"][i]}.lock')])
                        collector_command = [str(base.COLLECTOR), '--collect', 'ad102' if i in (2, 3, 4) else 'gb202',
                            str(i), *map(str, fds), ','.join(map(str, sorted(graphics[i] | native_pids))),
                            str(plan['PM']['sampling_seconds_max']), str(capture)]
                        process = subprocess.Popen(collector_command,
                            env={**os.environ, 'LD_LIBRARY_PATH': base.LIBRARIES, 'CUDA_VISIBLE_DEVICES': plan['uuids'][i],
                                 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'},
                            stdout=output, stderr=errors, pass_fds=fds, start_new_session=True,
                            preexec_fn=lambda: base.child_caps(set(collector_cores), controller_pid))
                        collectors[i] = process
                        start_times[i] = time.monotonic()
                        record['collectors'][str(i)] = dict(PID=process.pid, command=collector_command, physical_GPU=i,
                            UUID=plan['uuids'][i], capture_directory=str(capture))
                all_ready = len(collectors) == 6
                for i, process in collectors.items():
                    current = record['collectors'][str(i)]
                    raw = (base.read_rows(pm / f'gpu{i}/capture.jsonl')
                           if 'ready' not in current or (process.returncode is not None and 'summary' not in current) else [])
                    if 'ready' not in current:
                        ready = [row for row in raw if row.get('type') == 'ready']
                        require(len(ready) <= 1, 'Duplicate collector READY')
                        if ready:
                            targets = [row for row in raw if row.get('type') == 'target']
                            require(process.returncode is None and len(targets) == 1
                                and ready[0]['device_used_after_guard'] - targets[0]['setup_device_used_before'] <= 32 * 2**20,
                                'Collector READY/memory before paused-rank release failed')
                            current.update(ready=ready[0], target=targets[0])
                    all_ready = all_ready and 'ready' in current
                    if process.returncode is not None and 'summary' not in current:
                        require(process.returncode == 0 and released, 'Collector failed or ended before all-six READY release')
                        current['summary'] = base.collector_gate(raw)
                    require(process.returncode is not None or time.monotonic() - start_times[i] <= 120,
                            'Collector setup/sample/drain120s bound')
                if all_ready and not released:
                    now = base.sample(base.LAB)
                    for i in range(6):
                        base.owner_gate(now, i, graphics[i], native_pids, collectors[i].pid)
                        observers[i] = base.RateObserver(pm / f'gpu{i}/nvml-pcie.jsonl', plan['uuids'][i])
                        observers[i].start()
                    base.write(control / 'release.json', dict(token=config['token'], status='ready', pm_enabled=True))
                    released = True
                require(not any(observer.error for observer in observers.values()), 'Independent NVML rate observer failed')
                if released and time.monotonic() - last_owner_poll >= 1:
                    now = base.sample(base.LAB)
                    for i in range(6):
                        base.owner_gate(now, i, graphics[i], native_pids, collectors[i].pid)
                    record['owners_latest'] = now
                    last_owner_poll = time.monotonic()
                stops = base.rank_records(control, 'stop', config)
                if stops is not None:
                    for i, process in collectors.items():
                        if process.returncode is None and not record['collectors'][str(i)].get('stop_sent'):
                            os.killpg(process.pid, signal.SIGINT)
                            record['collectors'][str(i)]['stop_sent'] = True
                if trainer.returncode is not None:
                    require(trainer.returncode == 0 and released and stops is not None, 'Trainer failed before actual update1 completion')
                    if all(p.returncode is not None for p in collectors.values()):
                        break
                time.sleep(.05)
            record.update(status='ALL6_CURRENT_AV_PM_DIAGNOSTIC_COMPLETED',
                rank_starts=base.rank_records(control, 'start', config), rank_stops=base.rank_records(control, 'stop', config))
    except BaseException as error:
        record.update(status='FAILED_RETAINED', error=dict(type=type(error).__name__, message=str(error)))
        if not (control / 'release.json').exists():
            base.write(control / 'release.json', dict(token=config['token'], status='abort'))
        raise
    finally:
        for process in collectors.values():
            base.stop(process)
        if trainer and trainer.returncode is None:
            base.stop_rank_groups(control, config, trainer.pid)
        base.stop(trainer)
        for i, observer in observers.items():
            try:
                observer.stop()
            except BaseException as error:
                record.update(status='FAILED_RETAINED', observer_error=str(error))
        record.update(trainer_exit_code=trainer.returncode if trainer else None,
            collector_exit_codes={str(i): p.returncode for i, p in collectors.items()},
            wall_seconds=time.monotonic() - began,
            output_sha256={str(p): base.sha(p) for p in args.output.rglob('*') if p.is_file()},
            source_sha256=plan['source_sha256'], external_runtime_sha256=plan['external_runtime_sha256'],
            performance_evidence=False, quality_evidence=False, automatic_promotion=False,
            whole48_dram_GB_s=None, PCIe_wire_bytes=None, physics_limit_proven=False)
        base.write(pm / 'receipt.json', record)
        signal.alarm(0)
    print(json.dumps(dict(status=record['status'], receipt=str(pm / 'receipt.json'), physical_ceiling_proven=False)))


if __name__ == '__main__':
    main()
