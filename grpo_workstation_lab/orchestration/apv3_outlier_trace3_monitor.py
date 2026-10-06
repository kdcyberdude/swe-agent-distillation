#!/usr/bin/python3
"""Exact-unit CPU monitor for APV3OUTLIERTRACE3; never controls another unit."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from stack_monitor import System as BaseSystem, atomic_json, preflight as base_preflight

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / 'experiments/APV3OUTLIERTRACE3'
UNIT = 'grpo-lab-apv3outliertrace3.service'
ENTRY = str(LAB / 'adapters/apv3_outlier_trace_v4.py')
TORCHRUN = str(ROOT / 'benchmarks/.venv/bin/torchrun')
COMMAND = ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
           'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', TORCHRUN, '--standalone',
           '--nproc-per-node=6', '--max-restarts=0', ENTRY, '--output-dir', str(OUT)]
MONITOR_COMMAND = ['systemd-run', '--user', '--unit=grpo-lab-apv3outliertrace3-monitor.service',
                   '--property=RuntimeMaxSec=1800', '--property=Restart=no',
                   '--property=CPUQuota=100%', '--property=MemoryMax=1073741824',
                   f'--property=StandardOutput=append:{OUT / "monitor_unit.log"}',
                   f'--property=StandardError=append:{OUT / "monitor_unit.log"}',
                   '/usr/bin/python3', str(LAB / 'orchestration/apv3_outlier_trace3_monitor.py')]
TELEMETRY_COMMAND = ['systemd-run', '--user', '--unit=grpo-lab-apv3outliertrace3-telemetry.service',
                     '--property=RuntimeMaxSec=1800', '--property=Restart=no',
                     '--property=CPUQuota=100%', '--property=MemoryMax=1073741824',
                     f'--property=StandardOutput=append:{OUT / "telemetry_unit.log"}',
                     f'--property=StandardError=append:{OUT / "telemetry_unit.log"}',
                     '/home/kd/anaconda3/bin/python', str(LAB / 'orchestration/sample_resource.py'),
                     'APV3OUTLIERTRACE3', '--interval-seconds', '5']
LEASE_COMMAND = ['/home/kd/anaconda3/bin/python',
                 'grpo_workstation_lab/orchestration/lease_run.py',
                 'grpo_workstation_lab/experiments/APV3OUTLIERTRACE3/manifest.json']


def gpu_systemd_command(manifest):
    req = manifest['resource_request']
    return ['systemd-run', '--user', f'--unit={UNIT}',
            '--property=RuntimeMaxSec=1800', '--property=KillMode=control-group',
            '--property=Restart=no', f'--property=CPUQuota={req["cpu_threads"] * 100}%',
            f'--property=MemoryMax={int((req["host_ram_peak_gib_estimate"] + req["host_ram_reserve_gib"]) * 1024**3)}',
            '--property=MemorySwapMax=0',
            f'--property=StandardOutput=append:{OUT / "unit.log"}',
            f'--property=StandardError=append:{OUT / "unit.log"}', *COMMAND]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_gpu_free_mib(raw):
    rows = raw.splitlines()
    if len(rows) < 7:
        raise RuntimeError('Expected seven or more physical GPU readings')
    targets = {}
    for line in rows:
        fields = line.split(',')
        if len(fields) != 2:
            raise RuntimeError('Malformed physical GPU reading')
        try:
            index, free = (int(field.strip()) for field in fields)
        except ValueError as error:
            raise RuntimeError('Malformed physical GPU reading') from error
        if index < 0 or free < 0:
            raise RuntimeError('Malformed physical GPU reading')
        if index in range(6):
            if index in targets:
                raise RuntimeError('Duplicate target GPU reading')
            targets[index] = free
    if set(targets) != set(range(6)):
        raise RuntimeError('Missing target GPU reading')
    return targets


def verify_launch_receipts(launch, outer, controls, manifest,
                           manifest_sha, entry_sha):
    if (launch.get('returncode') != 0 or
            launch.get('argv') != controls['gpu_systemd_command']):
        raise RuntimeError('Exact lease_run GPU systemd launch receipt differs')
    pins = launch.get('source_sha256')
    if (not isinstance(pins, dict)
            or pins.get('grpo_workstation_lab/experiments/APV3OUTLIERTRACE3/manifest.json') != manifest_sha
            or pins.get('grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py') != entry_sha):
        raise RuntimeError('lease_run code snapshot receipt differs')
    if outer.get('returncode') != 0 or outer.get('argv') != LEASE_COMMAND:
        raise RuntimeError('Outer lease invocation differs')
    try:
        lease = json.loads(outer['stdout'].strip())
        pid = int(lease['main_pid_at_launch'])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError('Outer lease stdout malformed') from error
    if (lease.get('id') != 'APV3OUTLIERTRACE3' or lease.get('unit') != UNIT
            or lease.get('gpu_uuids') != manifest['resource_request']['gpu_uuids']
            or lease.get('artifact_root') != str(OUT)
            or lease.get('timeout_seconds') != 1800 or pid <= 1):
        raise RuntimeError('Outer lease stdout identity differs')
    return pid


def assert_launch():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    controls = json.loads((OUT / 'external_controls_plan.json').read_text())
    launch = json.loads((OUT / 'launch.json').read_text())
    outer = json.loads((OUT / 'lease_invocation.json').read_text())
    if (manifest.get('id') != 'APV3OUTLIERTRACE3' or manifest.get('command') != COMMAND
            or controls.get('expected_unit') != UNIT
            or controls.get('command') != COMMAND
            or controls.get('gpu_manifest_sha256') != sha(OUT / 'manifest.json')
            or controls.get('monitor_source_sha256') != sha(__file__)
            or controls.get('base_monitor_source_sha256') != sha(LAB / 'orchestration/stack_monitor.py')
            or controls.get('telemetry_source_sha256') != sha(LAB / 'orchestration/sample_resource.py')
            or controls.get('lease_source_sha256') != sha(LAB / 'orchestration/lease_run.py')
            or controls.get('monitor_command') != MONITOR_COMMAND
            or controls.get('telemetry_command') != TELEMETRY_COMMAND
            or controls.get('gpu_lease_command') != LEASE_COMMAND
            or controls.get('gpu_systemd_command') != gpu_systemd_command(manifest)
            or controls.get('monitor_interval_seconds') != 5
            or controls.get('hard_timeout_seconds') != 1800):
        raise RuntimeError('Frozen TRACE3 control or source differs')
    pid = verify_launch_receipts(launch, outer, controls, manifest,
                                 sha(OUT / 'manifest.json'),
                                 sha(LAB / 'adapters/apv3_outlier_trace_v4.py'))
    return hashlib.sha256(json.dumps(COMMAND, separators=(',', ':')).encode()).hexdigest(), pid


class System(BaseSystem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.unit = UNIT

    def properties(self):
        raw = subprocess.check_output(['systemctl', '--user', 'show', UNIT,
            '-p', 'ActiveState', '-p', 'ControlGroup', '-p', 'InvocationID', '-p', 'MainPID'], text=True)
        return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)

    def main_identity(self, pid, cgroup):
        start = self.identity(pid, cgroup)
        if start is None:
            raise RuntimeError('Main PID outside owned cgroup')
        proc = self.proc_root / str(pid)
        argv = [p.decode() for p in proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
        env = set(proc.joinpath('environ').read_bytes().split(b'\0'))
        interpreter = Path(TORCHRUN).open().readline().strip().removeprefix('#!')
        if (argv[1:] != COMMAND[4:] or proc.joinpath('exe').resolve(strict=True) != Path(interpreter).resolve()
                or not {x.encode() for x in COMMAND[1:4]}.issubset(env)):
            raise RuntimeError('Main PID exact command or environment differs')
        return pid, start

    def gpu_free_mib(self):
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'], text=True, timeout=3)
        return parse_gpu_free_mib(raw)

    def stop_exact(self, invocation, cgroup, main):
        props = self.properties()
        if (props.get('ActiveState') != 'active' or props.get('InvocationID') != invocation
                or props.get('ControlGroup') != cgroup
                or self.main_identity(int(props.get('MainPID', '0')), cgroup) != main):
            raise RuntimeError('Owned invocation changed before stop')
        self.stop(invocation, cgroup)


def progress_state(path, rank):
    last = None
    try:
        lines = path.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            if index == len(lines) - 1 and not line.endswith('\n'):
                break  # Concurrent append; only complete, fsynced lines count.
            row = json.loads(line)
            if row.get('rank') != rank or not isinstance(row.get('monotonic_ns'), int):
                raise RuntimeError('Malformed rank progress')
            last = row
    except FileNotFoundError:
        pass
    return last


class Monitor:
    def __init__(self, system=None, now_ns=time.monotonic_ns):
        self.system = system or System()
        self.now_ns = now_ns
        self.receipts = OUT / 'monitor_receipts'
        self.binding = None

    def receipt(self, name):
        path = self.receipts / name
        return json.loads(path.read_text()) if path.exists() else None

    def record(self, name, **fields):
        atomic_json(self.receipts / name, {'unit': UNIT, 'invocation_id': self.binding[0],
                                          'main_pid': self.binding[2][0],
                                          'main_start_ticks': self.binding[2][1], **fields})

    def stop(self, reason, now):
        prior = self.receipt('stop.json')
        if prior is None:
            self.record('stop.json', reason=reason, status='intent', monotonic_ns=now)
        self.system.stop_exact(*self.binding)
        self.record('stop.json', reason=reason, status='stopped', monotonic_ns=now)

    def tick(self):
        digest, lease_pid = assert_launch()
        props = self.system.properties()
        if props.get('ActiveState') != 'active':
            return False
        uid = os.getuid()
        cgroup = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}'
        invocation = props.get('InvocationID')
        if props.get('ControlGroup') != cgroup or not invocation:
            raise RuntimeError('Exact unit cgroup/invocation unavailable')
        main = self.system.main_identity(int(props.get('MainPID', '0')), cgroup)
        if main[0] != lease_pid:
            raise RuntimeError('Live main PID differs from lease invocation')
        binding = (invocation, cgroup, main)
        if self.binding is None:
            self.binding = binding
        if binding != self.binding:
            raise RuntimeError('Unit invocation or main PID changed')
        now = self.now_ns()
        prior = self.receipt('unit.json')
        if prior is None:
            self.record('unit.json', command_sha256=digest, cgroup=cgroup)
        elif (prior.get('invocation_id') != invocation or prior.get('main_pid') != main[0]
              or prior.get('main_start_ticks') != main[1]
              or prior.get('command_sha256') != digest):
            raise RuntimeError('Monitor receipt belongs to another run')
        pending = self.receipt('stop.json')
        if pending:
            if pending.get('status') == 'intent':
                self.stop(pending['reason'], now)
            return False
        start_ns = main[1] * 1_000_000_000 // os.sysconf('SC_CLK_TCK')
        if now - start_ns >= 1800 * 1_000_000_000:
            self.stop('1800s_exact_unit_cap', now)
            return False
        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason, now)
            return False
        free = self.system.gpu_free_mib()
        self.record('latest_telemetry.json', monotonic_ns=now, gpu_free_mib=free)
        if any(value < 2048 for value in free.values()):
            self.stop('physical_gpu_reserve_below_2gib', now)
            return False
        for rank in range(6):
            failure = OUT / f'first_exception_rank_{rank}.json'
            if failure.exists():
                row = json.loads(failure.read_text())
                if row.get('rank') != rank or not row.get('phase'):
                    raise RuntimeError('Malformed rank exception receipt')
                self.stop(f'first_exception_rank_{rank}', now)
                return False
            if (OUT / f'rank_{rank}.json').exists():
                continue
            row = progress_state(OUT / f'progress_rank_{rank}.jsonl', rank)
            latest = start_ns if row is None else row['monotonic_ns']
            loading = row is not None and row.get('phase') == 'load_policy'
            stop_seconds = 720 if loading else 120
            if now - latest >= stop_seconds * 1_000_000_000:
                self.stop(f'rank_{rank}_no_progress_{stop_seconds}s', now)
                return False
            signal_seconds = 600 if loading else 30
            if row and now - latest >= signal_seconds * 1_000_000_000:
                pid = row.get('pid')
                start = self.system.identity(pid, cgroup) if type(pid) is int and pid > 1 else None
                if start is None or start * 1_000_000_000 // os.sysconf('SC_CLK_TCK') > row['monotonic_ns']:
                    self.stop(f'rank_{rank}_identity_lost', now)
                    return False
                identity_name = f'identity_rank_{rank}.json'
                identity = self.receipt(identity_name)
                if identity and (identity.get('pid') != pid or identity.get('start_ticks') != start):
                    self.stop(f'rank_{rank}_identity_changed', now)
                    return False
                if identity is None:
                    self.record(identity_name, pid=pid, start_ticks=start)
                name = f'signal_rank_{rank}.json'
                if self.receipt(name) is None:
                    self.record(name, pid=pid, start_ticks=start, status='intent', monotonic_ns=now)
                    self.system.signal(pid, start, cgroup)
                    self.record(name, pid=pid, start_ticks=start, status='sent', monotonic_ns=now)
        return True

    def run(self):
        while self.tick():
            time.sleep(5)


def preflight():
    if Path(sys.executable).resolve() != Path('/usr/bin/python3').resolve():
        raise RuntimeError('Run monitor with /usr/bin/python3')
    base_preflight()
    manifest = json.loads((OUT / 'manifest.json').read_text())
    if manifest.get('command') != COMMAND:
        raise RuntimeError('Frozen command differs')
    if not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('pidfd signaling unavailable')


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--preflight']):
        raise SystemExit('Only --preflight is accepted')
    preflight()
    if sys.argv[1:] == ['--preflight']:
        print('ready: ' + UNIT)
    else:
        Monitor().run()
