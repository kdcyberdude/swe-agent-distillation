#!/usr/bin/python3
"""Exact-unit CPU monitor for APV3OUTLIERTRACE1; never controls another unit."""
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
OUT = LAB / 'experiments/APV3OUTLIERTRACE1'
UNIT = 'grpo-lab-apv3outliertrace1.service'
ENTRY = str(LAB / 'adapters/apv3_outlier_trace_v2.py')
TORCHRUN = str(ROOT / 'benchmarks/.venv/bin/torchrun')
COMMAND = ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
           'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', TORCHRUN, '--standalone',
           '--nproc-per-node=6', '--max-restarts=0', ENTRY, '--output-dir', str(OUT)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_launch():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    controls = json.loads((OUT / 'external_controls.json').read_text())
    launch = json.loads((OUT / 'launch.json').read_text())
    if (manifest.get('id') != 'APV3OUTLIERTRACE1' or manifest.get('command') != COMMAND
            or controls.get('expected_unit') != UNIT
            or controls.get('command') != COMMAND
            or controls.get('manifest_sha256') != sha(OUT / 'manifest.json')
            or controls.get('monitor_sha256') != sha(__file__)
            or controls.get('sample_resource_sha256') != sha(LAB / 'orchestration/sample_resource.py')):
        raise RuntimeError('Frozen TRACE1 control or source differs')
    argv = launch.get('argv')
    if (launch.get('returncode') != 0 or not isinstance(argv, list)
            or argv[-len(COMMAND):] != COMMAND
            or f'--unit={UNIT}' not in argv
            or '--property=Restart=no' not in argv
            or '--property=MemorySwapMax=0' not in argv
            or '--property=RuntimeMaxSec=1800' not in argv
            or f'--property=StandardOutput=append:{OUT / "unit.log"}' not in argv):
        raise RuntimeError('TRACE1 launch not bound to exact unit/command/limits')
    return hashlib.sha256(json.dumps(COMMAND, separators=(',', ':')).encode()).hexdigest()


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
        rows = [tuple(int(x.strip()) for x in line.split(',')) for line in raw.splitlines()]
        if len(rows) != 6 or sorted(i for i, _ in rows) != list(range(6)):
            raise RuntimeError('Six physical GPU readings unavailable')
        return dict(rows)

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
        for line in path.read_text().splitlines():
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
        digest = assert_launch()
        props = self.system.properties()
        if props.get('ActiveState') != 'active':
            return False
        uid = os.getuid()
        cgroup = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}'
        invocation = props.get('InvocationID')
        if props.get('ControlGroup') != cgroup or not invocation:
            raise RuntimeError('Exact unit cgroup/invocation unavailable')
        main = self.system.main_identity(int(props.get('MainPID', '0')), cgroup)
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
            if now - latest >= 120 * 1_000_000_000:
                self.stop(f'rank_{rank}_no_progress_120s', now)
                return False
            if row and now - latest >= 30 * 1_000_000_000:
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
