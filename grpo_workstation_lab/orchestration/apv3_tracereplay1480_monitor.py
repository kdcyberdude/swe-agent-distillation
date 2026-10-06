#!/usr/bin/python3
"""Exact one-unit pressure/stall monitor for APV3TRACEREPLAY1480."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from stack_monitor import System as BaseSystem, atomic_json, preflight as base_preflight

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / 'experiments/APV3TRACEREPLAY1480'
UNIT = 'grpo-lab-apv3tracereplay1480.service'
PYTHON = str(ROOT / 'benchmarks/.venv/bin/python')
ENTRY = str(LAB / 'adapters/apv3_tracereplay1480.py')
COMMAND = ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
           'CUDA_VISIBLE_DEVICES=0,1,5', PYTHON, ENTRY]
LEASE_COMMAND = ['/home/kd/anaconda3/bin/python',
                 'grpo_workstation_lab/orchestration/lease_run.py',
                 'grpo_workstation_lab/experiments/APV3TRACEREPLAY1480/manifest.json']
MONITOR_COMMAND = ['systemd-run', '--user', '--unit=grpo-lab-apv3tracereplay1480-monitor.service',
                   '--property=RuntimeMaxSec=900', '--property=Restart=no',
                   '--property=CPUQuota=100%', '--property=MemoryMax=1073741824',
                   f'--property=StandardOutput=append:{OUT / "monitor_unit.log"}',
                   f'--property=StandardError=append:{OUT / "monitor_unit.log"}',
                   '/usr/bin/python3', str(LAB / 'orchestration/apv3_tracereplay1480_monitor.py')]
TELEMETRY_COMMAND = ['systemd-run', '--user', '--unit=grpo-lab-apv3tracereplay1480-telemetry.service',
                     '--property=RuntimeMaxSec=900', '--property=Restart=no',
                     '--property=CPUQuota=100%', '--property=MemoryMax=1073741824',
                     f'--property=StandardOutput=append:{OUT / "telemetry_unit.log"}',
                     f'--property=StandardError=append:{OUT / "telemetry_unit.log"}',
                     '/home/kd/anaconda3/bin/python', str(LAB / 'orchestration/sample_resource.py'),
                     'APV3TRACEREPLAY1480', '--interval-seconds', '5']
GPU_UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
             'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
             'GPU-1738707b-dfa6-96df-839a-a291d4272011')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def gpu_systemd_command(manifest):
    req = manifest['resource_request']
    return ['systemd-run', '--user', f'--unit={UNIT}',
            '--property=RuntimeMaxSec=900', '--property=KillMode=control-group',
            '--property=Restart=no', f'--property=CPUQuota={req["cpu_threads"] * 100}%',
            f'--property=MemoryMax={int((req["host_ram_peak_gib_estimate"] + req["host_ram_reserve_gib"]) * 1024**3)}',
            '--property=MemorySwapMax=0',
            f'--property=StandardOutput=append:{OUT / "unit.log"}',
            f'--property=StandardError=append:{OUT / "unit.log"}', *COMMAND]


def parse_free(raw):
    rows = raw.splitlines()
    if len(rows) < 7:
        raise RuntimeError('Seven-GPU inventory unavailable')
    result = {}
    for line in rows:
        fields = line.split(',')
        if len(fields) != 2:
            raise RuntimeError('Malformed GPU free reading')
        try:
            index, free = (int(x.strip()) for x in fields)
        except ValueError as error:
            raise RuntimeError('Malformed GPU free reading') from error
        if index < 0 or free < 0:
            raise RuntimeError('Malformed GPU free reading')
        if index in (0, 1, 5):
            if index in result:
                raise RuntimeError('Duplicate selected GPU reading')
            result[index] = free
    if set(result) != {0, 1, 5}:
        raise RuntimeError('Selected GPU reading missing')
    return result


def parse_progress(path):
    last = None
    try:
        lines = path.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            if index == len(lines) - 1 and not line.endswith('\n'):
                break
            row = json.loads(line)
            if row.get('phase') not in {'load_vllm', 'one_trace_replay_request', 'result_complete'} or not isinstance(row.get('monotonic_ns'), int):
                raise RuntimeError('Malformed progress')
            last = row
    except FileNotFoundError:
        pass
    return last


def verify_launch():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    plan = json.loads((OUT / 'external_controls_plan.json').read_text())
    inner = json.loads((OUT / 'launch.json').read_text())
    outer = json.loads((OUT / 'lease_invocation.json').read_text())
    if (manifest.get('id') != 'APV3TRACEREPLAY1480' or manifest.get('command') != COMMAND
            or plan.get('manifest_sha256') != sha(OUT / 'manifest.json')
            or plan.get('monitor_source_sha256') != sha(__file__)
            or plan.get('telemetry_source_sha256') != sha(LAB / 'orchestration/sample_resource.py')
            or plan.get('lease_source_sha256') != sha(LAB / 'orchestration/lease_run.py')
            or plan.get('gpu_systemd_command') != gpu_systemd_command(manifest)
            or plan.get('gpu_lease_command') != LEASE_COMMAND
            or plan.get('monitor_command') != MONITOR_COMMAND
            or plan.get('telemetry_command') != TELEMETRY_COMMAND
            or plan.get('sample_interval_seconds') != 5):
        raise RuntimeError('TRACEREPLAY1480 frozen controls/source differ')
    if inner.get('returncode') != 0 or inner.get('argv') != plan['gpu_systemd_command']:
        raise RuntimeError('Resolved GPU launch differs')
    pins = inner.get('source_sha256')
    if (not isinstance(pins, dict)
            or pins.get('grpo_workstation_lab/experiments/APV3TRACEREPLAY1480/manifest.json') != sha(OUT / 'manifest.json')
            or pins.get('grpo_workstation_lab/adapters/apv3_tracereplay1480.py') != sha(LAB / 'adapters/apv3_tracereplay1480.py')):
        raise RuntimeError('GPU code snapshot differs')
    if outer.get('returncode') != 0 or outer.get('argv') != LEASE_COMMAND:
        raise RuntimeError('Outer lease invocation differs')
    try:
        lease = json.loads(outer['stdout'].strip())
        pid = int(lease['main_pid_at_launch'])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError('Outer lease stdout malformed') from error
    if (lease.get('id') != 'APV3TRACEREPLAY1480' or lease.get('unit') != UNIT
            or lease.get('gpu_uuids') != list(GPU_UUIDS)
            or lease.get('artifact_root') != str(OUT)
            or lease.get('timeout_seconds') != 900 or pid <= 1):
        raise RuntimeError('Outer lease identity differs')
    return hashlib.sha256(json.dumps(COMMAND, separators=(',', ':')).encode()).hexdigest(), pid


def valid_result(path, workers, command_digest):
    try:
        result = json.loads(path.read_text())
        return (workers is not None and
                result.get('experiment_id') == 'APV3TRACEREPLAY1480' and
                result.get('status') == 'one_archived_trace_replay_diagnostic_complete' and
                result.get('unit') == UNIT and
                result.get('workers') == workers['workers'] and
                result.get('manifest_sha256') == sha(OUT / 'manifest.json') and
                result.get('worker_receipt_sha256') == sha(OUT / 'monitor_receipts/workers.json') and
                result.get('invocation_id') == workers['invocation_id'] and
                result.get('main_pid') == workers['main_pid'] and
                result.get('main_start_ticks') == workers['main_start_ticks'] and
                result.get('cgroup') == workers['cgroup'] and
                workers['command_sha256'] == command_digest and
                result.get('request_count') == 1 and
                result.get('generated_token_count_discarded') == 148 and
                result.get('trace_replay_enabled') is True and
                result.get('v2_model_runner_observed') is True and
                result.get('forced_trace_not_behavior_sampling') is True and
                result.get('input_ids_sha256') == '73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e' and
                result.get('prompt_length') == 1302 and
                result.get('trace_ids_sha256') == 'f0cd7b077471c9b10ee85aee4c64249f4a4dfbfe5e77d29ffe3541f184e083f5' and
                result.get('prompt_plus_trace_ids_sha256') == '8609fe4bb82efeff29b375a0cf3a2699a079310b4908c9f63dfbb8faf64c4fbe' and
                result.get('trace_length') == 148 and
                type(result.get('num_cached_tokens')) is int and
                result['num_cached_tokens'] >= 0 and
                isinstance(result.get('replayed_token_ids'), list) and
                len(result['replayed_token_ids']) == 148 and
                result['replayed_token_ids'][-1] == 3927 and
                json_sha(result['replayed_token_ids']) == result['trace_ids_sha256'] and
                isinstance(result.get('replayed_selected_raw_logprobs'), list) and
                len(result['replayed_selected_raw_logprobs']) == 148 and
                all(type(x) in (int, float) and math.isfinite(x) for x in result['replayed_selected_raw_logprobs']) and
                json_sha(result['replayed_selected_raw_logprobs']) == result.get('replayed_selected_scores_sha256') and
                result.get('api_selected_raw_generated_logprob') == result['replayed_selected_raw_logprobs'][147] and
                result.get('target_token_id') == 3927 and
                result.get('target_position') == 1449 and
                result.get('branch') in {'near_archive_far_from_onegen_cached_history_supported',
                                         'near_onegen_far_from_archive_history_insufficient',
                                         'third_or_ambiguous_unresolved'} and
                isinstance(result.get('api_selected_raw_generated_logprob'), (int, float)) and
                math.isfinite(result['api_selected_raw_generated_logprob']))
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
        argv = [part.decode() for part in proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
        env = set(proc.joinpath('environ').read_bytes().split(b'\0'))
        if (argv[1:] != [ENTRY] or proc.joinpath('exe').resolve(strict=True) != Path(PYTHON).resolve()
                or not {x.encode() for x in COMMAND[1:4]}.issubset(env)):
            raise RuntimeError('Main PID exact command or environment differs')
        return pid, start

    def free_mib(self):
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'], text=True, timeout=3)
        return parse_free(raw)

    def selected_workers(self, cgroup):
        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader'], text=True, timeout=3)
        found = {uuid: {} for uuid in GPU_UUIDS}
        for line in raw.splitlines():
            fields = [x.strip() for x in line.split(',')]
            if len(fields) != 2:
                raise RuntimeError('Malformed GPU compute process reading')
            uuid, pid_text = fields
            if uuid in found:
                try:
                    pid = int(pid_text)
                except ValueError as error:
                    raise RuntimeError('Malformed selected GPU process PID') from error
                if pid <= 1 or pid in found[uuid]:
                    raise RuntimeError('Invalid or duplicate selected GPU process PID')
                start = self.identity(pid, cgroup)
                if start is None:
                    raise RuntimeError('Unowned process on selected GPU')
                found[uuid][pid] = start
        return {uuid: [{'pid': pid, 'start_ticks': start} for pid, start in sorted(pids.items())]
                for uuid, pids in found.items()}

    def stop_exact(self, invocation, cgroup, main):
        props = self.properties()
        if (props.get('ActiveState') != 'active' or props.get('InvocationID') != invocation
                or props.get('ControlGroup') != cgroup
                or self.main_identity(int(props.get('MainPID', '0')), cgroup) != main):
            raise RuntimeError('Owned unit changed before stop')
        self.stop(invocation, cgroup)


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

    def worker_receipt(self, unit):
        receipt = self.receipt('workers.json')
        if receipt is None:
            return None
        if (receipt.get('unit') != UNIT
                or any(receipt.get(key) != unit.get(key) for key in
                       ('invocation_id', 'main_pid', 'main_start_ticks', 'cgroup', 'command_sha256'))
                or set(receipt.get('workers', {})) != set(GPU_UUIDS)
                or any(not receipt['workers'][uuid] for uuid in GPU_UUIDS)):
            raise RuntimeError('Worker receipt belongs to another run or is incomplete')
        return receipt

    def tick(self):
        digest, lease_pid = verify_launch()
        props = self.system.properties()
        if props.get('ActiveState') != 'active':
            if (OUT / 'result.json').exists():
                unit = self.receipt('unit.json')
                if (unit is None or unit.get('command_sha256') != digest
                        or unit.get('main_pid') != lease_pid
                        or self.worker_receipt(unit) is None
                        or not valid_result(OUT / 'result.json', self.worker_receipt(unit), digest)):
                    raise RuntimeError('Completed result lacks bound worker receipt')
            return False
        uid = os.getuid()
        cgroup = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{UNIT}'
        invocation = props.get('InvocationID')
        if props.get('ControlGroup') != cgroup or not invocation:
            raise RuntimeError('Exact unit cgroup/invocation unavailable')
        main = self.system.main_identity(int(props.get('MainPID', '0')), cgroup)
        if main[0] != lease_pid:
            raise RuntimeError('Live main PID differs from lease receipt')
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
        if now - start_ns >= 900 * 1_000_000_000:
            self.stop('900s_exact_unit_cap', now)
            return False
        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason, now)
            return False
        free = self.system.free_mib()
        self.record('latest_telemetry.json', monotonic_ns=now, selected_gpu_free_mib=free)
        if any(value < 2048 for value in free.values()):
            self.stop('physical_gpu_reserve_below_2gib', now)
            return False
        if (OUT / 'first_error.json').exists():
            self.stop('actor_first_error', now)
            return False
        unit = self.receipt('unit.json')
        try:
            workers = self.system.selected_workers(cgroup)
        except RuntimeError:
            self.stop('selected_gpu_worker_provenance_failed', now)
            return False
        complete = all(workers[uuid] for uuid in GPU_UUIDS)
        prior_workers = self.worker_receipt(unit)
        if prior_workers is None and complete:
            self.record('workers.json', cgroup=cgroup, command_sha256=digest,
                        workers=workers, monotonic_ns=now)
            prior_workers = self.worker_receipt(unit)
        if prior_workers is not None and complete and workers != prior_workers['workers']:
            self.stop('selected_gpu_worker_identity_changed', now)
            return False
        if (OUT / 'result.json').exists():
            if prior_workers is None or not valid_result(OUT / 'result.json', prior_workers, digest):
                self.stop('result_missing_or_invalid_worker_binding', now)
            return False
        if prior_workers is not None and workers != prior_workers['workers']:
            self.stop('selected_gpu_worker_identity_changed', now)
            return False
        row = parse_progress(OUT / 'progress.jsonl')
        latest = start_ns if row is None else row['monotonic_ns']
        phase = row.get('phase') if row else 'preflight'
        limit = 600 if phase == 'load_vllm' else 120
        if now - latest >= limit * 1_000_000_000:
            self.stop(f'{phase}_no_progress_{limit}s', now)
            return False
        return True

    def run(self):
        while self.tick():
            time.sleep(5)


def preflight():
    if Path(sys.executable).resolve() != Path('/usr/bin/python3').resolve():
        raise RuntimeError('Monitor requires /usr/bin/python3')
    base_preflight()
    manifest = json.loads((OUT / 'manifest.json').read_text())
    if manifest.get('command') != COMMAND:
        raise RuntimeError('Frozen command differs')


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--preflight']):
        raise SystemExit('Only --preflight is accepted')
    preflight()
    if sys.argv[1:] == ['--preflight']:
        print('ready: ' + UNIT)
    else:
        Monitor().run()
