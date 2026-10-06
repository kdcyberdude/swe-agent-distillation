"""CPU-only TRACE1 mask, exception, and exact-unit monitor gates."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
sys.path.insert(0, str(LAB / 'orchestration'))
import apv3_outlier_trace_v4 as trace
import apv3_outlier_trace3_monitor as monitor


def test_seven_gpu_parser_selects_exact_target_set():
    raw = '\n'.join(f'{index}, {4096 + index}' for index in range(7))
    assert monitor.parse_gpu_free_mib(raw) == {index: 4096 + index for index in range(6)}
    assert monitor.parse_gpu_free_mib(raw + '\n7, 8000')[5] == 4101
    for invalid in (raw.replace('5, 4101', '6, 4101'),
                    raw + '\n5, 8000', raw.replace('4, 4100', '4, bad'),
                    '\n'.join(f'{index}, 4096' for index in range(6))):
        with pytest.raises(RuntimeError):
            monitor.parse_gpu_free_mib(invalid)


def test_concurrent_partial_progress_and_bounded_load_window(tmp_path, monkeypatch):
    path = tmp_path / 'progress_rank_0.jsonl'
    path.write_text(json.dumps({'rank': 0, 'pid': 2000, 'phase': 'load_policy',
                                'monotonic_ns': 1_000_000_000_000}) + '\n{"rank":')
    assert monitor.progress_state(path, 0)['phase'] == 'load_policy'
    path.write_text(path.read_text() + '}\n')
    with pytest.raises(json.JSONDecodeError):
        monitor.progress_state(path, 0)
    monkeypatch.setattr(monitor, 'OUT', tmp_path / 'load')
    monkeypatch.setattr(monitor, 'assert_launch', lambda: ('command-sha', 1234))
    monitor.OUT.mkdir()
    now = 1_000_000_000_000
    clock = [now + 500_000_000_000]
    system = FakeSystem(now)
    for rank in range(6):
        (monitor.OUT / f'progress_rank_{rank}.jsonl').write_text(json.dumps({
            'rank': rank, 'pid': 2000 + rank, 'phase': 'load_policy',
            'monotonic_ns': now}) + '\n')
    actor = monitor.Monitor(system, lambda: clock[0])
    assert actor.tick() is True and system.signals == []
    clock[0] = now + 600_000_000_000
    assert actor.tick() is True and system.signals == list(range(2000, 2006))
    clock[0] = now + 720_000_000_000
    assert actor.tick() is False
    assert actor.receipt('stop.json')['reason'].endswith('no_progress_720s')


def test_exact_plan_and_manifest_pins():
    assert [row['prefix_input_length'] for row in trace.plan(1302, 183)] == [1391, 1406, 1450, 1459]
    assert trace.validate_manifest()['id'] == 'APV3OUTLIERTRACE3'
    with pytest.raises(ValueError):
        trace.plan(1302, 182)


def test_frozen_external_systemd_commands():
    out = LAB / 'experiments/APV3OUTLIERTRACE3'
    controls = json.loads((out / 'external_controls_plan.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    assert controls['gpu_systemd_command'] == monitor.gpu_systemd_command(manifest)
    assert controls['monitor_command'] == monitor.MONITOR_COMMAND
    assert controls['telemetry_command'] == monitor.TELEMETRY_COMMAND
    assert controls['gpu_lease_command'] == monitor.LEASE_COMMAND
    assert controls['hard_timeout_seconds'] == 1800
    assert controls['monitor_interval_seconds'] == 5
    for command in (controls['monitor_command'], controls['telemetry_command']):
        assert '--property=RuntimeMaxSec=1800' in command
        assert '--property=Restart=no' in command
        assert '--property=CPUQuota=100%' in command
        assert '--property=MemoryMax=1073741824' in command


def test_realistic_lease_run_launch_and_separate_outer_receipt(tmp_path, monkeypatch):
    out = LAB / 'experiments/APV3OUTLIERTRACE3'
    controls = json.loads((out / 'external_controls_plan.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    manifest_sha = monitor.sha(out / 'manifest.json')
    entry_sha = monitor.sha(LAB / 'adapters/apv3_outlier_trace_v4.py')
    resolved = {'argv': controls['gpu_systemd_command'], 'returncode': 0,
                'source_sha256': {
                    'grpo_workstation_lab/experiments/APV3OUTLIERTRACE3/manifest.json': manifest_sha,
                    'grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py': entry_sha},
                'stdout': 'Running as unit: grpo-lab-apv3outliertrace3.service'}
    lease = {'id': 'APV3OUTLIERTRACE3', 'unit': monitor.UNIT,
             'gpu_uuids': manifest['resource_request']['gpu_uuids'],
             'artifact_root': str(out), 'timeout_seconds': 1800,
             'main_pid_at_launch': '1234'}
    outer = {'argv': controls['gpu_lease_command'], 'returncode': 0,
             'stdout': json.dumps(lease) + '\n', 'stderr': ''}
    assert monitor.verify_launch_receipts(resolved, outer, controls, manifest,
                                          manifest_sha, entry_sha) == 1234
    original_read_text = Path.read_text
    def simulated_receipts(path, *args, **kwargs):
        if path == out / 'launch.json':
            return json.dumps(resolved)
        if path == out / 'lease_invocation.json':
            return json.dumps(outer)
        return original_read_text(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_text', simulated_receipts)
        digest, pid = monitor.assert_launch()
    assert pid == 1234 and len(digest) == 64
    bad = dict(resolved, argv=controls['gpu_lease_command'])
    with pytest.raises(RuntimeError, match='GPU systemd'):
        monitor.verify_launch_receipts(bad, outer, controls, manifest,
                                       manifest_sha, entry_sha)
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'assert_launch', lambda: ('command-sha', 1234))
    actor = monitor.Monitor(FakeSystem(1_000_000_000_000), lambda: 1_000_000_000_000)
    assert actor.tick() is True
    monkeypatch.setattr(monitor, 'assert_launch', lambda: ('command-sha', 9999))
    with pytest.raises(RuntimeError, match='Live main PID'):
        actor.tick()


def test_mask_provenance_observed_and_inferred():
    implicit = trace.mask_row(None, 3, 5, 'full_attention', torch, is_causal=True)
    assert implicit['actual_module_is_causal'] is True
    assert implicit['row_sha256_kind'] == 'inferred_from_observed_is_causal_not_tensor'
    assert implicit['row_sha256'] == hashlib.sha256(bytes([1, 1, 1, 1, 0])).hexdigest()
    with pytest.raises(ValueError, match='observed causal'):
        trace.mask_row(None, 3, 5, 'full_attention', torch, is_causal=False)
    mask = torch.zeros((1, 1, 5, 5), dtype=torch.bool)
    mask[0, 0, 3, 1:4] = True
    actual = trace.mask_row(mask, 3, 5, 'sliding_attention', torch, is_causal=True)
    assert actual['row_sha256_kind'] == 'observed_tensor_row'
    assert actual['allowed_first'] == 1


def test_first_failure_fsynced_and_primary_preserved(tmp_path, monkeypatch):
    syncs = []
    real_fsync = os.fsync
    monkeypatch.setattr(trace.os, 'fsync', lambda fd: (syncs.append(fd), real_fsync(fd)))
    primary = ValueError('first forward failure')
    trace.first_exception_receipt(tmp_path, 2, 'forward_prefix_88', primary)
    row = json.loads((tmp_path / 'first_exception_rank_2.json').read_text())
    assert row['rank'] == 2 and row['phase'] == 'forward_prefix_88'
    assert row['error_type'] == 'ValueError' and len(syncs) == 2
    assert row['input_manifest_sha256'] == trace.replay.INPUT_SHA
    with pytest.raises(FileExistsError):
        trace.first_exception_receipt(tmp_path, 2, 'later', RuntimeError('second'))
    trace.preserve_primary_during_teardown(lambda: (_ for _ in ()).throw(RuntimeError('teardown')), primary)
    with pytest.raises(RuntimeError, match='teardown'):
        trace.preserve_primary_during_teardown(lambda: (_ for _ in ()).throw(RuntimeError('teardown')), None)


class FakeSystem:
    def __init__(self, now, free=4096):
        self.start = (now - 50_000_000_000) * os.sysconf('SC_CLK_TCK') // 1_000_000_000
        self.free = free
        self.signals = []
        self.stops = []
        self.props = {'ActiveState': 'active', 'InvocationID': 'fixed-invocation',
                      'ControlGroup': f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{monitor.UNIT}',
                      'MainPID': '1234'}
    def properties(self):
        return self.props
    def main_identity(self, pid, cgroup):
        assert pid == 1234 and cgroup == self.props['ControlGroup']
        return (pid, self.start)
    def health(self, cgroup):
        return None
    def gpu_free_mib(self):
        return {i: self.free for i in range(6)}
    def identity(self, pid, cgroup):
        return self.start if pid in range(2000, 2006) else None
    def signal(self, pid, start, cgroup):
        self.signals.append(pid)
    def stop_exact(self, *binding):
        self.stops.append(binding)


def test_monitor_signal_once_stop_on_stall_and_physical_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'OUT', tmp_path)
    monkeypatch.setattr(monitor, 'assert_launch', lambda: ('command-sha', 1234))
    now = 1_000_000_000_000
    clock = [now]
    system = FakeSystem(now)
    actor = monitor.Monitor(system, lambda: clock[0])
    for rank in range(6):
        (tmp_path / f'progress_rank_{rank}.jsonl').write_text(json.dumps({
            'rank': rank, 'pid': 2000 + rank, 'phase': 'forward_full',
            'monotonic_ns': now - 31_000_000_000}) + '\n')
    assert actor.tick() is True
    assert system.signals == list(range(2000, 2006))
    assert actor.tick() is True and len(system.signals) == 6
    clock[0] = now + 90_000_000_000
    assert actor.tick() is False and system.stops
    assert actor.receipt('stop.json')['reason'].endswith('no_progress_120s')
    system2 = FakeSystem(now, free=2047)
    monkeypatch.setattr(monitor, 'OUT', tmp_path / 'low')
    actor2 = monitor.Monitor(system2, lambda: now)
    assert actor2.tick() is False
    assert actor2.receipt('stop.json')['reason'] == 'physical_gpu_reserve_below_2gib'


def test_monitor_exact_cap_and_rank_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, 'assert_launch', lambda: ('command-sha', 1234))
    now = 2_000_000_000_000
    monkeypatch.setattr(monitor, 'OUT', tmp_path / 'cap')
    system = FakeSystem(now)
    actor = monitor.Monitor(system, lambda: now + 1800 * 1_000_000_000)
    assert actor.tick() is False
    assert actor.receipt('stop.json')['reason'] == '1800s_exact_unit_cap'
    monkeypatch.setattr(monitor, 'OUT', tmp_path / 'failure')
    (monitor.OUT).mkdir()
    (monitor.OUT / 'first_exception_rank_3.json').write_text(json.dumps({
        'rank': 3, 'phase': 'forward_full', 'error_type': 'RuntimeError'}))
    actor2 = monitor.Monitor(FakeSystem(now), lambda: now)
    assert actor2.tick() is False
    assert actor2.receipt('stop.json')['reason'] == 'first_exception_rank_3'
