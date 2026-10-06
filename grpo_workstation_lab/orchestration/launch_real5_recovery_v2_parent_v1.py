"""One bounded continuation of the remaining five genuine seeds on the loaded actor."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
O = G / 'experiments/REAL5K6CAPTURERECOVERYV2'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
import real5_capture_recovery_entry_v1 as entry
load = lambda path: json.loads(path.read_text())

def main(candidate_path):
    candidate = load(candidate_path)
    assert candidate['status'] == 'pass' and candidate['returncode'] == 0
    for relative, digest in candidate['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    snapshot_path = G / 'reports/real5_episode00_root_completion_snapshot_v1.json'
    snapshot = load(snapshot_path)
    baseline = load(Path(snapshot['immutable_baseline']['path']))
    parent = load(Path(snapshot['original_capture_parent_manifest']['path']))
    service = load(G / 'experiments/QATSERVICEV92/parent_owned_v1.json')
    p.identity(p.Ops(), service['unit'], service['allowed_cmdlines'], invocation=service['invocation_id'])
    assert not subprocess.check_output(['docker', 'ps', '-q', '--no-trunc'], text=True, timeout=8).strip()
    pins = dict(baseline['source_sha256'])
    pins.update(parent['repository_source_sha256'])
    pins.update({str((G / relative).relative_to(R)): digest for relative, digest in parent['source_sha256'].items()})
    pins.update(candidate['source_sha256'])
    for relative in entry.REQUIRED_SOURCES:
        pins[str((G / relative).relative_to(R))] = p.sha(G / relative)
    for path in (snapshot_path, Path(snapshot['immutable_baseline']['path']),
        Path(snapshot['complete_capture_join']['path']), Path(snapshot['validation_receipt']['path']),
        candidate_path, Path(__file__), G / 'orchestration/stop_original_real5_recovery_v2.py'):
        pins[str(path.relative_to(R))] = p.sha(path)
    state = load(lease.STATE)
    live = [row for row in state['leases'] if p.Ops().show(row['unit'])['ActiveState'] in ('active', 'activating')]
    ram = 20 + sum(row['host_ram_peak_gib_estimate'] + row['host_ram_reserve_gib'] for row in live)
    cpu = 6 + sum(row['cpu_threads'] for row in live)
    assert cpu <= os.cpu_count() and ram < 214.95 and sum(row.get('docker_slots', 0) for row in live) == 0
    now = datetime.now(timezone.utc)
    charged = load(Path(snapshot['result']['path']))['elapsed_seconds']
    collection = {**parent, 'schema_version': 1, 'kind': 'real5_K6_capture_recovery_parent_manifest_v1',
        'collector_unit': entry.UNIT, 'group_dir': str(O / 'group'), 'source_sha256': pins,
        'recovered_completion_snapshot': {'path': str(snapshot_path), 'sha256': p.sha(snapshot_path)},
        'remaining_seeds': list(entry.original.SEEDS[1:]), 'original_episode_seconds_charged': charged,
        'lease_id': 'REAL5K6CAPTURERECOVERY-V1', 'holder_id': 'root-' + service['invocation_id'],
        'lease_deadline_utc': (now + timedelta(seconds=5700)).isoformat(),
        'parent_stop_command': ['/usr/bin/python3', str(G / 'orchestration/stop_original_real5_recovery_v2.py'),
            '--owner-path', str(O / 'parent_owned_v1.json')]}
    if O.exists():
        assert {path.name for path in O.iterdir()} == {'capture_recovery_parent_manifest_v1.json'}
        p.create(O / 'parent_failed_CPU_preflight_manifest_v1.json',
            load(O / 'capture_recovery_parent_manifest_v1.json'))
        p.create(O / 'parent_failed_CPU_preflight_v1.json', {
            'error': 'recovery entry declared source scope was missing in root manifest',
            'GPU_HTTP_Docker_or_collector_launched': False})
    else:
        O.mkdir(mode=0o700)
    parent_path = O / 'capture_recovery_parent_manifest_v1.json'
    if parent_path.exists():
        lease.atomic_json(parent_path, collection)
    else:
        p.create(parent_path, collection)
    entry.preflight(parent_path)
    command = ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_VISIBLE_DEVICES=', str(R / 'benchmarks/.venv/bin/python'),
        str(G / 'adapters/real5_capture_recovery_entry_v1.py'), '--manifest', str(parent_path)]
    m = {'schema_version': 1, 'id': 'REAL5K6CAPTURERECOVERY-V1', 'command': command,
        'source_sha256': {**pins, str(parent_path.relative_to(R)): p.sha(parent_path)},
        'resource_request': {'artifact_root': str(O), 'gpu_uuids': [], 'physical_gpu_indices': [],
            'per_gpu_peak_vram_gib_estimate': 1, 'per_gpu_reserve_gib': 0, 'ports': [],
            'cpu_threads': 4, 'host_ram_peak_gib_estimate': 4, 'host_ram_reserve_gib': 16,
            'docker_slots': 1, 'disk_free_min_gib': 100, 'disk_output_quota_gib': 4,
            'timeout_seconds': 5520, 'timeout_stop_seconds': 90, 'uses_live_service': service['unit']},
        'combined_tokens': 32768, 'K': 6, 'optimizer_admission': False}
    p.create(O / 'manifest.json', m)
    p.create(O / 'parent_admission_v1.json', {'utc': now.isoformat(), 'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'original_service_owner': service,
        'aggregate_CPU_including_Docker': cpu, 'aggregate_RAM_GiB': ram,
        'original_episode_seconds_charged': charged, 'optimizer_admission': False})
    argv = ['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'), str(O / 'manifest.json')]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=45)
    p.create(O / 'parent_launch_return_v1.json', {'returncode': result.returncode,
        'stdout': result.stdout, 'stderr': result.stderr})
    assert result.returncode == 0, result.stderr
    inner = load(O / 'launch.json')
    assert inner['argv'] == lease.systemd_command(m) and inner['returncode'] == 0
    owner = p.identity(p.Ops(), entry.UNIT, [command[3:]],
        invocation=p._returned_invocation(entry.UNIT, inner['stderr']))
    owner['allowed_cmdlines'] = [command[3:]]
    assert str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
    p.create(O / 'parent_owned_v1.json', owner)
    subprocess.run(['systemctl', '--user', 'set-property', '--runtime', entry.UNIT,
        'MemoryMax=8589934592'], check=True, capture_output=True, text=True, timeout=8)
    p.create(O / 'parent_effective_bounds_v1.json', {'original_owner': owner,
        'collector_MemoryMax_GiB': 8, 'external_Docker_memory_limit_GiB': 8,
        'external_Docker_reserve_GiB': 4, 'aggregate_reservation_GiB': 20})
    print(json.dumps({'launched_once': True, 'remaining_genuine_seeds': list(entry.original.SEEDS[1:]),
        'original_owner': owner, 'aggregate_RAM_GiB': ram}))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    main(parser.parse_args().candidate.resolve())
