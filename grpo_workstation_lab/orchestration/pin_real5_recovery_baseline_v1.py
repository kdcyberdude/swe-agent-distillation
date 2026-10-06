"""Pin immutable old capture files and a fresh original-service witness for recovery."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'adapters'))
from qatservicev92_witness import ServiceWitness, resident
import qatservicev92_launcher as launcher

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_new(path, payload):
    with path.open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')

def main():
    owner = json.loads((launcher.ARTIFACT / 'parent_owned_v1.json').read_text())
    service = ServiceWitness(unit=launcher.UNIT, config_path=launcher.ARTIFACT / 'server_config.json',
        base_url='http://127.0.0.1:8023/v1', expected_gpu_uuids=resident.UUIDS)
    live = service()
    assert live['invocation_id'] == owner['invocation_id'] and live['main_pid'] == owner['main_pid']
    assert live['main_start_ticks'] == owner['main_start_ticks']
    selected = G / 'reports/real5_recovery_original_service_selected_snapshot_v1.json'
    write_new(selected, {'utc': datetime.now(timezone.utc).isoformat(), 'observed_live': live,
        'selected': service.selected, 'original_owner': owner, 'optimizer_admission': False})
    paths = sorted((launcher.ARTIFACT / 'capture').glob('*.json'))
    paths += sorted((launcher.ARTIFACT / 'resident').glob('*.json'))
    paths += sorted((launcher.ARTIFACT / 'imports').glob('*.json'))
    old = G / 'experiments/REAL5K6CAPTUREV3'
    paths += sorted(path for path in (old / 'group').rglob('*') if path.is_file())
    paths += [old / 'capture_parent_manifest_v3.json', old / 'parent_owned_v1.json',
              old / 'parent_terminal_cleanup_v1.json', selected, launcher.ARTIFACT / 'server_config.json']
    pins = {str(path.relative_to(R)): digest(path) for path in paths}
    native = sorted(json.loads(path.read_text())['native_request_id']
        for path in (launcher.ARTIFACT / 'capture').glob('terminal-*.json'))
    assert len(native) == len(set(native)) == 24
    live_after = service()
    assert live_after == live
    for path in paths:
        assert digest(path) == pins[str(path.relative_to(R))]
    baseline = G / 'reports/real5_recovery_root_capture_baseline_v1.json'
    write_new(baseline, {'schema_version': 1, 'kind': 'real5_capture_recovery_immutable_baseline_v1',
        'utc': datetime.now(timezone.utc).isoformat(), 'root_authorized_recovery': True,
        'original_service_owner': owner, 'selected_snapshot_path': str(selected.relative_to(R)),
        'selected_snapshot_sha256': digest(selected), 'source_sha256': pins,
        'baseline_native_request_ids': native, 'old_episode_status': 'complete',
        'old_group_status': 'incomplete', 'K6_complete': False, 'optimizer_admission': False,
        'scope': 'Read-only baseline only; all-call join and recovery controller remain independently checked.'})
    print(json.dumps({'baseline_path': str(baseline), 'sha256': digest(baseline),
        'selected_snapshot_path': str(selected), 'files': len(pins), 'native_request_ids': len(native)}))

if __name__ == '__main__':
    main()
