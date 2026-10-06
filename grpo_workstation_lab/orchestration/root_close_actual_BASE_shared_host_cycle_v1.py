"""ROOT retires the exact completed shared-host job without signaling services."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import qatservicev90_eval_parent_support_v1 as owned

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMBASESHARED1'


def load(path):
    return json.loads(path.read_text())


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    owner, manifest = load(OUT / 'parent_owned_v1.json'), load(OUT / 'manifest.json')
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            474935, 5898448, 'a334c8a8bcc541b8bd5eb4697f9473e4'):
        raise RuntimeError('Exact original shared-host owner required')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    result = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    if result.returncode:
        raise RuntimeError('Original terminal properties unavailable')
    properties = dict(line.split('=', 1) for line in result.stdout.splitlines())
    success = properties == {'Result': 'success', 'ExecMainStatus': '0'}
    report_path = OUT / ('candidate_cycle_result.json' if success else 'candidate_cycle_failure.json')
    report = load(report_path)
    if report['status'] != ('pass' if success else 'failure'):
        raise RuntimeError('Actual service and report outcomes differ')
    if success:
        if (OUT / 'candidate_cycle_failure.json').exists() or report['owner'] != owner:
            raise RuntimeError('Conflicting success/failure or owner evidence')
        completion = load(Path(report['completion']['path']))
        if (owned.sha(Path(report['completion']['path'])) != report['completion']['sha256']
                or completion['owner'] != owner
                or completion['shared_backing_released_after_all_owned_children_gone'] is not True):
            raise RuntimeError('Exact backing release completion required')
    else:
        closed = load(OUT / 'candidate_failed_children_closed_v1.json')
        if closed['owner'] != owner or closed['owned_children_gone'] is not True:
            raise RuntimeError('Failed owned child cleanup incomplete')
    started = list((OUT / 'shared_host_dense_prepared').glob('*/rank_*_started.json'))
    epochs = [load(path) for path in started]
    builder = load(OUT / 'shared_gpu_builder_owned_v1.json')
    if success and (len(epochs) != 12 or len({(r['worker_pid'], r['worker_start_ticks']) for r in epochs}) != 12):
        raise RuntimeError('Actual update and fresh resume require twelve distinct epochs')
    if any(ops.start_ticks(row['worker_pid']) == row['worker_start_ticks'] for row in epochs):
        raise RuntimeError('An original worker remains live')
    if ops.start_ticks(builder['pid']) == builder['start_ticks']:
        raise RuntimeError('Original packing builder remains live')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() in set(manifest['resource_request']['gpu_uuids']) for line in apps.splitlines()):
        raise RuntimeError('Selected GPU processes remain after natural terminal')
    proof = OUT / 'root_actual_natural_terminal_before_p3_serving_v1.json'
    owned.create(proof, {'kind': 'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'actual_systemd_outcome': properties, 'actual_report': link(report_path),
        'all_original_worker_and_builder_epochs_gone': True, 'selected_GPU_apps_absent': True,
        'started_receipts': [link(path) for path in started], 'service_actions': 0,
        'source_sha256': owned.sha(Path(__file__)), 'production_admission': False})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(state_path)
        def matches(row):
            return row.get('id') == OUT.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
        leases = [row for row in state['leases'] if matches(row)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact single active shared-host lease required')
        leases[0].update(state_at_launch='ended', ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(proof), terminal_proof_sha256=owned.sha(proof))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
        temporary = state_path.with_name('state.BASE_shared_host_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        lease_receipt = OUT / 'root_actual_exact_lease_closed_v1.json'
        owned.create(lease_receipt, {'kind': 'ROOT_actual_BASE_shared_host_exact_lease_closed_v1',
            'original_owner': owner, 'ended_lease': leases[0], 'actual_terminal': link(proof),
            'campaign_counter_mutations': 0, 'service_actions': 0})
    print(json.dumps({'status': 'actual_shared_host_owner_naturally_closed', 'actual_service_success': success,
        'terminal': link(proof), 'lease_close': link(lease_receipt), 'qualification_claimed': False}), flush=True)


if __name__ == '__main__':
    main()
