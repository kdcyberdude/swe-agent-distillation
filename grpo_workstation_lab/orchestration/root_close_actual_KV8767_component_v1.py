"""ROOT closes the original bounded KV8767 component without service signals."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import qatservicev90_eval_parent_support_v1 as owned

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/KVACCUMULATOR8767BCB5090V1'


def load(path):
    return json.loads(path.read_text())


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    owner, manifest = load(OUT / 'parent_owned_v1.json'), load(OUT / 'manifest.json')
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            523110, 6489709, '62c264f458fc44b2a8b8cc344f08bb61'):
        raise RuntimeError('Exact original bounded component owner required')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    response = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    properties = dict(line.split('=', 1) for line in response.stdout.splitlines())
    if response.returncode or properties != {'Result': 'success', 'ExecMainStatus': '0'}:
        raise RuntimeError('Actual successful natural terminal required')
    row = load(OUT / 'rank_0_result.json')
    if not (row['strict_component_pass'] is True and row['optimizer_steps'] == 0
            and row['invocation_id'] == owner['invocation_id']
            and row['manifest_sha256'] == owned.sha(OUT / 'manifest.json')
            and row['source_sha256'] == manifest['source_sha256']):
        raise RuntimeError('Actual unchanged source-bound strict component required')
    if ops.start_ticks(row['worker_pid']) == row['worker_start_ticks']:
        raise RuntimeError('Original component worker remains live')
    for run in row['runs'].values():
        raw = run['raw_tensors']
        if owned.sha(Path(raw['path'])) != raw['sha256']:
            raise RuntimeError('Completed raw component bytes changed')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() == row['uuid'] for line in apps.splitlines()):
        raise RuntimeError('Selected GPU still has a process')
    proof = OUT / 'root_actual_natural_terminal_and_raw_component_v1.json'
    owned.create(proof, {'kind': 'ROOT_actual_KV8767_component_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'actual_systemd_outcome': properties, 'actual_result': link(OUT / 'rank_0_result.json'),
        'all_three_raw_result_files_rehashed': True, 'original_worker_epoch_gone': True,
        'selected_GPU_apps_absent': True, 'component_scope_only': True,
        'whole_model_or_policy_qualified': False, 'half_elapsed_verified': False,
        'service_actions': 0, 'source_sha256': owned.sha(Path(__file__))})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(state_path)
        def matches(item):
            return item.get('id') == OUT.name and item.get('unit') == owner['unit'] and item.get('main_pid_at_launch') == str(owner['main_pid'])
        leases = [item for item in state['leases'] if matches(item)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact single active component lease required')
        leases[0].update(state_at_launch='ended', ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(proof), terminal_proof_sha256=owned.sha(proof))
        state['active_lab_jobs'] = [item for item in state['active_lab_jobs'] if not matches(item)]
        temporary = state_path.with_name('state.KV8767_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        closed = OUT / 'root_actual_exact_lease_closed_v1.json'
        owned.create(closed, {'kind': 'ROOT_actual_KV8767_component_lease_closed_v1',
            'original_owner': owner, 'ended_lease': leases[0], 'terminal': link(proof),
            'campaign_counter_mutations': 0, 'service_actions': 0})
    print(json.dumps({'terminal': link(proof), 'lease_close': link(closed)}), flush=True)


if __name__ == '__main__':
    main()
