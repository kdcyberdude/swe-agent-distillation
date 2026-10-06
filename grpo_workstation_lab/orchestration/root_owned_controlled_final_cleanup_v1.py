"""Close the exact final controlled panel and actor after all18 cells are sealed."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time

import qatservicev90_eval_parent_support_v1 as ownership

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
REPORTS = LAB / 'reports'
STATE = LAB / 'orchestration/state.json'
ACTOR = LAB / 'experiments/CONTROLLEDRESUM4090ACTOR1'
PANEL = LAB / 'experiments/CONTROLLEDRESUM4090PANEL3'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close_lease(ident, owner, proof):
    with (STATE.parent / 'lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(STATE)
        match = lambda row: (row['id'] == ident and row['unit'] == owner['unit'] and
                             row['main_pid_at_launch'] == str(owner['main_pid']))
        active = [row for row in state['active_lab_jobs'] if match(row)]
        history = [row for row in state['leases'] if match(row)]
        assert len(history) == 1
        assert len(active) == 1 or (not active and history[0].get('ended') is True)
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not match(row)]
        history[0].update(ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
                          state_at_launch='ended', terminal_proof=str(proof.relative_to(ROOT)))
        temporary = STATE.with_name('state.final_controlled_cleanup.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(stat.S_IMODE(STATE.stat().st_mode))
        temporary.replace(STATE)


def gpu_apps():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=10, check=True)
    return [{'gpu_uuid': line.split(',')[0].strip(), 'pid': int(line.split(',')[1])}
            for line in result.stdout.splitlines() if line.strip()]


def main():
    assessment = REPORTS / 'controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json'
    final = load(assessment)
    assert final['status'] == 'sealed_all18_fixed_cells'
    assert (final['terminal_cells'], final['pending_cells']) == (18, 0)
    panel_readout = REPORTS / 'controlled_resum_4090_panel3_final_CPU_readout_v1.json'
    assert load(panel_readout)['status'] == 'final_six_cell_readout'
    ops = ownership.Ops()
    panel_owner = load(PANEL / 'parent_owned_v1.json')
    panel_terminal = ownership.terminal_owned(ops, panel_owner)
    assert not ops.cgroup_pids(panel_owner['control_group'])
    assert not (Path('/sys/fs/cgroup') / panel_owner['control_group'].lstrip('/')).exists()
    docker = []
    for cell in load(PANEL / 'manifest.json')['initial_cells']:
        directory = Path(cell['output_directory'])
        result = load(directory / 'controlled_cell_result_v1.json')
        cleanup_path = directory / 'owned_Docker_cleanup_v1.json'
        cleanup = load(cleanup_path)
        assert result['Docker_cleanup_verified'] is True
        assert cleanup['reconciled'] is True and cleanup['owned_after'] == []
        # Startup logs wrap the ID onto the next line on this terminal width.
        ids = set(re.findall(r'with ID\s+([0-9a-f]{64})',
                             (directory / 'controller.log').read_text()))
        assert len(ids) == 1
        ident = next(iter(ids))
        query = subprocess.run(['docker', 'inspect', ident], text=True, capture_output=True, timeout=8)
        assert query.returncode == 1 and json.loads(query.stdout) == []
        assert 'no such object:' in query.stderr.lower() and ident in query.stderr
        docker.append({'attempt': str(directory.relative_to(ROOT)), 'container_id': ident,
                       'actual_container_absent': True,
                       'cleanup_receipt_sha256': digest(cleanup_path)})
    panel_proof = PANEL / 'parent_terminal_cleanup_v1.json'
    ownership.create(panel_proof, {
        'kind': 'root_exact_owned_controlled_panel_terminal_cleanup_v1', 'status': 'pass',
        'utc': datetime.now(timezone.utc).isoformat(), 'original_owner': panel_owner,
        'terminal_properties': panel_terminal, 'original_PID_start_gone': True,
        'original_cgroup_gone': not (Path('/sys/fs/cgroup') / panel_owner['control_group'].lstrip('/')).exists(),
        'all_original_workers_gone': True, 'planned_cells': 6,
        'Docker_cleanup_all_six': docker, 'raw_failures_and_outcomes_preserved': True,
        'final_readout_sha256': digest(panel_readout), 'GPU_actor_stays_warm': False})
    close_lease('CONTROLLEDRESUM4090PANEL3', panel_owner, panel_proof)
    print('Final panel terminal; all six exact Docker IDs absent; lease closed.', flush=True)

    actor_owner = load(ACTOR / 'parent_owned_v1.json')
    current = ownership.identity(ops, actor_owner['unit'], actor_owner['allowed_cmdlines'],
                                 invocation=actor_owner['invocation_id'])
    assert all(current[k] == actor_owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
    members = [{'pid': pid, 'start_ticks': ops.start_ticks(pid)}
               for pid in sorted(ops.cgroup_pids(actor_owner['control_group']))]
    assert members and all(row['start_ticks'] is not None for row in members)
    selected = set(load(ACTOR / 'manifest.json')['resource_request']['gpu_uuids'])
    before_apps = gpu_apps()
    selected_apps = [row for row in before_apps if row['gpu_uuid'] in selected]
    assert len(selected_apps) == 3
    assert all(any(m['pid'] == app['pid'] for m in members) for app in selected_apps)
    unrelated_start = ops.start_ticks(8155)
    assert unrelated_start == 3628
    ownership.create(ACTOR / 'parent_actual_pre_stop_members_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'original_owner': actor_owner,
        'members': members, 'selected_GPU_apps': selected_apps,
        'unrelated_GPU6_PID_start': [8155, unrelated_start]})
    stop_action = ownership.stop_owned(ops, actor_owner)
    terminal = ownership.terminal_owned(ops, actor_owner)
    until = time.monotonic() + 15
    while True:
        after_apps = gpu_apps()
        gone = (all(ops.start_ticks(row['pid']) != row['start_ticks'] for row in members) and
                not any(row['gpu_uuid'] in selected for row in after_apps))
        if gone or time.monotonic() >= until:
            break
        time.sleep(.25)
    assert gone and not ops.cgroup_pids(actor_owner['control_group'])
    assert not (Path('/sys/fs/cgroup') / actor_owner['control_group'].lstrip('/')).exists()
    assert ops.start_ticks(8155) == unrelated_start

    tmp_proof = load(ACTOR / 'parent_actual_private_TMP_ownership_v1.json')
    expected = tmp_proof['directory_identity']
    tmp = Path(expected['tmp_path'])
    info = tmp.lstat()
    assert stat.S_ISDIR(info.st_mode) and not tmp.is_symlink()
    assert (info.st_dev, info.st_ino, info.st_uid, stat.S_IMODE(info.st_mode)) == (
        expected['device'], expected['inode'], expected['uid'], expected['mode'])
    assert expected['invocation_id'] == actor_owner['invocation_id']
    marker = Path(tmp_proof['marker_path'])
    assert marker.parent == tmp and digest(marker) == tmp_proof['marker_sha256']
    assert shutil.rmtree.avoids_symlink_attacks
    shutil.rmtree(tmp)
    assert not tmp.exists()

    amendment_path = ACTOR / 'parent_actual_warm_runtime_only_amendment_v2.json'
    amendment = load(amendment_path)
    assert amendment['original_owner'] == actor_owner
    drop_in = Path(amendment['drop_in']['path'])
    assert drop_in.lstat().st_uid == os.getuid() and not drop_in.is_symlink()
    assert digest(drop_in) == amendment['drop_in']['sha256']
    assert drop_in.read_text() == '[Service]\nRuntimeMaxSec=28800s\n'
    drop_in.unlink()
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True, timeout=10)
    assert not drop_in.exists()
    actor_proof = ACTOR / 'parent_terminal_cleanup_v1.json'
    ownership.create(actor_proof, {
        'kind': 'root_exact_owned_controlled_actor_terminal_cleanup_v1', 'status': 'pass',
        'utc': datetime.now(timezone.utc).isoformat(), 'original_owner': actor_owner,
        'terminal': terminal, 'stop_action': stop_action, 'all_original_workers_gone': True,
        'original_cgroup_absent_and_empty': not (Path('/sys/fs/cgroup') / actor_owner['control_group'].lstrip('/')).exists(),
        'selected_GPU_compute_apps_absent': True, 'owned_TMP_removed': True,
        'owned_TMP_proof_sha256': digest(ACTOR / 'parent_actual_private_TMP_ownership_v1.json'),
        'current_owned_runtime_drop_in_removed': True, 'runtime_amendment_sha256': digest(amendment_path),
        'original_runtime_and_memory_manifest_preserved': True, 'unrelated_GPU6_untouched': True})
    close_lease('CONTROLLEDRESUM4090ACTOR1', actor_owner, actor_proof)
    state = load(STATE)
    assert state['active_lab_jobs'] == []
    proof_paths = [Path(__file__), panel_proof, actor_proof,
        LAB / 'experiments/CONTROLLEDRESUM4090PANEL1/parent_terminal_cleanup_v1.json',
        LAB / 'experiments/CONTROLLEDRESUM4090PANEL2/parent_terminal_cleanup_v1.json',
        LAB / 'experiments/LONG32KTRAINK6COLLECT1/parent_terminal_cleanup_v1.json',
        LAB / 'experiments/LONG32KSUMMARYACTOR2/parent_terminal_cleanup_v1.json',
        REPORTS / 'long32k_train_K6_all6_CPU_binding_parent_actual_terminal_v1.json']
    closure = REPORTS / 'root_all_owned_campaign_terminal_cleanup_v1.json'
    ownership.create(closure, {
        'kind': 'root_all_owned_campaign_terminal_cleanup_v1', 'status': 'pass',
        'utc': datetime.now(timezone.utc).isoformat(), 'all_owned_campaign_jobs_closed': True,
        'active_owned_jobs': [], 'all_controlled_cells_terminal': 18,
        'scoped_lab_lease_state_sha256': digest(STATE),
        'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in proof_paths},
        'controlled_final_assessment_sha256': digest(assessment), 'unrelated_GPU6_untouched': True,
        'scope': 'This lab campaign only; unrelated user processes and GPU6 are preserved.'})
    print(json.dumps({'status': 'pass', 'closure_path': str(closure), 'sha256': digest(closure)}), flush=True)


if __name__ == '__main__':
    main()
