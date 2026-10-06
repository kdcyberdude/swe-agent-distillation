"""Root recovery after the observed reboot; preserve attempt6 and launch7 once."""
import ast
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load = lambda path: json.loads(path.read_text())
stamp = lambda: datetime.now(timezone.utc).isoformat()
O6 = G / 'experiments/BF16CONTEXT32KBACKWARD6'
O7 = G / 'experiments/BF16CONTEXT32KBACKWARD7'
S7 = G / 'experiments/BF16CONTEXT32KBACKWARD7TELEMETRY1'


def main():
    ops = p.Ops()
    owners = [load(folder / 'parent_owned_v1.json') for folder in
        (O6, G / 'experiments/BF16CONTEXT32KBACKWARD6TELEMETRY1')]
    assert not list(O6.glob('rank_*_result.json'))
    assert not list(O6.glob('rank_*_before_backward.json'))
    boot = subprocess.check_output(['journalctl', '--list-boots', '--no-pager'], text=True)
    current_boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', '')
    prior = [line.split()[1] for line in boot.splitlines() if line.split()[0] == '-1']
    assert len(prior) == 1 and prior[0] != current_boot
    boot_started = time.time() - float(Path('/proc/uptime').read_text().split()[0])
    latest = load(O6 / 'heartbeat.json')
    assert datetime.fromisoformat(latest['utc']).timestamp() < boot_started
    observations = []
    for owner in owners:
        assert ops.start_ticks(owner['main_pid']) != owner['main_start_ticks']
        props = ops.show(owner['unit'])
        assert props['ActiveState'] in ('inactive', 'failed') and props['MainPID'] == '0'
        assert not ops.cgroup_pids(owner['control_group'])
        observations.append({'owner': owner, 'current_unit': props})
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'], text=True, timeout=8)
    manifest6 = load(O6 / 'manifest.json')
    assert not any(uuid in apps for uuid in manifest6['resource_request']['gpu_uuids'])
    for port in (8036, 8037, 29699, 29702):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    assert not subprocess.check_output(['docker', 'ps', '-q', '--no-trunc'], text=True).strip()
    for owner in owners:
        target = O6 / ('parent_previous_boot_' + owner['invocation_id'] + '.journal.txt')
        result = subprocess.run(['journalctl', '-b', '-1', '--no-pager', '-o', 'short-iso',
            '_SYSTEMD_INVOCATION_ID=' + owner['invocation_id']], capture_output=True, text=True, check=True)
        with target.open('x') as out:
            out.write(result.stdout)
    with (O6 / 'parent_previous_boot_tail_v1.txt').open('x') as out:
        out.write(subprocess.check_output(['journalctl', '-b', '-1', '--no-pager', '-n', '150'], text=True))
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        assert {row['id'] for row in state['active_lab_jobs']} == {
            'BF16CONTEXT32KBACKWARD6', 'BF16CONTEXT32KBACKWARD6TELEMETRY1'}
        for owner in owners:
            rows = [row for row in state['active_lab_jobs'] if row['unit'] == owner['unit']]
            assert len(rows) == 1 and rows[0]['main_pid_at_launch'] == str(owner['main_pid'])
            for row in state['leases']:
                if row['id'] == rows[0]['id'] and row['main_pid_at_launch'] == str(owner['main_pid']):
                    row.update(ended_utc=stamp(), end_reason='observed_host_reboot_before_model_load_completed',
                        original_invocation_id=owner['invocation_id'], prior_boot_id=prior[0])
        state['active_lab_jobs'] = []
        lease.atomic_json(lease.STATE, state)
    p.create(O6 / 'parent_capacity_terminal_cleanup_v1.json', {
        'utc': stamp(), 'original_terminal_owners': observations, 'leases_reconciled': True,
        'previous_boot_id': prior[0], 'current_boot_id': current_boot,
        'last_actual_heartbeat': latest, 'gpu_compute_apps': apps,
        'completed_backward_results': 0, 'model_loaded_receipts': 0,
        'outcome': 'host_interruption_during_loading_no_capacity_conclusion',
        'cause_of_host_interruption': 'unknown; previous journal ends without recorded shutdown or new host OOM',
        'optimizer_steps': 0, 'unrelated_GPU6_untouched': True})

    O7.mkdir()
    S7.mkdir()
    entry6 = G / 'adapters/qat_bf16_context32k_backward_v6.py'
    entry7 = G / 'adapters/qat_bf16_context32k_backward_v7.py'
    before = entry6.read_text()
    after = before.replace('BF16CONTEXT32KBACKWARD6', 'BF16CONTEXT32KBACKWARD7').replace(
        'grpo-lab-bf16context32kbackward6.service', 'grpo-lab-bf16context32kbackward7.service')
    assert after != before and after.replace('BF16CONTEXT32KBACKWARD7', 'BF16CONTEXT32KBACKWARD6').replace(
        'grpo-lab-bf16context32kbackward7.service', 'grpo-lab-bf16context32kbackward6.service') == before
    ast.parse(after)
    with entry7.open('x') as out:
        out.write(after)
    launcher6 = G / 'orchestration/launch_bf16_context32k_backward_v6.py'
    launcher7 = G / 'orchestration/launch_bf16_context32k_backward_v7.py'
    launcher = launcher6.read_text().replace('BF16CONTEXT32KBACKWARD6', 'BF16CONTEXT32KBACKWARD7').replace(
        'BF16CONTEXT32KBACKWARD5/parent_capacity_terminal_cleanup_v1.json',
        'BF16CONTEXT32KBACKWARD6/parent_capacity_terminal_cleanup_v1.json').replace(
        '(8036,8037,29694,29699)', '(8036,8037,29699,29702)')
    ast.parse(launcher)
    with launcher7.open('x') as out:
        out.write(launcher)
    manifest = json.loads(json.dumps(manifest6).replace('BF16CONTEXT32KBACKWARD6', 'BF16CONTEXT32KBACKWARD7'))
    manifest['command'] = [arg.replace('qat_bf16_context32k_backward_v6.py', 'qat_bf16_context32k_backward_v7.py').replace(
        '--master-port=29699', '--master-port=29702') for arg in manifest['command']]
    manifest['command'].insert(2, 'TORCH_DISABLE_ADDR2LINE=1')
    manifest['resource_request']['ports'] = [29702]
    manifest['source_sha256'][str(entry7.relative_to(R))] = p.sha(entry7)
    manifest['prior_actual_failure_path'] = str((O6 / 'parent_capacity_terminal_cleanup_v1.json').relative_to(R))
    manifest['repairs'] = 'Attempt6 interrupted by host reboot during loading; identical factory6 and attention5 math. Disable expensive C++ addr2line symbolization while preserving C++ stack addresses.'
    manifest['status'] = 'root_prepared_post_reboot_capacity_attempt'
    p.create(O7 / 'manifest.json', manifest)
    support = json.loads(json.dumps(load(G / 'experiments/BF16CONTEXT32KBACKWARD6TELEMETRY1/manifest.json')).replace(
        'BF16CONTEXT32KBACKWARD6', 'BF16CONTEXT32KBACKWARD7'))
    p.create(S7 / 'manifest.json', support)
    review_path = G / 'reports/capacity5_backward_memory_focused_second_look_v1.json'
    review = load(review_path)
    assert review['capacity_diagnostic_decision'] == 'approved'
    assert review['approval_marker'] == 'APPROVED_BLOCK_BACKWARD_V5_CAPACITY_DIAGNOSTIC'
    for relative, digest in review['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    packet = load(O6 / 'candidate_package.json')
    for relative, digest in packet['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    packet['source_sha256'].update({str(entry7.relative_to(R)): p.sha(entry7),
        str(launcher7.relative_to(R)): p.sha(launcher7),
        str(review_path.relative_to(R)): p.sha(review_path),
        str((O6 / 'parent_capacity_terminal_cleanup_v1.json').relative_to(R)): p.sha(O6 / 'parent_capacity_terminal_cleanup_v1.json')})
    packet.update(id=manifest['id'], manifest_sha256=p.sha(O7 / 'manifest.json'),
        root_launcher_sha256=p.sha(launcher7), previous_attempt_package_sha256=p.sha(O6 / 'candidate_package.json'))
    for relative, digest in packet['source_sha256'].items():
        target = O7 / 'candidate_sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(R / relative, target)
        target.chmod(0o400)
        assert p.sha(target) == digest
    p.create(O7 / 'candidate_package.json', packet)
    p.create(O7 / 'parent_focused_recovery_check_v1.json', {'utc': stamp(),
        'entry_delta': 'run ID and unit only; executable model/training math unchanged',
        'launcher_delta': 'run folders, previous interrupted attempt cleanup, master port only',
        'environment_delta': 'TORCH_DISABLE_ADDR2LINE=1; C++ trace collection retained',
        'factory6_sha256': p.sha(G / 'adapters/qat_bf16_recomputed_policy_v6.py'),
        'attention5_sha256': p.sha(G / 'adapters/gemma_tiled_efficient_training_v5.py'),
        'reused_focused_review_sha256': p.sha(review_path), 'new_Bugbot_review_needed': False,
        'optimizer_steps': 0, 'combined_tokens': 32768})
    import launch_bf16_context32k_backward_v7 as launch7
    launch7.launch('f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702')
    owner = load(O7 / 'parent_owned_v1.json')
    p.identity(ops, owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    p.create(O7 / 'parent_custom_backward_review_admission_v1.json', {'utc': stamp(),
        'invocation_id': owner['invocation_id'], 'original_owner': owner,
        'manifest_sha256': p.sha(O7 / 'manifest.json'), 'source_sha256': manifest['source_sha256'],
        'review_path': str(review_path.relative_to(R)), 'review_sha256': p.sha(review_path),
        'scope': 'One synthetic full32768 capacity measurement; no actor/optimizer qualification',
        'optimizer_steps': 0})
    print(json.dumps({'recovery': 'complete', 'new_original_owner': owner,
        'combined_tokens': 32768, 'scoped_review_bound': True}))


if __name__ == '__main__':
    main()
