"""ROOT-only closure and exact verdict for the already launched strict control."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import BASE_cache_resolved_control_gate_v1 as gate
import qatservicev90_eval_parent_support_v1 as owned

ROOT, LAB = owned.ROOT, gate.LAB
OUT = LAB / 'experiments/RESUMBASECACHEREPEATDET1'


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            268725, 3157033, '440e358b63504ce29943f5a4fd253de6'):
        raise RuntimeError('Exact already launched ROOT control identity required')
    results = {str(rank): link(OUT / f'rank_{rank}_result.json') for rank in range(6)}
    raw = {rank: gate.raw_outcome(json.loads(Path(spec['path']).read_text()))
           for rank, spec in results.items()}
    ops = owned.Ops()
    properties = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p',
        'MemoryCurrent', '-p', 'MemoryPeak', '-p', 'MemoryMax', '-p', 'MemorySwapMax'], timeout=8)
    if properties.returncode:
        raise RuntimeError('Actual preterminal resource observation failed')
    action = owned.stop_owned(ops, owner)
    terminal_path = OUT / 'root_actual_terminal_before_next_all6_compute_v1.json'
    owned.create(terminal_path, {'kind': 'ROOT_actual_COMMON_control_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
        'terminal': owned.terminal_owned(ops, owner), 'action': action,
        'actual_preterminal_properties': dict(line.split('=', 1) for line in
            properties.stdout.splitlines() if '=' in line), 'source_sha256': owned.sha(Path(__file__))})
    selected = set(manifest['resource_request']['gpu_uuids'])
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() in selected for line in apps.splitlines()):
        raise RuntimeError('Selected GPU processes remain after exact owned closure')
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text())

        def matches(row):
            return (row.get('id') == manifest['id'] and row.get('unit') == owner['unit']
                and row.get('main_pid_at_launch') == str(owner['main_pid']))

        leases = [row for row in state['leases'] if matches(row)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact one active control lease required')
        leases[0].update(state_at_launch='ended', ended=True,
            ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(terminal_path), terminal_proof_sha256=owned.sha(terminal_path))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
        temporary = state_path.with_name('state.COMMON_control_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n')
            stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode))
        os.replace(temporary, state_path)
    verdict = {'kind': 'ROOT_BASE_cache_resolved_control_verdict_v1', 'status': 'pass',
        'UTC': datetime.now(timezone.utc).isoformat(),
        'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'root_control_resolved_for_full_zero_step_diagnostic': True,
        'resolution': 'All six actual ranks and all three strict COMMON branch pairs are byte equal. '
            'This qualifies further matched-workload comparison in the same backend mode; '
            'the earlier negative remains preserved and its cause is not definitively established.',
        'production_admission': False, 'comparison_tolerance': None,
        'control_candidate_packet': {'path': str(gate.PACKET), 'sha256': gate.PACKET_SHA},
        'independent_control_source_review': {'path': str(gate.REVIEW), 'sha256': gate.REVIEW_SHA},
        'manifest': link(OUT / 'manifest.json'), 'parent_owned': link(OUT / 'parent_owned_v1.json'),
        'rank_results': results, 'branch_backend': {
            'control_deterministic_algorithms': manifest['control_deterministic_algorithms'],
            'control_deterministic_warn_only': False,
            'attention_backend': 'unchanged_forced_EFFICIENT_ATTENTION'},
        'raw_outcome': raw, 'terminal_proof': link(terminal_path)}
    path = LAB / 'reports/root_actual_COMMON_cache_control_resolution_v1.json'
    # Verify all actual source/payload/owner/outcome gates before publishing a pass.
    temporary = LAB / 'reports/root_actual_COMMON_cache_control_resolution_candidate_v1.json'
    owned.create(temporary, verdict)
    try:
        gate.verify(link(temporary))
    except Exception as error:
        owned.create(OUT / 'root_actual_COMMON_control_unqualified_v1.json',
            {'kind': 'ROOT_actual_COMMON_control_unqualified_v1', 'status': 'not_qualified',
             'actual_raw_outcome': raw, 'failure': str(error), 'production_admission': False})
        raise
    owned.create(path, verdict)
    print(json.dumps({'status': 'actual_strict_COMMON_control_pass', 'verdict': link(path),
        'selected_GPU_apps_absent': True, 'production_admission': False}), flush=True)


if __name__ == '__main__':
    main()
