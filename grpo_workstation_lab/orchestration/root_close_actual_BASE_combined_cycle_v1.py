"""ROOT closes the actual matched cycle after successful natural termination."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import launch_BASE_cache_matched_cycle_parent_v2 as cycle
import native_V6_short_CPU_cache_source_compatibility_v1 as profile

ROOT, LAB, owned = cycle.R, cycle.G, cycle.p
OUT = LAB / 'experiments/RESUMBASECYCLE1'


def link(path):
    return {'path': str(path), 'sha256': owned.sha(path)}


def main():
    actual = cycle.verify_complete_cycle(link(OUT / 'matched_cycle_result.json'))
    owner, manifest, report = actual['owner'], actual['manifest'], actual['report']
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            316732, 3860933, '4b262e651a4f409f82c12c55771efed1'):
        raise RuntimeError('Exact original matched-cycle owner required')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    result = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    if result.returncode or dict(line.split('=', 1) for line in result.stdout.splitlines()) != {
            'Result': 'success', 'ExecMainStatus': '0'}:
        raise RuntimeError('Matched cycle must terminate successfully')
    rows = [row for arm in actual['arms'].values() for phase in arm['rows'].values() for row in phase.values()]
    if len(rows) != 24 or any(ops.start_ticks(row['worker_pid']) == row['worker_start_ticks'] for row in rows):
        raise RuntimeError('All original24 update/restore worker epochs must be gone')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() in set(manifest['resource_request']['gpu_uuids']) for line in apps.splitlines()):
        raise RuntimeError('Selected GPU processes remain after natural terminal')
    proof = OUT / 'root_actual_terminal_before_p2_serving_v1.json'
    owned.create(proof, {'kind': 'ROOT_actual_BASE_combined_cycle_natural_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'all_original24_worker_epochs_gone': True, 'selected_GPU_apps_absent': True,
        'service_actions': 0, 'matched_cycle': link(OUT / 'matched_cycle_result.json'),
        'source_sha256': owned.sha(Path(__file__))})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = cycle.c.load(state_path)
        def matches(row):
            return row.get('id') == OUT.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
        leases = [row for row in state['leases'] if matches(row)]
        if len(leases) != 1 or leases[0]['state_at_launch'] != 'active':
            raise RuntimeError('Exact single active matched-cycle lease required')
        leases[0].update(state_at_launch='ended', ended=True, ended_utc=datetime.now(timezone.utc).isoformat(),
            terminal_proof=str(proof), terminal_proof_sha256=owned.sha(proof))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
        temporary = state_path.with_name('state.BASE_combined_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
    baseline, candidate = (report['arms'][arm]['actual_memory'] for arm in cycle.ARMS)
    qualification = LAB / 'reports/root_actual_BASE_combined_short_profile_qualification_v1.json'
    owned.create(qualification, {'kind': profile.QUALIFICATION_KIND, 'status': 'pass',
        'current_boot_id': profile.current_boot(), 'profile': profile.PROFILE, 'comparison_tolerance': None,
        'root_short_cache_execution_qualified': True, 'production_source_packet': link(profile.PACKET),
        'independent_profile_source_review': link(LAB / 'reports/resum_V6_short_CPU_cache_profile_v2_independent_source_review.json'),
        'actual_control_resolution': manifest['resolved_control_verdict'],
        'actual_matched_complete_cycle': link(OUT / 'matched_cycle_result.json'), 'actual_natural_terminal': link(proof),
        'qualified_current_policy': {'version': 'base', 'checkpoint': profile.BASE_POLICY_CHECKPOINT},
        'base_checkpoint_sha256': profile.adapter.BASE_SHA,
        'qualified_envelope': {'maximum_combined_tokens': 8767, 'maximum_action_tokens': 2032,
            'actual_baseline_unit_memory_peak_bytes': baseline['peak_bytes'],
            'actual_candidate_unit_memory_peak_bytes': candidate['peak_bytes'],
            'actual_cgroup_memory_max_bytes': candidate['max_bytes']},
        'nonzero_policy_qualified': False, 'full32k_COMMON_cache_qualified': False,
        'observed_training_cycle_half_elapsed': report['actual_observed_training_cycle_half_elapsed'],
        'end_to_end_half_elapsed_verified': False, 'real_campaign_optimizer_updates': 0})
    profile.qualification_gate(link(qualification))
    print(json.dumps({'status': 'actual_matched_cycle_verified_and_naturally_closed',
        'terminal': link(proof), 'BASE_short_profile_qualification': link(qualification),
        'observed_training_cycle_half_elapsed': report['actual_observed_training_cycle_half_elapsed'],
        'elapsed_fraction': report['elapsed_fraction'], 'derived_pipeline_cost': report['derived_pipeline_cost']}), flush=True)


if __name__ == '__main__':
    main()
