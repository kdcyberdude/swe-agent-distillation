"""ROOT stock-only batch: saved sixth-cycle gate before original live resources."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'orchestration'))
import launch_context32k13_parent_v1 as controls

p = controls.p
IDENT = 'P2PSTOCKEMPIRICAL5090V1'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'reports/p2p_driver_isolated_stock_batch_config_v1.json'
PACKET = LAB / 'reports/p2p_driver_isolated_stock_batch_CPU_candidate_v1.json'
SUMMARY = LAB / 'reports/actual_sixth_native_update_export_fresh_resume_v1.json'
BOOT = '37c9f5d9-3899-4988-9d60-6212b10a184a'
UPDATE_EPOCH = (735191, 8698210, '5382613862ce4140be4e19584ffefbc8')
P6_EPOCH = (775894, 9225969, 'f616bbba4b0b4c4493f8b43d1587a596')
NAMES = ('RESUMNATIVEK6UPDATE6', 'RESUMNATIVEK6RESTOREV6P6')
UUIDS = [
    'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
    'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445',
    'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c',
    'GPU-1738707b-dfa6-96df-839a-a291d4272011',
]
COMMAND = ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
    'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
    'PYTHONDONTWRITEBYTECODE=1', '/usr/bin/python3',
    str(LAB / 'reports/p2p_driver_isolated_stock_batch_worker_v1.py'),
    '--execute', '--manifest', str(OUT / 'manifest.json')]


def validate_manifest(manifest):
    req = manifest['resource_request']
    controls.require(manifest['id'] == IDENT and manifest['unit'] == 'grpo-lab-p2pstockempirical5090v1.service'
        and manifest['command'] == COMMAND
        and req['gpu_uuids'] == UUIDS and req['physical_gpu_indices'] == list(range(6))
        and req['per_gpu_peak_vram_gib_estimate_by_index'] == [2] * 6
        and req['per_gpu_reserve_gib'] == 1 and req['ports'] == [29821]
        and req['host_ram_peak_gib_estimate'] == 8 and req['host_ram_reserve_gib'] == 0
        and req['cpu_threads'] == 4 and req['docker_slots'] == 0
        and req['timeout_seconds'] == 120 and req['timeout_stop_seconds'] == 10
        and req['artifact_root'] == str(OUT)
        and manifest['optimizer_steps'] == 0 and manifest['driver_changes'] == 0,
        'Exact stock-only owned-six resource namespace required; GPU6 excluded')


def build(packet_sha=None):
    packet = controls.load(PACKET)
    controls.require(packet_sha is None or p.sha(PACKET) == packet_sha, 'Exact CPU packet SHA required')
    controls.require(packet['kind'] == 'p2p_driver_isolated_stock_batch_CPU_candidate_v1'
        and packet['CUDA_initialized'] is False and packet['CPU_tests_passed'] >= 3
        and packet['config_sha256'] == p.sha(CONFIG), 'Source-bound stock CPU packet required')
    manifest = controls.load(CONFIG)
    validate_manifest(manifest)
    controls.require(manifest['source_sha256'] == packet['execution_source_sha256'], 'Exact execution pins required')
    controls.verify_pins(manifest['source_sha256'])
    manifest['source_sha256'].update({str(path.relative_to(ROOT)): p.sha(path) for path in (CONFIG, PACKET)})
    return manifest


def validate_summary(summary):
    controls.require(summary.get('kind') == 'ROOT_actual_sixth_native_update_export_fresh_resume_v1'
        and summary.get('status') == 'pass' and summary.get('current_boot_id') == BOOT
        and summary.get('campaign_training_iterations_complete') == 6
        and summary.get('campaign_optimizer_updates_complete') == 6
        and summary.get('all6_fresh_resume_exact') is True
        and summary.get('fresh_resume_optimizer_steps') == 0
        and summary.get('policy_version') == 'native-p6'
        and summary.get('remaining_training_iterations') == 0
        and summary.get('export') == str(LAB / 'experiments/RESUMNATIVEK6UPDATE6/updated'),
        'Actual sixth update/export/all-six fresh-resume pass required')


def validate_ended_leases(state, owners):
    ended = []
    for name, owner in zip(NAMES, owners):
        matches = [row for row in state['leases'] if row.get('id') == name
            and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])]
        controls.require(len(matches) == 1 and matches[0].get('state_at_launch') == 'ended'
            and matches[0].get('ended') is True
            and not any(row.get('id') == name for row in state['active_lab_jobs']),
            'Both exact UPDATE6/P6 leases must already be ended')
        ended.append(copy.deepcopy(matches[0]))
    return ended


def cycle_gate(summary_sha):
    controls.require(summary_sha and SUMMARY.is_file() and p.sha(SUMMARY) == summary_sha,
        'Exact actual sixth-cycle summary SHA required before live resources')
    summary = controls.load(SUMMARY)
    validate_summary(summary)
    owners, pins = [], {str(SUMMARY.relative_to(ROOT)): summary_sha}
    phase_path = LAB / 'experiments/RESUMNATIVEK6UPDATE6/root_actual_complete_update_export_v1.json'
    phase_sha = p.sha(phase_path)
    controls.require(summary['update_export_phase'] == {'path': str(phase_path), 'sha256': phase_sha},
        'Sixth summary must directly pin actual UPDATE6 export phase')
    phase = controls.load(phase_path)
    controls.require(phase['kind'] == 'ROOT_actual_native_update6_export_phase_v1'
        and phase['status'] == 'pass_update_export_only' and phase['actual_optimizer_updates'] == 6
        and phase['current_boot_id'] == BOOT and phase['fresh_all6_resume_verified'] is False,
        'Actual sixth update/export phase required')
    pins[str(phase_path.relative_to(ROOT))] = phase_sha
    for name in NAMES:
        path = LAB / 'experiments' / name / 'parent_owned_v1.json'
        sha = p.sha(path)
        controls.require(summary['source_and_raw_proofs'].get(str(path.relative_to(ROOT))) == sha,
            'Sixth summary must pin both exact actual owner files')
        owner = controls.load(path)
        controls.require(type(owner['main_pid']) is int and owner['main_pid'] > 1
            and type(owner['main_start_ticks']) is int and owner['main_start_ticks'] > 0
            and len(owner['invocation_id']) == 32 and owner['unit'] == 'grpo-lab-' + name.lower() + '.service',
            'Actual original owner epoch required')
        owners.append(owner); pins[str(path.relative_to(ROOT))] = sha
    controls.require([tuple(owner[k] for k in ('main_pid', 'main_start_ticks', 'invocation_id')) for owner in owners]
        == [UPDATE_EPOCH, P6_EPOCH], 'Exact original UPDATE6 and P6 epochs required')
    ended = validate_ended_leases(controls.load(controls.lease.STATE), owners)
    for name, owner, lease in zip(NAMES, owners, ended):
        path = Path(lease['terminal_proof']).resolve()
        sha = lease['terminal_proof_sha256']
        proof_pins = phase['source_and_raw_proofs'] if name == NAMES[0] else summary['source_and_raw_proofs']
        controls.require(path.parent == LAB / 'experiments' / name and p.sha(path) == sha
            and proof_pins.get(str(path.relative_to(ROOT))) == sha,
            'Exact ended lease terminal proof must be pinned by sixth summary/export phase')
        if name == NAMES[0]:
            controls.require(phase['terminal'] == {'path': str(path), 'sha256': sha},
                'UPDATE6 phase must directly bind its exact terminal proof')
        proof = controls.load(path)
        controls.require(proof['original_owner'] == owner and proof['all_original_workers_gone'] is True
            and proof['selected_GPU_apps_absent'] is True and proof['service_actions'] == 0,
            'Original natural terminal proof required')
        pins[str(path.relative_to(ROOT))] = sha
    return {'summary': {'path': str(SUMMARY), 'sha256': summary_sha},
            'exact_ended_leases': ended, 'metadata_source_sha256': pins,
            'all6_fresh_resume_exact': True, 'actual_optimizer_updates': 6}


def stock_gate():
    saved = controls.load(LAB / 'reports/p2p_driver_isolated_ROOT_current_stock_NVML_observation_v1.json')
    observed = next(row['stdout'] for row in saved['commands']
                    if row['argv'] == ['cat', '/proc/driver/nvidia/version'] and row['returncode'] == 0)
    controls.require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT
        and Path('/proc/driver/nvidia/version').read_text() == observed,
        'Exact original boot and saved stock595 driver build required')


def review_gate(path, sha):
    packet = controls.load(PACKET)
    controls.require(path and path.is_relative_to(LAB / 'reports') and sha and p.sha(path) == sha,
        'Exact local ROOT focused source review required')
    review = controls.load(path)
    controls.require(review['kind'] == 'p2p_driver_isolated_ROOT_stock_batch_source_review_v1'
        and review['status'] == 'pass_CPU_source_scope_only' and review['root_focused_review'] is True
        and review['source_sha256'] == packet['execution_source_sha256']
        and review['reviewed_packet'] == {'path': str(PACKET), 'sha256': p.sha(PACKET)},
        'ROOT review must bind the unchanged new execution source and CPU packet')


def admit(manifest, summary_sha, review, review_sha):
    gate = cycle_gate(summary_sha)
    review_gate(review, review_sha)
    stock_gate()
    resources = controls.live_preflight(manifest, OUT)
    manifest['cycle_admission'] = gate
    manifest['source_sha256'].update(gate['metadata_source_sha256'])
    manifest['source_sha256'][str(review.relative_to(ROOT))] = review_sha
    OUT.mkdir(mode=0o700)
    p.create(OUT / 'manifest.json', manifest)
    p.create(OUT / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(OUT / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'root_focused_review': {'path': str(review), 'sha256': review_sha},
        'sixth_cycle_admission': gate, 'optimizer_steps': 0, 'driver_changes': 0,
        'whole_model_or_policy_qualified': False, **resources})
    command = manifest['command'][manifest['command'].index('/usr/bin/python3'):]
    return controls.launch_owned(manifest, OUT, lambda owner: None, allowed=[command])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--sixth-summary-sha'); parser.add_argument('--review', type=Path)
    parser.add_argument('--review-sha')
    args = parser.parse_args()
    manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': IDENT, 'pending_actual_sixth_summary': str(SUMMARY),
                          'resource_request': manifest['resource_request'], 'launch_admitted': False}))
        return
    controls.require(all((args.packet_sha, args.sixth_summary_sha, args.review, args.review_sha)),
        'ROOT execution requires source packet, actual sixth summary and focused review pins')
    owner = admit(manifest, args.sixth_summary_sha, args.review.resolve(), args.review_sha)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'driver_changes': 0,
                      'optimizer_steps': 0, 'project_speedup_measured': False}), flush=True)


if __name__ == '__main__': main()
