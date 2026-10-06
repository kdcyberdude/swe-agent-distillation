"""Root-only concrete Capacity13 dispatch; dry run has no external actions."""
import argparse
import copy
import fcntl
import json
import math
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

PACKET = G / 'reports/qat_bf16_context32k_backward_v13_CPU_candidate.json'
PACKET_SHA = 'ac1e562fd39b5351d4a610baff72aec45dd0e86e8550f77242616a5244459efb'
TEMPLATE = G / 'reports/qat_bf16_context32k_backward_v13_root_template_v1.json'
TEMPLATE_SHA = '323b344203f6d64fa8c3ee2b622a2b3cff32abd5747a6028d6f7f5c2d6ac28a8'
NORM = G / 'reports/actual_matched_cast_norm_two_case_world3_v2_verified_readout_v1.json'
NORM_OUT = G / 'experiments/MATCHEDCASTNORMTWOCASEWORLD3V2'
O = G / 'experiments/BF16CONTEXT32KBACKWARD13'


def load(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def checked(path, sha):
    require(p.sha(path) == sha, 'Frozen dispatch source changed: ' + str(path))
    return load(path)


def verify_pins(pins):
    require(bool(pins), 'Nonempty source pins required')
    for relative, expected in pins.items():
        require(p.sha(R / relative) == expected, 'Source changed: ' + relative)


def source_links(report):
    require(isinstance(report.get('source_and_raw_proofs'), dict), 'Root readout needs exact source_and_raw_proofs')
    return report['source_and_raw_proofs']


def validate_norm(report, manifest, rows):
    require(report.get('factory17_preweight_arm_all_case_gates_passed') is True,
            'Actual factory17 numerical discriminator has not passed')
    require(manifest.get('id') == 'MATCHEDCASTNORMTWOCASEWORLD3V2'
        and manifest.get('segment_indices') == [0, 13], 'Exact actual V2 norm cases required')
    require(len(rows) == 3 and [row.get('rank') for row in rows] == [0, 1, 2], 'All three actual norm ranks required')
    vectors = []
    for row in rows:
        require(row.get('status') == 'matched_cast_norm_two_case_world3_complete'
            and row.get('source_sha256') == manifest['source_sha256']
            and row.get('optimizer_steps') == 0 and row.get('optimizer_admission') is False
            and row.get('head_chunk_size') == 128
            and row.get('allow_bf16_reduced_precision_reduction') is False
            and row.get('thresholds_unchanged') == {'mean_abs': .02, 'max_abs': .1},
            'Actual norm rank scope/source differs')
        phase = row['phases']['actor93_preweight_BF16']
        segments = phase['segments']
        require([segment['segment_index'] for segment in segments] == [0, 13]
            and [len(segment['learner_scores']) for segment in segments] == [216, 35],
            'Actual 216 plus 35 norm scores required')
        scores, expected = [], []
        for segment in segments:
            scores.extend(segment['learner_scores']); expected.extend(segment['actor_raw_scores'])
            require(len(segment['learner_scores']) == len(segment['actor_raw_scores']), 'Norm score counts differ')
            delta = [abs(a - b) for a, b in zip(segment['learner_scores'], segment['actor_raw_scores'])]
            require(all(math.isfinite(value) for value in delta) and sum(delta) / len(delta) <= .02
                and max(delta) <= .1 and segment['parity']['fixed_gate_passed'] is True,
                'Actual individual norm case failed fixed mean/max gate')
        delta = [abs(a - b) for a, b in zip(scores, expected)]
        require(len(scores) == 251 and sum(delta) / 251 <= .02 and max(delta) <= .1
            and phase['token_weighted_parity']['fixed_gate_passed'] is True, 'Actual 251-action norm gate failed')
        vectors.append((scores, expected))
    require(vectors[0] == vectors[1] == vectors[2], 'Actual norm rank score vectors differ')


def norm_gate():
    report = load(NORM)
    pins = source_links(report)
    paths = [NORM_OUT / 'manifest.json', *(NORM_OUT / f'rank_{rank}_result.json' for rank in range(3))]
    for path in paths:
        require(pins.get(str(path.relative_to(R))) == p.sha(path), 'Norm readout missing exact actual raw pin: ' + str(path))
    manifest = load(paths[0]); rows = [load(path) for path in paths[1:]]
    verify_pins(manifest['source_sha256'])
    validate_norm(report, manifest, rows)
    return report, {**{str(path.relative_to(R)): p.sha(path) for path in paths},
                    str(NORM.relative_to(R)): p.sha(NORM)}


def live_preflight(manifest, artifact):
    req = manifest['resource_request']
    require(not artifact.exists(), 'Create-only artifact root already exists')
    require(load(lease.STATE)['active_lab_jobs'] == [], 'All campaign leases must be reconciled before all-six launch')
    require(req['physical_gpu_indices'] == list(range(6)) and req['docker_slots'] == 0, 'Exact six GPUs and zero Docker required')
    hardware = load(G / 'inventory/hardware.json')
    require(req['gpu_uuids'] == [gpu['uuid'] for gpu in hardware['gpus'][:6]], 'Exact campaign UUIDs differ')
    require(hasattr(os, 'pidfd_open'), 'Parent must use system Python with pidfd cleanup support')
    ops = p.Ops()
    require(ops.show(manifest['unit']).get('ActiveState') not in ('active', 'activating'), 'Target unit is already live')
    mem = {line.split(':', 1)[0]: int(line.split()[1]) / 1024**2
           for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:', 'MemAvailable:'))}
    ram = req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib']
    require(req['cpu_threads'] <= (os.cpu_count() or 1) and ram <= mem['MemTotal'] - 32
        and ram <= mem['MemAvailable'], 'Current host resource bounds do not fit')
    require(shutil.disk_usage(G).free / 1024**3 >= req['disk_free_min_gib'] + req['disk_output_quota_gib'], 'Disk reserve does not fit')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True, timeout=8)
    require(not any(line.split(',')[0].strip() in req['gpu_uuids'] for line in apps.splitlines()), 'Campaign GPU has a compute process')
    for index, peak in zip(req['physical_gpu_indices'], req['per_gpu_peak_vram_gib_estimate_by_index']):
        free = float(subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True, timeout=8)) / 1024
        require(free >= peak + req['per_gpu_reserve_gib'], 'GPU memory reserve does not fit')
    for port in req['ports']:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    return {'host_MemAvailable_GiB': mem['MemAvailable'], 'aggregate_RAM_GiB': ram,
            'aggregate_CPU': req['cpu_threads'], 'campaign_GPU_indices': list(range(6)), 'unrelated_GPU6_untouched': True}


def cleanup(owner, artifact):
    p.stop_owned(p.Ops(), owner)
    terminal = p.terminal_owned(p.Ops(), owner)
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(lease.STATE)
        match = lambda row: row.get('id') == artifact.name and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
        for row in state['leases']:
            if match(row): row['state_at_launch'] = 'ended'
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not match(row)]
        lease.atomic_json(lease.STATE, state)
    p.create(artifact / 'parent_dispatch_failure_cleanup_v1.json', {'owner': owner, 'terminal': terminal, 'lease_reconciled': True})


def launch_owned(manifest, artifact, callback, allowed=None):
    result = subprocess.run(['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'),
        str(artifact / 'manifest.json')], capture_output=True, text=True, timeout=45)
    p.create(artifact / 'parent_launch_return_v1.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
    require(result.returncode == 0, result.stderr)
    inner = load(artifact / 'launch.json')
    require(inner['argv'] == lease.systemd_command(manifest), 'Actual bounded systemd command differs')
    if allowed is None:
        start = manifest['command'].index(str(R / 'benchmarks/.venv/bin/torchrun'))
        allowed = [manifest['command'][start:], [str(R / 'benchmarks/.venv/bin/python'), *manifest['command'][start:]]]
    owner = p.identity(p.Ops(), manifest['unit'], allowed,
        invocation=p._returned_invocation(manifest['unit'], inner['stderr']))
    owner['allowed_cmdlines'] = allowed
    require(str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch'], 'Returned launcher PID differs')
    try:
        callback(owner)
        p.create(artifact / 'parent_owned_v1.json', owner)
    except BaseException:
        cleanup(owner, artifact)
        raise
    return owner


def build(require_actual=True):
    candidate = checked(PACKET, PACKET_SHA)
    template = checked(TEMPLATE, TEMPLATE_SHA)
    require(candidate['CPU_guards_passed'] == 4 and candidate['CUDA_initialized'] is False, 'Capacity13 CPU packet differs')
    manifest = copy.deepcopy(template['manifest_template'])
    manifest['unit'] = 'grpo-lab-bf16context32kbackward13.service'
    require(manifest['factory'] == 'qat_bf16_recomputed_policy_v17'
        and manifest['command'][-1] == str(G / 'adapters/qat_bf16_context32k_backward_v13.py')
        and manifest['resource_request']['ports'] == [29740], 'Frozen concrete Capacity13 dispatch differs')
    verify_pins(manifest['source_sha256'])
    extras = {str(path.relative_to(R)): p.sha(path) for path in (PACKET, TEMPLATE, Path(__file__),
        G / 'orchestration/qatservicev90_eval_parent_support_v1.py', G / 'orchestration/lease_run_parallel_v1.py')}
    if require_actual:
        _, actual = norm_gate(); extras.update(actual)
    manifest['source_sha256'].update(extras)
    manifest['status'] = 'root_prepared_one_factory17_fullmodel32768_backward'
    return manifest, template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    manifest, template = build(require_actual=args.execute)
    if not args.execute:
        print(json.dumps({'status': 'CPU_dispatch_dry_run_only', 'pending_actual_norm_readout': str(NORM),
            'id': manifest['id'], 'factory': manifest['factory'], 'tokens': 32768,
            'source_count': len(manifest['source_sha256']), 'optimizer_steps': 0, 'launch_admitted': False}))
        return
    resources = live_preflight(manifest, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', manifest)
    mh = p.sha(O / 'manifest.json')
    focused = copy.deepcopy(template['parent_focused_verification_v1_template'])
    focused.update(manifest_sha256=mh, source_sha256=manifest['source_sha256'], root_authorized_focused_delta=True)
    p.create(O / 'parent_focused_verification_v1.json', focused)
    admission = copy.deepcopy(template['parent_admission_v1_template'])
    admission.update(root_authorized_once=True, manifest_sha256=mh,
        focused_verification_sha256=p.sha(O / 'parent_focused_verification_v1.json'), **resources)
    p.create(O / 'parent_admission_v1.json', admission)
    def bind(owner):
        gate = copy.deepcopy(template['parent_custom_backward_review_admission_v1_template'])
        gate.update(invocation_id=owner['invocation_id'], manifest_sha256=mh,
            source_sha256=manifest['source_sha256'], original_owner=owner)
        p.create(O / 'parent_custom_backward_review_admission_v1.json', gate)
    owner = launch_owned(manifest, O, bind)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__':
    main()
