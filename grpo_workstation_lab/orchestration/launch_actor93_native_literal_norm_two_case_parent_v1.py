"""Root dispatch for one literalnorm diagnostic; default dry run has no actions."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k13_parent_v1 as controls

p, lease = controls.p, controls.lease
PACKET = G / 'reports/actor93_native_literal_norm_two_case_world3_4090_v1_CPU_candidate.json'
TEMPLATE = G / 'reports/actor93_native_literal_norm_two_case_world3_4090_v1_root_template.json'
O = G / 'experiments/ACTOR93NATIVELITERALNORMTWOCASEWORLD34090V1'


def build(packet_sha=None):
    if packet_sha is not None:
        controls.require(p.sha(PACKET) == packet_sha, 'Frozen CPU packet SHA differs')
    candidate = controls.load(PACKET)
    controls.require(candidate['CPU_tests_passed'] == 2 and candidate['CUDA_initialized'] is False,
        'Focused literalnorm CPU guards have not passed')
    controls.require(p.sha(TEMPLATE) == candidate['root_template_sha256'], 'Frozen root template differs')
    manifest = controls.load(TEMPLATE)['manifest']
    controls.verify_pins(manifest['source_sha256'])
    manifest['source_sha256'].update({str(path.relative_to(R)): p.sha(path) for path in (PACKET, TEMPLATE)})
    return manifest


def live_preflight(manifest):
    controls.require(not O.exists(), 'Create-only output root already exists')
    controls.require(hasattr(os, 'pidfd_open'), 'Use system Python for exact PID cleanup')
    req = manifest['resource_request']; ops = p.Ops()
    controls.require(ops.show(manifest['unit']).get('ActiveState') not in ('active', 'activating'), 'Unit already active')
    live = [row for row in controls.load(lease.STATE)['leases']
        if ops.show(row['unit']).get('ActiveState') in ('active', 'activating')]
    controls.require(not any(set(row['gpu_uuids']) & set(req['gpu_uuids']) or set(row['ports']) & set(req['ports']) for row in live),
        'GPU or port conflicts with a live exact lease')
    cpu = req['cpu_threads'] + sum(row['cpu_threads'] for row in live)
    ram = req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] + sum(
        row['host_ram_peak_gib_estimate'] + row['host_ram_reserve_gib'] for row in live)
    mem = {line.split(':', 1)[0]: int(line.split()[1]) / 1024**2 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith(('MemTotal:', 'MemAvailable:'))}
    controls.require(cpu <= (os.cpu_count() or 1) and ram <= mem['MemTotal'] - 32
        and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] <= mem['MemAvailable'], 'Aggregate host resource bounds do not fit')
    controls.require(shutil.disk_usage(G).free / 1024**3 >= req['disk_free_min_gib'] + req['disk_output_quota_gib'], 'Disk reserve does not fit')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True, timeout=8)
    controls.require(not any(line.split(',')[0].strip() in req['gpu_uuids'] for line in apps.splitlines()), 'Selected4090 GPU already has compute')
    for index in req['physical_gpu_indices']:
        free = float(subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=8)) / 1024
        controls.require(free >= req['per_gpu_peak_vram_gib_estimate'] + req['per_gpu_reserve_gib'], 'Selected GPU reserve does not fit')
    for port in req['ports']:
        with socket.socket() as connection: connection.bind(('127.0.0.1', port))
    return {'aggregate_live_CPU': cpu, 'aggregate_live_RAM_GiB': ram,
        'campaign_GPU_indices': req['physical_gpu_indices'], 'concurrent_independent_leases': len(live)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    args = parser.parse_args()
    controls.require(not args.execute or args.packet_sha is not None, 'Root execution requires the reviewed concrete packet SHA')
    manifest = build(args.packet_sha)
    if not args.execute:
        print(json.dumps({'CPU_dry_run_only': True, 'id': manifest['id'], 'source_count': len(manifest['source_sha256']),
            'physical_GPU_indices': [2, 3, 4], 'full_model_loaded': True, 'optimizer_steps': 0}))
        return
    resources = live_preflight(manifest)
    O.mkdir(mode=0o700); p.create(O / 'manifest.json', manifest)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'CPU_candidate_sha256': p.sha(PACKET),
        'optimizer_steps': 0, 'scope': 'One genuine two-case nativefactory23 literalnorm diagnostic; no optimizer admission', **resources})
    owner = controls.launch_owned(manifest, O, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__': main()
