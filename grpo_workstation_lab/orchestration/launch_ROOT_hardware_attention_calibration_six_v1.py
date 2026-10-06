"""ROOT-owned bounded original deterministic FP32 attention reference; default CPU dry."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

import launch_context32k13_parent_v1 as c
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as closure

R, G, p, lease = c.R, c.G, c.p, c.lease
O = G / 'experiments/HARDWAREATTENTIONCAL6V1'
LEAF = G / 'adapters/hardware_attention_calibration_six_v1.py'
READY = G / 'reports/hardware_attention_calibration_six_v1_CPU_preparation.json'
READY_SHA = None
COMPLETE = G / 'experiments/RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1/ROOT_actual_update_export_original_factory_fresh_complete_v1.json'
GPU_QUERY = 'index,uuid,clocks.current.sm,clocks.current.memory,clocks.max.sm,utilization.gpu,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current'


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def link(path):
    return {'path': str(path), 'sha256': p.sha(path)}


def build():
    packet = c.checked(READY, READY_SHA or p.sha(READY))
    c.require(packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0,
        'Exact CPU-only leaf preparation required')
    for name, digest in packet['source_sha256'].items():
        c.require(p.sha(Path(name)) == digest, 'Prepared probe source changed')
    gpu_uuids = [row['uuid'] for row in c.load(G / 'inventory/hardware.json')['gpus'][:6]]
    entry = ['/usr/bin/python3', str(LEAF), '--execute', '--output', str(O / 'measurements')]
    command = ['env', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
        'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
        'PYTHONDONTWRITEBYTECODE=1', 'PYTHONPATH=' + str(R / 'benchmarks/.venv/lib/python3.12/site-packages'), *entry]
    sources = dict(packet['source_sha256'])
    for path in (Path(__file__), READY, Path(c.__file__), Path(closure.__file__), Path(p.__file__), Path(lease.__file__)):
        sources[str(path)] = p.sha(path)
    manifest = {'kind': 'ROOT_fixed_six_original_attention_calibration_v1',
        'id': O.name, 'unit': 'grpo-lab-hardwareattentioncal6v1.service', 'command': command,
        'source_sha256': sources, 'CPU_preparation': link(READY),
        'model_payload_reads': 0, 'optimizer_steps': 0, 'GPU6_touched': False,
        'absolute_ceiling_or_training_qualification': False,
        'resource_request': {'artifact_root': str(O), 'physical_gpu_indices': list(range(6)),
            'gpu_uuids': gpu_uuids, 'docker_slots': 0, 'ports': [29848],
            'cpu_threads': 16, 'host_ram_peak_gib_estimate': 12, 'host_ram_reserve_gib': 8,
            'per_gpu_peak_vram_gib_estimate_by_index': [5] * 6, 'per_gpu_reserve_gib': 2,
            'disk_free_min_gib': 32, 'disk_output_quota_gib': .1,
            'timeout_seconds': 180, 'timeout_stop_seconds': 30}}
    return manifest, entry


def execute(manifest, entry):
    deadline = time.monotonic() + 1800
    while not COMPLETE.exists():
        c.require(time.monotonic() < deadline, 'CURRENT fresh closure did not complete in the bounded wait')
        print(json.dumps({'event': 'waiting_CURRENT_natural_fresh_and_lease_closure', **stamp()}), flush=True)
        time.sleep(15)
    completed = c.load(COMPLETE)
    c.require(completed['kind'] == 'ROOT_actual_CURRENT_matched_arm_complete_v1'
        and completed['status'] == 'pass' and completed['all_GPU_phases_complete'] is True,
        'Successful original fresh restore and closures required before calibration')
    for name in ('update_closure', 'fresh_closure'):
        c.checked(Path(completed[name]['path']), completed[name]['sha256'])
    resources = c.live_preflight(manifest, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', manifest)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest': link(O / 'manifest.json'), 'preceding_closed_cycle': link(COMPLETE),
        'resources': resources, 'start': stamp()})
    owner = c.launch_owned(manifest, O, lambda owner: None, allowed=[entry])
    print(json.dumps({'event': 'hardware_calibration_owned_six_GPU_launch', 'owner': owner}), flush=True)
    ops = p.Ops()
    with (O / 'passive_clock_samples_v1.jsonl').open('x') as handle:
        while ops.show(owner['unit'])['ActiveState'] in ('active', 'activating', 'deactivating'):
            before = stamp()
            sample = subprocess.run(['nvidia-smi', '-i', '0,1,2,3,4,5', '--query-gpu=' + GPU_QUERY,
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
            c.require(sample.returncode == 0, 'Passive selected-card clock query failed')
            handle.write(json.dumps({'before': before, 'after': stamp(), 'query': GPU_QUERY,
                'csv': sample.stdout}) + '\n')
            handle.flush()
            time.sleep(.1)
    terminal = p.terminal_owned(ops, owner)
    outcome = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    fields = dict(line.split('=', 1) for line in outcome.stdout.splitlines() if '=' in line)
    c.require(terminal['state'] == 'inactive' and outcome.returncode == 0
        and fields == {'Result': 'success', 'ExecMainStatus': '0'}, 'Natural successful calibration required')
    result = c.load(O / 'measurements/result.json')
    c.require(result['kind'] == 'hardware_attention_calibration_six_complete_v1', 'Six completed calibration ranks required')
    rows = [c.load(O / 'measurements' / f'rank{rank}.json') for rank in range(6)]
    c.require([row['physical_index'] for row in rows] == list(range(6))
        and all(row['torch_peak_reserved_device_bytes'] <= 4 * 1024 ** 3 for row in rows),
        'Fixed six distinct cards and measured memory caps required')
    apps = ops.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], timeout=8)
    c.require(apps.returncode == 0 and all(line.split(',')[0].strip() not in manifest['resource_request']['gpu_uuids']
        for line in apps.stdout.splitlines() if line.strip()), 'Calibration GPU contexts must be gone')
    p.create(O / 'root_actual_natural_terminal_v1.json', {'owner': owner, 'terminal': terminal, 'outcome': fields, **stamp()})
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, retired = closure.retire_exact_lease(c.load(lease.STATE), O, owner,
            link(O / 'root_actual_natural_terminal_v1.json'), stamp()['UTC'])
        lease.atomic_json(lease.STATE, state)
    p.create(O / 'root_actual_calibration_closed_v1.json', {'status': 'pass',
        'owner': link(O / 'parent_owned_v1.json'), 'manifest': link(O / 'manifest.json'),
        'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
        'results': link(O / 'measurements/result.json'),
        'ranks': [link(O / 'measurements' / f'rank{rank}.json') for rank in range(6)],
        'clock_samples': link(O / 'passive_clock_samples_v1.jsonl'),
        'GPU6_touched': False, 'absolute_ceiling_or_training_qualification': False, **stamp()})
    print(json.dumps({'event': 'actual_hardware_calibration_closed', 'receipt': link(O / 'root_actual_calibration_closed_v1.json')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preparation-sha')
    args = parser.parse_args()
    global READY_SHA
    READY_SHA = args.preparation_sha
    c.require(not args.execute or READY_SHA is not None, 'Exact preparation SHA required for execution')
    manifest, entry = build()
    if args.execute:
        execute(manifest, entry)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))


if __name__ == '__main__':
    main()
