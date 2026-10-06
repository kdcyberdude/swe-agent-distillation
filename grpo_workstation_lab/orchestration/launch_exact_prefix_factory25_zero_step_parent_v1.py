"""Root-owned diagnostic: exact checkpoint1, fresh group2, zero optimizer steps."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import FunctionType

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_resum_native_K6_restore_parent_v1 as restore_parent

c, p = restore_parent.c, restore_parent.p
WORKER = G / 'adapters/exact_prefix_factory25_zero_step_worker_v3.py'
API_PACKET = G / 'reports/exact_prefix_factory25_zero_step_benchmark_v3_CPU_candidate.json'
API_PACKET_SHA = 'ccbbdb95f5593278df4e6099cc834ff566d7473dcabe1dc4628e161bbaa68b71'
PARENT_PACKET = G / 'reports/launch_exact_prefix_factory25_zero_step_parent_v1_CPU_candidate.json'


def source_pins():
    scan = FunctionType(restore_parent.source_pins.__code__,
        {**restore_parent.__dict__, '__file__': __file__, 'WORKER': WORKER})
    pins = scan()
    api = c.checked(API_PACKET, API_PACKET_SHA)
    for relative, sha in api['source_sha256'].items():
        c.require(relative not in pins or pins[relative] == sha, 'Sealed prefix/restore common source changed')
        pins[relative] = sha
    for path in (API_PACKET, G / 'tests/test_exact_prefix_factory25_zero_step_parent_v1.py'):
        pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import exact_prefix_factory25_zero_step_worker_v3 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_checkpoint1_fresh_next_group_zero_step_CPU_preflight_pass',
 'CUDA_initialized':False,'optimizer_steps':0,'production_admission':False}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code,
        str(G / 'adapters'), str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual prefix benchmark CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


def build(args):
    c.require(re.fullmatch(r'RESUMEXACTPREFIX[A-Z0-9]{1,48}', args.id), 'Exact fresh benchmark ID required')
    artifact = G / 'experiments' / args.id
    c.require(not artifact.exists(), 'Create-only benchmark namespace already exists')
    pins = source_pins()
    c.verify_pins(pins)
    names = ('update', 'rollouts', 'provenance', 'native_current_values', 'model_receipt')
    supplied = [getattr(args, name) is not None for name in names]
    if not any(supplied) and args.model_receipt_sha is None:
        c.require(not args.execute, 'Execution requires actual checkpoint1 and all fresh group2 inputs')
        return None, {'status': 'CPU_prefix_dry_pending_actual_checkpoint1_fresh_next_group',
            'launch_admitted': False, 'CUDA_initialized': False, 'optimizer_steps': 0,
            'production_admission': False, 'physical_gpu_indices': list(range(6)),
            'cpu_threads': 24, 'host_RAM_bound_GiB': 192, 'master_port': 29801,
            'timeout_seconds': 10800, 'comparison_tolerance': None}
    c.require(all(supplied), 'All exact checkpoint1/fresh-group2/model-receipt paths required')
    c.require(bool(args.model_receipt_sha), 'Explicit current model receipt SHA required')
    c.checked(args.model_receipt.resolve(), args.model_receipt_sha)
    export = args.update.resolve()
    prepared, provenance = restore_parent.actual_inputs(export, pins)
    paths = {name: getattr(args, name).resolve() for name in names}
    for path in paths.values():
        c.require(path.is_relative_to(G / 'experiments') or path.is_relative_to(G / 'reports'),
            'Actual benchmark inputs must be local campaign artifacts')
        if path.is_file():
            pins[str(path.relative_to(R))] = p.sha(path)
    group_manifest = paths['provenance'].parent / 'manifest.json'
    c.require(group_manifest.is_file(), 'Actual fresh-group2 manifest required')
    pins[str(group_manifest.relative_to(R))] = p.sha(group_manifest)
    command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29801', str(WORKER), '--manifest', str(artifact / 'manifest.json')]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [gpu['uuid'] for gpu in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
        'docker_slots': 0, 'ports': [29801], 'timeout_seconds': 10800, 'timeout_stop_seconds': 90,
        'disk_free_min_gib': 100, 'disk_output_quota_gib': 3,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    manifest = {'schema_version': 1, 'kind': 'exact_prefix_factory25_zero_step_parent_v1',
        'id': args.id, 'unit': 'grpo-lab-' + args.id.lower() + '.service', 'resource_request': request,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *command],
        'source_sha256': dict(sorted(pins.items())), 'update_dir': str(export),
        'prepared_rollouts': str(prepared), 'prepared_provenance': str(provenance),
        'original_update_registry': str(restore_parent.update.REGISTRY),
        'current_model_identity': {'path': str(paths['model_receipt']), 'sha256': args.model_receipt_sha},
        'benchmark_prepared_rollouts': str(paths['rollouts']), 'benchmark_provenance': str(paths['provenance']),
        'benchmark_native_current_values': str(paths['native_current_values']),
        'root_restore_evaluation_authorized': True, 'optimizer_steps': 0, 'optimizer_admission': False,
        'production_admission': False, 'benchmark_mode': 'same_checkpoint1_fresh_next_group_zero_step',
        'candidate_checkpoint_consumption': False, 'diagnostic_local_gradients': True,
        'comparison_tolerance': None, 'end_to_end_half_elapsed_verified': False}
    return manifest, validate_manifest_without_writing(manifest)


def execute(manifest, ready):
    artifact = Path(manifest['resource_request']['artifact_root'])
    resources = c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700)
    p.create(artifact / 'manifest.json', manifest)
    p.create(artifact / 'parent_actual_checkpoint1_group2_CPU_preflight_v1.json', ready)
    p.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(artifact / 'manifest.json'), 'optimizer_steps': 0,
        'optimizer_admission': False, 'production_admission': False, 'no_swap': True, **resources})
    owner = c.launch_owned(manifest, artifact, lambda owner: None)
    return {'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0,
        'production_admission': False, 'candidate_checkpoint_consumption': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--model-receipt-sha')
    parser.add_argument('--id', default='RESUMEXACTPREFIX1')
    for name in ('update', 'rollouts', 'provenance', 'native-current-values', 'model-receipt'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact benchmark CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__':
    main()
