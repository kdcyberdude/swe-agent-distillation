"""ROOT-only historical BASE six-call cache diagnostic, after verified first cycle."""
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
import launch_resum_native_K6_restore_parent_v1 as frozen_parent
import single5090_native_K6_launch_chain_gate_v1 as cycle_gate

c, p = frozen_parent.c, frozen_parent.p
WORKER = G / 'adapters/qat_native_marlin_BASE_partial_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_qat_native_marlin_BASE_partial_parent_v1_CPU_candidate.json'
AUDIT = G / 'reports/qat_native_marlin_BASE_partial_source_audit_v1.json'
GROUP = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'


def source_pins():
    scan = FunctionType(frozen_parent.source_pins.__code__,
        {**frozen_parent.__dict__, '__file__': __file__, 'WORKER': WORKER})
    pins = scan()
    for path in (AUDIT, G / 'reports/qat_native_marlin_short_CPU_cache_source_audit_v1.json',
        G / 'tests/test_qat_native_marlin_BASE_partial_v1.py',
        G / 'tests/test_qat_native_marlin_short_CPU_cache_v1.py'):
        pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import qat_native_marlin_BASE_partial_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
_,_,inputs=worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'historical_BASE_partial_actual_input_CPU_preflight_pass','CUDA_initialized':False,
 'original_group_calls':inputs['plan']['original_calls'],'selected_original_calls':6,'optimizer_steps':0,
 'exports':0,'input_consumption':False,'checkpoint_consumption':False,'complete_group_backward':False,
 'complete_cycle_verified':False,'full_K6_speed_qualification':False}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual BASE partial CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


def build(args):
    c.require(re.fullmatch(r'RESUMBASECACHE[A-Z0-9]{1,48}', args.id), 'Fresh separate BASE diagnostic namespace required')
    artifact = G / 'experiments' / args.id
    c.require(not artifact.exists(), 'Create-only BASE diagnostic namespace already exists')
    pins = source_pins()
    c.verify_pins(pins)
    if args.first_cycle_receipt is None and args.first_cycle_receipt_sha is None:
        c.require(not args.execute, 'Actual completed first-cycle receipt required before BASE diagnostic')
        return None, {'status': 'CPU_BASE_partial_dry_pending_verified_first_cycle', 'launch_admitted': False,
            'CUDA_initialized': False, 'optimizer_steps': 0, 'exports': 0, 'input_consumption': False,
            'checkpoint_consumption': False, 'partial_workload': True, 'selected_original_calls': 6,
            'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
            'physical_gpu_indices': list(range(6)), 'host_RAM_bound_GiB': 192, 'timeout_seconds': 1800}
    c.require(args.first_cycle_receipt is not None and bool(args.first_cycle_receipt_sha),
        'Exact actual first-cycle path and SHA both required')
    cycle = {'path': str(args.first_cycle_receipt.resolve()), 'sha256': args.first_cycle_receipt_sha}
    cycle_gate.first_cycle_gate(cycle)
    model = cycle_gate.current_model()
    paths = [GROUP / 'prepared_rollouts.json', GROUP / 'preparation_proof.json',
        GROUP / 'native_current_head_values_v1/native_current_values.json', GROUP / 'manifest.json',
        GROUP / 'complete_group_binding_v1.json', Path(cycle['path']), Path(model['path'])]
    for path in paths: pins[str(path.relative_to(R))] = p.sha(path)
    command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29801', str(WORKER), '--manifest', str(artifact / 'manifest.json')]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [gpu['uuid'] for gpu in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
        'docker_slots': 0, 'ports': [29801], 'timeout_seconds': 1800, 'timeout_stop_seconds': 90,
        'disk_free_min_gib': 100, 'disk_output_quota_gib': 3,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    manifest = {'schema_version': 1, 'kind': 'qat_native_marlin_BASE_partial_parent_v1', 'id': args.id,
        'unit': 'grpo-lab-' + args.id.lower() + '.service', 'resource_request': request,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
            'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *command], 'source_sha256': dict(sorted(pins.items())),
        'benchmark_prepared_rollouts': str(paths[0]), 'benchmark_provenance': str(paths[1]),
        'benchmark_native_current_values': str(paths[2]), 'first_cycle_receipt': cycle, 'current_model_identity': model,
        'root_restore_evaluation_authorized': True, 'optimizer_steps': 0, 'optimizer_admission': False,
        'production_admission': False, 'exports': 0, 'input_consumption': False, 'candidate_checkpoint_consumption': False,
        'benchmark_mode': 'historical_initial_BASE_group1_partial_zero_step', 'partial_workload': True,
        'selected_original_calls': 6, 'selection': 'first_real_original_call_per_rank', 'cache_storage_diagnostic': True,
        'comparison_branches': ['baseline', 'whole_cpu_cache'], 'checkpoint_loads': 0, 'initial_model_loads': 1,
        'gradient_comparison': 'named_unclipped_gradients_no_new_tolerance', 'comparison_tolerance': None,
        'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False}
    return manifest, validate_manifest_without_writing(manifest)


def execute(manifest, ready):
    artifact = Path(manifest['resource_request']['artifact_root'])
    resources = c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700)
    p.create(artifact / 'manifest.json', manifest)
    p.create(artifact / 'parent_actual_BASE_partial_CPU_preflight_v1.json', ready)
    p.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(artifact / 'manifest.json'), 'optimizer_steps': 0,
        'optimizer_admission': False, 'production_admission': False, 'no_swap': True, **resources})
    owner = c.launch_owned(manifest, artifact, lambda owner: None)
    return {'launched_once': True, 'original_owner': owner, 'partial_workload': True, 'optimizer_steps': 0,
        'exports': 0, 'input_consumption': False, 'checkpoint_consumption': False, 'production_admission': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMBASECACHEPARTIAL1')
    parser.add_argument('--first-cycle-receipt', type=Path)
    parser.add_argument('--first-cycle-receipt-sha')
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact BASE diagnostic CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__':
    main()
