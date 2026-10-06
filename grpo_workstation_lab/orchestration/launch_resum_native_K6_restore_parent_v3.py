"""Additive ROOT-only V6 fresh all-six restore, with zero optimizer steps."""
import ast
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import FunctionType

import launch_resum_native_K6_restore_parent_v1 as _V6_parent_source
import launch_resum_native_K6_update_parent_v4 as update
import PP1_three_actor_K6_gate_v1 as gate

R, G, c, p = update.R, update.G, update.c, update.p
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import resum_native_K6_restore_only_v2 as worker
WORKER = Path(worker.__file__)
PARENT_PACKET = worker.RESTORE_PACKET

_inputs_tree = ast.parse(__import__('inspect').getsource(_V6_parent_source.actual_inputs))
_inputs_changes = 0
for node in ast.walk(_inputs_tree):
    if isinstance(node, ast.Constant) and node.value == 'resum_grpo_training_native_value_admissions_v4':
        node.value = 'resum_grpo_training_native_value_admissions_v6'; _inputs_changes += 1
c.require(_inputs_changes == 1, 'Exact original actual-input registry boundary required')
exec(compile(ast.fix_missing_locations(_inputs_tree), __file__, 'exec'), globals())
execute = FunctionType(_V6_parent_source.execute.__code__, globals(), _V6_parent_source.execute.__name__)


def source_pins():
    c.require(p.sha(gate.PACKET) == 'ec12b347d08db3b9b7391ec87240f9958cd324829957aa0d4aab4c0f62dbcf4c', 'Frozen V6 packet required')
    pins = dict(gate.source_pins())
    pending = [Path(__file__), WORKER, G / 'tests/test_resum_native_K6_V6_restore_v1.py']
    seen = set(); directories = (G / 'adapters', G / 'orchestration', G / 'tests', R / 'benchmarks')
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        seen.add(path)
        digest = p.sha(path)
        c.require(str(path.relative_to(R)) not in pins or pins[str(path.relative_to(R))] == digest, 'Frozen restore source differs')
        pins[str(path.relative_to(R))] = digest
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                for directory in directories:
                    candidate = directory / (name.split('.')[0] + '.py')
                    if candidate.is_file(): pending.append(candidate); break
    for path in (gate.PACKET, gate.MODEL_RECEIPT, worker._V6_restore_source.SOURCE_RECORD):
        pins[str(path.relative_to(R))] = p.sha(path)
    for relative, digest in pins.items(): c.require(p.sha(R / relative) == digest, 'Unchanged restore source required')
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import resum_native_K6_restore_only_v2 as restore
manifest=json.load(sys.stdin);expected=Path(sys.argv[3]);original=restore.controls.read_json
restore.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
restore.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_V6_export_restore_CPU_preflight_pass','CUDA_initialized':False,'optimizer_steps':0}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'), str(G / 'orchestration'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')], input=json.dumps(manifest),
        capture_output=True, text=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual V6 CPU restore preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


def build(args):
    if args.update is None:
        c.require(not args.execute, 'Actual immutable V6 export required')
        return None, {'status': 'CPU_V6_restore_dry_actual_export_and_independent_review_required', 'CUDA_initialized': False,
            'launch_admitted': False, 'optimizer_steps': 0, 'physical_gpu_indices': list(range(6)),
            'RAM_bound_GiB': 192, 'cpu_threads': 24, 'timeout_seconds': 1800, 'master_port': 29803,
            'score_scope': 'last_consumed_group_first_original_full_call_exported_vs_resumed_custom_policy',
            'new_native_current_audit_or_native_exact_backward_claim': False}
    c.require(re.fullmatch(r'RESUMNATIVEK6RESTOREV6[A-Z0-9]{1,32}', args.id), 'Fresh explicit V6 restore ID required')
    gate.current_model(); gate.launch_review(args.V6_review); gate.first_cycle_gate(args.first_cycle)
    packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
    pins = source_pins()
    c.require(packet['kind'] == 'resum_native_K6_V6_restore_v1_CPU_candidate' and packet['CPU_checks_status'] == 'pass'
        and packet['CUDA_initialized'] is False and packet['source_sha256'] == pins, 'Exact additive restore CPU packet required')
    review = worker.native.checked(args.restore_review)
    c.require(review['kind'] == 'resum_native_K6_V6_restore_v1_independent_source_review' and review['status'] == 'pass'
        and review['independent_review'] is True and review['source_sha256'] == pins
        and review['reviewed_packet'] == {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)}, 'Independent exact restore source review required')
    export = args.update.resolve(strict=True)
    c.require(c.load(export / 'training_state.json')['contract']['kind'] == 'resum_grpo_training_native_value_v6',
        'This additive runtime path admits actual V6 exports only; unchanged V4 RESTORE1 stays original')
    prepared, provenance = actual_inputs(export, pins)
    artifact = G / 'experiments' / args.id
    command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29803', str(WORKER), '--manifest', str(artifact / 'manifest.json')]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [gpu['uuid'] for gpu in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32, 'docker_slots': 0, 'ports': [29803],
        'timeout_seconds': 1800, 'timeout_stop_seconds': 90, 'disk_free_min_gib': 100, 'disk_output_quota_gib': 2,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    first = gate.first_cycle_gate(args.first_cycle)
    pins.update(first['source_and_raw_proofs'])
    for spec in (args.restore_review, args.V6_review, args.first_cycle, gate.current_model(),
        {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)}): pins.update(gate.pinned(spec))
    manifest = {'schema_version': 1, 'kind': 'resum_native_K6_restore_parent_v3', 'id': args.id,
        'unit': 'grpo-lab-' + args.id.lower() + '.service', 'resource_request': request,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
            'QAT_LAB_GPU_LEASE=1', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *command],
        'source_sha256': dict(sorted(pins.items())), 'update_dir': str(export), 'prepared_rollouts': str(prepared),
        'prepared_provenance': str(provenance), 'original_update_registry': str(update.REGISTRY),
        'current_model_identity': gate.current_model(), 'root_restore_evaluation_authorized': True,
        'optimizer_steps': 0, 'optimizer_admission': False, 'restore_CPU_candidate': {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)},
        'independent_restore_source_review': args.restore_review, 'independent_V6_source_review': args.V6_review,
        'first_actual_cycle': args.first_cycle, 'score_scope': 'exported_vs_resumed_custom_policy_selected_logprobs',
        'custom_forward_native_actor_parity_claim': False, 'fixed_original_full_call': 'last_consumed_group_rollout0_segment0'}
    return manifest, validate_manifest_without_writing(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMNATIVEK6RESTOREV6FINAL1'); parser.add_argument('--update', type=Path)
    for name in ('restore-review', 'V6-review', 'first-cycle'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('restore_review', 'V6_review', 'first_cycle'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit review/first-cycle path and SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__': main()
