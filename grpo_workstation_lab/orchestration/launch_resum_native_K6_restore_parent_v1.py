"""Root-owned zero-step restore of an actual first final-V4 native update."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_resum_native_K6_update_parent_v2 as update
c, p = update.c, update.p
WORKER = G / 'adapters/resum_native_K6_restore_only_v1.py'
PARENT_PACKET = G / 'reports/launch_resum_native_K6_restore_parent_v1_CPU_candidate.json'
MODEL_PROOF = G / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
MODEL_PROOF_SHA = '9799ebd9a83f9090f3a461ae041063f2dc16fe977c2b8480e1bebd7c2e89ab9a'


def source_pins():
    pins = dict(c.checked(update.PACKET, update.PACKET_SHA)['source_sha256'])
    pending = [Path(__file__), WORKER, Path(update.__file__), Path(c.__file__),
        G / 'tests/test_resum_native_K6_restore_only_v1.py']
    directories = (G / 'adapters', G / 'orchestration', G / 'tests', R / 'benchmarks')
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        pins[str(path.relative_to(R))] = p.sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                for directory in directories:
                    candidate = directory / (name.split('.')[0] + '.py')
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    for path in (update.PACKET, update.REVIEW, MODEL_PROOF):
        pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def actual_inputs(export, pins):
    c.require(export.is_relative_to(G / 'experiments') and export.is_dir()
        and not export.name.endswith('.partial') and not export.with_name(export.name + '.partial').exists(),
        'Actual immutable published export required')
    registry = c.load(update.REGISTRY)
    record = registry.get('admissions', {}).get(str(export))
    c.require(registry.get('kind') == 'resum_grpo_training_native_value_admissions_v4'
        and isinstance(record, dict) and record.get('status') == 'approved', 'Actual original V4 update registry required')
    parent_manifest = Path(record['launcher_manifest_path'])
    c.require(p.sha(parent_manifest) == record['launcher_manifest_sha256'], 'Original update launcher changed')
    original = c.load(parent_manifest)
    command = original['command']
    prepared = Path(command[command.index('--rollouts') + 1]).resolve()
    provenance = Path(command[command.index('--provenance') + 1]).resolve()
    native_values = Path(command[command.index('--native-current-values') + 1]).resolve()
    metadata = c.load(export / 'training_state.json')
    c.require(record['source_sha256'] == c.load(update.PACKET)['source_sha256']
        and original['runtime_contract'] == record['runtime_contract'] == metadata['runtime_contract']
        and Path(command[command.index('--output') + 1]).resolve() == export,
        'Exact original V4 source/runtime/published output required')
    paths = [export / name for name in ('training_state.json', 'adapter_model.safetensors',
        'adapter_manifest.json', 'adapter_config.json')]
    paths += [export / f'{name}-rank{rank}.{suffix}' for rank in range(6)
        for name, suffix in (('update', 'json'), ('optimizer', 'pt'), ('rng', 'pt'))]
    parity = c.load(export / 'update-rank0.json')['parity']
    for link in [*parity['audit_receipts'].values(), *record['prerequisites'].values(), record['independent_review']]:
        path = Path(link['path']).resolve()
        c.require(p.sha(path) == link['sha256'], 'Original audit/admission/review changed')
        paths.append(path)
    paths += [prepared, provenance, native_values, update.REGISTRY, parent_manifest]
    paths += [parent_manifest.parent / name for name in ('parent_owned_v1.json', 'parent_admission_v1.json',
        'parent_worker_release_v1.json')]
    for path in paths:
        c.require(path.is_relative_to(R) and path.is_file(), 'Actual original artifact required: ' + str(path))
        pins[str(path.relative_to(R))] = p.sha(path)
    return prepared, provenance


def build(args):
    packet = c.checked(update.PACKET, update.PACKET_SHA)
    review = c.checked(update.REVIEW, update.REVIEW_SHA)
    c.require(review['status'] == 'pass' and review['source_sha256'] == packet['source_sha256'],
        'Frozen final V4 independent review required')
    c.checked(MODEL_PROOF, MODEL_PROOF_SHA)
    pins = source_pins()
    c.verify_pins(pins)
    if args.update is None:
        c.require(not args.execute, 'Execution requires --update with an actual published first export')
        return None, {'status': 'CPU_restore_dry_pending_actual_first_export', 'launch_admitted': False,
            'optimizer_steps': 0, 'CUDA_initialized': False, 'factory': 'qat_bf16_recomputed_policy_v25',
            'physical_gpu_indices': list(range(6)), 'cpu_threads': 24, 'host_RAM_bound_GiB': 192,
            'master_port': 29799, 'timeout_seconds': 1800,
            'score_scope': 'exported_vs_resumed_custom_policy_selected_logprobs',
            'custom_forward_native_actor_parity_claim': False}
    c.require(args.id.startswith('RESUMNATIVEK6RESTORE') and args.id[len('RESUMNATIVEK6RESTORE'):].isdigit(),
        'Exact fresh first-update restore ID required')
    export = args.update.resolve()
    prepared, provenance = actual_inputs(export, pins)
    artifact = G / 'experiments' / args.id
    command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29799', str(WORKER), '--manifest', str(artifact / 'manifest.json')]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [gpu['uuid'] for gpu in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
        'docker_slots': 0, 'ports': [29799], 'timeout_seconds': 1800, 'timeout_stop_seconds': 90,
        'disk_free_min_gib': 100, 'disk_output_quota_gib': 2,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    manifest = {'schema_version': 1, 'kind': 'resum_native_K6_restore_parent_v1', 'id': args.id,
        'unit': 'grpo-lab-' + args.id.lower() + '.service', 'resource_request': request,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *command],
        'source_sha256': dict(sorted(pins.items())), 'update_dir': str(export),
        'prepared_rollouts': str(prepared), 'prepared_provenance': str(provenance),
        'original_update_registry': str(update.REGISTRY), 'current_model_identity': update.link(MODEL_PROOF),
        'root_restore_evaluation_authorized': True, 'optimizer_steps': 0, 'optimizer_admission': False,
        'source_graph_stable_across_six_updates': True,
        'score_scope': 'exported_vs_resumed_custom_policy_selected_logprobs',
        'custom_forward_native_actor_parity_claim': False}
    return manifest, validate_manifest_without_writing(manifest)


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import resum_native_K6_restore_only_v1 as restore
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=restore.controls.read_json
restore.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
restore.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_first_export_restore_CPU_preflight_pass','CUDA_initialized':False,'optimizer_steps':0}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual first-export CPU restore preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


def execute(manifest, ready):
    artifact = Path(manifest['resource_request']['artifact_root'])
    resources = c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700)
    p.create(artifact / 'manifest.json', manifest)
    p.create(artifact / 'parent_actual_published_restore_CPU_preflight_v1.json', ready)
    p.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(artifact / 'manifest.json'), 'optimizer_steps': 0,
        'optimizer_admission': False, 'no_swap': True, **resources})
    owner = c.launch_owned(manifest, artifact, lambda owner: None)
    return {'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0,
        'all_six_adapter_AdamW_RNG_reload_required': True, 'first_original_call_selected_scores_exact_required': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMNATIVEK6RESTORE1')
    parser.add_argument('--update', type=Path)
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact restore CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__':
    main()
