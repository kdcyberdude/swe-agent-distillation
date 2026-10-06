"""Fresh single-5090 bounded component parent; only ROOT may execute."""
import argparse
import copy
import json
from pathlib import Path
import re
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_actor93_marlin_geometry_component_parent_v4 as old_parent
import local_head8_attention_component_v1 as probe

controls, p = old_parent.controls, old_parent.p
PACKET = LAB / 'reports/local_head8_attention_component_v1_CPU_candidate.json'
MODEL_RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
DEFAULT_ID = 'LOCALHEAD8ATTENTION5090V1'


def build(identity=DEFAULT_ID, gpu_index=0, port=29821, include_packet=False):
    controls.require(type(identity) is str and re.fullmatch(r'LOCALHEAD8ATTENTION[A-Z0-9]{1,40}', identity), 'Fresh component identity required')
    controls.require(type(gpu_index) is int and gpu_index in (0, 1, 5), 'ROOT must select one spare5090')
    controls.require(type(port) is int and 1024 <= port <= 65535, 'Private one-rank rendezvous port required')
    probe.reused.shared.model_identity(MODEL_RECEIPT)
    hardware = controls.load(LAB / 'inventory/hardware.json')['gpus']
    out = LAB / 'experiments' / identity
    request = {'artifact_root': str(out), 'physical_gpu_indices': [gpu_index], 'gpu_uuids': [hardware[gpu_index]['uuid']],
        'ports': [port], 'cpu_threads': 2, 'host_ram_peak_gib_estimate': 7, 'host_ram_reserve_gib': 1,
        'docker_slots': 0, 'per_gpu_peak_vram_gib_estimate': 4, 'per_gpu_reserve_gib': 1,
        'disk_free_min_gib': 50, 'disk_output_quota_gib': 1, 'timeout_seconds': 900, 'timeout_stop_seconds': 30}
    paths = [Path(__file__).resolve(), Path(probe.__file__).resolve(), Path(probe.reused.__file__).resolve(),
        Path(probe.reused.shared.__file__).resolve(), Path(probe.screen.__file__).resolve(),
        Path(old_parent.__file__).resolve(), Path(controls.__file__).resolve(), Path(p.__file__).resolve(),
        LAB / 'orchestration/lease_run.py', LAB / 'orchestration/lease_run_parallel_v1.py',
        LAB / 'inventory/hardware.json', MODEL_RECEIPT,
        ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/config.json',
        LAB / 'adapters/qat_bf16_context32k_backward_v5.py', LAB / 'adapters/qat_load_probe.py',
        LAB / 'adapters/gemma_local_head8_attention_v1.py',
        LAB / 'tests/test_gemma_local_head8_attention_v1.py', LAB / 'tests/test_local_head8_attention_component_v1.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/autograd/function.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/autograd/graph.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py']
    paths.extend(LAB / f'adapters/gemma_tiled_efficient_training_v{version}.py' for version in range(1, 9))
    pins = {str(path.relative_to(ROOT)): p.sha(path) for path in paths}
    if include_packet:
        packet = controls.load(PACKET)
        controls.require(packet['source_sha256'] == pins and packet['CPU_checks_passed'] == 7
            and packet['CUDA_initialized'] is False, 'Exact sealed CPU component packet required')
        pins[str(PACKET.relative_to(ROOT))] = p.sha(PACKET)
    command = ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', f'CUDA_VISIBLE_DEVICES={gpu_index}',
        'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2', 'PYTHONDONTWRITEBYTECODE=1', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1',
        str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1', '--nproc-per-node=1', '--max-restarts=0',
        '--master-addr=127.0.0.1', f'--master-port={port}', str(Path(probe.__file__).resolve()), '--manifest', str(out / 'manifest.json')]
    return {'schema_version': 1, 'kind': 'root_local_head8_attention_component_v1', 'id': identity,
        'unit': 'grpo-lab-' + identity.lower() + '.service', 'command': command, 'resource_request': request,
        'source_sha256': pins, 'component_contract': copy.deepcopy(probe.CONTRACT), 'root_authorized_once': True,
        'model_identity_receipt': str(MODEL_RECEIPT), 'full_model_loaded': False, 'optimizer_steps': 0,
        'whole_model_or_policy_qualified': False, 'exact_native_backward_claim': False}


def preflight_manifest(path):
    manifest = controls.load(path)
    expected = build(manifest['id'], manifest['resource_request']['physical_gpu_indices'][0],
                     manifest['resource_request']['ports'][0], include_packet=True)
    controls.require(manifest == expected, 'Exact source/owner/resources/local component manifest differs')
    config = controls.load(ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/config.json')['text_config']
    controls.require((config['num_attention_heads'], config['num_key_value_heads'], config['head_dim'], config['sliding_window'])
        == (32, 16, 256, 1024), 'Actual local Gemma geometry changed')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default=DEFAULT_ID); parser.add_argument('--gpu-index', type=int, choices=(0, 1, 5), default=0)
    parser.add_argument('--port', type=int, default=29821); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--packet-sha')
    args = parser.parse_args()
    manifest = build(args.id, args.gpu_index, args.port, include_packet=True)
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': manifest['id'], 'resource_request': manifest['resource_request'],
            'source_count': len(manifest['source_sha256']), 'full_model_loaded': False, 'optimizer_steps': 0})); return
    controls.require(args.packet_sha == p.sha(PACKET), 'ROOT execution requires exact sealed CPU packet SHA')
    out = Path(manifest['resource_request']['artifact_root'])
    live = FunctionType(old_parent.live_preflight.__code__, {**old_parent.__dict__, 'O': out})(manifest)
    out.mkdir(mode=0o700)
    p.create(out / 'manifest.json', manifest)
    p.create(out / 'parent_admission_v1.json', {'root_authorized_once': True, 'manifest_sha256': p.sha(out / 'manifest.json'),
        'CPU_candidate_sha256': p.sha(PACKET), 'optimizer_steps': 0, 'scope': probe.CONTRACT['input_scope'], **live})
    owner = controls.launch_owned(manifest, out, lambda owner: None)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'optimizer_steps': 0}))


if __name__ == '__main__': main()
