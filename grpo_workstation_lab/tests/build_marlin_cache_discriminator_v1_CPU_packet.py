"""Extract bounded real rows and seal a create-only CPU/root-launch packet."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import torch
import marlin_cache_discriminator_v1 as probe
import qat_load_probe as identities


def main():
    probe.require(not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
        'CPU-only builder requires CUDA_VISIBLE_DEVICES empty')
    raw = LAB / 'experiments/ACTOR93ACTUALNORMTWOCASEWORLD34090V1/rank_0_actual_norm_input_output_rows.pt'
    receipt_path = raw.with_name('rank_0_actual_norm_capture_receipt.json')
    receipt = probe.read_json(receipt_path)
    probe.require(receipt['artifact_sha256'] == probe.digest(raw)
        and receipt['policy_outputs_replaced'] is False, 'Original unchanged actual learner capture required')
    source = torch.load(raw, map_location='cpu', weights_only=True)['rows']
    selected, groups = {}, []
    for layer in probe.LAYERS:
        for kind, norm in (('qkv', 'input_layernorm'), ('gate_up', 'pre_feedforward_layernorm')):
            key, chosen = f'{layer}.{kind}', []
            for segment in (0, 13):
                seen = set()
                for index, row in enumerate(source):
                    if row['segment_index'] != segment or row['stem'] != f'layers.{layer}.{norm}':
                        continue
                    position = (row['token_chunk_start'], row['flattened_chunk_row'])
                    if position in seen or len(seen) == 2:
                        continue
                    seen.add(position)
                    chosen.append({'source_row_index': index, 'segment_index': segment,
                        'stem': row['stem'], 'token_chunk_start': position[0], 'flattened_chunk_row': position[1],
                        'selected_field': 'learner_output', 'tensor_sha256': probe.tensor_sha(row['learner_output'])})
            probe.require(bool(chosen), 'Each selected layer/norm must have genuine saved rows')
            selected[key] = torch.stack([source[item['source_row_index']]['learner_output'] for item in chosen])
            groups.append({'key': key, 'rows': chosen, 'shape': list(selected[key].shape),
                'available_saved_segments': sorted({item['segment_index'] for item in chosen}),
                'selected_tensor_sha256': probe.tensor_sha(selected[key])})
    tensors = LAB / 'reports/marlin_cache_discriminator_v1_selected_rows.pt'
    with tensors.open('xb') as stream:
        torch.save({'groups': selected}, stream)
    selection = LAB / 'reports/marlin_cache_discriminator_v1_input_selection.json'
    probe.new_json(selection, {'status': 'CPU_saved_learner_rows_selected',
        'norm_rows_artifact_sha256': probe.digest(raw), 'original_capture_receipt_sha256': probe.digest(receipt_path),
        'selected_tensor_artifact_sha256': probe.digest(tensors), 'groups': groups,
        'actor_input_tensors_captured': False, 'policy_outputs_replaced': False})
    model_receipt = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
    probe.model_identity(model_receipt)
    files = [Path(probe.__file__), Path(__file__), LAB / 'tests/test_marlin_cache_discriminator_v1.py',
        LAB / 'orchestration/launch_marlin_cache_discriminator_parent_v1.py',
        LAB / 'adapters/qat_actor_native_marlin_linear_v1.py', LAB / 'adapters/qat_actor_native_marlin_linear_v4.py',
        LAB / 'adapters/qat_load_probe.py', LAB / 'adapters/qat_bf16_context32k_backward_v5.py',
        LAB / 'orchestration/launch_actor93_marlin_geometry_component_parent_v4.py',
        LAB / 'orchestration/launch_context32k13_parent_v1.py',
        LAB / 'orchestration/lease_run.py', LAB / 'orchestration/lease_run_parallel_v1.py',
        LAB / 'orchestration/qatservicev90_eval_parent_support_v1.py',
        LAB / 'inventory/hardware.json', BASE / 'config.json', raw, receipt_path, selection, tensors, model_receipt]
    package = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    files.extend(package / p for p in ('_custom_ops.py', '_C_stable_libtorch.abi3.so', 'scalar_type.py',
        'model_executor/layers/quantization/utils/marlin_utils.py'))
    config = LAB / 'configs/marlin_cache_discriminator_v1.json'
    manifest = {'schema_version': 1, 'id': probe.IDENT, 'unit': probe.UNIT,
        'status': 'CPU_candidate_root_GPU_execution_required', 'component_contract': probe.CONTRACT,
        'optimizer_steps': 0, 'full_model_loaded': False, 'qualified_for_optimizer': False,
        'model_identity_receipt': str(model_receipt.relative_to(ROOT)),
        'norm_rows_artifact': str(raw.relative_to(ROOT)), 'input_selection': str(selection.relative_to(ROOT)),
        'selected_tensor_artifact': str(tensors.relative_to(ROOT)),
        'source_sha256': {str(path.relative_to(ROOT)): probe.digest(path) for path in files},
        'resource_request': {'artifact_root': str(probe.OUT), 'gpu_uuids': [identities.EXPECTED_GPUS[i][1] for i in (0, 1, 5)],
            'physical_gpu_indices': [0, 1, 5], 'ports': [29792], 'cpu_threads': 6,
            'host_ram_peak_gib_estimate': 8, 'host_ram_reserve_gib': 4,
            'per_gpu_peak_vram_gib_estimate': 3, 'per_gpu_reserve_gib': 1,
            'docker_slots': 0, 'timeout_seconds': 600, 'timeout_stop_seconds': 90,
            'disk_free_min_gib': 50, 'disk_output_quota_gib': 1},
        'command': ['/usr/bin/env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,5', 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
            'PYTHONDONTWRITEBYTECODE=1', str(ROOT / 'benchmarks/.venv/bin/torchrun'),
            '--nnodes=1', '--nproc-per-node=3', '--max-restarts=0', '--master-addr=127.0.0.1',
            '--master-port=29792', str(Path(probe.__file__)), '--manifest', str(probe.OUT / 'manifest.json')]}
    probe.new_json(config, manifest)
    result = subprocess.run([sys.executable, str(LAB / 'tests/test_marlin_cache_discriminator_v1.py')],
        text=True, capture_output=True, timeout=60, check=False)
    for suffix, text in (('stdout', result.stdout), ('stderr', result.stderr)):
        with (LAB / f'reports/marlin_cache_discriminator_v1_CPU.{suffix}').open('x') as stream:
            stream.write(text)
    probe.require(result.returncode == 0, result.stderr)
    packet = LAB / 'reports/marlin_cache_discriminator_v1_CPU_candidate.json'
    probe.new_json(packet, {'status': 'CPU_candidate_ready_for_root_GPU_launch', 'CPU_tests_passed': 4,
        'CUDA_initialized': torch.cuda.is_initialized(), 'config_sha256': probe.digest(config),
        'selection_sha256': probe.digest(selection), 'selected_rows_file_sha256': probe.digest(tensors),
        'selected_rows_file_bytes': tensors.stat().st_size, 'root_launch_only': True,
        'native_actor_intermediates_available': False,
        'cache_arithmetic_source_identical': True,
        'scope': probe.CONTRACT, 'test_command': 'CUDA_VISIBLE_DEVICES=\'\' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_marlin_cache_discriminator_v1.py',
        'first_divergence_next_if_component_exact': {
            'prompt': 'Exact historical segment13 prompt; one fresh neutral actor call and one learner replay',
            'first_pass': 'Capture selected prediction row at embedding output and per-layer decoder input/output, plus final normalized hidden; three PP ranks; ≤16 MiB total saved rows',
            'second_pass': 'At first divergent layer only capture input-layernorm, fused QKV before Q/K/V norms, attention output, O projection, residual carry, pre-FF norm, gate/up activation, down projection and decoder output from identical actor/learner prompt rows',
            'native_actor_instrumentation': 'Temporary lab-only forward hooks on eager vLLM worker model via extension; installed vLLM files unchanged; captured tensors do not replace outputs',
            'geometry': 'Record actual forward batch M, row mapping/token position and cached prompt count; identify teacher-forced prediction row rather than assuming generated token row',
            'no_repeated_norm_arms': True}})
    print(json.dumps({'packet_sha256': probe.digest(packet), 'config_sha256': probe.digest(config),
        'source_count': len(manifest['source_sha256']), 'selected_tensor_bytes': tensors.stat().st_size,
        'CPU_tests_passed': 4, 'CUDA_initialized': torch.cuda.is_initialized()}))


BASE = probe.BASE
if __name__ == '__main__':
    main()
