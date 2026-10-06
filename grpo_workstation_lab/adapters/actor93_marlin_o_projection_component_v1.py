"""Frozen layer0 o_proj Marlin/dense discriminator, without a full policy or update.

The saved causal row is learner-derived. Repeated rows are component stress
inputs; no actor input capture, score parity, gradient or policy proof is claimed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
IDENT = 'ACTOR93MARLINOPROJECTIONCOMPONENT1'
UNIT = 'grpo-lab-actor93marlinoprojectioncomponent1.service'
OUT = LAB / 'experiments' / IDENT
PREFIX = 'model.language_model.layers.0.self_attn.o_proj.'
COUNTS = (1, 8, 1024, 1394, 1485)
CONTRACT = {'layer': PREFIX, 'input_size': 8192, 'output_size': 5376,
    'group_size': 32, 'num_bits': 4, 'symmetric': True,
    'weight_type': 'uint4b8', 'activation_dtype': 'bfloat16',
    'scale_dtype': 'bfloat16', 'use_fp32_reduce': True,
    'use_atomic_add': False, 'dense_bf16_reduced_precision_reduction': False,
    'row_counts': list(COUNTS), 'full_model_loaded': False,
    'backward_passes': 0, 'optimizer_steps': 0,
    'policy_numerical_qualified': False,
    'input_scope': 'saved real learner-derived causal row0; remaining rows repeat it; no captured actor input'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def preflight(path):
    manifest = read_json(path)
    require(manifest.get('id') == IDENT and manifest.get('unit') == UNIT
        and manifest.get('component_contract') == CONTRACT,
        'Exact forward-only component contract required')
    req = manifest['resource_request']
    require(req['physical_gpu_indices'] == [2, 3, 4] and req['docker_slots'] == 0
        and req['ports'] == [29741] and req['timeout_seconds'] == 600
        and req['timeout_stop_seconds'] == 90,
        'Exact bounded three4090 component resource scope required')
    require(manifest['optimizer_steps'] == 0 and manifest['full_model_loaded'] is False
        and manifest['qualified_for_optimizer'] is False, 'No policy/update admission permitted')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Component source changed: ' + relative)
    proof = read_json(ROOT / manifest['full_checkpoint_stat_proof'])
    stat = (BASE / 'model.safetensors').stat()
    expected = proof
    require(expected['model_path'] == 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
        and expected['actual_full_sha256'] == manifest['base_sha256']
        and [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
        == [expected['device'], expected['inode'], expected['size_bytes'], expected['mtime_ns']],
        'Existing whole-checkpoint hash/stat proof differs; no optional whole-file rehash')
    weights = read_json(BASE / 'config.json')['quantization_config']['config_groups']['group_0']['weights']
    require(weights['group_size'] == 32 and weights['num_bits'] == 4
        and weights['symmetric'] is True and weights['strategy'] == 'group',
        'Actual symmetric group32 checkpoint quantization differs')
    reference = read_json(ROOT / manifest['row_reference'])
    require(reference['artifact_sha256'] == digest(ROOT / manifest['row_artifact'])
        and reference['native_row0_reproduction_established'] is True
        and reference['optimizer_steps'] == 0
        and reference['checks']['weight_descriptor']['shape'] == [5376, 8192],
        'Pinned actual learner causal row0/weight reference differs')
    return manifest, reference


def execution_gate(path):
    manifest, reference = preflight(path)
    require(Path(path).resolve() == OUT / 'manifest.json', 'Only the frozen create-only output root permitted')
    require(os.environ.get('QAT_LAB_GPU_LEASE') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '2,3,4'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        and os.environ.get('WORLD_SIZE') == '3', 'Exact root-owned physicalGPU lease required')
    admission = read_json(OUT / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256') == digest(path), 'Original root admission differs')
    deadline = time.monotonic() + 30
    while not (OUT / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    import qat_bf16_context32k_backward_v5 as controls
    owner = read_json(OUT / 'parent_owned_v1.json')
    FunctionType(controls.original_owner_gate.__code__,
        {**controls.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(manifest, owner)
    import qat_load_probe as identities
    require(manifest['resource_request']['gpu_uuids'] == [r[1] for r in identities.EXPECTED_GPUS[2:5]],
        'Original physicalGPU UUID mapping differs')
    return manifest, reference


def tensor_sha(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_component(reference):
    import torch
    from safetensors import safe_open
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    scheme = QuantizationConfig.model_validate(read_json(BASE / 'config.json')['quantization_config']).config_groups['group_0']
    with safe_open(BASE / 'model.safetensors', framework='pt', device='cpu') as reader:
        packed = {key: reader.get_tensor(PREFIX + key)
            for key in ('weight_packed', 'weight_scale', 'weight_shape')}
    require(packed['weight_packed'].dtype == torch.int32
        and tuple(packed['weight_packed'].shape) == (5376, 1024)
        and packed['weight_scale'].dtype == torch.bfloat16
        and tuple(packed['weight_scale'].shape) == (5376, 256)
        and packed['weight_shape'].tolist() == [5376, 8192], 'Actual o_proj packed layout differs')
    dense = PackedQuantizationCompressor.decompress(dict(packed), scheme)['weight'].to(torch.bfloat16)
    require(tensor_sha(dense) == reference['checks']['weight_sha256'],
        'Actual checkpoint dequantized frozen o_proj differs from saved reference')
    return packed, dense


def prepare_native(packed, device):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    # Exact CT Marlin process_weights_after_loading layout: input_dim1/output_dim0
    # becomes input_dim0/output_dim1 before the same pad/repack/scale functions.
    size_n, size_k = 5376, 8192
    padded_n, padded_k = marlin.marlin_padded_nk(size_n, size_k, 32)
    q = packed['weight_packed'].t().contiguous().to(device)
    q = ops.gptq_marlin_repack(marlin.marlin_pad_qweight(q, size_n, size_k, padded_n, padded_k),
        size_k=padded_k, size_n=padded_n, num_bits=4, is_a_8bit=False)
    scales = packed['weight_scale'].t().contiguous().to(device)
    scales = marlin.marlin_permute_scales(marlin.marlin_pad_scales(scales,
        size_n, size_k, padded_n, padded_k, 32), size_k=padded_k, size_n=padded_n,
        group_size=32, is_a_8bit=False)
    return marlin, scalar_types.uint4b8, q, scales, marlin.marlin_make_empty(device), marlin.marlin_make_workspace_new(device)


def compare(left, right):
    import torch
    delta = (left.float() - right.float()).abs()
    require(torch.isfinite(delta).all().item(), 'Nonfinite component output')
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(torch.count_nonzero(delta)),
        'max_abs': delta.max().item(), 'mean_abs': delta.mean().item()}


def run(path):
    manifest, reference = execution_gate(path)  # Before CUDA or checkpoint tensor reads.
    import torch
    import torch.nn.functional as F
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    require(torch.cuda.device_count() == 3, 'Exactly three4090 CUDA devices required')
    expected = identities.EXPECTED_GPUS[2:5]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})(rank)
    started = time.monotonic()
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'component_contract': CONTRACT, 'optimizer_steps': 0, 'full_model_loaded': False,
        'policy_numerical_qualified': False, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        packed, dense_cpu = load_component(reference)
        row = torch.load(ROOT / manifest['row_artifact'], map_location='cpu', weights_only=True)['reconstructed_input_row0']
        require(row.dtype == torch.bfloat16 and tuple(row.shape) == (1, 1, 8192), 'Exact saved causal row required')
        before = {key: tensor_sha(value) for key, value in {**packed, 'dense': dense_cpu, 'input_row': row}.items()}
        device = torch.device('cuda', rank)
        marlin, wtype, q, scales, zp, workspace = prepare_native(packed, device)
        dense = dense_cpu.to(device); input_row = row.to(device)
        native_before = {key: tensor_sha(value) for key, value in {'q': q, 'scales': scales, 'dense': dense}.items()}
        output_rows, checks = {}, {}
        with torch.inference_mode():
            for count in COUNTS:
                inputs = input_row.repeat(1, count, 1).contiguous()
                require(marlin.should_use_atomic_add_reduce(count, 5376, 8192, device, inputs.dtype) is False,
                    'Actual CT Marlin atomic_add flag differs')
                native = marlin.apply_gptq_marlin_linear(inputs, q, scales, zp, workspace,
                    wtype, output_size_per_partition=5376, input_size_per_partition=8192,
                    bias=None, use_fp32_reduce=True, input_dtype=torch.bfloat16)
                dense_output = F.linear(inputs, dense)
                repeated = marlin.apply_gptq_marlin_linear(inputs, q, scales, zp, workspace,
                    wtype, output_size_per_partition=5376, input_size_per_partition=8192,
                    bias=None, use_fp32_reduce=True, input_dtype=torch.bfloat16)
                require(torch.equal(native, repeated), 'Same shape native Marlin repeat differs')
                require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
                    'Dense BF16 reduction control changed')
                checks[str(count)] = {'all_rows_native_vs_dense': compare(native, dense_output),
                    'row0_native_vs_dense': compare(native[0, 0], dense_output[0, 0]),
                    'native_same_shape_repeat_exact': True,
                    'native_row0_sha256': tensor_sha(native[0, 0]),
                    'dense_row0_sha256': tensor_sha(dense_output[0, 0]),
                    'input_row0_sha256': tensor_sha(inputs[0, 0]),
                    'actual_use_fp32_reduce': True, 'actual_use_atomic_add': False}
                output_rows[str(count)] = {'native': native[0, 0].cpu().clone(),
                    'dense': dense_output[0, 0].cpu().clone()}
                del inputs, native, repeated, dense_output
        require(native_before == {key: tensor_sha(value) for key, value in {'q': q, 'scales': scales, 'dense': dense}.items()},
            'Frozen native/dense weights changed')
        require(before == {key: tensor_sha(value) for key, value in {**packed, 'dense': dense_cpu, 'input_row': row}.items()},
            'Frozen checkpoint component/input changed')
        tensors = OUT / f'rank_{rank}_component_output_rows.pt'
        with tensors.open('xb') as stream: torch.save({'input_row': row, 'rows': output_rows}, stream)
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'actor93_marlin_o_projection_component_complete', 'checks': checks,
            'native_rowcount_vs_M1': {str(count): compare(output_rows[str(count)]['native'], output_rows['1']['native']) for count in COUNTS},
            'dense_rowcount_vs_M1': {str(count): compare(output_rows[str(count)]['dense'], output_rows['1']['dense']) for count in COUNTS},
            'frozen_component_unchanged': True, 'source_checkpoint_tensor_sha256': before,
            'native_prepared_tensor_sha256': native_before, 'artifact_sha256': digest(tensors),
            'elapsed_seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank)})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
