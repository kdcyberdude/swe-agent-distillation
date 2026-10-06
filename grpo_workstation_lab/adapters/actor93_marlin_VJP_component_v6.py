"""Frozen native BF16 forward/VJP component; no full policy or optimizer.

The saved causal row is learner-derived. Repeated rows are component stress
inputs; no actor input capture, score parity or full policy proof is claimed.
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
IDENT = 'ACTOR93MARLINVJPCOMPONENT6'
UNIT = 'grpo-lab-actor93marlinvjpcomponent6.service'
OUT = LAB / 'experiments' / IDENT
PREFIX = 'model.language_model.layers.0.self_attn.o_proj.'
COUNTS = (1, 1024)
CONTRACT = {'layer': PREFIX, 'input_size': 8192, 'output_size': 5376,
    'group_size': 32, 'num_bits': 4, 'symmetric': True,
    'weight_type': 'uint4b8', 'activation_dtype': 'bfloat16',
    'scale_dtype': 'bfloat16', 'use_fp32_reduce': True,
    'use_atomic_add': False, 'dense_bf16_reduced_precision_reduction': False,
    'row_counts': list(COUNTS), 'full_model_loaded': False,
    'CPU_cache_scope': 'one_current_layer', 'CPU_cache_limit_bytes': 306561024,
    'GPU_cache_limit_bytes': 306561024, 'cache_layer_sequence': [0, 1, 0],
    'backward_passes': 68, 'native_backward_passes': 34,
    'checkpointed_component_rows': 32768, 'checkpoint_chunk_rows': 1024,
    'fixed_dense_weight_input_VJP': True, 'optimizer_steps': 0,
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
        and req['ports'] == [29753] and req['timeout_seconds'] == 600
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
    require(len(manifest.get('native_baseline_artifacts', [])) == 3,
        'All three actual hardware-matching native baseline row artifacts required')
    for rank, relative in enumerate(manifest['native_baseline_artifacts']):
        baseline = read_json(ROOT / relative.replace('component_output_rows.pt', 'result.json'))
        require(baseline['rank'] == rank and baseline['status'] == 'actor93_marlin_o_projection_component_complete'
            and baseline['artifact_sha256'] == digest(ROOT / relative)
            and baseline['frozen_component_unchanged'] is True, 'Actual frozen native baseline differs')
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


def compare(left, right):
    import torch
    delta = (left.float() - right.float()).abs()
    require(torch.isfinite(delta).all().item(), 'Nonfinite component output')
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(torch.count_nonzero(delta)),
        'max_abs': delta.max().item(), 'mean_abs': delta.mean().item()}


def run(path):
    manifest, reference = execution_gate(path)
    import torch
    import torch.nn.functional as F
    import qat_load_probe as identities
    import qat_actor_native_marlin_linear_v4 as native
    from torch.utils.checkpoint import checkpoint
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    require(torch.cuda.device_count() == 3, 'Exactly three4090 devices required')
    expected = identities.EXPECTED_GPUS[2:5]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})(rank)
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'component_contract': CONTRACT, 'optimizer_steps': 0, 'full_model_loaded': False,
        'policy_numerical_qualified': False, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    started = time.monotonic(); native.clear_native_marlin_caches()
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        packed, dense_cpu = load_component(reference)
        row = torch.load(ROOT / manifest['row_artifact'], map_location='cpu', weights_only=True)['reconstructed_input_row0']
        require(tuple(row.shape) == (1, 1, 8192) and row.dtype == torch.bfloat16, 'Exact saved learner row required')
        device = torch.device('cuda', rank); weight = dense_cpu.to(device); input_row = row.to(device)
        spec = native.make_native_marlin_spec(BASE, PREFIX.rstrip('.'), (5376, 8192))
        before = tensor_sha(weight)
        baseline = torch.load(ROOT / manifest['native_baseline_artifacts'][rank], map_location='cpu', weights_only=True)['rows']
        grad_row = ((torch.arange(5376, device=device) % 17).float() - 8).div(8).to(torch.bfloat16)
        checks, saved = {}, {}
        for count in COUNTS:
            x = input_row.repeat(1, count, 1).contiguous().requires_grad_()
            go = grad_row.reshape(1, 1, -1).expand(1, count, -1).contiguous()
            actual = native.native_marlin_fixed_base(x, weight, spec)
            expected_native = native._native_forward(x.detach(), spec)
            require(torch.equal(actual, expected_native), 'Custom forward changed actual native BF16 values')
            require(torch.equal(actual[0, 0].cpu(), baseline[str(count)]['native']), 'Frozen actual native component baseline changed')
            actual.backward(go)
            ref_x = x.detach().clone().requires_grad_(); dense_output = F.linear(ref_x, weight)
            dense_output.backward(go)
            require(torch.equal(x.grad, ref_x.grad), 'Native fixed-weight input VJP differs from same-shape dense derivative')
            require(weight.grad is None and torch.isfinite(x.grad).all().item()
                and x.grad.float().abs().sum().item() > 0, 'Frozen base/nonzero finite input gradient guard failed')
            checks[str(count)] = {'native_BF16_forward_exact': True, 'actual_baseline_row0_exact': True,
                'same_shape_dense_input_VJP_exact': True, 'input_gradient': compare(x.grad, ref_x.grad),
                'native_vs_dense_forward': compare(actual, dense_output), 'frozen_base_gradient_absent': True,
                'input_gradient_abs_sum': x.grad.float().abs().sum().item(), 'cache': native.cache_readout()}
            saved[str(count)] = {'native': actual[0, 0].detach().cpu(), 'dense': dense_output[0, 0].detach().cpu(),
                'input_gradient_row0': x.grad[0, 0].cpu()}
            del x, go, actual, expected_native, ref_x, dense_output
        # A real32768-row input tensor, differentiated through32 checkpointed1024
        # native calls. This is a projection component stress test, not policy32k.
        x = input_row.repeat(1, 32768, 1).contiguous().requires_grad_()
        chunk_checks = []; total_loss = 0.
        for index in range(32):
            start, stop = index * 1024, (index + 1) * 1024
            part = x[:, start:stop]
            value = checkpoint(lambda inputs: native.native_marlin_fixed_base(inputs, weight, spec),
                part, use_reentrant=False, preserve_rng_state=False)
            expected_native = native._native_forward(part.detach(), spec)
            require(torch.equal(value, expected_native), 'Checkpointed32k native BF16 forward differs')
            del expected_native
            go = grad_row.reshape(1, 1, -1).expand(1, 1024, -1).contiguous() / 32768
            ref_part = part.detach().clone().requires_grad_()
            F.linear(ref_part, weight).backward(go)
            value.backward(go)
            require(torch.equal(x.grad[:, start:stop], ref_part.grad), 'Checkpointed32k component chunk input VJP differs')
            total_loss += (value.detach().float() * go.float()).sum().item()
            chunk_checks.append({'index': index, 'start': start, 'stop': stop, 'native_BF16_forward_exact': True, 'same_shape_dense_input_VJP_exact': True})
            del part, value, go, ref_part
        require(torch.isfinite(x.grad).all().item() and x.grad.float().abs().sum().item() > 0
            and weight.grad is None and tensor_sha(weight) == before, '32k component frozen/finite/nonzero guard failed')
        long_check = {'component_input_rows': 32768, 'chunk_rows': 1024, 'checkpointed_chunks': 32,
            'chunks': chunk_checks, 'finite_nonzero_input_gradient': True, 'input_gradient_abs_sum': x.grad.float().abs().sum().item(),
            'input_gradient_sha256': tensor_sha(x.grad), 'weighted_output_probe': total_loss, 'frozen_base_gradient_absent': True,
            'cache': native.cache_readout(), 'fullmodel32768_backward_qualified': False}
        del x
        # Actual layer1 o_proj, followed by layer0, checks bounded cache eviction.
        next_spec = native.make_native_marlin_spec(BASE, PREFIX.replace('layers.0.', 'layers.1.').rstrip('.'), (5376, 8192))
        transition0 = native.cache_readout()
        with torch.no_grad():
            next_value = native._native_forward(input_row, next_spec); transition1 = native.cache_readout()
            next_repeat = native._native_forward(input_row, next_spec); next_hit = native.cache_readout()
            require(torch.equal(next_value, next_repeat) and next_hit['native_repack_calls'] == transition1['native_repack_calls'],
                'Actual layer1 cache hit changed forward or repacked')
            again = native._native_forward(input_row, spec); transition2 = native.cache_readout()
        require(transition1['native_repack_calls'] == transition0['native_repack_calls'] + 1
            and transition2['native_repack_calls'] == transition1['native_repack_calls'] + 1
            and transition2['CPU_layer_evictions'] == transition0['CPU_layer_evictions'] + 2,
            'Actual0->1->0 CPU cache did not evict and repack once per transition')
        require(transition1['GPU_active_layers'] == {str(rank): 1}
            and transition2['GPU_active_layers'] == {str(rank): 0}
            and transition2['GPU_projection_entries'] == 1 and transition2['CPU_projection_entries'] == 1
            and transition2['GPU_peak_layer_bytes'] <= native.GPU_LAYER_LIMIT_BYTES
            and transition2['CPU_prepared_bytes'] <= native.CPU_LIMIT_BYTES
            and transition2['CPU_peak_prepared_bytes'] <= native.CPU_LIMIT_BYTES
            and transition1['CPU_projection_entries'] == 1
            and torch.equal(again[0, 0].cpu(), baseline['1']['native']), 'Actual layer cache eviction/reload differs')
        require(tensor_sha(weight) == before and weight.grad is None, 'Frozen component changed')
        tensors = OUT / f'rank_{rank}_component_output_rows.pt'
        with tensors.open('xb') as stream: torch.save({'input_row': row, 'rows': saved}, stream)
        native.clear_native_marlin_gpu_cache(); final_cache = native.cache_readout()
        require(final_cache['GPU_projection_entries'] == 0, 'Explicit GPU cache release failed')
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'actor93_marlin_VJP_component_v6_complete', 'checks': checks, 'checkpointed32768_component': long_check,
            'cache_layer0_layer1_layer0': [transition0, transition1, transition2],
            'layer1_cache_hit_exact_without_repack': True, 'CPU_eviction_repack_verified': True, 'final_cache': final_cache,
            'actual_native_forward_values_exact': True, 'input_VJP_dense_reference_exact': True,
            'frozen_component_unchanged': True, 'artifact_sha256': digest(tensors),
            'elapsed_seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank)})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        native.clear_native_marlin_caches()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
