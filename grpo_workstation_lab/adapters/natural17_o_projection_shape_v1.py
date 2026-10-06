"""Selective native o_proj discriminator; no full-model load or optimizer.

Only causal row0 is reconstructed from real first1024 V-projection inputs.
Other rows repeat row0 to vary the native dense GEMM row count independently.
Native row0 witnesses must match before claiming trace reproduction.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import torch
from safetensors import safe_open
from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationConfig

import natural17_operation_trace_world3_v1 as previous
import qat_bf16_recomputed_policy_v8 as factory

ROOT = previous.previous.prior.R
BASE = previous.loader.BASE
IDENT = 'NATURAL17OPROJECTIONSHAPEV1'
UNIT = 'grpo-lab-natural17oprojectionshapev1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.scope.gate.__code__,
    {**previous.scope.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'O': OUT})
atomic_new_json = previous.previous.atomic_new_json


def causal_row0(values, groups):
    """A causal row0 has one allowed key: output is V0 repeated per KV group."""
    if values.ndim != 4 or values.shape[0] != 1 or groups != 2:
        raise ValueError('Expected real first-layer BTHD values and two query groups')
    return values[:, :1].repeat_interleave(groups, dim=2).flatten(2).contiguous()


def describe(tensor):
    return {'shape': list(tensor.shape), 'stride': list(tensor.stride()),
            'dtype': str(tensor.dtype), 'storage_offset': tensor.storage_offset(),
            'contiguous': tensor.is_contiguous(), 'pointer_mod256': tensor.data_ptr() % 256}


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(left, right):
    delta = (left.float() - right.float()).abs()
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(torch.count_nonzero(delta)),
            'max_abs': delta.max().item(), 'mean_abs': delta.mean().item()}


def selective_modules():
    policy = factory.make_policy(BASE)
    policy.eval()
    layer = policy.text_model.layers[0]
    modules = (layer.input_layernorm, layer.self_attn.v_proj, layer.self_attn.v_norm,
               layer.self_attn.o_proj)
    shape = tuple(layer.self_attn.q_proj.lora_A.weight.shape)
    scale = policy.text_model.embed_tokens.scalar_embed_scale
    if (layer.self_attn.num_key_value_groups != 2 or layer.self_attn.head_dim != 256
            or layer.self_attn.o_proj.bias is not None or layer.self_attn.v_norm.with_scale):
        raise ValueError('Real first-layer topology differs')
    return modules, shape, scale


def read_effective(reader, source, scheme):
    if source in reader.keys():
        return reader.get_tensor(source).to(torch.bfloat16)
    stem = source.removesuffix('.weight')
    packed = {key: reader.get_tensor(stem + '.' + key)
              for key in ('weight_packed', 'weight_scale', 'weight_shape')}
    return PackedQuantizationCompressor.decompress(packed, scheme)['weight'].to(torch.bfloat16)


def reconstruct_row0(case):
    (norm, v_proj, v_norm, o_proj), q_a_shape, embed_scale = selective_modules()
    scheme = QuantizationConfig.model_validate(json.loads((BASE / 'config.json').read_text())[
        'quantization_config']).config_groups['group_0']
    token_ids = torch.tensor(case['prompt'][:1024], dtype=torch.long)
    unique, inverse = token_ids.unique(sorted=True, return_inverse=True)
    generator = torch.Generator(device='cpu').manual_seed(7)
    # Original state order initializes Q0.A before V0.A. Preserve its RNG advance.
    q_a = torch.empty(q_a_shape, dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(q_a, a=math.sqrt(5), generator=generator)
    a = torch.empty(v_proj.lora_A.weight.shape, dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
    b = torch.zeros(v_proj.lora_B.weight.shape, dtype=torch.bfloat16)
    prefix = 'model.language_model.layers.0.'
    with safe_open(BASE / 'model.safetensors', framework='pt', device='cpu') as reader:
        embedding = reader.get_slice('model.language_model.embed_tokens.weight')
        selected = torch.cat([embedding[token:token+1, :] for token in unique.tolist()]).to(torch.bfloat16)
        norm.load_state_dict({'weight': read_effective(reader, prefix+'input_layernorm.weight', scheme).cuda()},
                             strict=True, assign=True)
        v_proj.load_state_dict({
            'base_layer.weight': read_effective(reader, prefix+'self_attn.v_proj.weight', scheme).cuda(),
            'lora_A.weight': a.to(torch.bfloat16).cuda(), 'lora_B.weight': b.cuda()}, strict=True, assign=True)
        # This clone is the sole frozen o_proj weight used by every comparison.
        weight = read_effective(reader, prefix+'self_attn.o_proj.weight', scheme).cuda().clone()
    o_proj.load_state_dict({'weight': weight}, strict=True, assign=True)
    for module in (norm, v_proj, v_norm, o_proj):
        module.requires_grad_(False)
    hidden = selected.index_select(0, inverse).cuda()[None]
    hidden = hidden * torch.tensor(embed_scale, dtype=torch.float32, device='cuda').to(hidden.dtype)
    projected = v_proj(norm(hidden)).view(1, 1024, 16, 256)
    values = v_norm(projected)
    row = causal_row0(values, 2).clone()
    return o_proj, row, {'first_v_base_call_shape': [1, 1024, 5376],
        'selected_embedding_rows': unique.numel(), 'embedding_scale': embed_scale,
        'normalized_v0_first8': values[0, 0].flatten()[:8].float().tolist(),
        'reconstructed_o_input0_first8': row.flatten()[:8].float().tolist(),
        'scope': 'Real row0 reconstruction; remaining dense GEMM rows are synthetic repetitions'}


def projection_checks(o_proj, row):
    inputs = row.repeat(1, 1485, 1).contiguous().clone()
    weights_before = tensor_sha(o_proj.weight)
    inputs_before = tensor_sha(inputs)
    shapes, outputs = {}, {}
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    controls = {'original_allow_bf16_reduced_precision_reduction': flag,
                'original_allow_fp16_reduced_precision_reduction':
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                'float32_matmul_precision': torch.get_float32_matmul_precision(),
                'cuda_version': torch.version.cuda, 'torch_version': torch.__version__}

    def call(label, count):
        value = inputs[:, :count]
        shapes[label] = describe(value)
        outputs[label] = o_proj(value)[0, 0].detach().cpu().clone()

    try:
        for label, count in [('full', 1485), ('midpoint', 1394), ('full_repeat', 1485), ('fixed8', 8)]:
            call(label, count)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        call('full_reduction_false', 1485)
        call('midpoint_reduction_false', 1394)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
    if weights_before != tensor_sha(o_proj.weight) or inputs_before != tensor_sha(inputs):
        raise RuntimeError('Frozen projection weights or inputs changed')
    return {'input_descriptors': shapes, 'weight_descriptor': describe(o_proj.weight),
        'weight_sha256': weights_before, 'input_sha256': inputs_before, 'controls': controls,
        'full_vs_midpoint_row0': compare(outputs['full'], outputs['midpoint']),
        'same_shape_repeat_row0': compare(outputs['full'], outputs['full_repeat']),
        'full_vs_fixed8_row0': compare(outputs['full'], outputs['fixed8']),
        'reduction_false_full_vs_midpoint_row0': compare(outputs['full_reduction_false'], outputs['midpoint_reduction_false']),
        'default_vs_reduction_false_full_row0': compare(outputs['full'], outputs['full_reduction_false']),
        'row0_output_first8': {label: value[:8].float().tolist() for label, value in outputs.items()}}, outputs


def run():
    manifest, case = gate()  # Original source/lease/owner/caps gate precedes CUDA and weight reads.
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = previous.verify_rank_gpu(rank)
    if torch.cuda.device_count() != 3:
        raise RuntimeError('Exactly the three campaign4090 GPUs are required')
    started = time.monotonic()
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'policy_numerical_qualified': False, 'full_model_loaded': False}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    try:
        reference_path = ROOT / 'grpo_workstation_lab/experiments/NATURAL17OPERATIONTRACEWORLD3V1' / f'rank_{rank}_result.json'
        reference = json.loads(reference_path.read_text())
        operation = next(item for item in reference['operations'] if item['operation'] == 'layer_00.attention.o_proj.output')
        if reference['uuid'] != identity['uuid'] or operation['first_changed_token_position'] != 0:
            raise RuntimeError('Hardware-bound native row0 reference differs')
        with torch.no_grad():
            o_proj, row, reconstruction = reconstruct_row0(case)
            checks, outputs = projection_checks(o_proj, row)
        witnesses = {label: checks['row0_output_first8'][label] == operation[f'first_changed_row_{label}_first8']
                     for label in ('full', 'midpoint')}
        tensor_path = OUT / f'rank_{rank}_projection_rows.pt'
        with tensor_path.open('xb') as stream:
            torch.save({'reconstructed_input_row0': row.cpu(), 'output_rows': outputs}, stream)
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'selective_o_projection_complete', 'reconstruction': reconstruction,
            'native_first8_witness_exact': witnesses, 'native_row0_reproduction_established': all(witnesses.values()),
            'reference_path': str(reference_path.relative_to(ROOT)), 'checks': checks,
            'elapsed_seconds': time.monotonic()-started, 'artifact_sha256': hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
