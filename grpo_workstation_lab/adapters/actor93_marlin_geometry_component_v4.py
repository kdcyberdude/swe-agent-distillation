"""Bounded fused-projection M discriminator and explicit geometry input VJP.

Inputs derive from one saved learner row. These are operator stress inputs,
not captured actor projections; no full-model or optimizer qualification.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor93_marlin_VJP_component_v2 as previous

ROOT, LAB, BASE = previous.ROOT, previous.LAB, previous.BASE
IDENT = 'ACTOR93MARLINGEOMETRYCOMPONENT4'
UNIT = 'grpo-lab-actor93marlingeometrycomponent4.service'
OUT = LAB / 'experiments' / IDENT
COUNTS = (1, 2, 8, 1024, 2048, 12109)
SHAPES = {'0.qkv': (16384, 5376), '0.gate_up': (43008, 5376),
    '0.o': (5376, 8192), '0.down': (5376, 21504),
    '5.qkv': (20480, 5376), '5.gate_up': (43008, 5376),
    '5.o': (5376, 16384), '5.down': (5376, 21504)}
CONTRACT = {'group_size': 32, 'num_bits': 4, 'symmetric': True, 'weight_type': 'uint4b8',
    'activation_dtype': 'bfloat16', 'scale_dtype': 'bfloat16', 'use_fp32_reduce': True,
    'use_atomic_add': False, 'dense_bf16_reduced_precision_reduction': False,
    'row_counts': list(COUNTS), 'fused_projection_shapes': {key: list(value) for key, value in SHAPES.items()},
    'full_model_loaded': False, 'optimizer_steps': 0, 'policy_numerical_qualified': False,
    'geometry_component_rows': 32768, 'geometry_prompt_rows': 16384, 'geometry_generated_rows': 16384,
    'checkpoint_chunk_rows': 1024, 'saved_weight_per_projection': 1, 'generated_M': 1,
    'mixed_decode_rows': 8,
    'prompt_M_candidate': 1024, 'physical_actor_geometry_proved': False,
    'input_scope': 'Frozen learner causal o0 input; other widths derive from its frozen output/repeats; operator stress, no captured actor inputs'}
require, digest, read_json = previous.require, previous.digest, previous.read_json
tensor_sha, compare = previous.tensor_sha, previous.compare


def specs_from_policy(policy):
    selected = {}
    for index in (0, 5):
        layer = policy.text_model.layers[index]
        for name, module in {'qkv': layer.self_attn.q_proj.base_layer,
                'gate_up': layer.mlp.gate_proj, 'o': layer.self_attn.o_proj, 'down': layer.mlp.down_proj}.items():
            spec = dict(module._actor_native_marlin_spec)
            spec['shape'] = spec['group_shape']; spec['output_slice'] = (0, spec['group_shape'][0])
            selected[f'{index}.{name}'] = spec
    return selected


def preflight(path):
    manifest = read_json(path)
    require(manifest.get('id') == IDENT and manifest.get('unit') == UNIT
        and manifest.get('component_contract') == CONTRACT, 'Exact frozen M/geometry component required')
    req = manifest['resource_request']
    require(req['physical_gpu_indices'] == [2, 3, 4] and req['docker_slots'] == 0
        and req['ports'] == [29745] and req['timeout_seconds'] == 600
        and req['timeout_stop_seconds'] == 90, 'Exact bounded three4090 resources required')
    require(manifest['optimizer_steps'] == 0 and manifest['full_model_loaded'] is False
        and manifest['qualified_for_optimizer'] is False, 'No fullpolicy/update admission allowed')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Component source changed: ' + relative)
    proof = read_json(ROOT / manifest['full_checkpoint_stat_proof']); stat = (BASE / 'model.safetensors').stat()
    require(proof['model_path'] == 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
        and proof['actual_full_sha256'] == manifest['base_sha256']
        and [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]
        == [proof['device'], proof['inode'], proof['size_bytes'], proof['mtime_ns']], 'Immutable full-checkpoint hash/stat differs')
    weights = read_json(BASE / 'config.json')['quantization_config']['config_groups']['group_0']['weights']
    require(weights['group_size'] == 32 and weights['num_bits'] == 4 and weights['symmetric'] is True
        and weights['strategy'] == 'group', 'Actual quantized checkpoint differs')
    reference = read_json(ROOT / manifest['row_reference'])
    require(reference['artifact_sha256'] == digest(ROOT / manifest['row_artifact'])
        and reference['native_row0_reproduction_established'] is True and reference['optimizer_steps'] == 0,
        'Exact frozen learner causal row required')
    import qat_actor_native_marlin_linear_v1 as native
    header = native.checkpoint_header(BASE / 'model.safetensors')
    require(set(manifest['fused_specs']) == set(SHAPES), 'Exact two-layer four-projection scope required')
    for key, spec in manifest['fused_specs'].items():
        n, k = SHAPES[key]
        require(spec['path'] == str(BASE / 'model.safetensors') and tuple(spec['checkpoint_stat']) == native.checkpoint_stat(spec['path'])
            and tuple(spec['shape']) == (n, k) and tuple(spec['group_shape']) == (n, k)
            and spec['output_slice'] == [0, n] and spec['layer'] == int(key.split('.')[0]), 'Exact fused projection descriptor differs')
        require(sum(header[stem + '.weight_packed']['shape'][0] for stem in spec['group_stems']) == n
            and all(header[stem + '.weight_packed']['shape'][1] == k // 8
                and header[stem + '.weight_scale']['dtype'] == 'BF16' for stem in spec['group_stems']), 'Actual packed projection shape differs')
    return manifest, reference


def execution_gate(path):
    return FunctionType(previous.execution_gate.__code__, {**previous.__dict__,
        'preflight': preflight, 'OUT': OUT, 'UNIT': UNIT, 'IDENT': IDENT})(path)


def runtime_spec(spec):
    return {**spec, **{key: tuple(spec[key]) for key in ('shape', 'group_shape', 'group_stems', 'output_slice', 'checkpoint_stat')}}


def direct_geometry_reference(inputs, input_row, spec, offset):
    import qat_actor_native_marlin_linear_v1 as native
    if offset < 16384:
        return native._native_forward(inputs.detach(), spec)
    return native._native_forward(input_row, spec).expand(1, inputs.shape[1], -1)


def run(path):
    manifest, reference = execution_gate(path)
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    import qat_load_probe as identities
    import qat_actor_native_marlin_linear_v1 as native
    import qat_actor_native_marlin_linear_v2 as geometry
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    require(torch.cuda.device_count() == 3, 'Exactly three4090 devices required')
    expected = identities.EXPECTED_GPUS[2:5]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__,
        'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})(rank)
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'component_contract': CONTRACT, 'optimizer_steps': 0, 'full_model_loaded': False,
        'policy_numerical_qualified': False}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    started = time.monotonic(); native.clear_native_marlin_caches()
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        source = torch.load(ROOT / manifest['row_artifact'], map_location='cpu', weights_only=True)
        row = source['reconstructed_input_row0']
        require(tuple(row.shape) == (1, 1, 8192) and row.dtype == torch.bfloat16, 'Exact learner o0 input required')
        derived = source['output_rows']['full_reduction_false'].reshape(1, 1, 5376)
        require(derived.dtype == torch.bfloat16, 'Frozen learner-derived output row required')
        device = torch.device('cuda', rank)
        saved, checks = {}, {}
        with torch.no_grad():
            for key, descriptor in manifest['fused_specs'].items():
                spec = runtime_spec(descriptor); n, k = spec['group_shape']
                input_cpu = row if k == 8192 else row.repeat(1, 1, 2) if k == 16384 else derived.repeat(1, 1, k // 5376)
                require(tuple(input_cpu.shape) == (1, 1, k), 'Explicit stress input width differs')
                input_row = input_cpu.to(device); rows = {}
                for count in COUNTS:
                    inputs = input_row.repeat(1, count, 1).contiguous()
                    value = native._native_forward(inputs, spec)
                    require(tuple(value.shape) == (1, count, n) and torch.isfinite(value).all().item(), 'Native fused output shape/finite guard failed')
                    rows[str(count)] = value[0, 0].cpu()
                    del inputs, value
                repeated = native._native_forward(input_row, spec)[0, 0].cpu()
                require(torch.equal(repeated, rows['1']), 'Same native M1 input/source repeat differs')
                factors = (1 + torch.arange(8, device=device).float() / 16).to(torch.bfloat16).reshape(1, 8, 1)
                mixed = (input_row.repeat(1, 8, 1) * factors).contiguous()
                mixed8 = native._native_forward(mixed, spec)
                mixed1 = torch.cat([native._native_forward(part, spec) for part in mixed.split(1, dim=1)], dim=1)
                checks[key] = {'shape': [n, k], 'M1_repeat_exact': True,
                    'mixed8_vs_eight_M1_allrows': compare(mixed8, mixed1),
                    'input_row_sha256': tensor_sha(input_cpu),
                    'M1_vs_M2': compare(rows['1'], rows['2']),
                    'M1_vs_M8': compare(rows['1'], rows['8']),
                    'M1024_vs_M2048': compare(rows['1024'], rows['2048']),
                    'M1024_vs_M12109': compare(rows['1024'], rows['12109']),
                    'M1_vs_M1024': compare(rows['1'], rows['1024']), 'cache': native.cache_readout()}
                saved[key] = {**rows, 'mixed8': mixed8.cpu(), 'mixed_individual_M1': mixed1.cpu()}
                atomic_new_json(OUT / f'rank_{rank}_{key.replace(".", "_")}_completed.json', checks[key])
                del input_row, mixed, mixed8, mixed1
        # Real32768 input rows with P16384, generated M1 calls and one saved
        # own weight per existing1024 input/chunk under CPU save hooks.
        _, dense_cpu = previous.load_component(reference)
        weight = dense_cpu.to(device); before = tensor_sha(weight)
        spec = runtime_spec(manifest['fused_specs']['0.o'])
        input_row = row.to(device)
        x = input_row.repeat(1, 32768, 1).contiguous().requires_grad_()
        scalar_context = {'input_tokens': 16384, 'sequence_tokens': 32768}
        dy_row = ((torch.arange(5376, device=device) % 17).float() - 8).div(8 * 32768).to(torch.bfloat16)
        chunks, weight_save_counts = [], []
        for index in range(32):
            start, stop = index * 1024, (index + 1) * 1024; part = x[:, start:stop]
            packed_weights = []
            def pack(value):
                if tuple(value.shape) == tuple(weight.shape): packed_weights.append(value.numel() * value.element_size())
                return value.detach().cpu()
            def unpack(value): return value.to(device)
            def apply(inputs, offset):
                return geometry.GeometryNativeMarlinFixedBase.apply(inputs, weight, spec, scalar_context, offset)
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                value = checkpoint(apply, part, start, use_reentrant=False, preserve_rng_state=False)
            with torch.no_grad(): expected_value = direct_geometry_reference(part, input_row, spec, start)
            expected_row0 = saved['0.o']['1024' if start < 16384 else '1']
            forward_check = {'index': index, 'offset': start,
                'native_full_geometry_reference': compare(value.detach(), expected_value),
                'row0_vs_prior_row0': compare(value[0, 0].detach().cpu(), expected_row0),
                'tail_vs_prior_row0': compare(value[0, -1].detach().cpu(), expected_row0)}
            atomic_new_json(OUT / f'rank_{rank}_geometry_chunk_{index}_forward.json', forward_check)
            require(forward_check['native_full_geometry_reference']['exact_equal'], 'Geometry value differs from full direct native reference')
            del expected_value
            go = dy_row.reshape(1, 1, -1).expand(1, 1024, -1).contiguous()
            reference_x = part.detach().clone().requires_grad_(); F.linear(reference_x, weight).backward(go)
            value.backward(go)
            require(torch.equal(x.grad[:, start:stop], reference_x.grad), 'Geometry chunk VJP differs from same-shape dense reference')
            require(len(packed_weights) <= 1, 'Frozen weight saved more than once per existing projection input/chunk')
            chunks.append({'index': index, 'offset': start, 'dense_input_VJP_exact': True, 'native_full_geometry_reference_exact': True})
            weight_save_counts.append(len(packed_weights)); del part, value, go, reference_x
        require(torch.isfinite(x.grad).all().item() and x.grad.float().abs().sum().item() > 0
            and weight.grad is None and tensor_sha(weight) == before and geometry._CONTEXT.get() is None,
            'Geometry32k frozen/finite/nonzero/context cleanup failed')
        # Direct saved-hook measurement exercises saved weight beyond checkpoint
        # internals on an actual1024 generated-row projection.
        direct_saves = []
        part = x.detach()[:, 16384:17408].requires_grad_()
        def direct_pack(value): direct_saves.append(value.numel() * value.element_size()); return value.cpu()
        with torch.autograd.graph.saved_tensors_hooks(direct_pack, lambda value: value.to(device)):
            direct = apply(part, 16384)
        require(direct_saves == [weight.numel() * weight.element_size()], 'Exactly one real saved own weight required for1024decode calls')
        direct.backward(dy_row.reshape(1, 1, -1).expand_as(direct).contiguous())
        long_check = {'component_input_rows': 32768, 'input_tokens': 16384, 'generated_rows': 16384,
            'chunks': chunks, 'checkpoint_weight_save_counts': weight_save_counts,
            'direct1024_decode_saved_weight_bytes': direct_saves, 'finite_nonzero_input_gradient': True,
            'input_gradient_sha256': tensor_sha(x.grad), 'frozen_base_gradient_absent': True,
            'geometry': geometry.geometry_readout(), 'fullmodel32768_backward_qualified': False}
        tensors = OUT / f'rank_{rank}_component_output_rows.pt'
        with tensors.open('xb') as stream: torch.save({'rows': saved}, stream)
        native.clear_native_marlin_gpu_cache(); final_cache = native.cache_readout()
        require(final_cache['GPU_projection_entries'] == 0 and final_cache['CPU_prepared_bytes'] <= native.CPU_LIMIT_BYTES
            and final_cache['GPU_peak_layer_bytes'] <= native.GPU_LAYER_LIMIT_BYTES, 'One-layer cache bounds/release failed')
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata, 'status': 'actor93_marlin_geometry_component_complete',
            'checks': checks, 'geometry32768_component': long_check, 'final_cache': final_cache,
            'sample_all_fused_M1_M2_exact': all(v['M1_vs_M2']['exact_equal'] for v in checks.values()),
            'sample_all_fused_M1_M8_exact': all(v['M1_vs_M8']['exact_equal'] for v in checks.values()),
            'sample_all_fused_mixed_M8_vs_individual_M1_allrows_exact': all(v['mixed8_vs_eight_M1_allrows']['exact_equal'] for v in checks.values()),
            'sample_all_fused_M1024_M12109_exact': all(v['M1024_vs_M12109']['exact_equal'] for v in checks.values()),
            'M_equivalence_for_all_inputs_proved': False, 'input_VJP_dense_reference_exact': True,
            'artifact_sha256': digest(tensors), 'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank)})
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
