"""Synthetic attention-only forward comparison; no model or policy qualification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor93_marlin_o_projection_component_v1 as owner_controls

ROOT, LAB = owner_controls.ROOT, owner_controls.LAB
IDENT = 'ACTOR93ATTENTIONCASTCOMPONENT1'
UNIT = 'grpo-lab-actor93attentioncastcomponent1.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29776
CASES = (
    {'label': 'sliding_prefill1302', 'query_tokens': 1302, 'kv_tokens': 1302, 'head_dim': 256, 'kv_heads': 16, 'window': 1024},
    {'label': 'sliding_decode12116', 'query_tokens': 1, 'kv_tokens': 12116, 'head_dim': 256, 'kv_heads': 16, 'window': 1024},
    {'label': 'global_decode12116', 'query_tokens': 1, 'kv_tokens': 12116, 'head_dim': 512, 'kv_heads': 4, 'window': None},
    {'label': 'global_decode32768', 'query_tokens': 1, 'kv_tokens': 32768, 'head_dim': 512, 'kv_heads': 4, 'window': None},
)
CONTRACT = {'cases': list(CASES), 'query_heads': 32, 'dtype': 'bfloat16', 'scale': 1.0,
    'seed': 2026100302, 'synthetic_distribution': 'CPU FP32 randn times0.5 then BF16',
    'block_size': 32, 'native_prefill': 'installed unified_attention 2D',
    'native_decode': 'installed unified_attention 3D16 plus2D control',
    'learner_forward': 'unchanged attention6/4 FP32 efficient tiles1024',
    'input_scope': 'REGISTERED_SYNTHETIC_COMPONENT_NOT_ACTOR_QKV', 'actual_actor_input': False,
    'BF16_efficient_candidate': 'same1024/queryhead8/mask/scaling; explicitly BF16 Q/K/V',
    'full_model_loaded': False, 'backward_passes': 1, 'backward_scope': 'BF16efficient global M1/K32768 only, if installed dispatch supported', 'optimizer_steps': 0,
    'policy_numerical_qualified': False, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}
require, digest, read_json = owner_controls.require, owner_controls.digest, owner_controls.read_json


def preflight(path):
    manifest = read_json(path)
    require(manifest.get('id') == IDENT and manifest.get('unit') == UNIT
        and manifest.get('component_contract') == CONTRACT, 'Exact synthetic component contract required')
    req = manifest['resource_request']
    require(req['physical_gpu_indices'] == [2, 3, 4] and req['ports'] == [PORT]
        and req['cpu_threads'] == 9 and req['host_ram_peak_gib_estimate'] == 6
        and req['host_ram_reserve_gib'] == 2 and req['docker_slots'] == 0
        and req['timeout_seconds'] == 360 and req['timeout_stop_seconds'] == 30,
        'Exact bounded three4090 component resources required')
    require(manifest['optimizer_steps'] == 0 and manifest['full_model_loaded'] is False
        and manifest['qualified_for_optimizer'] is False, 'No model/update admission permitted')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Component source changed: ' + relative)
    return manifest, None


execution_gate = FunctionType(owner_controls.execution_gate.__code__,
    {**owner_controls.__dict__, 'preflight': preflight, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})


def synthetic_inputs(case):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(CONTRACT['seed'])
    shapes = ((case['query_tokens'], 32, case['head_dim']),
        (case['kv_tokens'], case['kv_heads'], case['head_dim']))
    return [torch.randn(shape, generator=generator, dtype=torch.float32).mul_(.5).to(torch.bfloat16)
        for shape in (shapes[0], shapes[1], shapes[1])]


def native_forward(case, q, k, v, *, segmented, operation=None):
    import torch
    if operation is None:
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention as operation
    block = CONTRACT['block_size']; blocks = (case['kv_tokens'] + block - 1) // block
    caches = []
    for value in (k, v):
        cache = torch.zeros((blocks * block, case['kv_heads'], case['head_dim']), dtype=value.dtype, device=value.device)
        cache[:case['kv_tokens']].copy_(value)
        caches.append(cache.view(blocks, block, case['kv_heads'], case['head_dim']))
    out = torch.empty_like(q)
    kwargs = {}
    if segmented:
        require(case['query_tokens'] == 1, 'Source3D control requires decodeM1')
        threshold = 128 // case['kv_heads']
        kwargs = {'seq_threshold_3D': threshold, 'num_par_softmax_segments': 16,
            'softmax_segm_output': torch.empty((threshold, 32, 16, case['head_dim']), dtype=torch.float32, device=q.device),
            'softmax_segm_max': torch.empty((threshold, 32, 16), dtype=torch.float32, device=q.device),
            'softmax_segm_expsum': torch.empty((threshold, 32, 16), dtype=torch.float32, device=q.device)}
    operation(q=q, k=caches[0], v=caches[1], out=out,
        cu_seqlens_q=torch.tensor([0, case['query_tokens']], dtype=torch.int32, device=q.device),
        max_seqlen_q=case['query_tokens'], seqused_k=torch.tensor([case['kv_tokens']], dtype=torch.int32, device=q.device),
        max_seqlen_k=case['kv_tokens'], softmax_scale=1.0, causal=True,
        window_size=(-1, -1) if case['window'] is None else (case['window'] - 1, 0),
        block_table=torch.arange(blocks, dtype=torch.int32, device=q.device).unsqueeze(0),
        softcap=0.0, q_descale=None, k_descale=None, v_descale=None, use_td=False, **kwargs)
    return out


def learner_forward(case, q, k, v, *, bf16=False):
    import torch
    import gemma_tiled_efficient_training_v4 as kernel
    query = q.transpose(0, 1).unsqueeze(0)
    key, value = (item.transpose(0, 1).unsqueeze(0).to(dtype=q.dtype if bf16 else torch.float32) for item in (k, v))
    pieces = []; context = case['kv_tokens'] - case['query_tokens']
    for start in range(0, case['query_tokens'], 1024):
        end = min(start + 1024, case['query_tokens'])
        absolute = context + start
        k_start = 0 if case['window'] is None else max(0, absolute - case['window'] + 1)
        q_tile, k_tile, v_tile = query[:, :, start:end], key[:, :, k_start:context+end], value[:, :, k_start:context+end]
        if bf16:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            from transformers.integrations.sdpa_attention import repeat_kv
            qp = torch.arange(absolute, context+end, device=q.device)[:, None]
            kp = torch.arange(k_start, context+end, device=q.device)[None, :]
            allowed = kp <= qp
            if case['window'] is not None: allowed &= kp > qp - case['window']
            groups = q_tile.shape[1] // k_tile.shape[1]
            kv_chunk = min(4, max(1, 8 // groups)); heads = []
            for head in range(0, k_tile.shape[1], kv_chunk):
                stop = min(head + kv_chunk, k_tile.shape[1])
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    output = torch.nn.functional.scaled_dot_product_attention(q_tile[:, head*groups:stop*groups],
                        repeat_kv(k_tile[:, head:stop], groups), repeat_kv(v_tile[:, head:stop], groups),
                        attn_mask=allowed[None, None], dropout_p=0.0, scale=1.0, is_causal=False)
                heads.append(output)
            tile = torch.cat(heads, dim=1)
        else:
            tile = kernel._attend(q_tile, k_tile, v_tile, absolute, k_start, case['window'], 1.0)
        pieces.append(tile.squeeze(0).transpose(0, 1))
    return torch.cat(pieces, dim=0)


def bf16_component(case, inputs, native2):
    import torch
    try:
        with torch.enable_grad():
            leaves = [value.detach().requires_grad_(case['kv_tokens'] == 32768) for value in inputs]
            output = learner_forward(case, *leaves, bf16=True)
            record = {'status': 'BF16_efficient_forward_complete',
                'native2D_vs_BF16efficient': owner_controls.compare(native2, output),
                'output_sha256': owner_controls.tensor_sha(output)}
            if case['kv_tokens'] == 32768:
                gradients = torch.autograd.grad(output.float().square().mean(), leaves)
                require(all(g.dtype == torch.bfloat16 and torch.isfinite(g).all().item() for g in gradients),
                    'BF16 component input VJP nonfinite or wrong dtype')
                record.update(backward_passes=1, input_VJP_finite=True,
                    input_VJP_norms=[g.float().norm().item() for g in gradients])
            return record
    except RuntimeError as error:
        text = str(error)
        if any(marker in text.lower() for marker in ('no available kernel', 'no viable backend', 'no kernel found', 'not supported')):
            return {'status': 'installed_BF16_efficient_dispatch_unsupported', 'error': text,
                'backward_passes': 0, 'policy_numerical_qualified': False}
        raise


def run(path):
    manifest, _ = execution_gate(path)  # Owner/lease/source guards before CUDA.
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    require(torch.cuda.device_count() == 3, 'Exactly3 CUDA devices required')
    expected = identities.EXPECTED_GPUS[2:5]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected,
        'assert_rank_gpu_identity': assertion})(rank)
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'component_contract': CONTRACT,
        'source_sha256': manifest['source_sha256'], 'full_model_loaded': False,
        'policy_numerical_qualified': False, 'optimizer_steps': 0, 'synthetic': True}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic(); rows = []
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        with torch.no_grad():
            for case in CASES:
                inputs = [value.to('cuda') for value in synthetic_inputs(case)]
                before = [owner_controls.tensor_sha(value) for value in inputs]
                reference = learner_forward(case, *inputs)
                native2 = native_forward(case, *inputs, segmented=False)
                row = {'case': case, 'input_sha256': before,
                    'native2D_vs_learner': owner_controls.compare(native2, reference),
                    'output_sha256': {'learner': owner_controls.tensor_sha(reference), 'native2D': owner_controls.tensor_sha(native2)}}
                row['BF16_efficient_candidate'] = bf16_component(case, inputs, native2)
                if case['query_tokens'] == 1:
                    native3 = native_forward(case, *inputs, segmented=True)
                    repeated = native_forward(case, *inputs, segmented=True)
                    require(torch.equal(native3, repeated), 'Identical source/input3D repeat differs')
                    row.update(native3D_vs_learner=owner_controls.compare(native3, reference),
                        native2D_vs_native3D=owner_controls.compare(native2, native3), native3D_repeat_exact=True)
                    row['output_sha256']['native3D'] = owner_controls.tensor_sha(native3)
                    del native3, repeated
                require(before == [owner_controls.tensor_sha(value) for value in inputs], 'Inputs mutated')
                require(torch.isfinite(reference).all().item() and torch.isfinite(native2).all().item(), 'Nonfinite output')
                rows.append(row)
                atomic_new_json(OUT / f'rank_{rank}_{case["label"]}.json', row)
                del inputs, reference, native2
        torch.cuda.synchronize()
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata, 'status': 'complete_synthetic_attention_component_only',
            'cases': rows, 'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
            'scope': 'Same synthetic BF16 Q/K/V; exact installed native2D/3D versus unchanged FP32 efficient component. Differences cannot attribute a sole cause, prove real actor inputs, score parity, or justify an optimizer.'})
    except BaseException:
        atomic_new_json(OUT / f'rank_{rank}_exception.json', {**metadata, 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
