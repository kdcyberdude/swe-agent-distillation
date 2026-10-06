"""Bounded synthetic actual-PP0 QKnorm/RoPE kernel diagnostic on three5090s."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
IDENT = 'BF16ACTORCOMPILEDQKROPEGPU1'
UNIT = 'grpo-lab-bf16actorcompiledqkropegpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
ROWS = 129


def gate():
    if (os.environ.get('QAT_LAB_GPU_LEASE') != '1'
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,5'
            or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'
            or os.environ.get('WORLD_SIZE') != '3'):
        raise RuntimeError('Original root-issued three5090 diagnostic lease required')
    path = OUT / 'manifest.json'
    manifest = json.loads(path.read_text())
    if (manifest['id'] != IDENT or manifest['optimizer_steps'] != 0
            or manifest['resource_request']['physical_gpu_indices'] != [0, 1, 5]
            or manifest['resource_request']['docker_slots'] != 0):
        raise RuntimeError('Exact synthetic primitive manifest required')
    for relative, expected in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Diagnostic source changed: '+relative)
    admission = json.loads((OUT / 'parent_admission_v1.json').read_text())
    if admission.get('root_authorized_once') is not True or admission.get('manifest_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError('Root original diagnostic admission differs')
    deadline = time.monotonic()+30
    while not (OUT / 'parent_owned_v1.json').is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    import qat_bf16_context32k_backward_v5 as controls
    FunctionType(controls.original_owner_gate.__code__,
        {**controls.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(manifest, owner)
    return manifest


def single_round(inputs, weight, cos=None, sin=None):
    import torch
    value = inputs.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True)+1e-6)
    if weight is not None:
        normalized = normalized * weight.float()
    if cos is not None:
        half = normalized.shape[-1]//2
        rotated = torch.cat((-normalized[..., half:], normalized[..., :half]), dim=-1)
        normalized = normalized*cos.float() + rotated*sin.float()
    return normalized.to(inputs.dtype)


def factory8_eager(inputs, weight, cos=None, sin=None):
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, apply_rotary_pos_emb
    norm = Gemma4RMSNorm(inputs.shape[-1], with_scale=weight is not None).to(device=inputs.device, dtype=inputs.dtype)
    if weight is not None:
        with torch.no_grad():
            norm.weight.copy_(weight)
    value = norm(inputs)
    if cos is not None:
        value = apply_rotary_pos_emb(value[None], cos[:, 0][None], sin[:, 0][None], unsqueeze_dim=2)[0]
    return value


def compare(left, right):
    import torch
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise RuntimeError('Synthetic primitive produced nonfinite values')
    delta = (left.float()-right.float()).abs()
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(torch.count_nonzero(delta)),
            'total_values': delta.numel(), 'mean_abs': delta.mean().item(), 'max_abs': delta.max().item()}


def run():
    manifest = gate()
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    expected = [identities.EXPECTED_GPUS[index] for index in (0, 1, 5)]
    assert_identity = FunctionType(identities.assert_rank_gpu_identity.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verify = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assert_identity})
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify(rank)
    if torch.cuda.device_count() != 3 or manifest['resource_request']['gpu_uuids'] != [row[1] for row in expected]:
        raise RuntimeError('Exact three5090 UUIDs required')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'model_weights_read': False, 'full_model_loaded': False,
        'policy_numerical_qualified': False, 'input_provenance': 'synthetic_BF16_seed31_plus_rank',
        'scope': 'Literal source-exact actual PP0 kernel on synthetic rows; no actual actor activations, policy, gradient or optimizer qualification.',
        'launch': {'XBLOCK': 1, 'R0_BLOCK': 256, 'num_warps': 4, 'enable_fp_fusion': True}}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        import triton
        from actor_compiled_qknorm_rope_kernel_v1 import triton_red_fused_3
        with torch.no_grad():
            torch.manual_seed(31+rank)
            packed = torch.randn(ROWS, 16384, device='cuda', dtype=torch.bfloat16)
            qweight = (1+.125*torch.randn(256, device='cuda')).to(torch.bfloat16)
            kweight = (1+.125*torch.randn(256, device='cuda')).to(torch.bfloat16)
            positions = torch.tensor([0, 1, 127, 1023, 16383, 32767, 262143], device='cuda').repeat(triton.cdiv(ROWS, 7))[:ROWS].contiguous()
            cache = torch.zeros(262144, 256, device='cuda', dtype=torch.bfloat16)
            unique = torch.unique(positions)
            angles = torch.randn(len(unique), 128, device='cuda')
            cache[unique] = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
            selected = cache[positions]
            cos = torch.cat((selected[:, :128], selected[:, :128]), dim=-1)[:, None]
            sin = torch.cat((selected[:, 128:], selected[:, 128:]), dim=-1)[:, None]
            q = packed[:, :8192].reshape(ROWS, 32, 256)
            k = packed[:, 8192:12288].reshape(ROWS, 16, 256)
            v = packed[:, 12288:].reshape(ROWS, 16, 256)
            outputs = [torch.empty_like(value, memory_format=torch.contiguous_format) for value in (q, k, v)]
            triton_red_fused_3[(ROWS*64,)](packed, qweight, positions, cache, kweight, *outputs,
                ROWS*32, ROWS*16, ROWS*16, XBLOCK=1, R0_BLOCK=256, num_warps=4, enable_fp_fusion=True)
            comparisons = {}
            for name, value, weight, compiled in zip(('Q', 'K', 'V'), (q, k, v), (qweight, kweight, None), outputs):
                eager = factory8_eager(value, weight, cos if name != 'V' else None, sin if name != 'V' else None)
                single = single_round(value, weight, cos if name != 'V' else None, sin if name != 'V' else None)
                comparisons[name] = {'compiled_vs_factory8_eager': compare(compiled, eager),
                    'compiled_vs_FP32_single_round': compare(compiled, single),
                    'FP32_single_round_vs_factory8_eager': compare(single, eager)}
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'actor_compiled_QKnorm_RoPE_synthetic_primitive_complete',
            'comparisons': comparisons, 'packed_shape': [ROWS, 16384], 'cache_shape': [262144, 256],
            'position_boundary_samples': [0, 1, 127, 1023, 16383, 32767, 262143],
            'elapsed_seconds': time.monotonic()-started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'exact_candidate_equivalence_assumed': False, 'unchanged_policy_score_thresholds': {'mean_abs': .02, 'max_abs': .1}})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
