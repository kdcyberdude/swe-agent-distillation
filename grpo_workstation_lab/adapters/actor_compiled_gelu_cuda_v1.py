"""One synthetic-input comparison of the actual actor kernel's arithmetic.

No model weights, full-model forward, or optimizer. The source-exact kernel
body is recompiled for each 4090 with a fixed launch instead of actor autotune.
"""

import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import torch
import torch.nn.functional as F

import natural17_operation_trace_world3_v1 as previous

ROOT = previous.previous.prior.R
IDENT = 'BF16ACTORCOMPILEDGELUGPU1'
UNIT = 'grpo-lab-bf16actorcompiledgelugpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.scope.gate.__code__,
    {**previous.scope.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'O': OUT})
atomic_new_json = previous.previous.atomic_new_json


def compare(left, right):
    delta = (left.float() - right.float()).abs()
    return {'exact_equal': torch.equal(left, right),
            'changed_values': int(torch.count_nonzero(delta)),
            'total_values': delta.numel(), 'mean_abs': delta.mean().item(),
            'max_abs': delta.max().item()}


def run():
    manifest, _ = gate()  # Original root source/lease/owner/caps/capture gate before CUDA.
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = previous.verify_rank_gpu(rank)
    if torch.cuda.device_count() != 3:
        raise RuntimeError('Exactly the three campaign4090 GPUs are required')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'policy_numerical_qualified': False, 'full_model_loaded': False,
        'model_weights_read': False, 'input_provenance': 'synthetic_BF16_seed17_plus_rank',
        'launch': {'XBLOCK': 256, 'num_warps': 4, 'enable_fp_fusion': True},
        'scope': 'Source-exact compiled arithmetic body; synthetic inputs and diagnostic4090 launch. '
                 'No actual actor activation rows were persisted. This does not qualify a policy repair.'}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        import triton
        import vllm._custom_ops
        from actor_compiled_gelu_kernel_v1 import triton_poi_fused_gelu_mul_slice_1
        with torch.no_grad():
            torch.manual_seed(17 + rank)
            gate_values = torch.randn(1024, 21504, device='cuda', dtype=torch.bfloat16)
            up = torch.randn_like(gate_values)
            packed = torch.cat([gate_values, up], dim=-1)
            compiled = torch.empty_like(gate_values)
            kernel = triton_poi_fused_gelu_mul_slice_1
            kernel[(triton.cdiv(compiled.numel(), 256),)](
                packed, compiled, compiled.numel(), XBLOCK=256, num_warps=4, enable_fp_fusion=True)
            native = F.gelu(gate_values, approximate='tanh') * up
            custom = torch.empty_like(native)
            torch.ops._C.gelu_tanh_and_mul(custom, packed)
            single_round = (F.gelu(gate_values.float(), approximate='tanh') * up.float()).to(torch.bfloat16)
            comparisons = {name: compare(left, right) for name, left, right in (
                ('compiled_vs_native_eager', compiled, native),
                ('compiled_vs_custom_CUDA', compiled, custom),
                ('compiled_vs_FP32_single_round', compiled, single_round),
                ('custom_CUDA_vs_native_eager', custom, native))}
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'actor_compiled_GELU_arithmetic_comparison_complete',
            'comparisons': comparisons, 'gate_up_shape': [1024, 21504],
            'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json',
                        {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
