"""Literal intermediate and terminal actor norm2 arithmetic on synthetic5090s."""

import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor_compiled_qknorm_rope_cuda_v1 as previous

ROOT = previous.ROOT
IDENT = 'BF16ACTORCOMPILEDNORMCARRYGPU1'
UNIT = 'grpo-lab-bf16actorcompilednormcarrygpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.gate.__code__, {**previous.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})
ROWS, WIDTH = 129, 5376


def formulas(mlp, w_mlp, attention, sum_attention_sq, w_attention, residual, scalar, w_next):
    import torch
    a, m = attention.float(), mlp.float()
    attn_norm = a * torch.rsqrt(sum_attention_sq[:, None]/WIDTH+1e-6) * w_attention.float()
    mlp_norm = m * torch.rsqrt(m.square().mean(-1, keepdim=True)+1e-6) * w_mlp.float()
    raw = (mlp_norm + (attn_norm + residual.float())) * scalar.float()
    row_stat = raw.square().mean(-1, keepdim=True)
    rounded = raw.to(torch.bfloat16)
    carry = (rounded.float()*torch.rsqrt(row_stat+1e-6)*w_next.float()).to(torch.bfloat16)
    terminal = (raw*torch.rsqrt(row_stat+1e-6)*w_next.float()).to(torch.bfloat16)
    rounded_variance = (rounded.float()*torch.rsqrt(rounded.float().square().mean(-1, keepdim=True)+1e-6)
                        *w_next.float()).to(torch.bfloat16)
    return raw, rounded, carry, terminal, rounded_variance


def run():
    manifest = gate()
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    expected = [identities.EXPECTED_GPUS[index] for index in (0, 1, 5)]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verify = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify(rank)
    if torch.cuda.device_count() != 3 or manifest['resource_request']['gpu_uuids'] != [row[1] for row in expected]:
        raise RuntimeError('Exact three5090 UUIDs required')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'model_weights_read': False,
        'full_model_loaded': False, 'policy_numerical_qualified': False,
        'input_provenance': 'synthetic_BF16_seed53_plus_rank',
        'scope': 'Literal actual intermediate and terminal norm2 bodies; synthetic inputs/no model/NCCL/optimizer.',
        'launch': {'XBLOCK': 1, 'R0_BLOCK': 8192, 'num_warps': 4, 'enable_fp_fusion': True}}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        from actor_compiled_normcarry_intermediate_kernel_v1 import intermediate_kernel
        from actor_compiled_normcarry_terminal_kernel_v1 import terminal_kernel
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
        with torch.no_grad():
            torch.manual_seed(53+rank)
            m, a, r = [torch.randn(ROWS, WIDTH, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
            w_m, w_a, w_next = [(1+.125*torch.randn(WIDTH, device='cuda')).to(torch.bfloat16) for _ in range(3)]
            scalar = torch.ones(1, device='cuda', dtype=torch.bfloat16)
            a_sum = a.float().square().sum(-1).contiguous()
            raw, rounded, carry, terminal_formula, rounded_variance = formulas(m,w_m,a,a_sum,w_a,r,scalar,w_next)
            norm = Gemma4RMSNorm(WIDTH, eps=1e-6).to(device='cuda', dtype=torch.bfloat16)
            norm.weight.copy_(w_next)
            eager = norm(rounded)
            results = []
            for form, kernel, out_dtype, proposed in (
                    ('intermediate_BF16_numerator_FP32_variance', intermediate_kernel, torch.bfloat16, carry),
                    ('terminal_FP32_numerator_FP32_variance', terminal_kernel, torch.float32, terminal_formula)):
                layer_output = torch.empty((ROWS, WIDTH), device='cuda', dtype=out_dtype)
                normalized = torch.empty((ROWS, WIDTH), device='cuda', dtype=torch.bfloat16)
                kernel[(ROWS,)](m,w_m,a,a_sum,w_a,r,scalar,w_next,layer_output,normalized,
                    ROWS,WIDTH,XBLOCK=1,R0_BLOCK=8192,num_warps=4,enable_fp_fusion=True)
                results.append({'form':form,'layer_output_dtype':str(out_dtype),
                    'layer_output_vs_formula':previous.compare(layer_output,rounded if out_dtype==torch.bfloat16 else raw),
                    'literal_vs_proposed_formula':previous.compare(normalized,proposed),
                    'literal_vs_rounded_variance_single_round':previous.compare(normalized,rounded_variance),
                    'literal_vs_HF_eager':previous.compare(normalized,eager),
                    'proposed_vs_HF_eager':previous.compare(proposed,eager)})
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT / f'rank_{rank}_result.json',{**metadata,
            'status':'actor_compiled_normcarry_two_form_synthetic_complete', 'forms':results,
            'input_shape':[ROWS,WIDTH],'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'exact_proposed_equivalence_assumed':False,
            'unchanged_policy_score_thresholds':{'mean_abs':.02,'max_abs':.1}})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
