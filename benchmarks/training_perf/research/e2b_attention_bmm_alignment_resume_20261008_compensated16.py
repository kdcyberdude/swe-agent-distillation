"""Default-off K16 Kahan and K32 Neumaier follow-up on actual AV/dQ."""
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated as previous

prior, original = previous.prior, previous.original
HERE, ROOT = original.HERE, original.ROOT
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-compensated16-preparation-v1.json'
NAMES = prior.NAMES
CONFIG = {**previous.CONFIG, 'block_K': 16, 'chunk_K': [16, 32],
          'combination': ['FP32 Kahan K16', 'FP32 Neumaier K32'], 'variants': [[16, 0], [32, 1]]}
POLICY = {**original.POLICY, 'padding': [], 'compensated_launch': CONFIG}
_KERNEL = None


def kernel():
    global _KERNEL, triton, tl
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def contraction(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    ASM: tl.constexpr, ASK: tl.constexpr, BSK: tl.constexpr, BSN: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr, MODE: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        reduction = tl.arange(0, BK)
        total = tl.full((BM, BN), 0, tl.float32)
        compensation = tl.full((BM, BN), 0, tl.float32)
        for group in range(tl.cdiv(K, CHUNK)):
            partial = tl.full((BM, BN), 0, tl.float32)
            for offset in tl.static_range(0, CHUNK, BK):
                indices = group * CHUNK + offset + reduction
                a = tl.load(A + rows[:, None] * ASM + indices[None, :] * ASK,
                            (rows[:, None] < M) & (indices[None, :] < K), other=0)
                b = tl.load(B + indices[:, None] * BSK + cols[None, :] * BSN,
                            (indices[:, None] < K) & (cols[None, :] < N), other=0)
                partial = tl.dot(a, b, partial, input_precision='ieee', out_dtype=tl.float32)
            if MODE == 0:
                corrected = partial - compensation
                updated = total + corrected
                compensation = (updated - total) - corrected
            else:
                updated = total + partial
                error = tl.where(tl.abs(total) >= tl.abs(partial),
                                 (total - updated) + partial, (partial - updated) + total)
                compensation = compensation + error
            total = updated
        if MODE == 1:
            total = total + compensation
        tl.store(Y + rows[:, None] * N + cols[None, :], total.to(tl.bfloat16),
                 (rows[:, None] < M) & (cols[None, :] < N))

    _KERNEL = contraction
    return _KERNEL


def compensated_mm(a, b, chunk, mode):
    import torch
    original.require([chunk, mode] in CONFIG['variants'] and a.dtype == b.dtype == torch.bfloat16
                     and tuple(a.shape) == (7437, 7437) and tuple(b.shape) == (7437, 512)
                     and not torch.backends.cuda.matmul.allow_tf32
                     and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                     and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                     'Actual BF16 AV/dQ contraction and original precision flags')
    function = kernel()
    result = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.bfloat16)
    function[(triton.cdiv(a.shape[0], CONFIG['block_M']), triton.cdiv(b.shape[1], CONFIG['block_N']))](
        a, b, result, a.shape[0], b.shape[1], a.shape[1], *a.stride(), *b.stride(),
        CONFIG['block_M'], CONFIG['block_N'], CONFIG['block_K'], chunk, mode,
        num_warps=CONFIG['num_warps'], num_stages=CONFIG['num_stages'],
        enable_fp_fusion=CONFIG['enable_fp_fusion'])
    return result


def source():
    code = previous.source()
    before = "            candidates = (('BF16_chunk32_FP32_Kahan', lambda: compensated_mm(a, b, 32)),\n" \
             "                          ('BF16_chunk128_FP32_Kahan', lambda: compensated_mm(a, b, 128)))\n"
    after = "            candidates = (('BF16_chunk16_FP32_Kahan', lambda: compensated_mm(a, b, 16, 0)),\n" \
            "                          ('BF16_chunk32_FP32_Neumaier', lambda: compensated_mm(a, b, 32, 1)))\n"
    original.require(code.count(before) == 1, 'Frozen compensated candidate seam changed')
    return code.replace(before, after, 1).replace('e2b_attention_bmm_alignment_compensated_operation_v1',
                                                'e2b_attention_bmm_alignment_compensated16_operation_v1')


def run(plan, output):
    def cases(binding):
        rows = original.capture_cases(binding)
        return [row for name in NAMES for row in rows if row['name'] == name]

    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'NAMES': NAMES, 'POLICY': POLICY, 'capture_cases': cases,
                 'plan_contract': previous.previous.plan_contract, 'guard_owned_modules': prior.guard_owned_modules,
                 'compensated_mm': compensated_mm, 'CONFIG': CONFIG}
    exec(compile(source(), __file__ + ':same-actual-envelope-shorter-dot-alternate-compensation', 'exec'), namespace)
    return namespace['run'](plan, output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output, 'Exact root plan and fresh output required')
        run(args.plan, args.output)
