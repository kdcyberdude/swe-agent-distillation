"""Default-off direct BF16 dot chunks with FP32 compensated accumulation."""
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_fp32_v2 as previous

prior, original = previous.prior, previous.prior.original
HERE, ROOT = original.HERE, original.ROOT
PREP = HERE / 'e2b-attention-bmm-alignment-resume-20261008-compensated-preparation-v1.json'
NAMES = prior.NAMES
CONFIG = dict(block_M=32, block_N=64, block_K=32, chunk_K=[32, 128],
              num_warps=4, num_stages=2, enable_fp_fusion=False,
              represented_input='BF16', partial='FP32', combination='FP32 Kahan', output='BF16')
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
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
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
            corrected = partial - compensation
            updated = total + corrected
            compensation = (updated - total) - corrected
            total = updated
        tl.store(Y + rows[:, None] * N + cols[None, :], total.to(tl.bfloat16),
                 (rows[:, None] < M) & (cols[None, :] < N))

    _KERNEL = contraction
    return _KERNEL


def compensated_mm(a, b, chunk):
    import torch
    original.require(chunk in CONFIG['chunk_K'] and a.dtype == b.dtype == torch.bfloat16
                     and tuple(a.shape) == (7437, 7437) and tuple(b.shape) == (7437, 512)
                     and not torch.backends.cuda.matmul.allow_tf32
                     and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                     and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                     'Actual BF16 AV/dQ contraction and original precision flags')
    function = kernel()
    # Every measured call allocates its output; inputs retain their actual strides.
    result = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=torch.bfloat16)
    function[(triton.cdiv(a.shape[0], CONFIG['block_M']), triton.cdiv(b.shape[1], CONFIG['block_N']))](
        a, b, result, a.shape[0], b.shape[1], a.shape[1], *a.stride(), *b.stride(),
        CONFIG['block_M'], CONFIG['block_N'], CONFIG['block_K'], chunk,
        num_warps=CONFIG['num_warps'], num_stages=CONFIG['num_stages'],
        enable_fp_fusion=CONFIG['enable_fp_fusion'])
    return result


def source():
    code = prior.source()
    before = "            candidates = (('FP32_input_mm', lambda: f32_mm(a, b, 1)),\n" \
             "                          ('FP32_splitK4_F64_sum', lambda: f32_mm(a, b, 4)),\n" \
             "                          ('FP32_splitK16_F64_sum', lambda: f32_mm(a, b, 16)))\n"
    after = "            candidates = (('BF16_chunk32_FP32_Kahan', lambda: compensated_mm(a, b, 32)),\n" \
            "                          ('BF16_chunk128_FP32_Kahan', lambda: compensated_mm(a, b, 128)))\n"
    original.require(code.count(before) == 1, 'Frozen FP32 candidate seam changed')
    code = code.replace(before, after, 1)
    code = code.replace("schema='e2b_attention_bmm_alignment_FP32_operation_v1'",
                        "schema='e2b_attention_bmm_alignment_compensated_operation_v1'")
    before = '            precision_flags_false_during_arithmetic_source_guarded=True,\n'
    original.require(code.count(before) == 1, 'Frozen precision evidence seam changed')
    return code.replace(before, before + '            compensated_launch_configuration=CONFIG,\n', 1)


def run(plan, output):
    def cases(binding):
        rows = original.capture_cases(binding)
        return [row for name in NAMES for row in rows if row['name'] == name]

    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'PREP': PREP,
                 'NAMES': NAMES, 'POLICY': POLICY, 'capture_cases': cases,
                 'plan_contract': previous.plan_contract, 'guard_owned_modules': prior.guard_owned_modules,
                 'compensated_mm': compensated_mm, 'CONFIG': CONFIG}
    exec(compile(source(), __file__ + ':same-actual-envelope-compensated-BF16', 'exec'), namespace)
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
