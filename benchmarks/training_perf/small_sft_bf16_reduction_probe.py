"""Screen BF16 intermediate GEMM reductions only inside the frozen MLP VJP.

This is a precision experiment, not the qualified BF16/F32 recipe. The original
represented-input FP32 error gates and native control remain unchanged.
"""
import inspect
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
except ImportError:
    import small_sft_mlp_layout_probe as parent


def input_vjp(torch, fast, x, incoming, weights, transposes):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        return fast.input_vjp(torch, x, incoming, *weights)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ("packed = tuple(w.T.contiguous() for w in weights)", "packed = ()"),
        ("for mode in ('native', 'packed', 'packed_cold')", "for mode in ('native', 'candidate')"),
        ("transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed", "transpose = ()"),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Precision experiment: allow BF16 intermediate GEMM reductions only inside frozen MLP VJP; original BF16 stored values, native epilogues and BF16 dX sum. Same full32K FP32 reference and unchanged error caps. No MFU or training-quality claim.'"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original operation-probe seam required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Operation probe source inverse failed')
    scope = {**vars(parent), 'input_vjp': input_vjp}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
