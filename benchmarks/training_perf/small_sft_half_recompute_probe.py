"""Precision screen: FP16 only for redundant frozen MLP gate/up reconstruction.

Useful forward and the three input-gradient products keep BF16 operands/F32
accumulation. FP16 replay changes represented intermediates and requires the
unchanged full-input FP32 gradient and training-quality gates.
"""
import inspect
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
except ImportError:
    import small_sft_mlp_layout_probe as parent


def input_vjp(torch, fast, x, incoming, weights, transposes):
    wg, wu, wd = weights
    previous = torch.backends.cuda.matmul.allow_fp16_accumulation
    try:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        represented = x.half()
        g = torch.nn.functional.linear(represented, transposes[0]).bfloat16()
        u = torch.nn.functional.linear(represented, transposes[1]).bfloat16()
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = previous
    dm = fast.product(torch, incoming, wd.T)
    fast.gate._kernel[((g.numel() + 511) // 512,)](
        g, u, dm, g, g, u, g.numel(), True, 512, enable_fp_fusion=False)
    del dm
    return fast.product(torch, g, wg.T) + fast.product(torch, u, wu.T)


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ("packed = tuple(w.T.contiguous() for w in weights)",
         "packed = tuple(w.half() for w in weights[:2])"),
        ("for mode in ('native', 'packed', 'packed_cold')",
         "for mode in ('native', 'half_recompute', 'half_recompute_cold')"),
        ("transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed",
         "transpose = tuple(w.half() for w in weights[:2]) if mode == 'half_recompute_cold' else packed"),
        ("transpose_bytes=sum(t.numel() * t.element_size() for t in packed)",
         "converted_weight_bytes=sum(t.numel() * t.element_size() for t in packed)"),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Precision experiment: redundant gate/up reconstruction uses FP16 operands/accumulation then BF16 boundaries; down/gate/up input-gradient products and their sum stay native BF16/F32. Same full32K FP32 dX reference and unchanged error caps. Warm and conversion-inclusive timing; no MFU or training-quality claim.'"),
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
    scope = {**vars(parent), 'input_vjp': input_vjp, '__doc__': __doc__}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
