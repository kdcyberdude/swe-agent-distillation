"""BF16/F32 paired GEMM only for redundant frozen MLP gate/up reconstruction."""
import inspect
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
except ImportError:
    import small_sft_mlp_layout_probe as parent


def input_vjp(torch, fast, x, incoming, weights, packed):
    wg, wu, wd = weights
    if packed is None:
        packed = torch.stack((wg, wu))
    rows = x.reshape(-1, x.shape[-1])
    pair = torch.bmm(rows.unsqueeze(0).expand(2, -1, -1), packed.transpose(1, 2))
    g, u = [part.view(*x.shape[:-1], wg.shape[0]) for part in pair.unbind(0)]
    dm = fast.product(torch, incoming, wd.T)
    fast.gate._kernel[((g.numel() + 511) // 512,)](
        g, u, dm, g, g, u, g.numel(), True, 512, enable_fp_fusion=False)
    del dm
    return fast.product(torch, g, wg.T) + fast.product(torch, u, wu.T)


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ('packed = tuple(w.T.contiguous() for w in weights)', 'packed = torch.stack(weights[:2])'),
        ("for mode in ('native', 'packed', 'packed_cold')",
         "for mode in ('native', 'paired', 'paired_cold')"),
        ("transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed",
         "transpose = None if mode == 'paired_cold' else packed"),
        ('transpose_bytes=sum(t.numel() * t.element_size() for t in packed)',
         'paired_weight_bytes=packed.numel() * packed.element_size()'),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Only redundant gate/up reconstruction is batched with shared BF16 inputs/F32 accumulation. Native three input-gradient products and BF16 boundaries/sum remain. Same full32K FP32 dX gates; warm prepacked and cold per-chunk weight-stack timing. Useful forward unchanged. No MFU/training-quality claim.'"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original MLP numerical probe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Paired reconstruction source inverse failed')
    scope = {**vars(parent), 'input_vjp': input_vjp, '__doc__': __doc__}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
