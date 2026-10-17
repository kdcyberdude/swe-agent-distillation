"""Original retained-input FP32 gates/timing for zero-row gate/up replay elision."""
import inspect
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
    from . import small_sft_zero_reconstruction as candidate
except ImportError:
    import small_sft_mlp_layout_probe as parent
    import small_sft_zero_reconstruction as candidate


def input_vjp(torch, fast, x, incoming, weights, transposes):
    return candidate.input_vjp(torch, fast, x, incoming, weights)


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ('packed = tuple(w.T.contiguous() for w in weights)', 'packed = None'),
        ('transpose_bytes=sum(t.numel() * t.element_size() for t in packed)', 'transpose_bytes=0'),
        ("for mode in ('native', 'packed', 'packed_cold')", "for mode in ('native', 'zero_rows')"),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Full actual represented inputs/incoming and unchanged FP32 dX caps. Only gate/up reconstruction omits rows with exactly zero incoming gradient; all three full-size native BF16/F32 VJP GEMMs, epilogue and sum retained. Timings include mask/nonzero synchronization, gather, zero allocation and scatter. No fullmodel lifetime, MFU or quality claim.'"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original full-input MLP probe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Zero-row probe source inverse failed')
    scope = {**vars(parent), 'input_vjp': input_vjp, '__doc__': __doc__}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
