"""Full-input FP32 VJP screen for exact retained gate/up, including GPU copies."""
import inspect
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
    from .small_sft_cached_mlp import input_vjp as cached_vjp
except ImportError:
    import small_sft_mlp_layout_probe as parent
    from small_sft_cached_mlp import input_vjp as cached_vjp


def prepare(torch, fast, x, weights, chunk):
    return [(fast.product(torch, part, weights[0]), fast.product(torch, part, weights[1]))
            for part in x.split(chunk, 1)]


def input_vjp(torch, fast, x, incoming, weights, iterator):
    pair = tuple(t.clone() for t in next(iterator))
    return cached_vjp(torch, fast, pair, incoming, weights)


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ('packed = tuple(w.T.contiguous() for w in weights)', 'packed = None\n        packed_chunk = None'),
        ('transpose_bytes=sum(t.numel() * t.element_size() for t in packed)',
         'cache_bytes=2 * x.numel() // x.shape[-1] * weights[0].shape[0] * x.element_size()'),
        ("for mode in ('native', 'packed', 'packed_cold')", "for mode in ('native', 'cached_GPU_copy')"),
        ("            label = f'{mode}_{chunk}'", """            label = f'{mode}_{chunk}'
            if packed_chunk != chunk:
                packed = _prepare(torch, fast, x, weights, chunk)
                packed_chunk = chunk"""),
        ("transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed",
         'transpose = iter(packed)'),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Exact retained BF16 gate/up produced at the same chunk geometry outside VJP timing. Each VJP includes clones into one-use owned GPU storage, native three input-gradient GEMMs and BF16 epilogue/sum. Same full32K FP32 dX gates. Producer lifetime, useful-forward integration, host/DMA overlap and wholemodel memory/time remain unqualified; no MFU claim.'"),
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
        raise ValueError('Retained reconstruction probe inverse failed')
    scope = {**vars(parent), 'input_vjp': input_vjp, '_prepare': prepare, '__doc__': __doc__}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
