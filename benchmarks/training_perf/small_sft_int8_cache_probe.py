"""INT8 storage-only MLP reconstruction screen; original FP32 dX caps unchanged."""
import inspect
import math
from pathlib import Path

try:
    from . import small_sft_mlp_layout_probe as parent
    from .small_sft_cached_mlp import input_vjp as cached_vjp
except ImportError:
    import small_sft_mlp_layout_probe as parent
    from small_sft_cached_mlp import input_vjp as cached_vjp


def pack(torch, value):
    if value.dtype != torch.bfloat16 or not value.numel():
        raise ValueError('Nonempty represented BF16 activation required')
    flat = value.detach().reshape(-1).float()
    padding = (-flat.numel()) % 256
    flat = torch.nn.functional.pad(flat, (0, padding)).view(-1, 256)
    maximum = flat.abs().amax(dim=1)
    scale = torch.where(maximum > 0, maximum / 127., 1.)
    codes = (flat / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale, tuple(value.shape)


def unpack(torch, packed):
    codes, scale, shape = packed
    values = (codes.float() * scale[:, None]).reshape(-1)[:math.prod(shape)]
    return values.to(torch.bfloat16).view(shape)


def stored_bytes(bank):
    return sum(t.untyped_storage().nbytes() for pair in bank for packed in pair for t in packed[:2])


def prepare(torch, fast, x, weights, chunk):
    return [tuple(pack(torch, fast.product(torch, part, weight)) for weight in weights[:2])
            for part in x.split(chunk, 1)]


def input_vjp(torch, fast, x, incoming, weights, iterator):
    pair = tuple(unpack(torch, packed) for packed in next(iterator))
    return cached_vjp(torch, fast, pair, incoming, weights)


def main():
    source = inspect.getsource(parent.main)
    edits = [
        ('packed = tuple(w.T.contiguous() for w in weights)', 'packed = None\n        packed_chunk = None'),
        ('transpose_bytes=sum(t.numel() * t.element_size() for t in packed)',
         'native_cache_bytes=2 * x.shape[0] * x.shape[1] * weights[0].shape[0] * x.element_size(), stored_bytes_by_chunk={}, prepare_seconds={}'),
        ("for mode in ('native', 'packed', 'packed_cold')", "for mode in ('native', 'int8_cache')"),
        ("            label = f'{mode}_{chunk}'", """            label = f'{mode}_{chunk}'
            if packed_chunk != chunk:
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                packed = _prepare(torch, fast, x, weights, chunk)
                end.record()
                end.synchronize()
                result['prepare_seconds'][str(chunk)] = begin.elapsed_time(end) / 1000
                result['stored_bytes_by_chunk'][str(chunk)] = _stored_bytes(packed)
                packed_chunk = chunk"""),
        ("transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed",
         'transpose = iter(packed)'),
        ("scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.'",
         "scope='Lossy storage-only INT8 gate/up reconstruction, fixed256-element absmax groups and FP32 scales, deterministic nearest-even rounding. Useful forward and weights unchanged; decompressed BF16 values feed native three BF16/F32 GEMMs and epilogue/sum. Original full32K FP32 dX caps unchanged. VJP timing includes unfused Torch decompression and allocation. Producer+compression measured separately, outside component VJP timing. No DMA, fullmodel lifetime, memory, MFU or quality claim; no unbiased-gradient claim.'"),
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
        raise ValueError('Compressed-cache probe inverse failed')
    scope = {**vars(parent), 'input_vjp': input_vjp, '_prepare': prepare,
             '_stored_bytes': stored_bytes, '__doc__': __doc__}
    exec(compile(changed, str(Path(__file__)) + ':probe', 'exec'), scope)
    return scope['main']()


if __name__ == '__main__':
    main()
