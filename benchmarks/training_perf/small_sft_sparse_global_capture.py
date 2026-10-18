"""Capture global34 operands and every global incoming-gradient row support."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def binding(torch, gemma, output):
    from safetensors.torch import save_file
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    registry = gemma.ALL_ATTENTION_FUNCTIONS
    original = registry['sdpa']
    seen, density, tensors, metadata = set(), [], {}, {}
    state = dict(closed=False, density=density)

    def forward(module, query, key, value, mask, **kwargs):
        result = original(module, query, key, value, mask, **kwargs)
        layer = module.layer_idx
        if module.is_sliding or layer in seen:
            return result
        if mask is not None or module.head_dim != 512 or not module.is_causal or kwargs.get('scaling') != 1. or kwargs.get('dropout', 0.) != 0.:
            raise ValueError('Original unpadded BF16 global causal contract required')
        seen.add(layer)
        if layer == 34:
            for name, tensor in [('query', query), ('key', key), ('value', value)]:
                tensors[name] = tensor.detach().to('cpu', copy=True).contiguous()
                metadata[name] = dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype))
            metadata.update(layer=34, mask_is_none=True, is_causal=True, scale=1., dropout=0.,
                            output_saved=False, scope='Actual current R12288 zero-replay recipe global34 warmup inputs and upstream gradient. Primal output is recomputed by the isolated probe. No MFU/quality claim.')

        def incoming(gradient):
            support = gradient.detach().ne(0).any(dim=-1).transpose(1, 2).squeeze(0).cpu().contiguous()
            length = support.shape[-1]
            tiles = torch.nn.functional.pad(support, (0, (-length) % 64)).reshape(8, -1, 64).any(dim=-1)
            row = dict(layer=layer, shape=list(gradient.shape), finite=bool(torch.isfinite(gradient).all()),
                       nonzero_query_rows=int(support.any(dim=0).sum()),
                       nonzero_rows_per_head=support.sum(dim=-1).tolist(),
                       nonzero_64row_tiles_per_head=tiles.sum(dim=-1).tolist(), total_64row_tiles_per_head=tiles.shape[-1])
            density.append(row)
            with (output / 'global-density.checks.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            if layer == 34:
                tensors['incoming'] = gradient.detach().to('cpu', copy=True).contiguous()
                metadata['incoming'] = dict(shape=list(gradient.shape), stride=list(gradient.stride()), dtype=str(gradient.dtype))
                save_file(tensors, str(output / 'operands.safetensors'))
                metadata['sha256'] = sha(output / 'operands.safetensors')
                (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
                tensors.clear()
                state['closed'] = True
        result[0].register_hook(incoming)
        return result

    registry['sdpa'] = forward
    try:
        yield state
        if not state['closed']:
            raise RuntimeError('Actual global34 upstream capture did not close')
        (output / 'global-density.json').write_text(json.dumps(dict(rows=density, diagnostic=True), indent=2) + '\n')
    finally:
        if registry['sdpa'] is not forward:
            raise RuntimeError('Capture registry ownership changed')
        registry['sdpa'] = original
