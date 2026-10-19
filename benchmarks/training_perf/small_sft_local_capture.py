"""Capture actual current local1 Q/K/V/Y/incoming and checked causal512 mask rows."""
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
    state = dict(seen=False, closed=False)

    def forward(module, query, key, value, mask, **kwargs):
        result = original(module, query, key, value, mask, **kwargs)
        if module.layer_idx != 1 or state['seen']:
            return result
        length = query.shape[2]
        if (not module.is_sliding or module.head_dim != 256 or not module.is_causal
                or tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or key.shape != value.shape or query.shape[2:] != key.shape[2:]
                or mask is None or mask.dtype != torch.bool or tuple(mask.shape) != (1, 1, length, length)
                or kwargs.get('scaling') != 1. or kwargs.get('dropout', 0.) != 0.):
            raise ValueError('Original unpadded BF16 local8:1 D256 causal512 contract required')
        state['seen'] = True
        if mask.layout not in (torch.strided, torch.sparse_csr):
            raise ValueError('Original dense or exact CSR local mask required')
        crow = mask.crow_indices()[0, 0].detach().cpu() if mask.layout == torch.sparse_csr else None
        indices = sorted({i for i in (0, 1, 127, 128, 255, 256, 510, 511, 512, 513,
                                     1023, 1024, 2047, 4095, 8191, 16383,
                                     length-4, length-3, length-2, length-1) if 0 <= i < length})
        rows = {}
        for index in indices:
            if crow is None:
                row = mask[:, :, index:index+1].detach().to('cpu', copy=True).contiguous()
            else:
                begin, end = int(crow[index]), int(crow[index+1])
                columns = mask.col_indices()[0, 0, begin:end].detach().cpu().long()
                values = mask.values()[0, 0, begin:end].detach().cpu()
                row = torch.zeros((1, 1, 1, length), dtype=torch.bool)
                row[0, 0, 0, columns] = values
            keys = torch.arange(length)
            expected = ((keys <= index) & (keys > index-512)).reshape(1, 1, 1, length)
            if not torch.equal(row, expected):
                raise ValueError('Captured local mask row differs from causal512')
            rows[f'query_{index}'] = row
        save_file(rows, str(output / 'mask-rows.safetensors'))
        tensors, metadata = {}, dict(layer=1, length=length, window=512, scale=1., dropout=0.,
            closed=False, mask_layout=str(mask.layout), mask_rows=indices, mask_rows_sha256=sha(output / 'mask-rows.safetensors'),
            provenance='Actual current sparse-score/narrow-cache/zero-wide-replay recipe first warmup local1. Fresh fixture; distinct from historical native-early capture.')
        for name, tensor in [('query', query), ('key', key), ('value', value), ('output', result[0])]:
            if tensor.dtype != torch.bfloat16:
                raise ValueError('Original BF16 local attention values required')
            tensors[name] = tensor.detach().to('cpu', copy=True).contiguous()
            metadata[name] = dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype))
        (output / 'metadata.partial.json').write_text(json.dumps(metadata, indent=2) + '\n')

        def incoming(gradient):
            if gradient.dtype != torch.bfloat16 or not bool(torch.isfinite(gradient).all()):
                raise ValueError('Finite actual BF16 incoming gradient required')
            tensors['upstream_gradient'] = gradient.detach().to('cpu', copy=True).contiguous()
            metadata['upstream_gradient'] = dict(shape=list(gradient.shape), stride=list(gradient.stride()), dtype=str(gradient.dtype))
            save_file(tensors, str(output / 'operands.safetensors'))
            metadata.update(closed=True, sha256=sha(output / 'operands.safetensors'))
            (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            tensors.clear()
            state['closed'] = True
        result[0].register_hook(incoming)
        return result

    registry['sdpa'] = forward
    try:
        yield state
        if not state['closed']:
            raise RuntimeError('Actual local1 capture did not close')
    finally:
        if registry['sdpa'] is not forward:
            raise RuntimeError('Local capture registry ownership changed')
        registry['sdpa'] = original
