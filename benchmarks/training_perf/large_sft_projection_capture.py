"""Retain actual K operands from one genuine continuation, without mutation."""
from contextlib import contextmanager
import hashlib
import json

try:
    from . import large_sft_qkv_reuse as qkv
except ImportError:
    import large_sft_qkv_reuse as qkv


@contextmanager
def binding(policy, native, *, output, rank, enabled=False):
    with qkv.binding(policy, native, enabled=enabled) as stats:
        original = native._native_forward
        captured = set()

        def forward(inputs, descriptor):
            stamp = qkv.identity(inputs)
            result = original(inputs, descriptor)
            assert qkv.identity(inputs) == stamp
            layer = descriptor['layer']
            if (rank in (2, 5) and layer in (58, 59) and layer not in captured
                    and descriptor['stem'].endswith('.k_proj')):
                from safetensors.torch import save_file
                length = inputs.shape[1]
                indices = sorted({0, 1, 127, 128, 1023, 1024, length//2, length-2, length-1})
                path = output / f'rank{rank}.layer{layer}.actual-K.safetensors'
                assert not path.exists()
                save_file(dict(inputs=inputs.detach().cpu().contiguous(),
                    candidate_K=result[:, indices].detach().cpu().contiguous()), str(path))
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                record = dict(rank=rank, layer=layer, length=length, rows=indices,
                    actual_model_projection_inputs=True, stem=descriptor['stem'],
                    sha256=digest)
                path.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
                captured.add(layer)
            return result

        native._native_forward = forward
        try:
            yield stats
            assert rank not in (2, 5) or captured == {58, 59}
        finally:
            assert native._native_forward is forward
            native._native_forward = original
