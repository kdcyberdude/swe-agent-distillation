"""Default-off bundled FlashAttention2 for one unpadded BF16 local document."""
reference_operation = __import__('baseline32k-small-sft-fa4-local32k-operation-v1')
observer = __import__('baseline32k-SFT600-observer-v1')
LIMITS = dict(reference_operation.LIMITS, compiler_cache_bytes=0)
POLICY = dict(reference_operation.POLICY)
TOKENS = reference_operation.TOKENS
PARAMETERS = dict(scale=1.0, window_size_left=511, window_size_right=0)
native_mask = reference_operation.native_mask
workspace_bound = reference_operation.workspace_bound


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit bundled FlashAttention operation admission required')

    def attention(query, key, value):
        if (tuple(query.shape) != (1, 8, TOKENS, 256)
                or tuple(key.shape) != (1, 1, TOKENS, 256) or value.shape != key.shape
                or any(t.dtype != torch.bfloat16 or not t.is_cuda
                       or t.device != query.device or t.stride(-1) != 1
                       for t in (query, key, value))):
            raise ValueError('Exact retained unpadded BF16 Q8/KV1 D256 document')
        # The pinned generated autograd rule passes both window sizes to backward.
        # Native grouped-query attention avoids materializing eight KV copies.
        return torch.ops.aten._flash_attention_forward(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            None, None, TOKENS, TOKENS, 0.0, True, False, **PARAMETERS)[0]

    return attention


def configure(deadline, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit same-input bundled FlashAttention diagnostic required')
    edits = [
        ('fa4_sm120', 'fa2_sm89', 2),
        ('local_FA4_complete', 'local_FA2_complete', 1),
        ('FA4_parameters', 'FA2_parameters', 1),
        ('create(torch,binding,enabled=True)', '_bundled_attention(torch,enabled=True)', 1),
        ('dict(binding=binding,create=create', 'dict(binding=binding,_bundled_attention=create,create=create', 1),
        ('actual privately configured SM120 FA4 FW+VJP', 'bundled SM89 FlashAttention2 FW+VJP', 1),
    ]
    configured = observer.private(reference_operation.configure, None, edits,
        globals_override=dict(create=create, PARAMETERS=PARAMETERS, POLICY=POLICY, LIMITS=LIMITS))
    return configured(None, deadline, enabled=True)


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
