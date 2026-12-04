"""SM120 full-D512 BF16/F32 causal primal; native full VJP remains separate."""


def forward(torch, query, key, value):
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8, 512)
            or not 0 < query.shape[1] <= 32768
            or any(t.shape != query.shape or t.dtype != torch.bfloat16
                   or t.device != query.device or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Original BSHD8 full D512 BF16 global primal required')
    # Native HF repeat-KV views have zero head stride. Preserve MQA without
    # materializing eight identical copies; distinct heads remain distinct.
    k = key[:, :, :1] if key.stride(2) == 0 else key
    v = value[:, :, :1] if value.stride(2) == 0 else value
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_dsl_sm120
    result = sdpa_fwd_wrapper_dsl_sm120(query.transpose(1, 2), k.transpose(1, 2),
        v.transpose(1, 2), is_causal=True, scale_softmax=1., q_tile=64, kv_tile=32)
    return result['o_tensor'].transpose(1, 2), result['lse_tensor']
