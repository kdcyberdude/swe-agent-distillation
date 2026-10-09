"""Explicit suffix shared-KV contractions; native CUTLASS intermediates unobserved."""


def partials(torch, query, key, value, incoming, saved_output, saved_incoming,
             query_start, key_start, late_start):
    q, k, v, go = [x.float() for x in (query, key, value, incoming)]
    qpos = torch.arange(query_start, query_start + q.shape[2], device=q.device)[:, None]
    kpos = torch.arange(key_start, key_start + k.shape[2], device=q.device)[None, :]
    allowed = kpos <= qpos
    score = q @ k.transpose(-2, -1)
    probability = torch.softmax(score.masked_fill(~allowed, float('-inf')), dim=-1)
    product = go @ v.transpose(-2, -1)
    # Exact source expression from attention_backward.cu, including contiguous gO.
    native_go = saved_incoming.transpose(1, 2).contiguous()
    native_y = saved_output.transpose(1, 2)
    delta_saved = (native_go.float() * native_y.float()).sum(-1).transpose(-2, -1).contiguous()
    deltas = {'probability': (probability * product).sum(-1, keepdim=True),
              'saved_output': delta_saved.unsqueeze(-1)}
    offset = late_start - key_start
    result = {'probability_F32': probability, 'dP_F32': product}
    for name, delta in deltas.items():
        ds = probability * (product - delta)
        result[name + '_delta_F32'] = delta
        result[name + '_dS_F32'] = ds
        result[name + '_gK_partial_F32'] = (ds[..., offset:].transpose(-2, -1) @ q).sum(1, keepdim=True)
        result[name + '_gV_partial_F32'] = (probability[..., offset:].transpose(-2, -1) @ go).sum(1, keepdim=True)
    return result


def shared_sum(torch, first, second, dtype):
    # Original backward initializes zero then adds reverse head gangs on CPU.
    result = torch.zeros_like(first, dtype=dtype, device='cpu')
    result.add_(first.to(dtype=dtype, device='cpu'))
    result.add_(second.to(dtype=dtype, device='cpu'))
    return result
