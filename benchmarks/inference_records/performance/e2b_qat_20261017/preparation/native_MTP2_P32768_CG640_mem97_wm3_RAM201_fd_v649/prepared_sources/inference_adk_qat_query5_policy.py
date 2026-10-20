"""Keep native/local/M32 dispatch and select the measured5090 q5 geometries."""
from functools import wraps

QUALIFIED_CONTEXT_COUNTS = tuple(range(64, 86)) + (127, 128)


def device_capability(query):
    import torch
    return torch.cuda.get_device_capability(query.device)


def wrap(native, prefill, query5):
    @wraps(native)
    def forward(**kwargs):
        window = tuple(kwargs.get('window_size', (-1, -1)))
        if window == (511, 0):
            kwargs['seq_threshold_3D'] = 0
        elif forward.enabled and window == (-1, -1):
            maximum = kwargs.get('max_seqlen_q', 0)
            eligible_q5 = (forward.query5_enabled and maximum == 5 and
                len(kwargs['seqused_k']) in QUALIFIED_CONTEXT_COUNTS)
            if maximum >= 64 or eligible_q5:
                q, k, v = kwargs['q'], kwargs['k'], kwargs['v']
                if (tuple(q.shape[-2:]) == (8, 512) and tuple(k.shape[-3:]) == (16, 1, 512)
                        and k.shape == v.shape and
                        all(str(x.dtype) == 'torch.bfloat16' for x in (q, k, v))):
                    if maximum >= 64:
                        forward.selected_calls += 1
                        return prefill(**kwargs)
                    if device_capability(q) == (12, 0):
                        contexts = len(kwargs['seqused_k'])
                        forward.query5_selected_calls += 1
                        forward.query5_shape_calls[contexts] = forward.query5_shape_calls.get(contexts, 0) + 1
                        return query5(**kwargs)
        return native(**kwargs)
    forward.enabled = True
    forward.selected_calls = 0
    forward.query5_enabled = True
    forward.query5_selected_calls = 0
    forward.query5_shape_calls = {}
    return forward
