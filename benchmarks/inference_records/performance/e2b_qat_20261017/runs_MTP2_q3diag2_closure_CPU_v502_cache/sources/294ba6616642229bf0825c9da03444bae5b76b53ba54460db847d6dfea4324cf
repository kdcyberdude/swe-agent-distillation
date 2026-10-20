"""Keep native/local/M32 dispatch and select the measured5090 q5 geometries."""
from functools import wraps

QUALIFIED_CONTEXT_COUNTS = tuple(range(64, 86)) + (127, 128)


def device_capability(query):
    import torch
    return torch.cuda.get_device_capability(query.device)



QUALIFIED_QUERY3_COUNTS = {(12, 0): (95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128), (8, 9): (64, 80, 117, 118, 119, 120, 121, 122, 123, 124, 125)}

def wrap(native, prefill, query5, query3):
    @wraps(native)
    def forward(**kwargs):
        window = tuple(kwargs.get('window_size', (-1, -1)))
        if window == (511, 0):
            kwargs['seq_threshold_3D'] = 0
        elif forward.enabled and window == (-1, -1):
            maximum = kwargs.get('max_seqlen_q', 0)
            eligible_q5 = (forward.query5_enabled and maximum == 5 and
                len(kwargs['seqused_k']) in QUALIFIED_CONTEXT_COUNTS)
            eligible_q3 = (forward.query3_enabled and maximum == 3 and
                any(len(kwargs['seqused_k']) in counts for counts in QUALIFIED_QUERY3_COUNTS.values()))
            if maximum >= 64 or eligible_q5 or eligible_q3:
                q, k, v = kwargs['q'], kwargs['k'], kwargs['v']
                if (tuple(q.shape[-2:]) == (8, 512) and tuple(k.shape[-3:]) == (16, 1, 512)
                        and k.shape == v.shape and
                        all(str(x.dtype) == 'torch.bfloat16' for x in (q, k, v))):
                    if maximum >= 64:
                        forward.selected_calls += 1
                        return prefill(**kwargs)
                    capability = device_capability(q)
                    contexts = len(kwargs['seqused_k'])
                    if eligible_q3 and contexts in QUALIFIED_QUERY3_COUNTS.get(capability, ()):
                        forward.query3_selected_calls += 1
                        forward.query3_shape_calls[contexts] = forward.query3_shape_calls.get(contexts, 0) + 1
                        return query3(**kwargs)
                    if eligible_q5 and capability == (12, 0):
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
    forward.query3_enabled = True
    forward.query3_selected_calls = 0
    forward.query3_shape_calls = {}
    return forward
