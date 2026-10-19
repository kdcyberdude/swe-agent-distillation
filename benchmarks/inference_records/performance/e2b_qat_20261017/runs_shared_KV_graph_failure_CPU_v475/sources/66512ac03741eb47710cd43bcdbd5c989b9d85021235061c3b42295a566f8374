"""Diagnostic-only split2 selection for the measured5090/24-context q5 shape."""
from functools import wraps

from inference_adk_qat_query5_policy import device_capability


def wrap(native, split2):
    @wraps(native)
    def forward(**kwargs):
        if kwargs.get('max_seqlen_q') == 5 and tuple(kwargs.get('window_size', ())) == (-1, -1):
            q, k, v = kwargs['q'], kwargs['k'], kwargs['v']
            if (len(kwargs['seqused_k']) == 24 and tuple(q.shape) == (120, 8, 512)
                    and tuple(k.shape[-3:]) == (16, 1, 512) and k.shape == v.shape
                    and all(str(t.dtype) == 'torch.bfloat16' for t in (q, k, v))
                    and device_capability(q) == (12, 0)):
                forward.split2_selected_calls += 1
                return split2(**kwargs)
        return native(**kwargs)
    forward.split2_selected_calls = 0
    forward.native_fallback = native
    return forward
