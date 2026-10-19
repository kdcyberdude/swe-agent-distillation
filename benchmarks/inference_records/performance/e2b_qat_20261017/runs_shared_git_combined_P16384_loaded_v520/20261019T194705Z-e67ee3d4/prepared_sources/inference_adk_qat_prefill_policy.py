"""Compose the existing local2D policy with the qualified global M32 tile."""
from functools import wraps


def wrap(native,candidate):
    @wraps(native)
    def forward(**kwargs):
        window=tuple(kwargs.get('window_size',(-1,-1)))
        if window==(511,0):
            kwargs['seq_threshold_3D']=0
        elif forward.enabled and kwargs.get('max_seqlen_q',0)>=64 and window==(-1,-1):
            q,k,v=kwargs['q'],kwargs['k'],kwargs['v']
            if (tuple(q.shape[-2:])==(8,512) and tuple(k.shape[-3:])==(16,1,512)
                    and k.shape==v.shape and all(str(x.dtype)=='torch.bfloat16' for x in (q,k,v))):
                forward.selected_calls+=1
                return candidate(**kwargs)
        return native(**kwargs)
    forward.enabled=True
    forward.selected_calls=0
    return forward
