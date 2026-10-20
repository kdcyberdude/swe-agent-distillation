"""Select the qualified native2D path only for original512-token local attention."""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path

from vllm.v1.attention.backends import triton_attn

CONFIG_SHA='d1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
BACKEND_SHA='1057663d110e1d5229495a799027b27277c1eca325d5b6780fa2259afbf58a1a'
if (hashlib.sha256(Path('/model/config.json').read_bytes()).hexdigest()!=CONFIG_SHA
        or hashlib.sha256(Path(triton_attn.__file__).read_bytes()).hexdigest()!=BACKEND_SHA):
    raise ValueError('Local2D selector requires the pinned original QAT config and native backend')

_NATIVE=triton_attn.unified_attention


@wraps(_NATIVE)
def local2d(**kwargs):
    if tuple(kwargs.get('window_size',(-1,-1)))==(511,0):
        kwargs['seq_threshold_3D']=0
    return _NATIVE(**kwargs)


triton_attn.unified_attention=local2d
print(json.dumps(dict(type='native_attention_selector',pid=os.getpid(),local_window=[511,0],
    local_3D_threshold=0,global_policy='original',config_sha256=CONFIG_SHA,
    backend_sha256=BACKEND_SHA,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)


class Local2DWorkerExtension:
    def local_attention_policy(self):
        return dict(installed=triton_attn.unified_attention is local2d,local_window=[511,0],local_3D_threshold=0)
