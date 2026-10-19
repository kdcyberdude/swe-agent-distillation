"""Install only the original QAT/local2D and operation-qualified M32 policy."""
import hashlib
import json
import os
from pathlib import Path

from vllm.v1.attention.backends import triton_attn
import inference_adk_qat_prefill_reuse as helper
from inference_adk_qat_local2d import _NATIVE,CONFIG_SHA,BACKEND_SHA
from inference_adk_qat_prefill_policy import wrap

QUALIFIED_HELPER_SHA='d52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'
if hashlib.sha256(Path(helper.__file__).read_bytes()).hexdigest()!=QUALIFIED_HELPER_SHA:
    raise ValueError('Require the exact operation-qualified M32 helper')

_FORWARD=wrap(_NATIVE,helper.build(_NATIVE))
triton_attn.unified_attention=_FORWARD
print(json.dumps(dict(type='native_prefill_reuse_policy',pid=os.getpid(),
    default_enabled=True,global_head_size=512,query_heads=8,KV_heads=1,block_size=16,
    min_query_length=64,query_tile=32,num_warps=4,local_window=[511,0],local_3D_threshold=0,
    config_sha256=CONFIG_SHA,backend_sha256=BACKEND_SHA,helper_sha256=QUALIFIED_HELPER_SHA,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)


class PrefillReuseWorkerExtension:
    def local_attention_policy(self):
        return dict(installed=triton_attn.unified_attention is _FORWARD,
            local_window=[511,0],local_3D_threshold=0)

    def prefill_attention_policy(self):
        import torch
        prop=torch.cuda.get_device_properties(self.device)
        return dict(installed=triton_attn.unified_attention is _FORWARD,
            enabled=_FORWARD.enabled,selected_calls=_FORWARD.selected_calls,
            helper_sha256=QUALIFIED_HELPER_SHA,query_tile=32,min_query_length=64,
            actual_UUID=str(prop.uuid),capability=[prop.major,prop.minor])

    def set_prefill_attention_policy(self,enabled):
        if type(enabled) is not bool:raise ValueError('Require an explicit Boolean witness mode')
        _FORWARD.enabled=enabled;_FORWARD.selected_calls=0
        return self.prefill_attention_policy()
