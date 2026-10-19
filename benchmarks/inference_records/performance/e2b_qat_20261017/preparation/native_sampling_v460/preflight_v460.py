import sys,json
from types import SimpleNamespace as N
from unittest.mock import patch
sys.path.insert(0,'/code')
import torch
from inference_adk_qat_mtp_sampling_worker import MtpSamplingWorkerExtension,MAX_BYTES,MAX_FRAMES
x=MtpSamplingWorkerExtension();x.device=None
with patch.object(torch.cuda,'get_device_properties',lambda d:N(major=12,minor=0,uuid='CPU-fixture-no-device')):
    assert x.query5_attention_policy()['installed']
assert MAX_FRAMES==6 and MAX_BYTES==1536*2**20 and not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,original_policy_installed=True,maximum_frames=MAX_FRAMES,maximum_bytes=MAX_BYTES,CUDA_initialized=False)))
