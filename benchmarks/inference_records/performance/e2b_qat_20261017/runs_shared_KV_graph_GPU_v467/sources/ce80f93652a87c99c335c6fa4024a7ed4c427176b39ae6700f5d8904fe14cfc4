import sys,json
from types import SimpleNamespace as N
from unittest.mock import patch
sys.path.insert(0,'/code')
import torch
import inference_adk_qat_mtp_shared_graph_worker as x
assert x.installed() and x.ModelCudaGraphManager.capture is x.capture and not x.forward.enabled
worker=x.MtpSharedGraphWorkerExtension();worker.device=None;worker.model_runner=N(cudagraph_manager=N())
with patch.object(torch.cuda,'get_device_properties',lambda d:N(major=12,minor=0,uuid='CPU-fixture-no-device')):
    rows=[worker.query5_attention_policy(),worker.prefill_attention_policy(),worker.local_attention_policy()]
    assert all(r['installed'] for r in rows)
    assert not rows[0]['shared_graphs']['prepared'] and not rows[0]['shared_graphs']['candidate_active']
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,installed=True,native_default=True,CUDA_initialized=False)))
