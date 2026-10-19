import json,sys
from types import SimpleNamespace as N
from unittest.mock import patch
sys.path.insert(0,'/code')
import torch
from inference_adk_qat_mtp_small_batch_worker import MtpSmallBatchWorkerExtension, installed
assert installed() and not torch.cuda.is_initialized()
x=MtpSmallBatchWorkerExtension();x.device=None
prop=N(major=12,minor=0,uuid='CPU-fixture-no-device')
with patch.object(torch.cuda,'get_device_properties',lambda d:prop):
    q=x.query5_attention_policy();p=x.prefill_attention_policy();local=x.local_attention_policy()
    assert all(r['installed'] for r in (q,p,local))
    assert q['small_batch_split2']['installed_before_model_capture'] and q['small_batch_split2']['selected_python_calls']==0
    assert q['small_batch_split2']['contexts']==[24] and p['enabled']
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CUDA_initialized=False,actual_installer_chain=True,all_policy_RPCS_installed=True,selected_python_calls=0)))
