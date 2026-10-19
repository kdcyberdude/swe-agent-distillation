"""Installed dispatcher selection, argument identity and native scratch checks."""
import json
from types import SimpleNamespace

import torch
import inference_31b_mtp4_attention_worker as candidate

q = torch.ones((5,32,512),dtype=torch.bfloat16)
k = torch.ones((1,32,4,512),dtype=torch.bfloat16)
kwargs = dict(q=q,k=k,v=k,out=torch.empty_like(q),max_seqlen_q=5,window_size=(-1,-1),
    causal=True,seqused_k=torch.tensor([33]),num_par_softmax_segments=16,seq_threshold_3D=12,
    softmax_segm_output=torch.empty(12,32,16,512),softmax_segm_max=torch.empty(12,32,16),
    softmax_segm_expsum=torch.empty(12,32,16),q_descale=None,k_descale=None,v_descale=None)
sentinel = object(); calls = []
def native(**values): calls.append(('native',values)); return sentinel
def segmented(**values): calls.append(('segments16',values)); return sentinel
candidate.NATIVE,candidate.CANDIDATE = native,segmented
snapshot = q.clone()
assert candidate.forward(**kwargs) is sentinel and calls[-1][0] == 'segments16'
assert all(calls[-1][1][key] is value for key,value in kwargs.items()) and torch.equal(q,snapshot)
fallbacks = [dict(max_seqlen_q=i) for i in (1,2,3,4)] + [dict(window_size=(1023,0)),
    dict(seqused_k=torch.tensor([33,33])),dict(causal=False),dict(q_descale=object()),
    dict(q=torch.empty(5,8,512,dtype=torch.bfloat16)),dict(k=k.float(),v=k.float()),
    dict(kv_quant_mode=candidate.triton_attn.KVQuantMode.FP8_PER_TENSOR)]
for change in fallbacks:
    values = kwargs | change
    assert candidate.forward(**values) is sentinel and calls[-1][0] == 'native'
    assert all(calls[-1][1][key] is value for key,value in values.items())
for change in (dict(num_par_softmax_segments=8),dict(seq_threshold_3D=None),
        dict(softmax_segm_output=torch.empty(4,32,16,512)),dict(softmax_segm_max=torch.empty(12,32,16,dtype=torch.float16))):
    count = len(calls)
    try: candidate.forward(**(kwargs | change))
    except ValueError: pass
    else: raise AssertionError('Insufficient native scratch accepted')
    assert len(calls) == count
def fail(**values): raise ArithmeticError('original operation failure')
candidate.NATIVE = fail
try: candidate.forward(**(kwargs | dict(max_seqlen_q=1)))
except ArithmeticError: pass
else: raise AssertionError('Native failure swallowed')
candidate.CANDIDATE = fail
try: candidate.forward(**kwargs)
except ArithmeticError: pass
else: raise AssertionError('Candidate failure swallowed')
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,model_startups=0,GPU_devices=0,
    candidate_argument_identity=True,native_fallback_cases=len(fallbacks),scratch_rejections=4,
    native_and_candidate_failures_preserved=True,BF16_input_bytes_preserved=True,
    source_guard_and_installer_import_passed=True,
    scope='Real installed dispatch wrapper with native/candidate GPU arithmetic replaced by CPU callbacks. Actual arithmetic qualified separately; no performance/model-output claim.')))
