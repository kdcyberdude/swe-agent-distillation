"""Exercise the installed Gemma4 proposal fallback up to its native input copy."""
import inspect
import json
from types import SimpleNamespace as S

import numpy as np
import torch
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
import inference_31b_partial_prefill_worker as candidate

spec=Gemma4Speculator.__new__(Gemma4Speculator)
spec.dp_size=1;spec.pcp_manager=None;spec.supports_mm_inputs=False
spec.num_speculative_steps=4;spec.max_model_len=32768
with torch.inference_mode():
    spec.draft_tokens=torch.full((12,4),123,dtype=torch.int64)
batch=S(idx_mapping=torch.tensor([0]),has_structured_output_reqs=False,req_ids=['CPU_only'],num_reqs=1,has_prefill=True,num_draft_tokens=0,
    is_prefilling_np=np.array([True]),num_computed_prefill_tokens_np=np.array([0]),
    num_scheduled_tokens=np.array([1024]),prefill_len_np=np.array([31489]),
    num_tokens=1024,num_tokens_after_padding=1024,seq_lens_cpu_upper_bound=torch.tensor([1024]))
required=(None,None,torch.empty((0,5376),dtype=torch.bfloat16),None,
    torch.zeros(1,dtype=torch.int32),torch.zeros(1,dtype=torch.int32),
    torch.zeros(12,dtype=torch.int64),torch.zeros(12,dtype=torch.int64),
    torch.zeros(12),torch.zeros(12,dtype=torch.int64))
seen=[]
class NativeBoundary(Exception):pass

def boundary(*args):
    seen.append(args)
    raise NativeBoundary('Native _copy_request_inputs reached')
spec._copy_request_inputs=boundary
result=spec.propose(batch,*required)
assert result.data_ptr()==spec.draft_tokens.data_ptr() and result.shape==(1,4)
assert result.tolist()==[[0,0,0,0]] and spec.draft_tokens[1:].eq(123).all()
assert not seen and candidate.POLICY.skipped_calls==1
fallbacks=[]
for kind in ('final','decode','dummy','profile','optional_positional','partial_final_boundary','keyword_dummy'):
    batch.has_prefill=True;batch.is_prefilling_np[:]=True
    batch.num_computed_prefill_tokens_np[:]=0;batch.prefill_len_np[:]=31489
    kwargs={};args=required
    if kind=='final':batch.num_computed_prefill_tokens_np[:]=30465
    elif kind=='decode':batch.has_prefill=False;batch.is_prefilling_np[:]=False
    elif kind=='dummy':kwargs['dummy_run']=True
    elif kind=='profile':kwargs['is_profile']=True
    elif kind=='optional_positional':args=required+(None,)
    elif kind=='partial_final_boundary':batch.prefill_len_np[:]=1024
    elif kind=='keyword_dummy':
        names=('attn_metadata','slot_mappings','last_hidden_states','aux_hidden_states','num_sampled','num_rejected','last_sampled','next_prefill_tokens','temperature','seeds')
        kwargs=dict(zip(names,required))|dict(input_batch=batch,dummy_run=True);args=()
    try:
        if kind=='keyword_dummy':spec.propose(**kwargs)
        else:spec.propose(batch,*args,**kwargs)
    except NativeBoundary:pass
    else:raise AssertionError('Native fallback did not reach original input-copy boundary: '+kind)
    assert seen[-1][0]==1
    fallbacks.append(kind)
witness=candidate.PartialPrefillCPUFeedbackWitness.gemma31b_partial_prefill_witness(S(rank=5))
assert witness['fallback_delegates'] and witness['skipped_calls']==1 and witness['delegated_calls']==7
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds
scheduler=Scheduler.__new__(Scheduler)
request=S(is_prefill_chunk=True,spec_token_ids=[123],is_finished=lambda:False)
scheduler.requests={'CPU_only':request}
def validate(*args):raise AssertionError('Discarded drafts reached token validation')
scheduler.structured_output_manager=S(validate_tokens=validate)
Scheduler.update_draft_token_ids(scheduler,DraftTokenIds(['CPU_only'],[[0,0,0,0]]))
assert request.spec_token_ids==[]
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
    actual_Gemma4_speculator_class=True,actual_native_scheduler_ignores_partial_drafts=True,
    inference_tensor_write_preserves_native_inference_mode=True,native_input_copy_boundary_fallbacks=fallbacks,
    original_draft_storage_and_other_rows_preserved=True,unchanged_four_placeholder_shape=True,
    witness=witness,scope='Actual installed proposal fallback and CPU-only guards/storage. No target/assistant model arithmetic, RNG outputs, native quality or performance qualification.')))
