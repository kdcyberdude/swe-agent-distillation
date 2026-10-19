from types import SimpleNamespace as S

import pytest

from inference_31b_partial_prefill_drafts import PartialPrefillDrafts,wrapped


class Drafts:
    def __init__(self):self.rows=[];self.zeroed=False
    def __getitem__(self,rows):self.rows.append(rows);return self
    def zero_(self):self.zeroed=True;return self


def fixture():
    spec=S(dp_size=1,pcp_manager=None,supports_mm_inputs=False,advance_draft_positions=False,
        num_speculative_steps=4,draft_tokens=Drafts())
    batch=S(has_structured_output_reqs=False,req_ids=["CPU_request"],num_reqs=1,has_prefill=True,num_draft_tokens=0,is_prefilling_np=[True],
        num_computed_prefill_tokens_np=[1024],num_scheduled_tokens=[1024],prefill_len_np=[31489])
    return spec,batch


def test_only_discarded_chunk_returns_zero_placeholders():
    spec,batch=fixture()
    def native(*args,**kwargs):raise AssertionError('Unused proposal executed')
    policy=PartialPrefillDrafts(native)
    assert wrapped(policy)(spec,batch,*range(10)) is spec.draft_tokens
    assert spec.draft_tokens.zeroed and spec.draft_tokens.rows==[slice(None,1,None)]
    assert (policy.skipped_calls,policy.skipped_prompt_tokens,policy.delegated_calls)==(1,1024,0)


@pytest.mark.parametrize('change',[
    dict(num_computed_prefill_tokens_np=[30720],num_scheduled_tokens=[769]),
    dict(num_computed_prefill_tokens_np=[30720],num_scheduled_tokens=[770]),
    dict(has_prefill=False),dict(is_prefilling_np=[False]),dict(num_draft_tokens=4),
    dict(num_reqs=2),dict(has_structured_output_reqs=True),dict(num_scheduled_tokens=[0]),dict(num_scheduled_tokens=[2048]),
])
def test_final_decode_mixed_and_unsupported_batches_delegate(change):
    spec,batch=fixture();batch.__dict__.update(change);args=tuple(range(10));payload=object();result=object();seen=[]
    def native(*received,**kwargs):seen.append((received,kwargs));return result
    policy=PartialPrefillDrafts(native)
    assert wrapped(policy)(spec,batch,*args,temperature_marker=payload) is result
    assert seen==[((spec,batch,*args),dict(temperature_marker=payload))]
    assert not spec.draft_tokens.zeroed and policy.skipped_calls==0


@pytest.mark.parametrize('kwargs,args',[
    (dict(dummy_run=True),()),(dict(is_profile=True),()),
    (dict(skip_attn_for_dummy_run=True),()),(dict(dp_sync=object()),()),
    (dict(mm_inputs=object()),()),({},tuple(range(11))),
])
def test_capture_sync_and_optional_positional_calls_delegate(kwargs,args):
    spec,batch=fixture();seen=[]
    policy=PartialPrefillDrafts(lambda *a,**k:seen.append((a,k)))
    wrapped(policy)(spec,batch,*args,**kwargs)
    assert seen==[((spec,batch,*args),kwargs)] and policy.skipped_calls==0


def test_native_failure_propagates_on_final_chunk():
    spec,batch=fixture();batch.prefill_len_np=[2048]
    def fail(*args,**kwargs):raise RuntimeError('native proposal failure')
    policy=PartialPrefillDrafts(fail)
    with pytest.raises(RuntimeError,match='native proposal failure'):wrapped(policy)(spec,batch)
    assert policy.delegated_calls==1 and not spec.draft_tokens.zeroed


def test_native_keyword_input_batch_call_is_preserved():
    spec,batch=fixture();seen=[]
    policy=PartialPrefillDrafts(lambda *args,**kwargs:seen.append((args,kwargs)))
    wrapped(policy)(spec,input_batch=batch,dummy_run=True)
    assert seen==[((spec,batch),dict(dummy_run=True))]
    assert policy.skipped_calls==0
