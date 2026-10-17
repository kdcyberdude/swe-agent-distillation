import pytest
import torch

from inference_adk_qwen_native_snapshot_v2 import identify_api_row


def choice(logits):
    scores=torch.log_softmax(logits.float(),dim=-1)
    return dict(token_ids=[int(logits.argmax())],logprobs=dict(top_logprobs=[{f'token_id:{i}':float(v) for i,v in enumerate(scores)}]))


def test_intermediate_prefill_row_cannot_be_used_as_generated_token():
    intermediate=torch.tensor([[5.,1.,0.]])
    generated=torch.tensor([[0.,6.,1.]])
    reply=choice(generated[0])
    with pytest.raises(ValueError,match='found0'):
        identify_api_row([dict(logits=intermediate)],reply)
    selected=identify_api_row([dict(logits=intermediate),dict(logits=generated)],reply)
    assert selected==dict(call=1,row=0,API_logprob_max_error=0.)


def test_ambiguous_head_rows_are_rejected():
    logits=torch.tensor([[0.,6.,1.]])
    with pytest.raises(ValueError,match='found2'):
        identify_api_row([dict(logits=logits),dict(logits=logits)],choice(logits[0]))
