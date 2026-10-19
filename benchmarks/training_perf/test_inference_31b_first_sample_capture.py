from types import SimpleNamespace

import numpy as np
import pytest
import torch

import inference_31b_first_sample_capture as capture


def batch():
    return SimpleNamespace(num_reqs=2,req_ids=['prefill','decode'],cu_num_logits_np=np.array([0,1,6,0]),
        is_prefilling_np=np.array([True,False]),num_computed_prefill_tokens_np=np.array([8192,64]),
        num_scheduled_tokens=np.array([1,5]),prefill_len_np=np.array([8193,64]))


def test_first_sample_uses_actual_row_map_not_query_count():
    b=batch()
    assert capture.first_rows(b,6,set()) == [dict(request_id='prefill',request_index=0,logit_row=0,
        computed_prefill_tokens=8192,scheduled_queries=1,prompt_tokens=8193)]
    assert capture.first_rows(b,6,{'prefill'}) == []
    b.num_computed_prefill_tokens_np[0]=4096
    assert capture.first_rows(b,6,set()) == []


@pytest.mark.parametrize('fault',['wrong_total','multiple_prefill_logits','duplicate_request'])
def test_invalid_mapping_cannot_create_a_capture(fault):
    b=batch()
    if fault=='wrong_total': b.cu_num_logits_np[2]=7
    if fault=='multiple_prefill_logits': b.cu_num_logits_np[1]=2
    if fault=='duplicate_request': b.req_ids[1]='prefill'
    with pytest.raises(ValueError): capture.first_rows(b,6,set())


class Model:
    def __init__(self,dtype): self.calls=[]; self.value=torch.arange(6,dtype=dtype)[:,None].expand(6,262144)
    def compute_logits(self,h): self.calls.append(h); return self.value


class Runner:
    def __init__(self,dtype): self.model=Model(dtype)
    def get_model(self): return self.model
    def sample(self,hidden_states,input_batch,grammar_output): return self.model.compute_logits(hidden_states)


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float32])
def test_delegates_exact_output_once_per_request_and_restores(tmp_path,dtype):
    runner=Runner(dtype); native_sample,native_logits=runner.sample,runner.model.compute_logits
    phase=['MTP4_public_canary']; saved=[]
    def writer(tensors,path): saved.append(tensors); return 'CPU_TEST'
    capture.install(runner,tmp_path/'capture',phase_reader=lambda:phase[0],writer=writer)
    h=torch.ones((6,5376),dtype=torch.bfloat16); b=batch()
    assert runner.sample(h,b,None) is runner.model.value and not saved
    phase[0]='serial_before'
    assert runner.sample(h,b,None) is runner.model.value
    assert runner.sample(h,b,None) is runner.model.value and len(saved)==1
    assert torch.equal(saved[0]['hidden_states'],h) and saved[0]['hidden_states'].data_ptr()!=h.data_ptr()
    assert saved[0]['selected_logits'].shape==(1,262144) and torch.equal(saved[0]['selected_logits'],runner.model.value[:1])
    result=capture.finish(runner)
    assert result['counts']==dict(serial_before=1,isolated6=0)
    assert result['native_methods_restored'] and runner.sample==native_sample and runner.model.compute_logits==native_logits
    assert runner.model.calls==[h,h,h]
