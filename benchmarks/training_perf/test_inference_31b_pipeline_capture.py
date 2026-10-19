from types import SimpleNamespace

import numpy as np
import pytest
import torch

import inference_31b_pipeline_capture as capture


def batch():
    return SimpleNamespace(num_reqs=2,req_ids=['decode','prefill'],query_start_loc_np=np.array([0,5,8,0]),
        num_scheduled_tokens=np.array([5,3]),is_prefilling_np=np.array([False,True]),
        num_computed_prefill_tokens_np=np.array([64,8190]),prefill_len_np=np.array([64,8193]),
        positions=torch.tensor([60,61,62,63,64,8190,8191,8192,0,0]),input_ids=torch.arange(10))


def test_first_prompt_output_row_uses_query_offsets_not_head_offsets():
    b=batch();row=capture.first_tokens(b,10,set())[0]
    assert row['query_row']==7 and row['request_id']=='prefill'
    assert capture.first_tokens(b,10,{'prefill'})==[]
    b.num_computed_prefill_tokens_np[1]=4096
    assert capture.first_tokens(b,10,set())==[]


def test_invalid_query_map_is_rejected():
    b=batch();b.query_start_loc_np[2]=9
    with pytest.raises(ValueError):capture.first_tokens(b,10,set())


class Runner:
    def __init__(self,rank):
        self.rank=rank;self.value=torch.arange(10*5376).reshape(10,5376).to(torch.bfloat16)
        self.output=None if rank==5 else SimpleNamespace(tensors=dict(hidden_states=self.value))
    def execute_model(self,scheduler_output,dummy_run=False):
        self.execute_model_state=SimpleNamespace(input_batch=batch(),hidden_states=self.value)
        return self.output


@pytest.mark.parametrize('rank',[0,5])
def test_observes_native_output_object_and_skips_dummy_or_empty_calls(tmp_path,rank):
    runner=Runner(rank);native=runner.execute_model;saved=[]
    capture.install(runner,rank,tmp_path/'stage',phase_reader=lambda:'serial_before',writer=lambda tensors,path:saved.append(tensors) or 'CPU_TEST')
    schedule=SimpleNamespace(total_num_scheduled_tokens=8)
    assert runner.execute_model(schedule,dummy_run=True) is runner.output and not saved
    assert runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0)) is runner.output and not saved
    assert runner.execute_model(schedule) is runner.output and len(saved)==1
    assert torch.equal(saved[0]['hidden_states'],runner.value[7:8]) and saved[0]['positions'].tolist()==[8192]
    if rank==0:assert saved[0]['input_ids'].tolist()==[7]
    else:assert 'input_ids' not in saved[0]
    result=capture.finish(runner)
    assert result['counts']==dict(serial_before=1,isolated6=0) and runner.execute_model==native
