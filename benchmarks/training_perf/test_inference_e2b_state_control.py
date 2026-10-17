import copy
import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import inference_e2b_state_control as control
from benchmarks.training_perf.test_inference_e2b_offline_batch_control import Model, data


class Sampling:
    def __init__(self,temperature,max_tokens):
        self.temperature=temperature;self.max_tokens=max_tokens;self.seed=None;self.logprobs=None


def launch(tmp_path,monkeypatch,problem=None):
    inputs=data();model=Model(problem);configs=[];snapshots=[]
    def llm(**config):configs.append(config);return model
    def rpc(method,args):
        assert len(model.calls)==4
        snapshots.append((method,args))
        return [dict(uuid=control.original.UUID,skipped=False)]
    model.collective_rpc=rpc
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(LLM=llm,SamplingParams=Sampling))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',control.original.UUID)
    output=tmp_path/'generation';output.mkdir();(output/'cache').mkdir()
    return inputs,model,configs,snapshots,SimpleNamespace(output=output)


def test_only_observes_after_original_nine_response_prefix(tmp_path,monkeypatch):
    inputs,model,configs,snapshots,args=launch(tmp_path,monkeypatch)
    original=copy.deepcopy(inputs);control.worker(args,inputs)
    assert inputs==original
    assert list(map(len,model.calls))==[6,1,1,1]
    assert [p['prompt_token_ids'][-1] for group in model.calls for p in group]==control.original.INDICES+[73,79,85]
    assert configs==[inputs['config']|dict(worker_extension_cls='inference_e2b_native_state.E2BNativeStateProbe')]
    assert snapshots==[('e2b_native_state',(control.original.UUID,inputs['requests'][2]['prompt_token_ids'],[123]))]
    requests=[json.loads(line) for line in (args.output/'requests.jsonl').read_text().splitlines()]
    assert len(requests)==4 and all(row['sampling']==dict(temperature=0.,max_tokens=512,seed=None,logprobs=None) for row in requests)
    proof=json.loads((args.output/'completion.json').read_text())
    assert proof['model_responses']==9 and not proof['full_quality_qualified'] and not proof['promoted']


@pytest.mark.parametrize('problem',['missing','prompt','preemption'])
def test_bad_generation_preserves_partial_without_snapshot(tmp_path,monkeypatch,problem):
    inputs,model,configs,snapshots,args=launch(tmp_path,monkeypatch,problem)
    with pytest.raises(ValueError):control.worker(args,inputs)
    assert (args.output/'requests.jsonl').exists() and not snapshots and not (args.output/'completion.json').exists()


@pytest.mark.parametrize('problem',['GPU','existing','policy','wrong_snapshot'])
def test_changed_control_or_observation_is_rejected(tmp_path,monkeypatch,problem):
    inputs,model,configs,snapshots,args=launch(tmp_path,monkeypatch)
    if problem=='GPU':monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-other')
    elif problem=='existing':(args.output/'outputs.jsonl').write_text('retained prior attempt\n')
    elif problem=='policy':inputs['config']['seed']=0
    else:model.collective_rpc=lambda *a,**kw:[dict(uuid='GPU-other',skipped=False)]
    with pytest.raises(ValueError):control.worker(args,inputs)
    assert not (args.output/'completion.json').exists()
    if problem!='wrong_snapshot':assert not model.calls
