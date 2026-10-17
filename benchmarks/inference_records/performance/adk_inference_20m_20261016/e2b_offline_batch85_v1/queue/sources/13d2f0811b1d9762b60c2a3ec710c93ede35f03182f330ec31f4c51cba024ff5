import copy
from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import inference_e2b_offline_batch_control as control


def data():
    return dict(gpu_uuid=control.UUID,config=dict(model='/models/gemma-4-E2B-it',dtype='bfloat16',
        kv_cache_dtype='auto',max_model_len=32768,max_num_seqs=6,max_num_batched_tokens=2048,
        gpu_memory_utilization=.8,language_model_only=True,enable_prefix_caching=False,seed=42,
        disable_log_stats=False,tensor_parallel_size=1,pipeline_parallel_size=1,kv_sharing_fast_prefill=False),
        requests=[dict(dataset='gsm8k',index=i,prompt_token_ids=[2,i]) for i in control.INDICES])


@dataclass
class Metrics:
    is_corrupted: bool=False
    num_preemptions: int=0


class Model:
    def __init__(self,problem=None):self.calls=[];self.problem=problem
    def generate(self,prompts,sampling,use_tqdm):
        assert sampling.temperature==0 and sampling.max_tokens==512 and sampling.seed is None and sampling.logprobs is None
        assert not use_tqdm;self.calls.append(prompts)
        rows=[SimpleNamespace(prompt_token_ids=p['prompt_token_ids'],metrics=Metrics(),
            outputs=[SimpleNamespace(token_ids=[123],text='test response',finish_reason='stop',logprobs=None)]) for p in prompts]
        if self.problem=='missing':rows.pop()
        elif self.problem=='prompt':rows[0].prompt_token_ids=[999]
        elif self.problem=='preemption':rows[0].metrics.num_preemptions=1
        return rows


def test_exact_bracket_and_original_natural_sampling_are_preserved(tmp_path):
    inputs=data();control.validate_inputs(inputs);model=Model();control.generate(model,inputs,tmp_path)
    assert list(map(len,model.calls))==[6]+[1]*6+[6]+[1]*6
    rows=[json.loads(l) for l in (tmp_path/'outputs.jsonl').open()]
    assert len(rows)==24
    for phase in ('batch_before','serial_first','batch_after','serial_repeat'):
        assert [r['index'] for r in rows if r['phase']==phase]==control.INDICES
    result=json.loads((tmp_path/'completion.json').read_text())
    assert result['calls']==14 and result['responses']==24 and not result['full_quality_qualified']


def test_changed_original_contract_is_rejected():
    original=data();control.validate_inputs(original)
    for change in ['GPU','order','missing','precision','APC','engine','capacity','maxseq']:
        wrong=copy.deepcopy(original)
        if change=='GPU':wrong['gpu_uuid']='GPU-other'
        elif change=='order':wrong['requests'].reverse()
        elif change=='missing':wrong['requests'].pop()
        elif change=='precision':wrong['config']['dtype']='float16'
        elif change=='APC':wrong['config']['enable_prefix_caching']=True
        elif change=='engine':wrong['config']['seed']=0
        elif change=='maxseq':wrong['config']['max_num_seqs']=1
        else:wrong['requests'][0]['prompt_token_ids']=[2]*32768
        with pytest.raises(ValueError,match='original six'):control.validate_inputs(wrong)


@pytest.mark.parametrize('problem',['missing','prompt','preemption'])
def test_bad_model_work_preserves_attempt_and_never_writes_completion(tmp_path,problem):
    with pytest.raises(ValueError):control.generate(Model(problem),data(),tmp_path)
    assert len((tmp_path/'requests.jsonl').read_text().splitlines())==1
    assert not (tmp_path/'completion.json').exists()
