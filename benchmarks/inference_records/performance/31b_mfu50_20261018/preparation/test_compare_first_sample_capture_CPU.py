import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from compare_first_sample_capture_CPU import compare


def fixture(root,fault):
    (root/'first_sample_probe').mkdir(); (root/'first_sample_capture').mkdir()
    records=[]
    for phase in ('serial_before','isolated6'):
        responses=[]
        for i in range(6):
            reply_id=f'{phase}{i}'; request=reply_id+'-0-request'
            h=torch.ones((1,5376),dtype=torch.bfloat16); logits=torch.ones((1,262144),dtype=torch.bfloat16)
            lp={str(k):float(k) for k in range(5)}
            if phase=='isolated6' and i==0:
                if fault=='hidden': h[0,0]=2
                if fault=='logits': logits[0,0]=2
                if fault=='report': lp['0']=.015625
            responses.append(dict(session=i,reply=dict(id=reply_id,choices=[dict(logprobs=dict(top_logprobs=[lp]))])))
            name=f'{phase}{i}.safetensors';file=root/'first_sample_capture'/name
            save_file(dict(hidden_states=h,selected_logits=logits),file)
            records.append(dict(phase=phase,file=name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                head_input_shape=[1,5376],request_ids=[request],cu_num_logits=[0,1],
                rows=[dict(request_id=request,request_index=0,logit_row=0,computed_prefill_tokens=8192,prompt_tokens=8193,scheduled_queries=1)]))
        (root/'first_sample_probe'/(phase+'.json')).write_text(json.dumps(dict(responses=responses)))
    (root/'first_sample_capture/records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


@pytest.mark.parametrize('fault,expected',[(None,'first_sample_identical'),('hidden','before_target_logits'),
    ('logits','inside_target_logits_path'),('report','after_target_logits')])
def test_distinguishes_first_observed_boundary_without_claiming_a_kernel(tmp_path,fault,expected):
    fixture(tmp_path,fault)
    report=compare(tmp_path)
    assert report['actual_first_sample_pairs']==6 and report['pairs'][0]['first_sample_difference_stage']==expected
    assert all(p['first_sample_difference_stage']=='first_sample_identical' for p in report['pairs'][1:])


def test_changed_capture_bytes_are_rejected(tmp_path):
    fixture(tmp_path,None)
    file=tmp_path/'first_sample_capture/serial_before0.safetensors'
    with file.open('ab') as stream: stream.write(b'changed')
    with pytest.raises(AssertionError): compare(tmp_path)
