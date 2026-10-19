import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file,save_file

from compare_pipeline_capture_CPU import compare
from test_compare_first_sample_capture_CPU import fixture as head_fixture


def fixture(root):
    head_fixture(root,'hidden')
    requests=[dict(phase=p,session=i,payload=dict(prompt=[i]*8192+[2]))
        for p in ('serial_before','isolated6') for i in range(6)]
    (root/'first_sample_probe/requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in requests))
    for rank in range(6):
        directory=root/'pipeline_capture'/f'rank{rank}';directory.mkdir(parents=True)
        records=[]
        for phase in ('serial_before','isolated6'):
            for i in range(6):
                h=torch.ones((1,5376),dtype=torch.bfloat16)
                if phase=='isolated6' and i==0 and rank>=2:h[0,0]=2
                tensors=dict(hidden_states=h,positions=torch.tensor([8192]))
                if rank==0:tensors['input_ids']=torch.tensor([2])
                name=f'{phase}{i}.safetensors';file=directory/name;save_file(tensors,file)
                req=f'{phase}{i}-0-request'
                records.append(dict(rank=rank,phase=phase,file=name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    request_ids=[req],query_start_loc=[0,1],rows=[dict(request_id=req,request_index=0,query_row=0,
                        prompt_tokens=8193,computed_prefill_tokens=8192,scheduled_queries=1)]))
        (directory/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))


def mutate(root,rank,key,value):
    directory=root/'pipeline_capture'/f'rank{rank}';file=directory/'isolated60.safetensors'
    tensors=load_file(file);tensors[key].view(-1)[0]=value;save_file(tensors,file)
    path=directory/'records.jsonl';records=list(map(json.loads,path.read_text().splitlines()))
    next(r for r in records if r['file']==file.name)['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))


def test_finds_first_affected_boundary_with_verified_last_stage_mapping(tmp_path):
    fixture(tmp_path);report=compare(tmp_path)
    assert report['all72stage_rows_mapped'] and report['all_last_stage_rows_equal_native_prehead_inputs']
    assert report['pairs'][0]['first_differing_pipeline_output_rank']==2
    assert all(r['first_differing_pipeline_output_rank'] is None for r in report['pairs'][1:])


@pytest.mark.parametrize('rank,key,value',[(5,'hidden_states',3),(3,'positions',8191),(0,'input_ids',9)])
def test_wrong_head_identity_or_prompt_position_cannot_qualify(tmp_path,rank,key,value):
    fixture(tmp_path);mutate(tmp_path,rank,key,value)
    with pytest.raises(AssertionError):compare(tmp_path)
