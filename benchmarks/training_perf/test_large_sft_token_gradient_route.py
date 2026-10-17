import pytest
import torch

from benchmarks.training_perf import large_sft_token_gradient_route as candidate


def fixture():
    owners=[i%6 for i in range(60)]
    rows=[(f'layer{i}.lora_A',torch.nn.Parameter(torch.zeros((i+1,2),dtype=torch.bfloat16)),i)
        for i in range(8)]
    return rows,candidate.layout(rows,owners)


def fill(send,description,rank):
    for document in range(6):
        for name,slot in candidate.document_slots(send,description,rank,document).items():
            bits=torch.arange(slot.numel(),dtype=torch.int32).reshape(slot.shape)*17+document*509+rank*37+int(name.split('.')[0][5:])*11
            bits=bits.to(torch.int16)
            bits.flatten()[0]=-32768 if document%2 else 32767
            slot.copy_(bits.view(torch.bfloat16))


def test_unequal_noncontiguous_stage_owners_preserve_every_document_gradient_bit():
    rows,description=fixture();sends=[]
    for rank in range(6):
        send=torch.empty((6,description['elements_by_owner'][rank]),dtype=torch.bfloat16)
        fill(send,description,rank);sends.append(send)
    for document in range(6):
        received=torch.cat([send[document] for send in sends])
        candidate.assign(rows,received,description)
        for (name,p,_),entry in zip(rows,description['entries']):
            expected=candidate.document_slots(sends[entry['owner']],description,entry['owner'],document)[name]
            assert torch.equal(p.grad.view(torch.int16),expected.view(torch.int16))
    assert description['elements_by_owner'][0]!=description['elements_by_owner'][5]


def test_missing_stage_owner_or_duplicate_parameter_name_is_rejected():
    rows,_=fixture()
    with pytest.raises(AssertionError):candidate.layout(rows,[0]*60)
    with pytest.raises(AssertionError):candidate.layout([*rows,rows[0]],[i%6 for i in range(60)])
