import pytest

from benchmarks.training_perf import large_sft_token_overlap_screen as candidate


def costs(tokens,stages):return [[[float(n) for n in parts] for _ in range(stages)] for parts in tokens]


def test_one_document_reduces_to_full_forward_then_reverse_backward():
    tokens=[[1,1,1]];work=costs(tokens,2)
    report=candidate.simulate(work,work,tokens,[2,0],capacity=3,bandwidth=1e30)
    assert report['estimated_seconds']==8
    assert report['peak_retained_tokens']==[3,3]


@pytest.mark.parametrize('policy',['alternate','backward_first','forward_first'])
def test_one_document_capacity_keeps_the_forward_to_backward_bubble(policy):
    tokens=[[1,1,1]]*3;work=costs(tokens,2)
    report=candidate.simulate(work,work,tokens,[2,0],capacity=3,bandwidth=1e30,policy=policy)
    assert report['estimated_seconds']==24
    assert max(report['peak_retained_tokens'])==3
    assert report['task_count']==36
    assert report['transfer_bytes']==18*5376*2


def test_one_extra_token_of_live_capacity_can_overlap_document_waves():
    tokens=[[1,1,1]]*3;work=costs(tokens,2)
    report=candidate.simulate(work,work,tokens,[2,0],capacity=4,bandwidth=1e30)
    assert report['estimated_seconds']<24
    assert max(report['peak_retained_tokens'])==4
    compact=candidate.simulate(work,work,tokens,[2,0],capacity=report['peak_retained_tokens'],bandwidth=1e30)
    assert compact['estimated_seconds']==report['estimated_seconds']
    assert compact['capacity_tokens_per_stage']==[4,3]


def test_natural_unequal_tails_use_actual_tokens_for_capacity_and_communication():
    tokens=[[4,4,1],[4,4,3]];work=costs(tokens,3)
    report=candidate.simulate(work,work,tokens,[2,0,3],capacity=11,bandwidth=20)
    assert all(n<=11 for n in report['peak_retained_tokens'])
    assert report['transfer_bytes']==sum(map(sum,tokens))*2*2*5376*2
    assert all(row['retained_tokens_at_start']<=11 for row in report['trace'])


def test_less_than_one_full_document_cannot_admit_original_head_loss():
    tokens=[[4,4,3]];work=costs(tokens,2)
    with pytest.raises(AssertionError):candidate.simulate(work,work,tokens,[2,0],capacity=8)


def test_two_virtual_stages_on_one_GPU_have_serial_compute_and_no_PCIe_transfer():
    tokens=[[1,1,1]];work=costs(tokens,2)
    report=candidate.simulate(work,work,tokens,[2,2],capacity=3)
    assert report['estimated_seconds']==12
    assert report['GPU_compute_seconds']=={2:12}
    assert report['transfer_bytes']==0


def test_nonadjacent_virtual_stages_share_the_same_GPU_resource():
    tokens=[[1,1,1]]*2;work=costs(tokens,3)
    report=candidate.simulate(work,work,tokens,[2,0,2],capacity=4)
    assert report['GPU_compute_seconds']==pytest.approx({2:24,0:12},abs=1e-10)
    assert report['estimated_seconds']>=24
