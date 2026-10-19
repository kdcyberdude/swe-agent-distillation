import pytest

from MTP4_decode_pairs_frozen_audit import geometry


def fixture():
    prompts = [[1]*32 for _ in range(6)]; responses = []; steps = []
    for phase in ('serial_before','isolated6','serial_after'):
        for i in range(6):
            responses.append(dict(phase=phase,session=i,reply=dict(id=f'reply{i}')))
            steps.append(dict(phase=phase,isolated=phase == 'isolated6',speculative=True,
                pipeline_batches=7,token_budget=1024,total_tokens=32,
                scheduled={f'reply{i}-0-request':32},coalesced_empty=False,
                consecutive_coalesced_empty_steps=0,pure_decode_request_ids=[]))
        if phase == 'isolated6':
            for i in (0,2,4):
                pair = {f'reply{j}-0-request':5 for j in (i,i+1)}
                steps.append(dict(steps[-1],total_tokens=10,scheduled=pair,pure_decode_request_ids=list(pair)))
    return prompts,responses,steps


def test_pairs_reconstruct_every_original_prefill_chunk():
    report = geometry(*fixture())
    assert report['verified'] and report['paired_batches'] == report['actual_two_by_five_batches'] == 3


@pytest.mark.parametrize('fault',['prefill_pair','six_queries','no_pair','too_many_empty'])
def test_invalid_model_batch_or_missing_positive_witness_fails(fault):
    prompts,responses,steps = fixture()
    if fault == 'prefill_pair':
        row = next(r for r in steps if r['phase'] == 'isolated6')
        row.update(scheduled={'reply0-0-request':5,'reply1-0-request':5},total_tokens=10,
            pure_decode_request_ids=['reply0-0-request','reply1-0-request'])
    if fault == 'six_queries':
        row = next(r for r in steps if len(r['scheduled']) == 2)
        row['scheduled'][next(iter(row['scheduled']))] = 6; row['total_tokens'] = 11
    if fault == 'too_many_empty': steps[0]['consecutive_coalesced_empty_steps'] = 6
    if fault == 'no_pair':
        steps = [r for r in steps if len(r['scheduled']) == 1]
        assert not geometry(prompts,responses,steps)['verified']; return
    with pytest.raises(AssertionError): geometry(prompts,responses,steps)
