import pytest

from benchmarks.training_perf import large_sft_token_pipeline_schedule as candidate

LENGTHS=[32140,32101,32212,32142,32078,32157]


def drain(rows):
    cursor=[0]*6;transfers=0
    while any(cursor[i]<len(rows[i]) for i in range(6)):
        progressed=False
        for stage in range(6):
            if cursor[stage]==len(rows[stage]):continue
            event=rows[stage][cursor[stage]];kind=event['kind']
            if kind in ('recvF','recvB'):continue
            if kind in ('sendF','sendB'):
                peer=stage+(1 if kind=='sendF' else -1)
                if cursor[peer]==len(rows[peer]):continue
                expected=dict(event,kind='recvF' if kind=='sendF' else 'recvB')
                if rows[peer][cursor[peer]]!=expected:continue
                cursor[peer]+=1;transfers+=1
            cursor[stage]+=1;progressed=True
        assert progressed,'Blocking pipeline deadlocked or lost a natural-tail payload'
    return transfers


def test_all_six_natural_documents_have_matching_deadlock_free_blocking_transfers():
    rows=[candidate.tasks(stage,LENGTHS) for stage in range(6)]
    assert drain(rows)==6*32*5*2
    for events in rows:
        for document,total in enumerate(LENGTHS):
            forward=[x for x in events if x['document']==document and x['kind']=='forward']
            backward=[x for x in events if x['document']==document and x['kind']=='backward']
            assert sum(x['end']-x['start'] for x in forward)==total
            assert [(x['start'],x['end']) for x in backward]==[(x['start'],x['end']) for x in reversed(forward)]
            assert forward[-1]['end']-forward[-1]['start']==total%1024


def test_changed_natural_tail_is_rejected_instead_of_silently_receiving_padded_work():
    rows=[candidate.tasks(stage,LENGTHS) for stage in range(6)]
    event=next(x for x in rows[1] if x['kind']=='recvF' and x['end']==LENGTHS[0])
    event['end']+=1
    with pytest.raises(AssertionError,match='deadlocked'):drain(rows)


def test_stage_ownership_covers_exactly60_layers_and_excludes_unrelated_GPU6():
    assert [layer for _,start,end in candidate.STAGES for layer in range(start,end)]==list(range(60))
    assert set(gpu for gpu,_,_ in candidate.STAGES)==set(range(6))
    assert len(candidate.GPU_MLP)==10 and set(candidate.GPU_MLP)<set(range(60))
