import pytest

from MTP4_pairs_CPU_frozen_audit import geometry
from MTP4_pairs_CPU_protocol_audit import protocol
from test_MTP4_decode_pairs_frozen_audit import fixture


def test_all_three_phases_keep_singleton_prefills_and_pure_decode_pairs():
    prompts,responses,steps = fixture()
    for row in steps: row['isolated'] = True
    middle = [r for r in steps if r['phase'] == 'isolated6' and len(r['scheduled']) == 2]
    for phase in ('serial_before','serial_after'):
        steps.extend(dict(r,phase=phase) for r in middle)
    assert geometry(prompts,responses,steps)['actual_two_by_five_batches'] == 9
    pair = next(r for r in steps if r['phase'] == 'serial_before' and len(r['scheduled']) == 2)
    pair['scheduled'][next(iter(pair['scheduled']))] = 6; pair['total_tokens'] = 11
    with pytest.raises(AssertionError): geometry(prompts,responses,steps)


def test_protocol_rejects_missing_receiver_consumption_or_pending_slot():
    keys=('cpu_sent','cpu_drafts_sent','native_sent','native_drafts_sent','native_received',
        'cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
    before=[dict(rank=i,handler='TwelveLaneCPUFeedbackHandler',native_queue_slots=6,
        pending_cpu_receives=0,counts={k:0 for k in keys}) for i in range(6)]
    after=[dict(r,counts=dict(r['counts'])) for r in before]
    for i,r in enumerate(after):
        selected = ('cpu_sent','cpu_drafts_sent') if i==5 else ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
        for k in selected: r['counts'][k]=17
    assert protocol(before,after)['transfers'] == 17
    after[4]['counts']['cpu_drafts_consumed']=16
    with pytest.raises(AssertionError): protocol(before,after)
    after[4]['counts']['cpu_drafts_consumed']=17; after[4]['pending_cpu_receives']=1
    with pytest.raises(AssertionError): protocol(before,after)
