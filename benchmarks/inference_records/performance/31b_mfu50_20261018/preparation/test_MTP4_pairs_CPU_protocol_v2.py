import pytest

from MTP4_pairs_CPU_protocol_audit_v2 import protocol


def records():
    keys=('cpu_sent','cpu_drafts_sent','native_sent','native_drafts_sent','native_received',
        'cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
    before=[dict(rank=i,handler='TwelveLaneCPUFeedbackHandler',native_queue_slots=0 if i==5 else 6,
        pending_cpu_receives=0,counts={k:0 for k in keys}) for i in range(6)]
    after=[dict(r,counts=dict(r['counts'])) for r in before]
    for i,r in enumerate(after):
        selected=('cpu_sent','cpu_drafts_sent') if i==5 else ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
        for key in selected: r['counts'][key]=17
    return before,after


def test_native_sender_has_no_receive_queue():
    before,after=records()
    assert protocol(before,after)['transfers']==17
    before[5]['native_queue_slots']=6
    with pytest.raises(AssertionError): protocol(before,after)


@pytest.mark.parametrize('fault',['missing_slot','missing_draft','pending_receive'])
def test_receiver_obligations_remain_binding(fault):
    before,after=records()
    if fault=='missing_slot': after[3]['native_queue_slots']=0
    if fault=='missing_draft': after[3]['counts']['cpu_drafts_consumed']=16
    if fault=='pending_receive': after[3]['pending_cpu_receives']=1
    with pytest.raises(AssertionError): protocol(before,after)
