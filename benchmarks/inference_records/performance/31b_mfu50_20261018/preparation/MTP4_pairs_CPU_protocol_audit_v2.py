"""Independent exact three-message consumption and mode boundaries for12slots."""
import json


def protocol(before,after):
    assert len(before) == len(after) == 6
    a,b = [{r['rank']:r for r in rows} for rows in (before,after)]
    assert a.keys() == b.keys() == set(range(6))
    assert all(r['handler'] == 'TwelveLaneCPUFeedbackHandler' and r['pending_cpu_receives'] == 0
        and r['native_queue_slots'] == (0 if r['rank'] == 5 else 6) for r in list(a.values())+list(b.values()))
    delta = lambda rank,key:b[rank]['counts'][key]-a[rank]['counts'][key]
    sent = delta(5,'cpu_sent')
    assert sent > 0 and delta(5,'cpu_drafts_sent') == sent
    assert delta(5,'native_sent') == delta(5,'native_drafts_sent') == 0
    for rank in range(5):
        assert delta(rank,'native_received') == 0
        assert all(delta(rank,k) == sent for k in ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed'))
    return dict(verified=True,transfers=sent,messages_per_transfer=3,all_five_receivers_consumed_every_payload=True)


def audit_protocol(run):
    changes = json.loads((run/'feedback_mode_changes.json').read_text())
    assert [r['phase'] for r in changes] == ['serial_before','isolated6','serial_after']
    for change,enabled in zip(changes,(False,True,False),strict=True):
        assert all(r['enabled'] is enabled for r in change['results'])
    frozen = protocol(changes[1]['results'],changes[2]['results'])
    before,after = [json.loads((run/'native_cpu_feedback'/(edge+'.json')).read_text()) for edge in ('before','after')]
    assert all(r['enabled'] is True for r in before) and all(r['enabled'] is False for r in after)
    native = protocol(before,after)
    return dict(frozen=frozen,native=native)
