"""Independently combine unchanged frozen gates, three-message transport and native work."""
import hashlib
import json

from MTP4_CPU_frozen_audit import analyze_native as frozen_audit
from MTP4_CPU_warmed_native_audit import analyze_native as actor_audit
from inference_adk_31b_mtp4_cache_control import seed_rows


def protocol(before, after):
    assert len(before) == len(after) == 6
    a, b = [{r['rank']:r for r in rows} for rows in (before, after)]
    assert a.keys() == b.keys() == set(range(6))
    assert all(r['handler'] == 'MTP4CPUFeedbackHandler' and not r['pending_cpu_receives'] for r in list(a.values())+list(b.values()))
    delta = lambda rank, key:b[rank]['counts'][key]-a[rank]['counts'][key]
    sent = delta(5, 'cpu_sent')
    assert sent > 0 and delta(5, 'cpu_drafts_sent') == sent
    assert delta(5, 'native_sent') == delta(5, 'native_drafts_sent') == 0
    for rank in range(5):
        assert delta(rank, 'native_received') == 0
        assert all(delta(rank, key) == sent for key in ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed'))
    return dict(verified=True, transfers=sent, original_messages_per_transfer=3,
        all_five_receivers_consumed_each_sample_count_and_draft_payload=True)


def cache_snapshot(path, spec):
    records = json.loads(path.read_text());actual = {r['relative']:r for r in records}
    expected = seed_rows(spec)
    assert len(records) == len(actual) == len(expected) == 130
    normalize = lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms','triton_cache_hash')}
    for row in expected:
        r = actual[row['relative']];data = r['original_text'].encode()
        assert hashlib.sha256(data).hexdigest() == r['sha256'] and json.loads(data) == r['value']
        assert normalize(r['value']) == normalize(row['value'])
    return dict(verified=True, selected_configs=130, exact_snapshot_bytes_verified=True)


def analyze_native(job, run, spec):
    report = dict(qualified=False, full_quality_qualified=False, native_task_quality_qualified=False,
        sustained_50pct_qualified=False, promoted=False)
    report['frozen_history'] = frozen_audit(job, run, spec)
    if not report['frozen_history']['qualified']:
        return report
    changes = json.loads((run/'feedback_mode_changes.json').read_text())
    assert [r['phase'] for r in changes] == ['serial_before','isolated6','serial_after']
    for r, enabled in zip(changes, (False, True, False), strict=True):
        assert all(worker['enabled'] is enabled for worker in r['results'])
    report['frozen_CPU_transport_protocol'] = protocol(changes[1]['results'], changes[2]['results'])
    folder = run/'native_mtp4_cpu'
    report['cache_before_native'] = cache_snapshot(folder/'cache_before.json', spec)
    report['native_actor'] = actor_audit(job, run, spec)
    before, after = [json.loads((folder/(edge+'_feedback.json')).read_text()) for edge in ('before','after')]
    assert all(row['enabled'] is True for row in before+after)
    report['native_CPU_transport_protocol'] = protocol(before, after)
    report['native_CPU_transport_protocol']['scope'] = 'Entire uninterrupted900s native campaign, including300s warmup; accepted useful work and power/counters use only fixed600s.'
    report['cache_after_native'] = cache_snapshot(folder/'cache_after.json', spec)
    report['qualified'] = report['native_actor']['qualified']
    report['scope'] = 'One cacheA/QAT/BF16/nativeMTP4 engine: original8public/repeat and18 concurrent '
    report['scope'] += 'native/CPU/native frozen gates before300s warmup plus600s original native six-agent SWE. Accepted API work only. No full1501/task quality/600s/50% or matched whole-job improvement qualification.'
    return report
