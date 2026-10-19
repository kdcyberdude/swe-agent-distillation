import copy
import hashlib
import json

import pytest

from MTP4_CPU_feedback_history_work_audit import cache_snapshot, protocol


@pytest.mark.parametrize('missing', [False, True])
def test_missing_draft_transfer_cannot_qualify_as_sample_count_transport(missing):
    keys = ('cpu_sent','cpu_drafts_sent','native_sent','native_drafts_sent','native_received',
        'cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed')
    before = [dict(rank=i, handler='MTP4CPUFeedbackHandler', pending_cpu_receives=0,
        counts=dict.fromkeys(keys, 0)) for i in range(6)]
    after = copy.deepcopy(before)
    after[5]['counts'].update(cpu_sent=5, cpu_drafts_sent=5)
    for r in after[:5]:
        for key in ('cpu_received','cpu_consumed','cpu_drafts_received','cpu_drafts_consumed'): r['counts'][key] = 5
    if missing:
        after[3]['counts']['cpu_drafts_consumed'] -= 1
        with pytest.raises(AssertionError): protocol(before, after)
    else: assert protocol(before, after)['transfers'] == 5


@pytest.mark.parametrize('changed_choice', [False, True])
def test_valid_checksum_cannot_hide_a_different_cached_kernel(tmp_path, monkeypatch, changed_choice):
    import MTP4_CPU_feedback_history_work_audit as auditor
    rows = [dict(relative=str(i), value=dict(XBLOCK=2, configs_hash='original')) for i in range(130)]
    monkeypatch.setattr(auditor, 'seed_rows', lambda spec:rows)
    records = []
    for i, r in enumerate(rows):
        value = r['value'] | (dict(XBLOCK=64) if changed_choice and i == 17 else {})
        text = json.dumps(value)+'\n'
        records.append(dict(relative=r['relative'], value=value, original_text=text,
            sha256=hashlib.sha256(text.encode()).hexdigest()))
    path = tmp_path/'snapshot.json'
    path.write_text(json.dumps(records))
    if changed_choice:
        with pytest.raises(AssertionError): cache_snapshot(path, {})
    else: assert cache_snapshot(path, {})['selected_configs'] == 130
