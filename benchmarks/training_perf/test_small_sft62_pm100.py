"""Cadence does not change integrated-byte arithmetic or reject fewer failures."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import small_sft62_pm100_build as build
import small_sft62_pm100_counters as counters
import small_sft62_pm100_readout as reader
import test_small_sft_counter_prefix as old_tests

HERE = Path(__file__).parent


def capture():
    records = old_tests.capture()
    records = [row for row in records if 'index' not in row or row['index'] < 103]
    for row in records:
        for key in ('completed_samples','raw_completed_samples','samples_requeried'):
            if row.get(key) == 1003: row[key] = 103
        if row.get('trailing_guard_samples') == 1000: row['trailing_guard_samples'] = 100
    return records


def test_full_raw_prefix_and_prospective_guard_are_preserved(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE/'research'))
    records = capture();before = deepcopy(records)
    view = reader.prefix_records(records)
    assert records == before
    assert [r['index'] for r in view if r['type'] == 'sample'] == [0,1,2]
    original = (HERE/'research/small_sft50_pm_collector.cpp').read_text()
    changed = build.rewrite(original)
    assert 'PERIOD_NS = 100000000;' in changed
    assert 'trailing_guard_samples = 100;' in changed
    assert 'std::chrono::milliseconds(100)' in changed
    assert 'owners(device, allowed); rss_gate();' in changed
    assert 'CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST' in changed
    assert 'cuptiProfilerHostEvaluateToGpuValues(&eval)' in changed
    assert 'all_metric_values_match_online' in changed


@pytest.mark.parametrize('fault',['included_timestamp_change','missing_tail_ledger','wrong_guard','tail_bytes_changed'])
def test_invalid_100ms_capture_still_rejected(fault,monkeypatch):
    monkeypatch.syspath_prepend(str(HERE/'research'));records = capture()
    if fault == 'included_timestamp_change': records.append(dict(type='final_timestamp_instability',index=1))
    elif fault == 'missing_tail_ledger': records.pop()
    elif fault == 'wrong_guard': records[0]['trailing_guard_samples'] = 99
    else: next(r for r in records if r['type']=='sample' and r['index']==102)['metric_values_bytes'][4] = 6.
    with pytest.raises(ValueError): reader.prefix_records(records)


def test_reread_only_own_pids_after_snapshot_preserves_foreign_owner_rejection(tmp_path):
    source = counters.controller_source()
    before = ('                snapshot = base.sample(base.LAB)\n'
              '                pids.update(read(path)["pid"] for path in output.glob("rank*.runner.json"))\n'
              '                for rank in range(6):\n'
              '                    base.owner_gate(snapshot, rank, graphics[rank], pids)\n')
    assert source.count(before) == 1
    snippet = '\n'.join(line[16:] for line in before.splitlines())
    base = counters.original.observer.load(HERE/'research/pm_sft_pcie_controller_v1.py','sft62_owner_test')
    UUIDS = base.UUIDS
    snapshot = dict(active_lab_jobs=[],gpus=[dict(uuid=u,owners=[]) for u in UUIDS])
    snapshot['gpus'][2]['owners'] = [dict(pid=12345,type='C')]
    def sample(_):
        (tmp_path/'rank2.runner.json').write_text(json.dumps(dict(pid=12345)))
        return snapshot
    scope = dict(base=SimpleNamespace(LAB=base.LAB,sample=sample,owner_gate=base.owner_gate),
        output=tmp_path,pids=set(),graphics={i:set() for i in range(6)},read=lambda p:json.loads(p.read_text()))
    exec(snippet,scope)
    snapshot['gpus'][2]['owners'].append(dict(pid=54321,type='C'))
    with pytest.raises(ValueError,match='Unexpected new GPU owner'):
        exec(snippet,scope)
    for baseline in (False,True):
        function = counters.configure(build=tmp_path,extension=tmp_path/'unused.so',baseline=baseline)
        assert function.__globals__['_WORKER'].name == 'small_sft62_all_rms_observed_worker.py'
        assert callable(function.__globals__['screen_analyze'].__globals__['observer'].model_binary_paths)
    assert '100_000_000' in counters.reader_source(screen=True)
    for constraint in ('all_windows_over_62_pct','full_window_counter_coverage','len(energy["windows"]) == 11'):
        assert constraint in counters.reader_source(screen=False)
