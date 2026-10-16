"""Excluded complete tail samples never supply counter bytes or time endpoints."""
import importlib.util
from pathlib import Path
from copy import deepcopy
import sys
import pytest

HERE=Path(__file__).with_name('research')
spec=importlib.util.spec_from_file_location('counter_prefix',HERE/'small_sft50_counter_windows.py')
prefix=importlib.util.module_from_spec(spec);spec.loader.exec_module(prefix)


def capture():
    records=[dict(type='finalization_begin',completed_samples=1003,accepted_prefix_samples=3,trailing_guard_samples=1000),
             dict(type='summary',raw_completed_samples=1003,accepted_prefix_samples=3,trailing_guard_samples=1000,
                  trailing_guard_included_in_time_or_bytes=False)]
    for stage in ('before_metrics','after_metrics'):
        records.append(dict(type='final_timestamp_stability',stage=stage,samples_requeried=1003,
                            accepted_prefix_samples=3,trailing_guard_samples=1000,trailing_guard_included_in_time_or_bytes=False,
                            all_accepted_samples_bit_exact=True,accepted_samples_requeried=2,all_prefix_bit_exact=True,
                            guard0_bit_exact=True,all_bit_exact=True))
    for kind in ('sample_observation','final_timestamp_snapshot','final_sample_before_validation','sample'):
        for index in range(1003):
            records.append(dict(type=kind,index=index,discard_tail=index>=3,metric_values_bytes=[1.,2.,3.,4.,5.]))
    return records


def test_fixed_prefix_projection_preserves_raw_capture(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    records=capture();before=deepcopy(records);view=prefix.prefix_records(records)
    assert records==before
    assert [r['index'] for r in view if r['type']=='sample']==[0,1,2]
    assert next(r for r in view if r['type']=='finalization_begin')['completed_samples']==3


@pytest.mark.parametrize('fault', ['included_timestamp_change','missing_tail_ledger','wrong_guard','tail_bytes_changed'])
def test_invalid_raw_capture_cannot_be_hidden_by_prefix(fault,monkeypatch):
    monkeypatch.syspath_prepend(str(HERE));records=capture()
    if fault=='included_timestamp_change':records.append(dict(type='final_timestamp_instability',index=1))
    elif fault=='missing_tail_ledger':records.pop()
    elif fault=='wrong_guard':records[0]['trailing_guard_samples']=999
    else:next(r for r in records if r['type']=='sample' and r['index']==1002)['metric_values_bytes'][4]=6.
    with pytest.raises(ValueError):prefix.prefix_records(records)
