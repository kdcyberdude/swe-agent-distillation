"""Energy bounds and failure preservation without reading any GPU sensor."""
import json
from unittest.mock import patch

import pytest

from gpu_queue import UUIDS
from inference_adk_quality_energy import bounds,measure


def samples(values):
    return [dict(before=a,after=b,snapshot=dict(millijoules={u:v for u in UUIDS}))
            for (a,b),v in zip([(0.,1.),(3.,4.),(8.,9.),(11.,12.)],values,strict=True)]


def test_inner_outer_counter_bounds():
    result=bounds(samples([0,10000,110000,120000]),2.,10.,UUIDS)
    assert result['valid'] and result['seconds']==8
    assert result['lower_joules']==600 and result['upper_joules']==720
    assert result['mean_board_watts_lower']==75 and result['mean_board_watts_upper']==90


@pytest.mark.parametrize('values', [[0,10000,None,120000],[0,10000,9000,120000],[0,10000,float('nan'),120000]])
def test_missing_reset_or_nonfinite_counter_never_becomes_energy(values):
    result=bounds(samples(values),2.,10.,UUIDS)
    assert not result['valid'] and result['lower_joules'] is None and result['upper_joules'] is None


def test_bad_order_and_unleased_card_are_rejected():
    with pytest.raises(ValueError):bounds(samples([0,1,2,3]),0.,10.,UUIDS)
    with pytest.raises(ValueError):bounds(samples([0,1,2,3]),2.,10.,UUIDS[:-1]+['unleased'])


@pytest.mark.parametrize('fail', [False,True])
def test_complete_child_or_failure_is_preserved(tmp_path,fail):
    class Meter:
        def __init__(self):self.index=0
        def snapshot(self):
            value=[0,10000,110000,120000][self.index];self.index+=1
            return dict(millijoules={u:value for u in UUIDS})
    calls=[]
    def child():
        calls.append('run')
        if fail:raise RuntimeError('retained child failure')
        return 'complete'
    directory=tmp_path/'energy'
    with patch('inference_adk_quality_energy.time.perf_counter',side_effect=range(10)):
        if fail:
            with pytest.raises(RuntimeError):measure(child,directory,UUIDS,meter=Meter())
        else:assert measure(child,directory,UUIDS,meter=Meter())=='complete'
    result=json.loads((directory/'energy.json').read_text())
    assert len((directory/'counter_samples.jsonl').read_text().splitlines())==4
    assert calls==['run'] and result['valid']
    assert result['controller_completed'] is not fail
    assert result['error_type']==('RuntimeError' if fail else None)
