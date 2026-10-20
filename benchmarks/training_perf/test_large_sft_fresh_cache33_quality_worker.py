import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_quality_worker as worker


class Collective:
    calls=0
    def all_gather_object(self,rows,local):
        self.calls+=1
        rows[:]=[dict(local,rank=rank) for rank in range(6)]


def test_fixed_endpoint_does_not_stop_at_earlier_common600_or_change_training_rows():
    dist=Collective();report={};rows=[dict(warmup=True)]
    scope=dict(plan=dict(seed=11,updates=13),rank=0,dist=dist,report=report,rows=rows)
    for repetition in range(1,14):
        row=dict(repetition=repetition,warmup=False,start_monotonic_seconds=1.,stop_monotonic_seconds=1.+51*repetition)
        rows.append(row);before=[dict(value) for value in rows];scope['repetition']=repetition
        assert worker.completed_update(scope)==(repetition==13)
        assert rows==before
    assert report['sustained_common_coverage'][11]['all6_cover_same600_seconds']
    assert not report['fixed_quality_update_stop'][11]['stop']
    assert dist.calls==13 and len(report['fixed_quality_update_stop'])==13


def test_wrong_seed_or_unsupported_update_count_is_rejected_before_collectives():
    for plan in (dict(seed=7,updates=13),dict(seed=11,updates=2),dict(seed=11,updates=20)):
        with pytest.raises(AssertionError):worker.completed_update(dict(plan=plan))


def test_only_stopping_callback_changes_in_the_actual_update_worker():
    assert worker.worker.__code__ is worker.parent.worker.__code__
    assert worker.worker.__globals__=={**worker.parent.worker.__globals__,'_completed_update':worker.completed_update,'__doc__':worker.__doc__}
    assert worker.owned_rank.__globals__['_worker'] is worker.worker
    assert worker.bound_rank.__globals__['owned_rank'] is worker.owned_rank
    assert worker.bound_outer.__globals__['bound_rank'] is worker.bound_rank
    assert worker.rank_main.__globals__['bound_outer'] is worker.bound_outer
