import json

import pytest

from benchmarks.training_perf import large_sft_restart_quality_fixture as fixture


def test_source_order_and_first_eligible_window_remain_fixed():
    def row(instance,targets):return json.dumps(dict(source=dict(instance_id=instance),target_tokens=targets))+'\n'
    rows=[row('a',2),row('a',32),row('b',64),row('a',80),row('b',128)]
    selected=fixture.select(rows)
    assert [number for number,_,_ in selected]==[2,3]
    assert [r['target_tokens'] for _,_,r in selected]==[32,64]


def test_repository_case_and_git_suffix_cannot_bypass_holdout_guard():
    source=dict(dataset_id='dataset',revision='rev',record_id='r0',instance_id='i0',repo='Org/Repo.git')
    other=dict(dataset_id='dataset',revision='rev',record_id='r1',instance_id='i1',repo='else/repo')
    fixture.disjoint([source],[other])
    for field,value in [('record_id','r0'),('instance_id','i0'),('repo','org/repo')]:
        with pytest.raises(AssertionError):fixture.disjoint([source],[{**other,field:value}])
