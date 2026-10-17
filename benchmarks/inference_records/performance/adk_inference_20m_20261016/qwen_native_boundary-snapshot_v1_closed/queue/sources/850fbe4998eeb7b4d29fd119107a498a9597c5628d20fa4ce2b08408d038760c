import copy

import pytest

from inference_adk_qwen_native_snapshot import boundary_comparison


def reports():
    return {str(i):dict(rank=i,arch=89 if i<3 else 120,parameters={'target:weight':dict(sha256='same')},
        head=dict(hidden_sha256='hidden',logits_sha256='logits') if i==5 else None) for i in range(6)}


def test_locates_first_available_boundary_without_claiming_root_cause():
    before=reports();after=copy.deepcopy(before)
    assert boundary_comparison(before,after)['earliest_observed_boundary']=='after_final_head_or_no_difference'
    after['5']['head']['logits_sha256']='different'
    assert boundary_comparison(before,after)['earliest_observed_boundary']=='final_head'
    after['5']['head']['hidden_sha256']='different'
    assert boundary_comparison(before,after)['earliest_observed_boundary']=='before_final_head'
    after['0']['parameters']['target:weight']['sha256']='different'
    result=boundary_comparison(before,after)
    assert result['earliest_observed_boundary']=='loaded_parameters' and not result['promoted']


def test_rejects_missing_or_reassigned_worker():
    before=reports();after=copy.deepcopy(before);after.pop('0')
    with pytest.raises(ValueError,match='six matched'):boundary_comparison(before,after)
    after=copy.deepcopy(before);after['0']['rank']=1
    with pytest.raises(ValueError,match='placement'):boundary_comparison(before,after)
