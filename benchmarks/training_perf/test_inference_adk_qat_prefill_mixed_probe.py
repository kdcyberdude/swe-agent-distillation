import pytest
from inference_adk_qat_prefill_mixed_probe import query_layout


def test_mixed_queries_keep_each_original_causal_position_and_ragged_offset():
    rows,cu,samples,groups=query_layout([17,31,64,257],[1,2,3,64])
    assert cu==[0,1,3,6,70] and rows[:6]==[16,29,30,61,62,63]
    assert rows[6:]==list(range(193,257))
    assert [rows[i] for i in samples[:6]]==[16,29,30,61,62,63]
    assert samples[-1]==69 and groups==[(0,1),(1,2),(3,3),(6,8)]


@pytest.mark.parametrize('lengths,counts',[([],[]),([17],[0]),([17],[18]),([32769],[1]),([17,31],[1])])
def test_invalid_query_layout_is_rejected(lengths,counts):
    with pytest.raises(ValueError):query_layout(lengths,counts)
