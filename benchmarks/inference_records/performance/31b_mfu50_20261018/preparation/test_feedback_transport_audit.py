import pytest

from audit_feedback_transport import overlap_fraction


@pytest.mark.parametrize('intervals,expected', [([],0),([(0,10)],1),([(0,7),(3,10)],1),([(-5,2),(8,20)],.4)])
def test_overlapping_NCCL_intervals_are_clipped_and_unioned(intervals,expected):
    assert overlap_fraction(0,10,intervals)==expected
