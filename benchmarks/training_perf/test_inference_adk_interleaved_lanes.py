from collections import Counter
import hashlib

from inference_adk_interleaved_lanes import interleave_lanes


def rank(instance):
    return int.from_bytes(hashlib.sha256(instance.encode()).digest()[:4], 'little') % 6


def lane_fixture(counts):
    ids = {}
    for index in range(100):
        instance = f'fixture_{index}'
        ids.setdefault(rank(instance), instance)
    assert set(ids) == set(range(6))
    groups = [[[
        dict(instance_id=ids[replica], episode_key=f'fixture--r{replica}-lane{slot}', turn=turn)
        for turn in range(3)] for slot in range(count)] for replica,count in enumerate(counts)]
    return groups, [lane for group in groups for lane in group]


def test_initial_submission_rounds_reach_all_six_replicas():
    _, lanes = lane_fixture([128]*6)
    ordered = interleave_lanes(lanes)
    assert len(ordered) == 768
    for start in range(0, 768, 6):
        assert [rank(lane[0]['instance_id']) for lane in ordered[start:start+6]] == list(range(6))


def test_original_lane_objects_and_per_replica_task_orders_are_preserved():
    groups, lanes = lane_fixture([3,2,4,1,2,3])
    before = [[dict(task) for task in lane] for lane in lanes]
    ordered = interleave_lanes(lanes)
    assert Counter(map(id, ordered)) == Counter(map(id, lanes))
    assert lanes == before
    for replica, original in enumerate(groups):
        actual = [lane for lane in ordered if rank(lane[0]['instance_id']) == replica]
        assert all(old is new for old,new in zip(original,actual,strict=True))


def test_empty_and_missing_replica_lanes_do_not_block_other_submissions():
    groups, lanes = lane_fixture([0,2,0,1,0,3])
    ordered = interleave_lanes([[], *lanes, []])
    assert [rank(lane[0]['instance_id']) for lane in ordered] == [1,3,5,1,5,5]
    assert Counter(map(id,ordered)) == Counter(map(id,lanes))
    assert interleave_lanes([]) == []
