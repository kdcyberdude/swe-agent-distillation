import pytest

from benchmarks.training_perf import inference_small_routing as routing


@pytest.mark.parametrize("length,total", [(1024, 6), (4096, 36), (31488, 6)])
def test_weighted_routing_preserves_every_original_prompt_occurrence(monkeypatch, length, total):
    def prompts(_, size, count):
        return [{"prompt_token_ids": [size, i]} for i in range(count)]
    monkeypatch.setattr(routing, "make_prompts", prompts)
    pairs = []
    for replica in range(6):
        ids, items = routing.shard(None, length, replica)
        assert len(ids) == len(items) == routing.COUNTS[length][replica]
        pairs.extend(zip(ids, items))
    assert sorted(i for i, _ in pairs) == list(range(total))
    assert [item for _, item in sorted(pairs)] == prompts(None, length, total // 6) * 6
    if length == 31488:
        assert routing.COUNTS[length] == (1,) * 6


@pytest.mark.parametrize("replica", [-1, 6])
def test_no_seventh_or_implicit_negative_gpu_replica(replica):
    with pytest.raises(ValueError, match="six comparison replicas"):
        routing.shard(None, 1024, replica)
