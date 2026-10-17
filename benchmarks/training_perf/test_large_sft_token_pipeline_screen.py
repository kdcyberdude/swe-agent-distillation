from benchmarks.training_perf import large_sft_token_pipeline_screen as candidate


def test_causal_pairs_include_entire_prefix_and_exact_sliding_window():
    for total in (1,37,1024,2049):
        assert candidate.prefix_pairs(total)==sum(i+1 for i in range(total))
        assert candidate.prefix_pairs(total,1024)==sum(min(i+1,1024) for i in range(total))
    assert candidate.prefix_pairs(2048)-candidate.prefix_pairs(1024)>candidate.prefix_pairs(1024)


def test_forward_then_reverse_backward_flowshop():
    assert candidate.flowshop([[1,1,1],[1,1,1]],[[1,1,1],[1,1,1]],[0,0,0])==8
    assert candidate.flowshop([[1,1,1],[1,1,1]],[[1,1,1],[1,1,1]],[.1,.1,.1])>8


def test_GPU_cache_inventory_keeps_two_GiB_margin_and_prefers_more_5090_storage():
    slow=candidate.inventory(2,0,8,1024,True)
    fast=candidate.inventory(0,8,20,1024,True)
    assert len(slow['GPU_cached_layers'])<=1 and len(fast['GPU_cached_layers'])<=3
    for row in (slow,fast):
        assert row['estimated_total_with_margin_bytes']<=row['unchanged_allocator_cap_bytes']
        assert all(i%6!=5 for i in row['GPU_cached_layers'])
