from benchmarks.training_perf.inference_adk_flops import key_pairs, request_flops


def test_causal_and_windowed_pairs_match_explicit_mask():
    for begin, end in ((0, 1), (0, 7), (3, 9), (20, 27)):
        for window in (None, 1, 4):
            explicit = sum(1 for query in range(begin, end) for key in range(query + 1)
                           if window is None or query - key < window)
            assert key_pairs(begin, end, window) == explicit


def test_prefix_cache_removes_projection_work_but_preserves_attention_to_history():
    # Toy Q,K,V,O: four2x2 matrices, each costing8 FLOPs per query.
    ledger = dict(projections_per_query=32, head_per_sample=12,
                  attention=[dict(flops_per_pair=8, window=None)],
                  gdn_matrix_per_query=0, gdn_conv_channels=0, gdn_conv_kernel=0)
    # P4/G2 means four prefill queries plus one decode query and two heads.
    cold = request_flops(ledger, 4, 0, 2)
    warm = request_flops(ledger, 4, 3, 2)
    assert cold['total'] == 5 * 32 + (1 + 2 + 3 + 4 + 5) * 8 + 2 * 12
    assert warm['total'] == 2 * 32 + (4 + 5) * 8 + 2 * 12
    assert warm['decode_queries'] == cold['decode_queries'] == 1
    assert warm['computed_prompt_tokens'] == 1
