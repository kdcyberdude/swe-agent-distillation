from benchmarks.training_perf.inference_adk_flops import coefficients, key_pairs, request_flops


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


def test_qwen_ignored_ba_weights_keep_their_bf16_precision_accounting():
    config=dict(text_config=dict(model_type='qwen3_5_text',hidden_size=2,intermediate_size=3,
        num_hidden_layers=2,layer_types=['linear_attention','full_attention'],vocab_size=5,
        num_attention_heads=1,num_key_value_heads=1,head_dim=2,linear_num_key_heads=1,
        linear_num_value_heads=2,linear_key_head_dim=2,linear_value_head_dim=2,linear_conv_kernel_dim=2),
        quantization_config=dict(quant_method='fp8',modules_to_not_convert=[
            'model.language_model.layers.0.linear_attn.in_proj_ba']))
    ledger=coefficients(config)
    # Linear:24qkvz+8out weights; BA:8 weights; full attention:20 weights;
    # two FFNs:36 weights. Each weight contributes one multiply-add/query.
    assert ledger['bf16_projections_per_query']==16
    assert ledger['fp8_projections_per_query']==176
    assert ledger['projections_per_query']==192
