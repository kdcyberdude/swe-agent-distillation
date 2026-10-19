"""Useful accepted-target matrix FLOPs, excluding cached work and padded execution.

One multiply-add is two FLOPs. Embedding lookups, scalar norms/activations,
softmax, quantization, communication and speculative overhead are excluded.
Prefill produces the first sampled token; only G-1 further target queries run.
"""


def key_pairs(begin, end, window=None):
    """Number of causal keys for query positions [begin,end), optionally windowed."""
    def prefix(n):
        m = n if window is None else min(n, window)
        return m * (m + 1) // 2 + (n - m) * (window or 0)
    return prefix(end) - prefix(begin)


def coefficients(config):
    c = config.get('text_config', config)
    h, intermediate, layers = (c[k] for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers'))
    kinds = c['layer_types']
    if len(kinds) != layers:
        raise ValueError('Layer type count differs from actual model')
    result = dict(model_type=c['model_type'], layers=layers, projections_per_query=0,
                  bf16_projections_per_query=0, fp8_projections_per_query=0,
                  head_per_sample=2 * h * c['vocab_size'], attention=[],
                  gdn_matrix_per_query=0, gdn_conv_channels=0, gdn_conv_kernel=0)
    if c['model_type'] == 'gemma4_text':
        first_shared = layers - c['num_kv_shared_layers']
        for index, kind in enumerate(kinds):
            full = kind == 'full_attention'
            if kind not in ('full_attention', 'sliding_attention'):
                raise ValueError('Unsupported Gemma attention kind')
            dim = c['global_head_dim'] if full else c['head_dim']
            q = c['num_attention_heads'] * dim
            kv = (c.get('num_global_key_value_heads') or c['num_key_value_heads']) * dim if full else c['num_key_value_heads'] * dim
            shared = index >= first_shared
            kv_width = 0 if shared else kv * (1 if full and c['attention_k_eq_v'] else 2)
            width = intermediate * (2 if shared and c['use_double_wide_mlp'] else 1)
            result['projections_per_query'] += 2 * h * (2 * q + kv_width + 3 * width)
            result['attention'].append(dict(flops_per_pair=4 * q, window=None if full else c['sliding_window']))
        # One H->(L*PLE) input projection plus each layer's H->PLE->H pair.
        result['projections_per_query'] += 6 * h * layers * c['hidden_size_per_layer_input']
        result['bf16_projections_per_query'] = result['projections_per_query']
    elif c['model_type'] == 'qwen3_5_text':
        quant = config.get('quantization_config', {})
        if quant.get('quant_method') != 'fp8':
            raise ValueError('The Qwen matrix ledger requires the official FP8 configuration')
        ignored = set(quant['modules_to_not_convert'])
        q, kv, dim = (c[k] for k in ('num_attention_heads', 'num_key_value_heads', 'head_dim'))
        kh, vh, kd, vd = (c[k] for k in ('linear_num_key_heads', 'linear_num_value_heads',
                                        'linear_key_head_dim', 'linear_value_head_dim'))
        channels = 2 * kh * kd + vh * vd
        for index, kind in enumerate(kinds):
            result['projections_per_query'] += 6 * h * intermediate
            if kind == 'full_attention':
                # q_proj includes the separate output gate; KV has no gate.
                result['projections_per_query'] += 2 * h * (3 * q + 2 * kv) * dim
                result['attention'].append(dict(flops_per_pair=4 * q * dim, window=None))
            elif kind == 'linear_attention':
                # qkvz, ba and output projections, with grouped QK and V heads.
                result['projections_per_query'] += 2 * h * (2 * kh * kd + 3 * vh * vd + 2 * vh)
                if f'model.language_model.layers.{index}.linear_attn.in_proj_ba' not in ignored:
                    raise ValueError('Unexpected BA projection precision in the original FP8 checkpoint')
                result['bf16_projections_per_query'] += 4 * h * vh
                result['gdn_matrix_per_query'] += 6 * vh * kd * vd
                result['gdn_conv_channels'] += channels
                result['gdn_conv_kernel'] = c['linear_conv_kernel_dim']
            else:
                raise ValueError('Unsupported Qwen attention kind')
        result['fp8_projections_per_query'] = result['projections_per_query'] - result['bf16_projections_per_query']
    else:
        raise ValueError('Matrix ledger supports the three pinned campaign models')
    return result


def request_flops(ledger, prompt, cached, generated):
    if not (0 <= cached < prompt and generated >= 1):
        raise ValueError('Require an actual sampled response and a recomputed final prompt token')
    end = prompt + generated - 1
    queries = end - cached
    attention = sum(row['flops_per_pair'] * key_pairs(cached, end, row['window'])
                    for row in ledger['attention'])
    convolution = (2 * ledger['gdn_conv_channels'] * key_pairs(cached, end, ledger['gdn_conv_kernel'])
                   if ledger['gdn_conv_channels'] else 0)
    values = dict(projections=queries * ledger['projections_per_query'],
                  attention=attention, output_head=generated * ledger['head_per_sample'],
                  gdn_matrix=queries * ledger['gdn_matrix_per_query'], gdn_convolution=convolution)
    return dict(queries=queries, computed_prompt_tokens=prompt - cached,
                decode_queries=generated - 1, components=values, total=sum(values.values()))
