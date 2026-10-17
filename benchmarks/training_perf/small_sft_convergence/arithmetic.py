"""Useful matrix FLOPs for the BF16 E2B notebook; no replay/padding credit."""
PEAK_TFLOPS = (209.5, 209.5, 165.2, 165.2, 165.2, 209.5)


def recipe(config, inventory):
    c = config['text_config']
    if (c['num_hidden_layers'], c['hidden_size'], c['num_kv_shared_layers']) != (35, 1536, 20):
        raise ValueError('Expected Gemma4 E2B shared-KV text architecture')
    h, d, layers = c['hidden_size'], c['hidden_size_per_layer_input'], c['num_hidden_layers']
    # This projection reads frozen embeddings; its input VJP is unnecessary.
    linear = 2*h*layers*d
    for i, kind in enumerate(c['layer_types']):
        dim = c['head_dim'] if kind == 'sliding_attention' else c['global_head_dim']
        qkv = h*c['num_attention_heads']*dim
        if i < layers-c['num_kv_shared_layers']:
            qkv += 2*h*c['num_key_value_heads']*dim
        output = h*c['num_attention_heads']*dim
        mlp = 3*h*c['intermediate_size']*(2 if i >= 15 and c['use_double_wide_mlp'] else 1)
        linear += (2 if i == 0 else 4)*qkv + 4*(output+mlp+2*h*d)
    modules = {}
    for row in inventory:
        name = row['name']
        for letter in ('A', 'B'):
            suffix = '.lora_'+letter+'.default.weight'
            if name.endswith(suffix):
                if '.language_model.' not in name:
                    raise ValueError('Only notebook text adapters may be trainable')
                modules.setdefault(name.removesuffix(suffix), {})[letter] = row['shape']
    if not modules or any(set(pair) != {'A', 'B'} for pair in modules.values()):
        raise ValueError('Incomplete adapter inventory')
    for name, pair in modules.items():
        r, width = pair['A']; out, r2 = pair['B']
        if r != r2 or r != 8:
            raise ValueError('Notebook rank8 required')
        input_vjp = not ('.layers.0.self_attn.' in name and name.endswith(('q_proj', 'k_proj', 'v_proj')))
        linear += (4+2*int(input_vjp))*width*r + 6*r*out
    return dict(projection_flops_per_input_token=linear,
        head_flops_per_target_token=4*h*c['vocab_size'], layers=c['layer_types'],
        heads=c['num_attention_heads'], local_dim=c['head_dim'], global_dim=c['global_head_dim'],
        window=c['sliding_window'], projection_modules=len(modules),
        active_dense_bf16_tflops=PEAK_TFLOPS[1], reserved_dense_bf16_tflops=sum(PEAK_TFLOPS),
        scope='Algorithmic useful matrix estimate: BF16 frozen forward/input VJP, LoRA forward/weight/input VJP, '
              'causal/window attention and supervised head. One FMA=2 FLOPs. Excludes padding, replay, '
              'frozen weight gradients and scalar work. Not a hardware FLOP counter or full-finetuning6N formula.')


def useful_flops(spec, lengths, targets):
    work = sum(lengths)*spec['projection_flops_per_input_token'] + targets*spec['head_flops_per_target_token']
    for tokens in lengths:
        for kind in spec['layers']:
            window = min(tokens, spec['window']) if kind == 'sliding_attention' else tokens
            pairs = window*(window+1)//2 + max(0, tokens-window)*window
            dim = spec['local_dim'] if kind == 'sliding_attention' else spec['global_dim']
            work += 12*spec['heads']*dim*pairs
    return work
