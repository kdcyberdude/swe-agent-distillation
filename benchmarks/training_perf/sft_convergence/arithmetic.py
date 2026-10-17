"""CPU-only useful LoRA matrix arithmetic estimate; checkpoint replay excluded."""
PEAK_TFLOPS = (209.5, 209.5, 165.2, 165.2, 165.2, 209.5)


def recipe(config, inventory):
    text = config.get('text_config', config)
    modules = {}
    for row in inventory:
        name = row['name']
        if '.lora_A.default.weight' in name:
            key = name.removesuffix('.lora_A.default.weight')
            modules.setdefault(key, {})['a'] = row['shape']
        elif '.lora_B.default.weight' in name:
            key = name.removesuffix('.lora_B.default.weight')
            modules.setdefault(key, {})['b'] = row['shape']
    if len(modules) != 410 or any(set(row) != {'a', 'b'} for row in modules.values()):
        raise ValueError('Expected the actual410 paired language LoRA projections')
    per_token = 0
    for name, row in modules.items():
        rank, width = row['a']; out, other_rank = row['b']
        if rank != other_rank or rank != 8:
            raise ValueError('Arithmetic inventory changed rank')
        # Frozen embeddings have no useful trainable input path to layer0 Q/K/V.
        input_vjp = not ('.layers.0.self_attn.' in name and name.endswith(('q_proj', 'k_proj', 'v_proj')))
        per_token += 2*width*out*(1+int(input_vjp))
        per_token += 2*width*rank*(2+int(input_vjp)) + 6*rank*out
    return dict(projection_flops_per_input_token=per_token,
        head_flops_per_target_token=4*text['hidden_size']*text['vocab_size'],
        layers=text['layer_types'], heads=text['num_attention_heads'],
        local_dim=text['head_dim'], global_dim=text['global_head_dim'], window=text['sliding_window'],
        aggregate_dense_bf16_tflops=sum(PEAK_TFLOPS), projection_modules=len(modules),
        scope='Algorithmic dense-equivalent useful matrix FLOPs estimate: frozen NF4 forward/input VJP '
              'and rank8 LoRA forward/weight/input VJPs, causal/window attention and response-only head. '
              'One FMA=2 FLOPs; excludes checkpoint replay, padding, softmax/norm/optimizer scalar work '
              'and quantization. This is not an observed hardware FLOP counter or a6N full-training formula.')


def useful_flops(spec, lengths, targets):
    work = sum(lengths)*spec['projection_flops_per_input_token'] + targets*spec['head_flops_per_target_token']
    for tokens in lengths:
        for kind in spec['layers']:
            window = min(tokens, spec['window']) if kind == 'sliding_attention' else tokens
            pairs = window*(window+1)//2 + max(0, tokens-window)*window
            dim = spec['local_dim'] if kind == 'sliding_attention' else spec['global_dim']
            work += 12*spec['heads']*dim*pairs
    return work
