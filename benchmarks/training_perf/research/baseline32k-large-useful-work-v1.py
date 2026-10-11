"""Useful matrix work for the native frozen-base, q/v-LoRA SFT contract.

Counts the original mathematical work once. Group/MLP/head replay, packed GEMM
padding, transfers, softmax, normalization and Adam are excluded.
"""


def report(policy, owner, tokens, targets):
    config = policy.text_model.config
    assert 1 < tokens <= 32768 and 0 < targets < tokens
    assert config.num_hidden_layers == 60 and config.num_kv_shared_layers == 0
    assert not policy.text_model.embed_tokens.weight.requires_grad
    assert len(owner.shapes) == 410
    frozen = 0
    for (_path,stem),(outputs,inputs) in owner.shapes.items():
        parts = stem.split('.')
        assert parts[:3] == ['model','language_model','layers']
        layer = int(parts[3])
        first_frozen_input = layer == 0 and parts[-1] in ('q_proj','k_proj','v_proj')
        frozen += 2*tokens*outputs*inputs*(1 if first_frozen_input else 2)
    lora, projections, parameters = 0, 0, 0
    for name,module in policy.named_modules():
        if not hasattr(module,'lora_A') or not hasattr(module,'lora_B'):
            continue
        parts = name.split('.')
        assert parts[:2] == ['text_model','layers'] and parts[-1] in ('q_proj','v_proj')
        layer = int(parts[2])
        a,b = module.lora_A.weight,module.lora_B.weight
        rank,inputs = a.shape
        outputs,b_rank = b.shape
        assert rank == b_rank == 32 and a.requires_grad and b.requires_grad
        # A has a weight VJP and an input VJP except at frozen layer0 input.
        # B has both VJPs because A's output and B's weight require gradients.
        lora += 2*tokens*inputs*rank*(2 if layer==0 else 3)
        lora += 2*tokens*rank*outputs*3
        parameters += a.numel()+b.numel()
        projections += 1
    assert projections == 110 and parameters == 43827200
    vocab,hidden = policy.lm_head.weight.shape
    assert hidden == 5376 and not policy.lm_head.weight.requires_grad
    head = 4*targets*vocab*hidden
    attention = 0
    for index,layer in enumerate(policy.text_model.layers):
        local = config.layer_types[index] == 'sliding_attention'
        window = min(tokens,config.sliding_window) if local else tokens
        pairs = window*(window+1)//2 + max(0,tokens-window)*window
        attention += (10 if index==0 else 12)*config.num_attention_heads*layer.self_attn.head_dim*pairs
    return dict(frozen_projection_forward_input_VJP_flops=frozen,
        trainable_LoRA_forward_input_weight_VJP_flops=lora,
        selected_head_forward_input_VJP_flops=head,
        causal_window_attention_forward_backward_flops=attention,
        useful_model_training_flops_estimate=frozen+lora+head+attention,
        tokens=tokens,supervised_tokens=targets,
        scope='Dense BF16-equivalent useful matrix estimate, not an instruction counter. Frozen embedding and first-layer q/k/v inputs have no gradient; LoRA rank32/110 projections/43,827,200 elements. Counts requested original weight shapes, not fused-group padding. Excludes every checkpoint replay and non-matrix operation.')
