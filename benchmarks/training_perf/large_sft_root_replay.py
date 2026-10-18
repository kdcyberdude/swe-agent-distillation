"""Reconstruct one decoder output from saved root/O/down projection values.

This is an operation-only identity helper. Cache ownership, prefix anchors,
lookahead reads, memory fit and training integration remain unimplemented.
Preserve both BF16 residual roundings and the checkpoint layer scalar.
"""


def replay(torch,module,root,attention_output,down):
    assert not torch.is_grad_enabled()
    assert not module.enable_moe_block and not module.hidden_size_per_layer_input
    assert root.shape==attention_output.shape==down.shape and root.ndim==3 and root.shape[-1]==5376
    assert root.dtype==attention_output.dtype==down.dtype==torch.bfloat16
    assert root.device==attention_output.device==down.device==module.layer_scalar.device
    assert module.layer_scalar.numel()==1 and module.layer_scalar.dtype==torch.bfloat16
    hidden=root+module.post_attention_layernorm(attention_output)
    hidden=hidden+module.post_feedforward_layernorm(down)
    hidden*=module.layer_scalar
    return hidden
