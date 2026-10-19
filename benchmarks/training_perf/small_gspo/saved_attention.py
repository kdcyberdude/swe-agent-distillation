"""Keep native global attention outputs across the original checkpoint replay."""
from contextlib import nullcontext
from functools import partial


def install(torch, model, result, *, operation=None):
    from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts
    # The optional operation lets CPU structural tests use CPU native attention.
    operation = operation or torch.ops.aten._efficient_attention_forward.default
    layers = [m for m in model.modules() if type(m).__name__ == 'Gemma4TextDecoderLayer']
    if len(layers) != 35:
        raise ValueError('Original E2B decoder layout required')
    previous = [layer._gradient_checkpointing_func for layer in layers]
    if any(not isinstance(function, partial) or function.func is not checkpoint
           or function.keywords.get('use_reentrant') is not False
           or 'context_fn' in function.keywords for function in previous):
        raise ValueError('Original non-reentrant checkpoint binding required')
    state = dict(enabled=False, forward_save_decisions=0, replay_policy_decisions=0, restored=False)
    result['saved_global_attention'] = state

    def policy(context, op, *args, **kwargs):
        if op is operation:
            # Newer PyTorch replays the stored policy without calling it again.
            # These are policy decisions, not observed kernel reuse counts.
            state['replay_policy_decisions' if context.is_recompute else 'forward_save_decisions'] += 1
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def contexts():
        if not state['enabled']:
            return nullcontext(), nullcontext()
        return create_selective_checkpoint_contexts(policy)

    replacements = [partial(function.func, *function.args,
        **dict(function.keywords, context_fn=contexts)) for function in previous]
    for layer, function in zip(layers, replacements, strict=True):
        layer._gradient_checkpointing_func = function

    def restore():
        for layer, old, replacement in zip(layers, previous, replacements, strict=True):
            if layer._gradient_checkpointing_func is not replacement:
                raise RuntimeError('Owned selective checkpoint binding changed')
            layer._gradient_checkpointing_func = old
        state['enabled'] = False
        state['restored'] = True

    return state, restore
