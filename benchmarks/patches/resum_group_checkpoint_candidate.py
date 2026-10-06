"""Opt-in grouped Gemma text checkpoint experiment; never installed by training."""

from functools import partial
from types import MethodType

from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import (
    BaseModelOutputWithPast,
    create_causal_mask,
    create_sliding_window_causal_mask,
)


def install_group_checkpoint(model, *, group_size=4, inner_checkpoints=True,
                             first_layer=0, last_layer=None, invocation=None):
    """Replace one model instance's forward with two- or four-layer checkpoints.

    `inner_checkpoints=True` preserves the trainer's per-layer checkpoints.
    The explicit second variant disables them only for grouped layers.
    """
    if last_layer is None:
        last_layer = model.config.num_hidden_layers
    span = last_layer - first_layer
    if (group_size not in (2, 4) or first_layer < 0 or last_layer > len(model.layers)
            or span < group_size or span % group_size):
        raise ValueError("Checkpoint range must contain complete two- or four-layer groups")
    if model.config.hidden_size_per_layer_input:
        raise ValueError("Per-layer inputs require a separate proof")
    if model.config.num_kv_shared_layers:
        raise ValueError("Shared KV state crossing checkpoint groups requires a separate proof")
    group = list(model.layers[first_layer:last_layer])
    if not all(layer.gradient_checkpointing for layer in group):
        raise ValueError("Enable the original per-layer checkpoints before installing the group")
    if not inner_checkpoints:
        for layer in group:
            layer.gradient_checkpointing = False

    def grouped_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                        past_key_values=None, inputs_embeds=None, per_layer_inputs=None,
                        use_cache=False, **kwargs):
        if not self.training or use_cache or past_key_values is not None:
            raise ValueError("Group checkpoint proof requires training and no cache")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if per_layer_inputs is not None:
            raise ValueError("Per-layer inputs require a separate proof")
        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            import torch
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            mask_args = dict(config=self.config, inputs_embeds=inputs_embeds,
                             attention_mask=attention_mask, past_key_values=None,
                             position_ids=position_ids)
            masks = {
                "full_attention": create_causal_mask(**mask_args),
                "sliding_attention": create_sliding_window_causal_mask(**mask_args),
            }
        embeddings = {kind: self.rotary_emb(inputs_embeds, position_ids, kind)
                      for kind in self.unique_layer_types}
        shared_kv_states = {}

        def run_layer(index, hidden):
            kind = self.config.layer_types[index]
            return self.layers[index](
                hidden, None, shared_kv_states=shared_kv_states,
                position_embeddings=embeddings[kind], attention_mask=masks[kind],
                position_ids=position_ids, past_key_values=None, **kwargs)

        def run_group(hidden, *, start):
            if invocation is not None:
                invocation("group")
            for index in range(start, start + group_size):
                hidden = run_layer(index, hidden)
            return hidden

        hidden = inputs_embeds
        for index in range(len(self.layers)):
            if first_layer <= index < last_layer:
                if (index - first_layer) % group_size == 0:
                    hidden = checkpoint(partial(run_group, start=index), hidden,
                                        use_reentrant=False)
            else:
                hidden = run_layer(index, hidden)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=None)

    model.forward = MethodType(grouped_forward, model)
    return model
