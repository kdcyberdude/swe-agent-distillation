"""Stream identical forward tiles into one buffer; retain reviewed backward5."""
import torch
import gemma_tiled_efficient_training_v5 as previous

NAME = 'gemma_tiled_efficient_training_v6'
TrainingMask, training_mask = previous.TrainingMask, previous.training_mask
QUERY_CHUNK = previous.QUERY_CHUNK


class _StreamedBackward(previous._GroupedBackward):
    @staticmethod
    def forward(ctx, query, key, value, module, mask, dropout, scaling, is_causal, position_bias, kwargs):
        # Same guards as attention2/attention1; all computation uses attention4.
        if query.dtype not in (torch.float32, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError('This candidate requires matching FP32 or BF16 Q/K/V')
        if (dropout != 0 or position_bias is not None or kwargs.get('output_attentions', False)
                or is_causal is False or not module.is_causal):
            raise ValueError('This candidate requires zero-dropout causal text attention')
        window = module.sliding_window
        if (not isinstance(mask, TrainingMask) or mask.window != window
                or query.shape[0] != 1 or query.shape[2] != mask.length
                or key.shape[2] != mask.length or key.shape != value.shape
                or query.shape[1] != key.shape[1] * module.num_key_value_groups):
            raise ValueError('Training mask or Gemma Q/K/V geometry differs')
        ctx.save_for_backward(query, key, value)
        ctx.window, ctx.scaling = window, scaling
        result = torch.empty((query.shape[0], query.shape[2], query.shape[1], query.shape[3]),
            dtype=query.dtype, device=query.device)
        fp_key, fp_value = key.float(), value.float()
        for start in range(0, query.shape[2], QUERY_CHUNK):
            end = min(start + QUERY_CHUNK, query.shape[2])
            k_start = 0 if window is None else max(0, start-window+1)
            tile = previous.prior._attend(query[:, :, start:end], fp_key[:, :, k_start:end],
                fp_value[:, :, k_start:end], start, k_start, window, scaling)
            result[:, start:end].copy_(tile.transpose(1, 2))
            del tile
        return result


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    return _StreamedBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
