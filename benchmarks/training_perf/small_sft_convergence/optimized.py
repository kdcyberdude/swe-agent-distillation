"""Port the qualified small-SFT attention/cache operations to notebook LoRA."""
from contextlib import ExitStack
from functools import partial
import sys
from pathlib import Path


def plain_mask(torch, mask, length, window, device):
    if mask is None:
        return window >= length
    if tuple(mask.shape) != (1, 1, length, length):
        return False
    index = torch.arange(length, device=device)
    expected = ((index[:, None] >= index[None, :]) & (index[:, None]-index[None, :] < window))[None, None]
    if mask.dtype == torch.bool:
        return torch.equal(mask, expected)
    return bool((mask[expected] == 0).all()) and bool((mask[~expected] <= -1e4).all())


class Binding:
    def __init__(self, model, result, capture=None):
        import torch
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        # Docker uses the pinned source copies next to this file.
        import small_sft_bmm_attention
        import small_sft_flash_attention
        import small_sft_attention_cache23
        texts = [m for m in model.modules() if hasattr(m, 'layers') and len(m.layers) == 35
                 and type(m.layers[0]).__name__ == 'Gemma4TextDecoderLayer']
        if len(texts) != 1:
            raise ValueError('Expected one35-layer E2B text decoder')
        self.model = model
        self.text, self.stack, self.active, self.paused = texts[0], ExitStack(), False, True
        self.original = ALL_ATTENTION_FUNCTIONS['sdpa']
        self.registry = ALL_ATTENTION_FUNCTIONS
        self.cache_module = small_sft_attention_cache23
        self.stats = dict(local=0, global_=0, deferred=0, checkpoint_cache={},
            port='Native-primal global BMM backward, local FlashAttention and seven global checkpoint caches. '
                 'Notebook rank8 attention/MLP adapters, optimizer, loss and Unsloth norms retained. '
                 'The32K frozen-MLP chunk optimization does not apply to trainable notebook MLP adapters.')
        result['optimization'] = self.stats
        global_op = small_sft_bmm_attention.create(torch, enabled=True)
        self.captured = set()

        def attention(module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            if self.paused:
                return self.original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
            local = getattr(module, 'is_sliding', False)
            length = q.shape[2]
            if not (q.shape[0] == 1 and length == k.shape[2] and scaling == 1. and dropout == 0.
                    and q.dtype == torch.bfloat16 and plain_mask(torch, mask, length, 512 if local else length, q.device)):
                self.stats['deferred'] += 1
                return self.original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
            kind = 'local' if local else 'global'
            if local:
                if mask is None or mask.dtype != torch.bool:
                    i = torch.arange(length, device=q.device)
                    mask = ((i[:, None] >= i[None, :]) & (i[:, None]-i[None, :] < 512))[None, None]
                operation = small_sft_flash_attention.create(torch, mask=mask, enabled=True)
            else:
                operation = global_op
            self.stats['local' if local else 'global_'] += 1
            output = operation(q, k, v)
            if capture and kind not in self.captured and output.requires_grad:
                def save(incoming):
                    if kind not in self.captured and bool(incoming.abs().sum()):
                        from safetensors.torch import save_file
                        from protocol import sha, write
                        path = capture/(kind+'-attention.safetensors')
                        save_file({name: tensor.detach().cpu().contiguous() for name, tensor in
                            zip(('query', 'key', 'value', 'incoming'), (q, k, v, incoming))}, str(path))
                        write(capture/(kind+'-attention.json'), dict(sha256=sha(path), kind=kind,
                            sequence=length, allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                            allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                            allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
                        self.captured.add(kind)
                output.register_hook(save)
            return output, None
        self.attention = torch.compiler.disable(attention)

    def activate(self):
        if self.active:
            raise ValueError('Checkpoint cache already installed')
        import torch
        metadata = self.stats['checkpoint_cache']
        metadata.update(layers={}, max_output_bytes=2000*2**20, cached_output_bytes=0,
            peak_cached_output_bytes=0, saved_output_bytes_total=0,
            cached_forward_calls=0, reused_forward_calls=0)
        from unsloth_zoo.temporary_patches.gemma4 import (
            _gemma4_force_nonreentrant_checkpointing, _resolve_pristine_checkpoint)
        import torch.utils.checkpoint as checkpoint_module
        # The pinned Unsloth runtime performs this shared-KV correction on each
        # original forward. Apply it before installing the same selective cache.
        _gemma4_force_nonreentrant_checkpointing(self.model)
        pristine = _resolve_pristine_checkpoint(checkpoint_module)
        selected = [(i,layer) for i,layer in enumerate(self.text.layers) if not layer.self_attn.is_sliding]
        if len(selected) != 7:
            raise ValueError('Expected seven global attention layers')
        for index,layer in selected:
            original = layer._gradient_checkpointing_func
            if (not layer.gradient_checkpointing or not isinstance(original,partial)
                    or original.func is not pristine or original.args
                    or original.keywords.get('use_reentrant') is not False
                    or 'context_fn' in original.keywords):
                raise ValueError('Original shared-KV nonreentrant checkpoint required')
            stats = dict(cached_forward_calls=0,reused_forward_calls=0)
            metadata['layers'][str(index)] = stats
            replacement = partial(original,context_fn=self.cache_module._context_factory(torch,metadata,stats))
            self.stack.callback(setattr, layer, '_gradient_checkpointing_func', original)
            layer._gradient_checkpointing_func = replacement
        metadata['selected_layer_indices'] = [i for i,_ in selected]
        self.active = True
        self.resume()

    def pause(self):
        if self.stats['checkpoint_cache'].get('cached_output_bytes', 0):
            raise ValueError('Unreplayed cached graph at evaluation boundary')
        self.registry['sdpa'] = self.original
        self.paused = True

    def resume(self):
        self.registry['sdpa'] = self.attention
        self.paused = False

    def close(self):
        self.pause()
        self.stack.close()
        self.stats['restored'] = True


def install(model, result, capture=None):
    return Binding(model, result, capture)
