"""Passive module-boundary snapshots for a common retained learner input."""
from contextlib import contextmanager
from functools import partial
import inspect
import os


@contextmanager
def record(model, torch, output, result, ids):
    from safetensors.torch import save_file
    text = model.get_base_model().model.language_model
    values, handles = {}, []
    modules = dict(text.named_modules())
    selected = {'embed_tokens', 'norm'} | {f'layers.{i}' for i in range(len(text.layers))}
    selected |= {name for name in modules if name.startswith('layers.0.') and
        (name.endswith('norm') or name in ('layers.0.self_attn', 'layers.0.mlp'))}
    def capture(name):
        def hook(module, args, value):
            value = value[0] if isinstance(value, tuple) else value
            if name not in values and isinstance(value, torch.Tensor):
                values[name] = value.detach().clone()
        return hook
    def implementation(module):
        function = inspect.unwrap(module.forward)
        while isinstance(function, partial):
            function = function.func
        return dict(module=getattr(function, '__module__', type(function).__module__),
            function=getattr(function, '__qualname__', type(function).__qualname__))
    config = getattr(model, 'peft_config', {}).get('default')
    result['forward_trace_metadata'] = dict(
        forced_float32=os.environ.get('UNSLOTH_FORCE_FLOAT32'),
        attention_implementation=getattr(text.config, '_attn_implementation', None),
        embedding_scale=float(text.embed_tokens.embed_scale),
        implementations={name: implementation(modules[name]) for name in selected & modules.keys()},
        adapter={key:getattr(config, key) for key in
            ('r', 'lora_alpha', 'lora_dropout', 'use_rslora', 'use_dora', 'bias', 'fan_in_fan_out')} if config else None)
    for name in sorted(selected & modules.keys()):
        handles.append(modules[name].register_forward_hook(capture(name)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
    positions = ids.unique().to(text.embed_tokens.weight.device)
    values['embedding_weight_rows'] = text.embed_tokens.weight[positions].detach().clone()
    for name in selected & modules.keys():
        weight = getattr(modules[name], 'weight', None)
        if weight is not None and weight.ndim == 1:
            values['weight.'+name] = weight.detach().clone()
    save_file({name:value.cpu().contiguous() for name,value in values.items()}, str(output/'forward-trace.safetensors'))
