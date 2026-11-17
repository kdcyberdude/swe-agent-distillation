"""Experimental loss-only suffix queries in E4B's eighteen shared-KV layers.

Pass ``e4b_tail_query_start=query_start(labels, attention_mask)`` on each model
request. Native checkpointing captures that integer in its per-call kwargs.
Keep the returned report's enabled flag fixed through each forward/backward.
Prefix output rows are passthroughs: only masked suffix loss and its gradients
are equivalent, not unrequested prefix logits/hidden states. No precision flags
or installed attention implementations are changed.
"""
from contextlib import contextmanager
import inspect
import re
from types import MethodType

import torch


def query_start(labels, attention_mask=None):
    """Choose the first supervised prediction row; unsupported requests use zero."""
    if (not isinstance(labels, torch.Tensor) or labels.ndim != 2
            or labels.shape[0] != 1 or labels.dtype != torch.long):
        return 0
    if attention_mask is not None and (not isinstance(attention_mask, torch.Tensor)
            or attention_mask.shape != labels.shape
            or not bool(attention_mask.eq(1).all())):
        return 0
    supervised = labels[0].ne(-100)
    positions = supervised.nonzero().flatten()
    if not positions.numel():
        return 0
    first = int(positions[0])
    return first - 1 if first > 1 and bool(supervised[first:].all()) else 0


def _tail_arguments(hidden, per_layer_input, cut, layer_type, window, kwargs):
    length = hidden.shape[1]
    if (type(cut) is not int or not 0 < cut < length or hidden.ndim != 3 or hidden.shape[0] != 1
            or kwargs.get('past_key_values') is not None or 'cache_position' in kwargs
            or kwargs.get('output_attentions', False) or kwargs.get('output_hidden_states', False)):
        return None
    shared = kwargs.get('shared_kv_states')
    if shared is None or layer_type not in shared:
        return None
    pair = shared[layer_type]
    if len(pair) != 2 or any(t.ndim != 4 or t.shape[0] != 1 or t.shape[-2] != length for t in pair):
        return None
    positions = kwargs.get('position_ids')
    rotary = kwargs.get('position_embeddings')
    if positions is None or tuple(positions.shape) != (1, length):
        return None
    if (not isinstance(rotary, (tuple, list)) or len(rotary) != 2
            or any(t.ndim != 3 or tuple(t.shape[:2]) != (1, length) for t in rotary)):
        return None
    if per_layer_input is not None and tuple(per_layer_input.shape[:2]) != (1, length):
        return None
    mask = kwargs.get('attention_mask')
    if mask is not None:
        if (not isinstance(mask, torch.Tensor) or mask.layout != torch.strided or mask.ndim != 4
                or tuple(mask.shape[-2:]) != (length, length) or mask.shape[0] != 1
                or not (mask.dtype == torch.bool or mask.is_floating_point())):
            return None
        mask = mask[..., cut:, :]
    else:
        # SDPA itself does not enforce a module's sliding window without a mask.
        if window is not None:
            return None
        keys = torch.arange(length, device=hidden.device)[None, :]
        queries = torch.arange(cut, length, device=hidden.device)[:, None]
        mask = keys <= queries
        mask = mask[None, None]
    arguments = dict(kwargs, attention_mask=mask, is_causal=False,
                     position_ids=positions[:, cut:],
                     position_embeddings=tuple(t[:, cut:] for t in rotary))
    ple = None if per_layer_input is None else per_layer_input[:, cut:]
    return ple, arguments


def _wrap(original, layer_type, window, control, counts, supported):
    def forward(self, hidden_states, per_layer_input=None, *, e4b_tail_query_start=0, **kwargs):
        tail = (_tail_arguments(hidden_states, per_layer_input, e4b_tail_query_start,
                               layer_type, window, kwargs)
                if self.training and control['enabled'] and supported else None)
        cut = e4b_tail_query_start if tail is not None else 0
        # Engine task identity separates checkpoint replay from useful forward work.
        phase = 'replay' if torch._C._current_graph_task_id() != -1 else 'forward'
        batch, length = hidden_states.shape[:2]
        short = cut if window is None else min(cut, window)
        pairs = short * (short + 1) // 2 + (cut - short) * (window or 0)
        for name, amount in [('calls', 1), ('input_rows', batch * length),
                             ('pruned_rows', batch * cut), ('suffix_rows', batch * (length - cut)),
                             ('pruned_causal_pairs', batch * pairs)]:
            key = phase + '_' + name
            counts[key] = counts.get(key, 0) + amount
        if tail is None:
            return original(hidden_states, per_layer_input, **kwargs)
        ple, arguments = tail
        suffix = original(hidden_states[:, cut:], ple, **arguments)
        return torch.cat((hidden_states[:, :cut], suffix), dim=1)
    return forward


@contextmanager
def binding(model, *, enabled=False, control=None):
    """Bind decoder bodies after PEFT; preserve native hooks and checkpoint calls.

    The yielded dictionary is also the optional caller-supplied control. Toggle
    ``report['enabled']`` for same-model native/candidate comparisons. Counters
    include all calls but distinguish engine replay: only forward_pruned_rows
    can feed a useful-work ledger. Full shared K/V are never sliced or detached.
    """
    if enabled is not True:
        raise ValueError('Explicit experimental E4B tail-query admission required')
    report = {} if control is None else control
    report.setdefault('enabled', True)
    report.update(owners=[], layers={})
    modules = []
    for name, module in model.named_modules():
        match = re.search(r'(?:^|\.)language_model\.layers\.(\d+)$', name)
        if match and 24 <= int(match[1]) < 42:
            attention = module.self_attn
            if not attention.is_kv_shared_layer:
                raise ValueError('All selected E4B tail layers must share full K/V')
            modules.append((name, module, attention))
    if len(modules) != 18:
        raise ValueError('Expected E4B shared-KV decoder layers24 through41')
    installed = []
    try:
        for name, module, attention in modules:
            slot = ('_old_forward' if '_hf_hook' in module.__dict__ and '_old_forward' in module.__dict__
                    else '_unsloth_forward' if hasattr(module, '_unsloth_forward') else 'forward')
            original = getattr(module, slot)
            previous = module.__dict__.get(slot)
            owned = slot in module.__dict__
            counts = report['layers'].setdefault(name, {})
            implementation = getattr(getattr(attention, 'config', None), '_attn_implementation', 'sdpa')
            supported = implementation == 'sdpa' and not getattr(module, 'enable_moe_block', False)
            replacement = MethodType(_wrap(original, attention.layer_type, attention.sliding_window,
                                           report, counts, supported), module)
            report['owners'].append(dict(name=name, slot=slot,
                source=inspect.getsourcefile(inspect.unwrap(original))))
            installed.append((module, slot, previous, owned))
            setattr(module, slot, replacement)
        yield report
    finally:
        for module, slot, previous, owned in reversed(installed):
            if owned:
                setattr(module, slot, previous)
            else:
                module.__dict__.pop(slot, None)
