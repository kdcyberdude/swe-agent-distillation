"""Observe exact adjoint support in the twenty shared-KV decoder layers."""
from contextlib import contextmanager
from functools import wraps
import json


ROLES = ('input', 'output', 'MLP_output')


def support_bounds(example):
    tokens = len(example['input_ids'])
    start = example['loss_start']
    assert 1 <= start < tokens
    # selected_logprobs uses hidden[action_positions - 1].
    return tokens, start - 1, tokens - 1


class Monitor:
    def __init__(self, torch, example):
        self.torch = torch
        self.tokens, self.start, self.stop = support_bounds(example)
        self.expected = {(i, role) for i in range(15, 35) for role in ROLES} | {(14, 'input')}
        self.armed = set()
        self.records = {}
        self.handles = []
        self.retired = False

    def watch(self, index, role, value):
        key = (index, role)
        if key in self.armed:
            return
        assert key in self.expected
        assert value.ndim == 3 and value.shape[:2] == (1, self.tokens) and value.requires_grad
        self.armed.add(key)

        def record(incoming):
            assert key not in self.records
            prefix = incoming[:, :self.start]
            tail = incoming[:, self.stop:]
            active = incoming[:, self.start:self.stop]
            self.records[key] = dict(
                shape=list(incoming.shape), dtype=str(incoming.dtype),
                inactive_nonzeros=int((prefix.count_nonzero() + tail.count_nonzero()).item()),
                active_nonzeros=int(active.count_nonzero().item()),
                nonfinite=int((~self.torch.isfinite(incoming)).count_nonzero().item()))
            if set(self.records) == self.expected:
                self.close()
            return None

        self.handles.append(value.register_hook(record))

    def attach(self, layer, index):
        def before(module, args, kwargs):
            value = args[0] if args else kwargs['hidden_states']
            self.watch(index, 'input', value)

        self.handles.append(layer.register_forward_pre_hook(before, with_kwargs=True))
        if index == 14:
            return

        def after(module, args, output):
            self.watch(index, 'output', output)

        def mlp(module, args, output):
            self.watch(index, 'MLP_output', output)

        self.handles.extend((layer.register_forward_hook(after), layer.mlp.register_forward_hook(mlp)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.retired = True

    def receipt(self):
        complete = set(self.records) == self.expected
        passed = complete and all(row['nonfinite'] == 0 and (index == 14 or row['inactive_nonzeros'] == 0)
                                  for (index, _), row in self.records.items())
        return dict(passed=passed, complete=complete, hooks_retired=self.retired,
                    tokens=self.tokens, hidden_support=[self.start, self.stop],
                    target_count=self.stop-self.start,
                    records={f'{i}.{role}': row for (i, role), row in sorted(self.records.items())},
                    scope='First native warm backward, every coordinate; no arithmetic or saved-tensor changes. '
                          'Layer14 input is an observed control, not required to have sparse support.')


@contextmanager
def binding(torch, gemma, *, output, rank, example):
    cls = gemma.Gemma4TextDecoderLayer
    original = cls.__init__
    monitor = Monitor(torch, example)

    @wraps(original)
    def initialize(layer, config, layer_idx):
        original(layer, config, layer_idx)
        assert config.num_hidden_layers == 35 and config.num_kv_shared_layers == 20
        assert config.hidden_size == 1536 and not layer.enable_moe_block
        if layer_idx >= 14:
            assert layer.self_attn.is_kv_shared_layer == (layer_idx >= 15)
            monitor.attach(layer, layer_idx)

    cls.__init__ = initialize
    try:
        yield monitor
    finally:
        assert cls.__init__ is initialize
        cls.__init__ = original
        monitor.close()
        report = monitor.receipt()
        report.update(rank=rank, restored=True)
        (output/f'rank{rank}.late-support.json').write_text(json.dumps(report, indent=2)+'\n')
