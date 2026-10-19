"""Store only supervised rows of late frozen-MLP checkpoint replay outputs."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import FunctionType

from torch.utils._python_dispatch import _disable_current_modes

import small_sft_compressed_mlp_scratch_cache as current
from small_sft_late_support import support_bounds


class Outputs(dict):
    def __init__(self, torch, layers, example):
        super().__init__()
        self.torch, self.layers = torch, layers
        self.tokens, self.start, self.stop = support_bounds(example)
        self.stats = dict(bytes=0, peak_bytes=0, logical_bytes=0, peak_logical_bytes=0,
                          saved=0, reused=0, layers=[])

    def __setitem__(self, module, value):
        assert module not in self
        if self.layers[module] < 15:
            return super().__setitem__(module, value)
        assert value.ndim == 3 and value.shape[:2] == (1, self.tokens)
        # Payload management must not enter the selective checkpoint op stream:
        # storing clones happens in forward, restoring zeros happens in replay.
        with _disable_current_modes():
            rows = value[:, self.start:self.stop].detach().clone()
        # Clone owns only selected rows; no full-tensor reference or view remains.
        assert rows.untyped_storage().nbytes() == rows.numel()*rows.element_size()
        logical = value.numel()*value.element_size()
        size = rows.numel()*rows.element_size()
        super().__setitem__(module, (rows, tuple(value.shape), rows._version, logical, size))
        stats = self.stats
        stats['bytes'] += size
        stats['logical_bytes'] += logical
        stats['peak_bytes'] = max(stats['peak_bytes'], stats['bytes'])
        stats['peak_logical_bytes'] = max(stats['peak_logical_bytes'], stats['logical_bytes'])
        stats['saved'] += 1
        if self.layers[module] not in stats['layers']:
            stats['layers'].append(self.layers[module])

    def pop(self, module):
        value = super().pop(module)
        if self.layers[module] < 15:
            return value
        rows, shape, version, logical, size = value
        assert rows._version == version, 'Packed replay output mutated'
        with _disable_current_modes():
            result = self.torch.zeros(shape, device=rows.device, dtype=rows.dtype)
            result[:, self.start:self.stop].copy_(rows)
        self.stats['bytes'] -= size
        self.stats['logical_bytes'] -= logical
        self.stats['reused'] += 1
        return result


def parent_binding(parent):
    fn = current.binding.__wrapped__
    return contextmanager(FunctionType(fn.__code__, {**fn.__globals__, 'build': lambda: parent}))


@contextmanager
def binding(torch, gemma, **kwargs):
    assert kwargs.get('resident') is True
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    fixture = Path(__file__).parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    example = json.loads(fixture.read_text())['examples'][rank]
    parent = current.build()
    with parent_binding(parent)(torch, gemma, **kwargs) as state:
        assert state['outputs'] == {}
        outputs = Outputs(torch, parent.schedule_layers, example)
        state['outputs'] = outputs
        state['late_sparse_outputs'] = outputs.stats
        yield state
        assert not outputs and outputs.stats['bytes'] == outputs.stats['logical_bytes'] == 0
        assert outputs.stats['saved'] == outputs.stats['reused']
        assert sorted(outputs.stats['layers']) == list(range(15, 35))
