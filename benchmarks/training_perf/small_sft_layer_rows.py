"""Test more peer MLP work around global attention, less at other layers.

The forward and backward partition of each layer is identical. All narrow
contexts fit the original cache quotas, including a full 32768-token document.
"""
from contextlib import contextmanager
from types import FunctionType

try:
    from . import small_sft_selective_schedule as current
except ImportError:
    import small_sft_selective_schedule as current


def peer_rows(module, layer):
    kinds = module.config.layer_types
    return 16384 if (kinds[layer] == 'full_attention' or
                     layer+1 < len(kinds) and kinds[layer+1] == 'full_attention') else 8192


def build():
    parent = current.build()
    original_load = parent.load

    def selected(path, name):
        bank = original_load(path, name)
        if path.name != 'small_sft_util50_bank12_binding.py':
            return bank
        previous = bank.original_load

        def bank_load(path, name):
            core = previous(path, name)
            if path.name != 'small_sft_util50_peer_bank.py':
                return core
            original = core.PeerMLP

            class LayerRows(original):
                def __init__(self, *args):
                    super().__init__(*args)
                    self.workspaces, self.outbounds = {}, {}
                    self.row_calls = {'forward': [], 'backward': []}

                def select_rows(self, module, direction):
                    layer = parent.schedule_layers[module]
                    self.rows = peer_rows(module, layer)
                    self.row_calls[direction].append([layer, self.rows])

                def forward(self, module, x, run):
                    self.select_rows(module, 'forward')
                    return super().forward(module, x, run)

                def backward(self, module, x, incoming, run):
                    self.select_rows(module, 'backward')
                    return super().backward(module, x, incoming, run)

                def buffer(self, x):
                    if self.receiving is not None:
                        return super().buffer(x)
                    self.workspace = self.workspaces.get(self.rows)
                    result = super().buffer(x)
                    self.workspaces[self.rows] = result
                    return result

                def send(self, tensor):
                    self.outbound = self.outbounds.get(self.rows)
                    result = super().send(tensor)
                    self.outbounds[self.rows] = self.outbound
                    return result

                def receipt(self):
                    result = super().receipt()
                    assert len(self.workspaces) <= 2 and len(self.outbounds) <= 2
                    result.update(row_calls=self.row_calls,
                        rows_scope='Last invocation; row_calls retains each exact layer partition.',
                        workspace_bytes=sum(t.numel()*t.element_size() for t in self.workspaces.values()),
                        outbound_bytes=sum(t.numel()*t.element_size() for t in self.outbounds.values()),
                        workspace_rows=sorted(self.workspaces), outbound_rows=sorted(self.outbounds),
                        scope=result['scope']+' Per-layer R16384 at global attention and its preceding layer, R8192 elsewhere; same partition in both directions.')
                    return result
            core.PeerMLP = LayerRows
            return core
        bank.original_load = bank_load
        return bank
    parent.load = selected
    return parent


# Retain the existing constructor ownership/weak identity and finally logic.
binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
                                     {**vars(current), 'build': build}))
