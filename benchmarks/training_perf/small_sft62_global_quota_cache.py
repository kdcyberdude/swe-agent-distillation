"""Move16384MLP rows at global-attention layers and12288 at the other layers."""
from contextlib import contextmanager
from types import FunctionType

import small_sft_compressed_mlp_scratch_cache as current


def transport(base,layers):
    class PeerMLP(base):
        def __init__(self,*args):
            super().__init__(*args)
            if self.rows!=12288:raise ValueError('Original resident-bank constructor required')
            self.send_workspaces = {};self.receive_workspaces = {}
            self.layer_rows = {};self.quota_calls = {'forward':{},'backward':{}}

        def select(self,module,direction):
            layer = layers[module]
            config = module.config
            if config.num_hidden_layers!=35 or len(config.layer_types)!=35:
                raise ValueError('Original35layer attention schedule required')
            rows = 16384 if config.layer_types[layer]=='full_attention' else 12288
            if self.layer_rows.setdefault(layer,rows)!=rows:
                raise ValueError('Forward/backward row assignment must remain identical')
            self.rows = rows
            counts = self.quota_calls[direction]
            counts[layer] = counts.get(layer,0)+1

        def forward(self,module,x,run):
            self.select(module,'forward')
            return super().forward(module,x,run)

        def backward(self,module,x,incoming,run):
            self.select(module,'backward')
            return super().backward(module,x,incoming,run)

        def send(self,tensor):
            self.outbound = self.send_workspaces.get(self.rows)
            result = super().send(tensor)
            self.send_workspaces[self.rows] = self.outbound
            return result

        def buffer(self,x):
            if self.receiving is None:
                self.workspace = self.receive_workspaces.get(self.rows)
            result = super().buffer(x)
            if self.receiving is None:self.receive_workspaces[self.rows] = self.workspace
            return result

        def receipt(self):
            result = super().receipt()
            result.update(layer_rows=self.layer_rows,quota_calls=self.quota_calls,
                send_workspace_total_bytes=sum(t.numel()*t.element_size() for t in self.send_workspaces.values()),
                receive_workspace_total_bytes=sum(t.numel()*t.element_size() for t in self.receive_workspaces.values()),
                quota_scope='Same full documents/weighted objective. Global-attention MLP layers move16384 rows; other layers12288. Both phases use identical per-layer row ownership. Every dense input-gradient product and original attention computation remains full sized.')
            return result
    return PeerMLP


def build():
    parent = current.build()
    native = parent.load
    def load(path,name):
        bank = native(path,name)
        if path.name=='small_sft_util50_bank12_binding.py':
            original_load = bank.original_load
            def selected(path,name):
                module = original_load(path,name)
                if path.name=='small_sft_util50_peer_bank.py':
                    module.PeerMLP = transport(module.PeerMLP,parent.schedule_layers)
                return module
            bank.original_load = selected
        return bank
    parent.load = load
    return parent


binding = contextmanager(FunctionType(current.binding.__wrapped__.__code__,
    {**current.binding.__wrapped__.__globals__,'build':build},name='binding'))
