"""Reuse NCCL receive storage across layers/updates; retain exact per-layer peer inputs."""
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('small_sft_util50_peer_remote_first.py')
spec=importlib.util.spec_from_file_location('peer_bank_parent',p)
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)


class PeerMLP(parent.PeerMLP):
    def __init__(self,*args):
        super().__init__(*args)
        self.banks={};self.workspace=None;self.outbound=None;self.receiving=None

    def send(self,tensor):
        if self.outbound is None:self.outbound=self.torch.empty_like(tensor,memory_format=self.torch.contiguous_format)
        assert self.outbound.shape==tensor.shape and self.outbound.dtype==tensor.dtype and self.outbound.device==tensor.device
        # NCCL records only this persistent buffer on its stream, rather than
        # extending the lifetime of the full document activation/gradient view.
        self.outbound.copy_(tensor.detach())
        return self.dist.isend(self.outbound,dst=self.partner,group=self.group),self.outbound

    def buffer(self,x):
        if self.receiving is not None:
            if self.receiving not in self.banks:
                self.banks[self.receiving]=super().buffer(x)
                assert len(self.banks)<=35 and sum(t.numel()*t.element_size()for t in self.banks.values())<=2*2**30
            result=self.banks[self.receiving]
        else:
            if self.workspace is None:self.workspace=super().buffer(x)
            result=self.workspace
        assert result.shape==(1,self.rows,x.shape[-1]) and result.dtype==x.dtype and result.device==x.device
        return result

    def forward(self,module,x,run):
        assert self.receiving is None
        if not self.source:self.receiving=module
        try:return super().forward(module,x,run)
        finally:self.receiving=None

    def receipt(self):
        result=super().receipt()
        result.update(input_bank_count=len(self.banks),input_bank_bytes=sum(t.numel()*t.element_size()for t in self.banks.values()),
          workspace_bytes=0 if self.workspace is None else self.workspace.numel()*self.workspace.element_size(),
          outbound_bytes=0 if self.outbound is None else self.outbound.numel()*self.outbound.element_size(),
          storage_scope='Per-layer peer inputs persist across updates; one receive and one send workspace per rank. NCCL current-stream dependencies precede overwrite; output/input-gradient concatenations own their returned storage.')
        return result
