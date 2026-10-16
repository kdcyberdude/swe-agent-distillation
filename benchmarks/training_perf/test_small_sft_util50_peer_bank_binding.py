"""Exchange transport is independently gated; its checkpoint composition must also restore exactly."""
from types import SimpleNamespace
import pytest
import torch.distributed as dist
from benchmarks.training_perf import test_small_sft_util50_tiled as composition
from benchmarks.training_perf.test_small_sft_util50_mlp import load as original_load, CPUKernel


@pytest.mark.parametrize('provider',['small_sft_util50_peer_bank_binding.py'])
@pytest.mark.parametrize('cap,chunk',[((8,9),2048),((12,0),16384)])
def test_peer_binding_uses_original_checkpoint_and_linear_hooks(monkeypatch,cap,chunk,provider):
    fast=original_load('small_sft_util50_bf16_lean_epilogues.py');fast.gate._kernel=CPUKernel()
    binding=original_load(provider);native_load=binding.load
    class Echo:
        def __init__(self,*args):self.forward_count=self.backward_count=0
        def forward(self,module,x,run):self.forward_count+=1;return run(module,x)
        def backward(self,module,x,g,run):self.backward_count+=1;return run(module,x,g)
        def receipt(self):
            assert self.forward_count==self.backward_count==2
            return dict(bytes=0,forwards=self.forward_count,backwards=self.backward_count)
    def selected(path,name):
        if path.name=='small_sft_util50_bf16_lean_epilogues.py':return fast
        if path.name in ('small_sft_util50_peer_mlp.py','small_sft_util50_peer_remote_first.py','small_sft_util50_peer_bank.py'):return SimpleNamespace(PeerMLP=Echo)
        return native_load(path,name)
    monkeypatch.setattr(binding,'load',selected)
    monkeypatch.setattr(composition,'load',lambda name:fast if name=='small_sft_util50_bf16_epilogues.py' else binding)
    monkeypatch.setattr(dist,'is_initialized',lambda:True);monkeypatch.setattr(dist,'get_world_size',lambda:6)
    monkeypatch.setattr(dist,'get_rank',lambda:2 if cap[0]==8 else 0)
    composition.test_ragged_measured_chunks_preserve_hooks_gradients_and_restore(monkeypatch,cap,chunk)
