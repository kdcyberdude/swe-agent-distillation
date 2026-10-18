"""Original operation, single NVTX selection and bounded hardware diagnostics."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.training_perf import small_sft_forward_ncu_probe as probe
from benchmarks.training_perf import small_sft_forward_ncu_run as runner


def test_exact_native_call_and_warm_bytes(monkeypatch):
    calls,scopes,syncs = [],[],[]

    @contextmanager
    def region(name):
        scopes.append(name)
        yield
    def forward(t,q,k,v,**kwargs):
        calls.append((q,k,v,kwargs))
        return q.clone(),torch.zeros((1,8,q.shape[1]),dtype=torch.float32)
    monkeypatch.setattr(probe.current,'native',lambda:SimpleNamespace(forward=forward))
    proxy = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:syncs.append(True),nvtx=SimpleNamespace(range=region)),
                            equal=torch.equal,uint8=torch.uint8)
    q = torch.zeros((1,7,8,512),dtype=torch.bfloat16)
    k = torch.zeros((1,7,1,512),dtype=torch.bfloat16).expand_as(q)
    y,lse = probe.measured(proxy,q,k,k)
    assert torch.equal(y,q) and lse.shape == (1,8,7)
    assert len(calls) == len(syncs) == 2 and scopes == ['small_sft_global_forward']
    assert all(a is q and b is c is k and kw == dict(tile=64,columns=64,warps=8) for a,b,c,kw in calls)
    assert not torch.cuda.is_initialized()


def test_command_selects_one_original_kernel_without_board_mutations():
    args = runner.command(Path('/repo'),Path('/capture'),Path('/out'))
    assert args[args.index('--clock-control')+1] == args[args.index('--cache-control')+1] == 'none'
    assert args[args.index('--replay-mode')+1] == 'kernel'
    assert args[args.index('--nvtx-include')+1] == 'small_sft_global_forward/'
    assert args[args.index('--launch-count')+1] == '1'
    assert set(args[i+1] for i,a in enumerate(args) if a == '--section') == set(runner.SECTIONS)
    assert '--kill' not in args and '--force-overwrite' not in args
    assert args[-5:] == ['/repo/benchmarks/training_perf/small_sft_forward_ncu_probe.py',
                        '--capture','/capture','--output','/out/probe']
