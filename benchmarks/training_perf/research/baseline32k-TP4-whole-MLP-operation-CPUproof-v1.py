"""CPU proof of whole-MLP chain rule, sharding, timing boundary and failure phase."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run():
    path = HERE/'baseline32k-TP4-whole-MLP-operation-worker-v1.py'
    worker = load(path)
    original = load(HERE/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py')
    checks = []
    assert json.loads(subprocess.check_output([sys.executable, '-B', str(path)], text=True)) == dict(default_off=True, framework_GPU_Docker_queue_calls=0)
    checks.append('Default-off worker starts no framework/GPU/Docker/queue activity.')
    # Research->training_perf->benchmarks, then the retained metadata path.
    config = HERE.parents[1]/'results/training_perf/unsloth-large-QAT-model-metadata-v2/config.json'
    site = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages')
    assert worker.config_gate(config, site)['activation'] == 'gelu_pytorch_tanh'
    checks.append('Exact QAT config, model source and activation source prove GELU-tanh, H5376/I21504/no double-wide layers.')
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    generator = torch.Generator().manual_seed(9302)
    X = torch.randn((3, 128), generator=generator)/4
    W = {name: torch.randn(shape, generator=generator)/16 for name, shape in [('g', (512, 128)), ('u', (512, 128)), ('d', (128, 512))]}
    P = {name: torch.randn(shape, generator=generator)/32 for name, shape in [('Ag', (32, 128)), ('Bg', (512, 32)), ('Au', (32, 128)), ('Bu', (512, 32)), ('Ad', (32, 512)), ('Bd', (128, 32))]}
    G = torch.randn((3, 128), generator=generator)/8
    full = {name: (lambda x, w=w: x@w.t()) for name, w in W.items()}
    x, parameters = worker.prepare(P, X, 0, 'native')
    output = worker.mlp_forward(torch, original, full, x, parameters, {})
    gradients = torch.autograd.grad(output, (x, *[parameters[name] for name in worker.PARAMS]), G)
    actual = dict(Y=output, **dict(zip(('dX', *['d'+name for name in worker.PARAMS]), gradients)))
    reference = worker.analytic_reference(torch, X, W, P, G)
    for key in reference:
        relative = float((torch.linalg.vector_norm(actual[key]-reference[key])/torch.linalg.vector_norm(reference[key]).clamp_min(1e-30)).item())
        assert relative < 1e-5, (key, relative)
        checks.append('Independent analytic FP32 GELU chain rule matches CPU autograd for '+key)
    values = torch.tensor([-10., -3., -1., 0., 1., 3., 10.], requires_grad=True)
    t = torch.tanh(math.sqrt(2/math.pi)*(values+.044715*values.pow(3)))
    derivative = .5*(1+t)+.5*values*(1-t.square())*math.sqrt(2/math.pi)*(1+3*.044715*values.square())
    automatic = torch.autograd.grad(torch.nn.functional.gelu(values, approximate='tanh').sum(), values)[0]
    assert torch.allclose(derivative, automatic, atol=1e-6, rtol=1e-6)
    checks.append('Independent GELU derivative covers negative/positive saturation and zero.')

    trace = []
    class DummyEvent:
        def __init__(self, **kw): pass
        def record(self): trace.append('event')
        def elapsed_time(self, other): return 1.
    class Cuda:
        Event = DummyEvent
        def synchronize(self): trace.append('sync')
        def reset_peak_memory_stats(self): pass
        def memory_allocated(self): return 1
        def max_memory_allocated(self): return 2
        def max_memory_reserved(self): return 3
    class TorchFacade:
        cuda = Cuda()
        def __getattr__(self, name): return getattr(torch, name)
    class Dist:
        def __init__(self, own, totals): self.own = own; self.totals = totals; self.index = 0
        def barrier(self): trace.append('barrier')
        def all_reduce(self, tensor):
            assert tensor.dtype == self.own[self.index].dtype
            assert torch.equal(tensor, self.own[self.index])
            tensor.copy_(self.totals[self.index]); self.index += 1

    X, G = X.to(torch.bfloat16), G.to(torch.bfloat16)
    W = {name: w.to(torch.bfloat16) for name, w in W.items()}
    for zero in (False, True):
        p = {name: torch.zeros_like(value) if zero and name.startswith('B') else value for name, value in P.items()}
        pieces, prepared, locals_ = [], [], []
        for rank in range(4):
            lo, hi = rank*128, (rank+1)*128
            localw = {'g': W['g'][lo:hi], 'u': W['u'][lo:hi], 'd': W['d'][:, lo:hi]}
            local = {name: (lambda x, w=w: x@w.t()) for name, w in localw.items()}
            x, selected = worker.prepare(p, X, rank, 'TP')
            y = worker.mlp_forward(torch, original, local, x, selected, {})
            grad = torch.autograd.grad(y, (x, *[selected[name] for name in worker.PARAMS]), G)
            pieces.append(dict(Y=y.detach(), **dict(zip(('dX', *['d'+name for name in worker.PARAMS]), grad))))
            prepared.append((x, selected)); locals_.append(local)
        own = [[v['Y'], v['dX'], torch.cat([v['d'+name].reshape(-1) for name in worker.REPLICATED])] for v in pieces]
        totals = [torch.stack([v[index] for v in own]).sum(0) for index in range(3)]
        outputs = []
        for rank in range(4):
            trace.clear(); d = Dist(own[rank], totals)
            result, timing = worker.step(TorchFacade(), d, original, locals_[rank], *prepared[rank], G, 'TP', {}, timed=True)
            assert d.index == 3 and trace[:3] == ['barrier', 'sync', 'event'] and timing['finite']
            assert result['Y'].shape == X.shape and result['dX'].shape == X.shape
            assert all(value.grad is None for value in prepared[rank][1].values())
            outputs.append(result)
        checks.append(f'zero_B={zero}: exactly one output SUM, one combined dX SUM, one FP32 replica bucket SUM; common start precedes timer.')
        complete = dict(outputs[0])
        for name in worker.OWNED:
            complete['d'+name] = torch.cat([v['d'+name] for v in outputs], dim=1 if name == 'Ad' else 0)
        reference = worker.analytic_reference(torch, X, W, p, G)
        for key, limit in worker.LIMITS.items():
            assert worker.metric(torch, complete[key], reference[key], limit)['passed'], key
        checks.append(f'zero_B={zero}: whole BF16 sharded CPU output/dX/all six LoRA gradients pass predeclared FP32 accuracy limits.')
        owned_norm = sum(v['d'+name].square().sum() for v in outputs for name in worker.OWNED)
        one_replica = sum(outputs[0]['d'+name].square().sum() for name in worker.REPLICATED)
        reconstructed = sum(complete['d'+name].square().sum() for name in worker.PARAMS)
        assert torch.allclose(owned_norm+one_replica, reconstructed, rtol=1e-6)
        checks.append(f'zero_B={zero}: logical norm counts owned gradients plus exactly one replica.')
        if zero:
            assert all(bool((complete['d'+name] == 0).all()) for name in ('Ag', 'Au', 'Ad'))
            assert all(bool((complete['d'+name] != 0).any()) for name in ('Bg', 'Bu', 'Bd'))
            checks.append('Zero adapter B gives exact zero A gradients and nonzero B gradients for all three projections.')

    def fail(_): raise torch.OutOfMemoryError('CPU injected native up allocation')
    modules = {'g': lambda x: x.new_zeros((x.shape[0], 512)), 'u': fail, 'd': lambda x: x.new_zeros((x.shape[0], 128))}
    outcome = worker.benchmark(TorchFacade(), None, original, modules, P, X, G, 1, 'native', time.monotonic()+10)
    assert not outcome['capacity_passed'] and outcome['failure_phase'] == 'forward_up' and outcome['samples'] == []
    checks.append('Native allocation failure retains exact forward_up phase and no fabricated timing.')
    assert not worker.metric(torch, torch.ones(8), torch.zeros(8), .02)['passed']
    assert not worker.metric(torch, torch.ones(8)*float('nan'), torch.ones(8), .02)['passed']
    checks.append('Numerical qualification rejects wrong zero-reference and nonfinite outputs.')
    assert not torch.cuda.is_initialized()
    output = dict(schema=1, passed=True, CPU_only=True, CUDA_initialized=False, checks=checks, count=len(checks),
                  worker_sha256=worker.sha(path), proof_source_sha256=worker.sha(__file__),
                  scope='New GELU chain rule and whole-block collective/timing semantics only; no GPU or full-model qualification.')
    target = HERE/'baseline32k-TP4-whole-MLP-operation-CPUproof-v1.json'
    with target.open('x') as stream: json.dump(output, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(passed=True, count=len(checks), path=str(target))))


if __name__ == '__main__': run()
