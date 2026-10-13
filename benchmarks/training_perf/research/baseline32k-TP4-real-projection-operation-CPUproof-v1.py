"""CPU-only semantic checks for the new shape/timing path, without CUDA initialization."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    worker_path = HERE/'baseline32k-TP4-real-projection-operation-worker-v1.py'
    worker = load(worker_path)
    original = load(HERE/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py')
    checks = []
    default = subprocess.check_output([sys.executable, '-B', str(worker_path)], text=True)
    assert json.loads(default) == dict(default_off=True, framework_GPU_Docker_queue_calls=0)
    checks.append('Default-off worker imports no framework and requests no GPU/Docker/queue work.')
    for style, O, I in worker.PROJECTIONS:
        for M in (17, 8192, 62976):
            m = worker.memory_contract(M, O, I, style)
            assert m['local_BF16_X_bytes'] == m['local_BF16_Y_bytes'] == 2*M*5376
            assert m['required_activation_SUM_payload_bytes'] == 2*M*5376
            assert m['required_FP32_LoRA_SUM_payload_bytes'] == 4*32*5376
            assert (O//4 if style == 'column' else O) % 8 == 0
            assert (I if style == 'column' else I//4) % 128 == 0
            checks.append(f'{style} M{M}: actual local5376x5376 TinyGEMM layout and payload accounting.')
    assert 2*62976*5376 == 677117952
    checks.append('Full B2x31488 hidden BF16 payload is exactly677117952 bytes.')
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    values = torch.tensor([[1., -2.], [0., 4.]])
    metric = worker.screen(torch, values, values, values.abs(), .005, 21504)
    assert metric['passed'] and metric['FP32_reduction_terms'] == 21504
    checks.append('Actual-shape screen accepts exact reference and uses the21504 reduction envelope.')
    assert not worker.screen(torch, values+1., values, values.abs(), .005, 21504)['passed']
    checks.append('Actual-shape relative error screen rejects wrong arithmetic.')
    assert not worker.screen(torch, values*float('nan'), values, values.abs(), .005, 21504)['passed']
    checks.append('Actual-shape screen rejects nonfinite output.')

    # Verify the newly timed path with CPU BF16 linears and explicit expected SUMs.
    # The CUDA facade supplies clocks only; all arithmetic/autograd is real CPU torch.
    class DummyEvent:
        def __init__(self, **kw): pass
        def record(self): pass
        def elapsed_time(self, other): return 1.
    class Cuda:
        Event = DummyEvent
        def synchronize(self): pass
        def reset_peak_memory_stats(self): pass
        def memory_allocated(self): return 1
        def max_memory_allocated(self): return 2
        def max_memory_reserved(self): return 3
    class TorchFacade:
        cuda = Cuda()
        def __getattr__(self, name): return getattr(torch, name)
    class Dist:
        def __init__(self, sums): self.sums = list(sums); self.index = 0
        def all_reduce(self, tensor):
            target = self.sums[self.index]
            assert tensor.dtype == target.dtype and tensor.shape == target.shape
            tensor.copy_(target); self.index += 1
    generator = torch.Generator().manual_seed(7213)
    X = torch.randn((3, 128), generator=generator).to(torch.bfloat16)
    W = torch.randn((32, 128), generator=generator).to(torch.bfloat16)
    A = torch.randn((32, 128), generator=generator)/32
    B = torch.randn((32, 32), generator=generator)/32
    G = torch.randn((3, 32), generator=generator).to(torch.bfloat16)
    for style in ('column', 'row'):
        partials, prepared, modules = [], [], []
        for rank in range(4):
            inputs, incoming = worker.prepare(torch, original, rank, style, X, A, B, G)
            lo, hi = original.boundaries(32, 128, style)[rank]
            weight = W[lo:hi] if style == 'column' else W[:, lo:hi]
            module = lambda x, weight=weight: x@weight.t()
            output = original.ordinary_peft(module, *inputs)
            gradients = torch.autograd.grad(output, inputs, incoming)
            partials.append((output.detach(), *gradients))
            prepared.append((inputs, incoming)); modules.append(module)
        for rank in range(4):
            if style == 'column':
                sums = [torch.stack([p[1] for p in partials]).sum(0), torch.stack([p[2] for p in partials]).sum(0)]
            else:
                sums = [torch.stack([p[0] for p in partials]).sum(0), torch.stack([p[3] for p in partials]).sum(0)]
            dist = Dist(sums)
            result = worker.timed_step(TorchFacade(), dist, original, modules[rank], style, *prepared[rank])
            assert dist.index == 2 and result['finite'] and result['peak_allocated_bytes'] == 2
            assert all(t.grad is None for t in prepared[rank][0])
            checks.append(f'{style} rank{rank}: timed real CPU autograd requests exactly the two required BF16/FP32 SUMs; no gather/no DP division/no accumulated gradients.')

    # Exercise receipt qualification, including native full-M capacity outcome.
    template_metric = dict(passed=True, finite=True, relative_L2=.001, coordinate_outliers=0, max_normalized_error=.1)
    ranks = []
    for rank in range(4):
        r = dict(rank=rank, closed=True, passed=True, boot_id='test', physical_GPUs=worker.PHYSICAL,
                 UUIDs=worker.UUIDS, worker_sha256=worker.sha(worker_path), actual_UUID=worker.UUIDS[rank],
                 SM=[12, 0] if rank == 3 else [8, 9], nccl_version=[2, 29, 7],
                 direct_before_payload=dict(all_rank_admitted=True), direct_after_payload=dict(all_rank_admitted=True),
                 direct_after_destroy=dict(passed=True, rank=rank), projections=[])
        for style, O, I in worker.PROJECTIONS:
            p = dict(style=style, O=O, I=I, numeric=[], timing=[])
            for zero in (False, True):
                results = {}
                for name in ('native', style):
                    results[name] = dict(passed=True, norm_relative_error=.001, zero_B_A_gradient_exact=True,
                                         B_gradient_nonzero=True, metrics={k: dict(template_metric, limit=v) for k, v in worker.TOLS[name].items()})
                p['numeric'].append(dict(M=17, zero_B=zero, results=results))
            for M in (8192, 62976):
                t = dict(capacity_passed=True, samples=[dict(finite=True, FW_CUDA_ms=1., FW_VJP_CUDA_ms=2., FW_VJP_host_ms=3., peak_allocated_bytes=100)]*3)
                n = (dict(capacity_passed=False, failure_class='native_full_projection_allocator_cap') if M == 62976 else t) if rank == 1 else None
                p['timing'].append(dict(M=M, TP=t, native=n))
            r['projections'].append(p)
        ranks.append(r)
    assert worker.assess_ranks(ranks, 'test')
    checks.append('Qualification permits explicitly retained native full-M allocator cap while TP full-M passes; no invented native time.')
    for name, edit in [
        ('wrong UUID', lambda r: r[0].update(actual_UUID=worker.UUIDS[3])),
        ('missing numeric gradient', lambda r: r[0]['projections'][0]['numeric'][0]['results']['column']['metrics'].pop('dA')),
        ('nonfinite timer', lambda r: r[0]['projections'][0]['timing'][0]['TP']['samples'][0].update(FW_CUDA_ms=float('nan'))),
        ('excess memory', lambda r: r[0]['projections'][0]['timing'][0]['TP']['samples'][0].update(peak_allocated_bytes=worker.TORCH_CAP+1)),
        ('TP failed', lambda r: r[0]['projections'][0]['timing'][1]['TP'].update(capacity_passed=False)),
        ('missing direct route', lambda r: r[0]['direct_after_payload'].update(all_rank_admitted=False)),
        ('native medium-M failure', lambda r: r[1]['projections'][0]['timing'][0]['native'].update(capacity_passed=False, failure_class='native_full_projection_allocator_cap')),
    ]:
        mutated = copy.deepcopy(ranks); edit(mutated)
        try: worker.assess_ranks(mutated, 'test')
        except (AssertionError, KeyError): checks.append('Qualification rejects '+name)
        else: raise AssertionError('Accepted '+name)
    assert not torch.cuda.is_initialized()
    output = dict(schema=1, passed=True, CPU_only=True, CUDA_initialized=False, checks=checks,
                  count=len(checks), worker_sha256=worker.sha(worker_path), proof_source_sha256=worker.sha(__file__))
    target = HERE/'baseline32k-TP4-real-projection-operation-CPUproof-v1.json'
    with target.open('x') as stream: json.dump(output, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(passed=True, count=len(checks), path=str(target))))


if __name__ == '__main__': run()
