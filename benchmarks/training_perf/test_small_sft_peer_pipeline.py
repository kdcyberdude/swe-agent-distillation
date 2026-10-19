"""Full peer scheduling, native-loop ownership and BF16 global averaging."""
import ast
from datetime import timedelta
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmarks.training_perf import small_sft_peer_pipeline as candidate
from benchmarks.training_perf import small_sft_peer_pipeline_native as native
from benchmarks.training_perf import test_small_sft_async_peer_forward as previous

HERE = Path(__file__).resolve().parent


def test_weighted_chain_flushes_after_backward_and_prefetches_own(monkeypatch):
    source = inspect.getsource(previous.test_three_layers_two_updates_keep_weighted_gradients_and_only_final_flush)
    changes = [
        ("assert peers[r].flushes == update+(i == 2)", "assert peers[r].flushes == update"),
        ("['async_peer_forward']", "['peer_pipeline']"),
        ('    def backward(module, x, gradient):\n',
         "    def backward(module, x, gradient):\n        assert torch.cuda.current_stream().kind == ('service' if x.shape[1] == 3 else 'owner')\n"),
        ('                return y, gradient\n',
         '                if r == 0:assert peers[r].flushes == update+1\n                return y, gradient\n'),
    ]
    for before, after in changes:
        assert source.count(before) == 1
        source = source.replace(before, after, 1)
    namespace = {**vars(previous), 'candidate': candidate}
    exec(compile(source, __file__+':weighted_chain', 'exec'), namespace)
    namespace[previous.test_three_layers_two_updates_keep_weighted_gradients_and_only_final_flush.__name__](monkeypatch)


def test_pipeline_cache_retains_encoded_owner_lifetime_and_exact_vjp(monkeypatch):
    function = previous.test_encoded_cache_records_owner_lifetime_and_keeps_exact_once_vjp
    namespace = {**vars(previous), 'candidate': candidate}
    exec(compile(inspect.getsource(function), __file__+':cache', 'exec'), namespace)
    namespace[function.__name__](monkeypatch)


def test_only_peer_service_wide_replay_avoids_nonzero_host_wait(monkeypatch):
    private = candidate.build()
    owner, service = object(), object()
    current = SimpleNamespace(value=owner)
    torch_proxy = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: current.value))
    calls, verified = [], []
    def dense(t, x, g, *weights):
        calls.append('dense');return 'dense_result'
    def sparse(t, fast, x, g, weights):
        calls.append('sparse');return 'sparse_result'
    monkeypatch.setattr(candidate.parent.current.current.zero, 'input_vjp', sparse)
    fast = SimpleNamespace(input_vjp=dense, product=object(), gate=object())
    cache = SimpleNamespace(verifier=lambda *args: verified.append(args))
    configured = private._configure_math(fast, torch_proxy, cache)
    wide = SimpleNamespace(shape=(12288,1536))
    narrow = SimpleNamespace(shape=(6144,1536))
    inputs, gradient = object(), object()
    assert configured.input_vjp(torch_proxy, inputs, gradient, wide,wide,wide) == 'sparse_result'
    private.async_peer_state['service'] = service
    assert configured.input_vjp(torch_proxy, inputs, gradient, wide,wide,wide) == 'sparse_result'
    current.value = service
    assert configured.input_vjp(torch_proxy, inputs, gradient, wide,wide,wide) == 'dense_result'
    assert configured.input_vjp(torch_proxy, inputs, gradient, narrow,narrow,narrow) == 'dense_result'
    assert calls == ['sparse','sparse','dense','dense'] and len(verified) == 3
    assert private.async_peer_state['dense_peer_wide_calls'] == 1


def test_native_loop_inverse_restoration_and_complete_end_fences(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('pipeline_native_test', HERE/'sft.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original = module.main
    source = inspect.getsource(original)
    changed = native.rewrite(source)
    restored = changed
    for before, after in reversed(native.EDITS):
        assert restored.count(after) == 1
        restored = restored.replace(after, before, 1)
    assert restored == source
    def syncs(text):
        return sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr == 'synchronize' for n in ast.walk(ast.parse(text)))
    assert syncs(changed) == syncs(source)-1
    assert changed.index('_peer_pipeline.average(') < changed.index('phases["backward_seconds"]')
    assert changed.count('optimizer.step()') == source.count('optimizer.step()') == 1
    assert changed.count('dist.barrier()') == source.count('dist.barrier()') == 4
    hooks = native.NativeLoop();hooks.install(module)
    assert module.main is not original
    hooks.restore()
    assert module.main is original and hooks.records[0]['restored'] and not hooks.hooks
    worker_spec = importlib.util.spec_from_file_location('pipeline_worker_test', HERE/'small_sft_peer_pipeline_run.py')
    worker = importlib.util.module_from_spec(worker_spec);worker_spec.loader.exec_module(worker)
    recipe_source = (HERE/'small_sft_forward_cache_run.py').read_text()
    rewritten = worker.rewrite(recipe_source)
    assert "'../small_sft_peer_pipeline.py'" in rewritten and '_shape_native=_shape_native' in rewritten
    compile(rewritten, 'pipeline_worker_recipe', 'exec')


def _gloo_average(rank, rendezvous):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    dist.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=3,
                            timeout=timedelta(seconds=25))
    try:
        class LoRA(torch.nn.Module):
            def __init__(self, inputs, outputs):
                super().__init__()
                self.base = torch.nn.Linear(inputs,outputs,bias=False,dtype=torch.bfloat16)
                self.base.requires_grad_(False)
                self.a = torch.nn.Linear(inputs,32,bias=False,dtype=torch.bfloat16)
                self.b = torch.nn.Linear(32,outputs,bias=False,dtype=torch.bfloat16)
                torch.nn.init.zeros_(self.b.weight)
            def forward(self, x):
                return self.base(x)+self.b(self.a(x))*2
        def model():return torch.nn.Sequential(LoRA(5,7),LoRA(7,3))
        torch.manual_seed(730)
        baseline = model();other = model();other.load_state_dict(baseline.state_dict())
        baseline = torch.nn.parallel.DistributedDataParallel(baseline,broadcast_buffers=False)
        other = torch.nn.parallel.DistributedDataParallel(other,broadcast_buffers=False)
        parameters = lambda m: [p for p in m.parameters() if p.requires_grad]
        optimizers = [torch.optim.AdamW(parameters(m),lr=1e-5) for m in (baseline,other)]
        n = (3,5,7)[rank]
        data = torch.randn(n,5,generator=torch.Generator().manual_seed(800+rank),dtype=torch.bfloat16)+rank
        for _ in range(2):
            for m,opt in zip((baseline,other),optimizers):opt.zero_grad(set_to_none=True)
            baseline(data).float().square().sum().mul(3/15).backward()
            with other.no_sync():
                other(data).float().square().sum().mul(3/15).backward()
            local = torch.cat([p.grad.reshape(-1) for p in parameters(other)])
            parts = [torch.empty_like(local) for _ in range(3)]
            dist.all_gather(parts,local)
            reference = sum(p.double() for p in parts)/3
            record = native.average_gradients(torch,dist,parameters(other))
            assert record['world_size'] == 3 and record['dtype'] == 'torch.bfloat16'
            for m in (baseline,other):
                ps = parameters(m)
                actual = torch.cat([p.grad.reshape(-1) for p in ps]).double()
                delta = actual-reference
                assert torch.isfinite(actual).all()
                assert float(delta.norm()/reference.norm()) <= .02
                assert float(delta.abs().max()/reference.abs().max()) <= .20
                offset = 0
                for p in ps:
                    expected = reference[offset:offset+p.numel()]
                    error = p.grad.reshape(-1).double()-expected
                    if bool(expected.ne(0).any()):
                        assert float(error.norm()/expected.norm()) <= .02
                        assert float(error.abs().max()/expected.abs().max()) <= .20
                    else:
                        assert not bool(error.ne(0).any())
                    offset += p.numel()
            for m,opt in zip((baseline,other),optimizers):
                ps = parameters(m)
                norm = sum(p.grad.double().square().sum() for p in ps).sqrt()
                with torch.no_grad():
                    for p in ps:p.grad.mul_(min(1.,1/float(norm)))
                opt.step()
            flat = torch.cat([p.detach().reshape(-1) for p in parameters(other)])
            copies = [torch.empty_like(flat) for _ in range(3)]
            dist.all_gather(copies,flat)
            assert all(torch.equal(flat.view(torch.uint8),p.view(torch.uint8)) for p in copies)
        assert all(int(v['step']) == 2 for v in optimizers[1].state.values())
        assert any(bool(p.grad.ne(0).any()) for name,p in other.named_parameters() if '.a.' in name)
    finally:
        dist.destroy_process_group()


def test_non_power_of_two_bf16_ddp_average_matches_fp64_reference(tmp_path):
    mp.spawn(_gloo_average,args=(str(tmp_path/'rendezvous'),),nprocs=3,join=True)
