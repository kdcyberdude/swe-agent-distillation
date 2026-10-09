"""Small actual nonreentrant/SAC regression for the two frozen-pointer additions."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ['CUDA_VISIBLE_DEVICES'] = ''


def main():
    os.sched_setaffinity(0, {36, 37})
    began = time.monotonic()
    output = HERE / 'e2b-single-mlp-cache-resume-20261008-CPU-proof-v1.json'
    assert not output.exists()
    import e2b_single_mlp_cache_sft_resume_20261008 as entry
    off = subprocess.run([sys.executable, entry.__file__], capture_output=True, text=True, timeout=5)
    assert off.returncode == 0 and json.loads(off.stdout)['framework_imports'] == []
    original = (HERE / 'e2b_extra_mlp_cache_sft_resume_20261008.py').read_text()
    expected = original.replace('e2b_extra_mlp_cache', 'e2b_single_mlp_cache').replace(
        'e2b-extra-mlp-cache', 'e2b-single-mlp-cache').replace('extra-mlp-cache-runtime', 'single-mlp-cache-runtime').replace(
        'extra2', 'extra1').replace('two-layer SAC extension', 'one-layer SAC extension').replace(
        'EXTRA_LAYERS = (15, 17)', 'EXTRA_LAYERS = (15,)').replace('before + 4', 'before + 2').replace(
        'four distinct additional', 'two distinct additional').replace('two wide-layer', 'one wide-layer')
    assert expected == Path(entry.__file__).read_text()
    import torch
    import selective_checkpointing as cache
    from torch.utils.checkpoint import checkpoint
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    checks = ['defaultoff has no plan or framework import',
        'original entry bytes equal after declared layer tuple/count/arm/witness identity substitutions only']
    def digest(value):
        return hashlib.sha256(value.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    class MLP(torch.nn.Module):
        def __init__(self, width):
            super().__init__(); self.intermediate_size = width
            self.gate_proj = torch.nn.Linear(4, width, bias=False)
            self.up_proj = torch.nn.Linear(4, width, bias=False)
            self.down_proj = torch.nn.Linear(width, 4, bias=False)
            self.requires_grad_(False)
        def forward(self, x):
            return self.down_proj(torch.nn.functional.gelu(self.gate_proj(x), approximate='tanh') * self.up_proj(x))
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.config = SimpleNamespace(intermediate_size=8)
            self.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(35)])
            for index, layer in enumerate(self.layers):
                layer.mlp = MLP(8 if index < 14 else 16)
            self.A = torch.nn.Parameter(torch.randn(4, 2) * .03)
            self.B = torch.nn.Parameter(torch.zeros(2, 4))
    torch.manual_seed(27)
    template = Toy().to(dtype=torch.bfloat16)
    records, counts = {}, {}
    original_capacity = torch.cuda.get_device_properties
    try:
        torch.cuda.get_device_properties = lambda *_: SimpleNamespace(total_memory=24 * 2**30)
        for arm in ('native', 'extra1'):
            model = copy.deepcopy(template)
            contexts, metadata = cache.configure(model, 'mlp_window_capacity')
            if arm == 'extra1':
                before, after = entry.extend(contexts, metadata, model)
                assert after == before+2
                checks.append('two distinct frozen-weight pointers added to original shared save/replay selector')
            optimizer = torch.optim.AdamW((model.A, model.B), lr=.01)
            rows = []
            for length in (3, 5, 7):
                optimizer.zero_grad(set_to_none=True)
                x = torch.arange(length*4).reshape(length,4).to(torch.bfloat16)/32
                x.requires_grad_(True)
                y = x + (x @ model.A) @ model.B
                for index in entry.EXTRA_LAYERS:
                    y = y + checkpoint(model.layers[index].mlp, y, use_reentrant=False, context_fn=contexts)
                loss = y.float().square().mean(); loss.backward()
                assert all(parameter.grad is None for layer in model.layers for parameter in layer.parameters())
                assert all(bool(torch.isfinite(p.grad).all()) for p in (model.A, model.B))
                gradients = {name:digest(value) for name,value in [('A',model.A.grad),('B',model.B.grad),('x',x.grad)]}
                optimizer.step()
                rows.append({'output':digest(y),'loss':digest(loss.reshape(1)),'gradients':gradients,
                    'adapters':{name:digest(p) for name,p in [('A',model.A),('B',model.B)]},
                    'Adam':{name:{key:digest(v.reshape(1) if v.ndim==0 else v) for key,v in optimizer.state[p].items()}
                        for name,p in [('A',model.A),('B',model.B)]}})
            records[arm], counts[arm] = rows, metadata['counts']
        assert records['native'] == records['extra1']
        checks.append('all three BF16 checkpointed outputs/losses/input and adapter gradients/Adam states exact')
        assert counts['extra1']['saved_calls'] > counts['native']['saved_calls']
        assert counts['extra1']['reused_calls'] > counts['native']['reused_calls']
        checks.append('actual native SAC adds saved/reused calls and avoided GEMM work')
        # A shared/trainable pointer would change the source contract.
        for invalid in ('trainable', 'already_cached'):
            model = copy.deepcopy(template); contexts, metadata = cache.configure(model, 'mlp_window_capacity')
            if invalid == 'trainable': model.layers[15].mlp.gate_proj.weight.requires_grad_(True)
            else: metadata['projections'][15] = ('gate_proj','up_proj','down_proj')
            try: entry.extend(contexts, metadata, model)
            except ValueError: checks.append(invalid + ' rejected')
            else: raise AssertionError(invalid)
    finally:
        torch.cuda.get_device_properties = original_capacity
    assert not torch.cuda.is_initialized()
    result = {'schema':'e2b_single_mlp_cache_CPU_proof_v1','status':'PASS','checks':checks,
        'entry_sha256':hashlib.sha256(Path(entry.__file__).read_bytes()).hexdigest(),
        'native_cache_source_sha256':hashlib.sha256(Path(cache.__file__).read_bytes()).hexdigest(),
        'records':records,'cache_counts':counts,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_calls':0,'actual_model_weights_loaded':False,
        'scope':'Actual CPU BF16 nonreentrant/SAC/frozen MLP with trainable low-rank input branch. Small represented dimensions; full E2B GPU memory and training equality remain unmeasured.'}
    assert result['wall_seconds'] < 90 and result['peak_RSS_bytes'] < 2*2**30
    with output.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'checks':len(checks),'cache_counts':counts,'wall_seconds':result['wall_seconds']}))


if __name__ == '__main__':
    main()
