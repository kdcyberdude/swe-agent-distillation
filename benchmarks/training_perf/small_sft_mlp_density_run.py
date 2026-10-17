"""Observe every real MLP incoming-gradient row without changing its computation."""
import json
import os
from pathlib import Path
import sys
from weakref import WeakKeyDictionary


class Density:
    def __init__(self, torch):
        self.torch = torch
        self.modules = WeakKeyDictionary()
        self.rows = []
        self.hooks = []

    def install(self, module):
        owner = module.ForwardCache
        begin, vjp = owner.begin_forward, owner.vjp_parts

        def forward(cache, mlp, inputs, chunk):
            self.modules.setdefault(mlp, len(self.modules))
            return begin(cache, mlp, inputs, chunk)

        def backward(cache, torch, fast, mlp, inputs, incoming, chunk):
            active = incoming.ne(0).any(dim=-1)
            self.rows.append(dict(layer=self.modules[mlp], width=mlp.gate_proj.weight.shape[0],
                                  shape=list(incoming.shape), total_rows=active.numel(),
                                  nonzero_rows=int(active.sum().item()),
                                  finite=bool(torch.isfinite(incoming).all().item())))
            return vjp(cache, torch, fast, mlp, inputs, incoming, chunk)

        owner.begin_forward, owner.vjp_parts = forward, backward
        self.hooks.append((owner, begin, vjp))
        return module

    def restore(self):
        for owner, begin, vjp in reversed(self.hooks):
            owner.begin_forward, owner.vjp_parts = begin, vjp
        self.hooks.clear()


def rewrite(source):
    before = '    def configure(module):\n'
    after = before + '        module = _density.install(module)\n'
    if source.count(before) != 1:
        raise ValueError('Exact qualified actual-forward runner required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Density instrumentation source inverse failed')
    return changed


if __name__ == '__main__':
    import torch
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    density = Density(torch)
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    try:
        exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
             dict(__name__='__main__', __file__=str(path), _density=density))
    finally:
        density.restore()
        output.mkdir(parents=True, exist_ok=True)
        (output / f"rank{os.environ.get('LOCAL_RANK', '0')}.mlp-density.json").write_text(json.dumps(dict(
            diagnostic=True, rows=density.rows,
            scope='Exact row support of actual MLP incoming gradients before unchanged cached/native VJP. Reductions synchronize; timing is diagnostic. No sparse computation, FLOP or quality claim.'),
            indent=2, allow_nan=False) + '\n')
        report = output / 'result.json'
        if os.environ.get('LOCAL_RANK', '0') == '0' and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; includes all-layer incoming-gradient density observations'
            report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
