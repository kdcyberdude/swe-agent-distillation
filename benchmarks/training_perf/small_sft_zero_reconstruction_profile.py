"""Profile unchanged zero-replay arithmetic with explicit peer/own call scopes."""
import json
import os
from pathlib import Path
import sys

try:
    from . import small_sft_zero_reconstruction_run as recipe
except ImportError:
    import small_sft_zero_reconstruction_run as recipe


class CallScopes:
    def __init__(self, torch):
        self.torch = torch
        self.builds, self.hooks = [], []

    def configure(self, module):
        original_build = module.build

        def build():
            private = original_build()
            owner = private.ForwardCache
            produce, vjp = owner.produce, owner.vjp_parts

            def forward(cache, call, index, original, mlp, part):
                if call is None:
                    return produce(cache, call, index, original, mlp, part)
                frame = cache.pending[mlp][-1]
                if frame[0] != call:
                    raise RuntimeError('Profile forward invocation identity changed')
                with self.torch.profiler.record_function(f'MLP_forward/tokens={frame[1][1]}/chunk={index}'):
                    return produce(cache, call, index, original, mlp, part)

            def backward(cache, t, fast, mlp, inputs, incoming, chunk):
                with self.torch.profiler.record_function(f'MLP_VJP/tokens={inputs.shape[1]}'):
                    return vjp(cache, t, fast, mlp, inputs, incoming, chunk)
            owner.produce, owner.vjp_parts = forward, backward
            self.hooks.append((owner, produce, vjp))
            return private
        module.build = build
        self.builds.append((module, original_build))
        return module

    def restore(self):
        for owner, produce, vjp in reversed(self.hooks):
            owner.produce, owner.vjp_parts = produce, vjp
        for module, original in reversed(self.builds):
            module.build = original
        self.hooks.clear()
        self.builds.clear()


def rewrite(source):
    source = recipe.rewrite(source)
    before = '    def configure(module):\n'
    after = before + '        module = _call_scopes.configure(module)\n'
    if source.count(before) != 1:
        raise ValueError('Exact qualified zero-replay runner required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Profile scope source inverse failed')
    return changed


if __name__ == '__main__':
    if '--profile' not in sys.argv:
        raise ValueError('This scoped worker requires diagnostic profiling')
    import torch
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    scopes = CallScopes(torch)
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    try:
        exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
             dict(__name__='__main__', __file__=str(path), _call_scopes=scopes))
    finally:
        scopes.restore()
        output.mkdir(parents=True, exist_ok=True)
        (output / f"rank{os.environ.get('LOCAL_RANK', '0')}.MLP-call-scopes.json").write_text(json.dumps(dict(
            diagnostic=True, hooks_restored=not scopes.hooks and not scopes.builds,
            scope='CPU profiler annotations only; whole forward-invocation token length and backward-call token length distinguish peer/own in this fixed R12288 fixture. No tensor copies, new CUDA fences or arithmetic changes.'),
            indent=2) + '\n')
