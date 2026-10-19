"""CPU NVTX cache scopes on the unchanged rejected service-stream candidate."""
from pathlib import Path
import json
import os
import sys
from types import SimpleNamespace

import small_sft_async_peer_forward_run as parent
from small_sft_zero_reconstruction_profile import CallScopes


def configure(module, scopes):
    assert module.scope is module.binding.__wrapped__.__globals__
    assert module.scope['build'] is module.build
    scopes.configure(module)
    module.scope['build'] = module.build
    return module


def restore(scopes):
    for module, original in reversed(scopes.builds):
        module.scope['build'] = original
    scopes.restore()


def rewrite(source):
    source = parent.rewrite(source)
    before = '    def configure(module):\n'
    if source.count(before) != 1:
        raise ValueError('Exact selected cache configuration required')
    return source.replace(before, before+'        module = _configure_scope(module)\n', 1)


if __name__ == '__main__':
    import torch
    option = sys.argv.index('--compressible-extension')
    extension_path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    # CallScopes only needs this context manager; no Torch profiler is enabled.
    scopes = CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=torch.cuda.nvtx.range)))
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension_path,
                     _configure_scope=lambda module: configure(module, scopes))
    try:
        exec(compile(rewrite(path.read_text()), __file__+':NVTX', 'exec'), namespace)
    finally:
        restore(scopes)
        output.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get('LOCAL_RANK', '0'))
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        (output/f'rank{rank}.NVTX-scopes.json').write_text(json.dumps(dict(
            diagnostic=True, hooks_restored=not scopes.hooks and not scopes.builds,
            scope='Original MLP cache producer/VJP CPU scopes only; no copies, timing events or new fences.'), indent=2)+'\n')
        result_path = output/'result.json'
        if rank == 0 and result_path.exists():
            result = json.loads(result_path.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; Nsight CUDA/NVTX diagnostic, no throughput qualification'
            result_path.write_text(json.dumps(result, indent=2)+'\n')
