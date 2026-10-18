"""CPU NVTX cache scopes on the compressed MLP scratch candidate."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import small_sft_compressed_mlp_scratch_model_run as parent
from small_sft_zero_reconstruction_profile import CallScopes as OriginalScopes


class CallScopes(OriginalScopes):
    def __init__(self, torch):
        super().__init__(torch)
        self.binding_builds = []

    def configure(self, module):
        # This cache owns a private FunctionType globals dict for its binding.
        scope = module.binding.__wrapped__.__globals__
        original = scope['build']
        assert original is module.build
        super().configure(module)
        self.binding_builds.append((scope, original))
        scope['build'] = module.build
        return module

    def restore(self):
        for scope, original in reversed(self.binding_builds):
            scope['build'] = original
        self.binding_builds.clear()
        super().restore()


def rewrite(source):
    source = parent.rewrite(source)
    before = '    def configure(module):\n'
    after = before+'        module = _call_scopes.configure(module)\n'
    if source.count(before) != 1:
        raise ValueError('Exact selected compressed cache configuration required')
    changed = source.replace(before,after,1)
    if changed.replace(after,before,1) != source:
        raise ValueError('Current-best NVTX source inverse failed')
    return changed


if __name__ == '__main__':
    import torch
    option = sys.argv.index('--compressible-extension')
    extension_path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    scopes = CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=torch.cuda.nvtx.range)))
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__',__file__=str(path),_compressed_extension=extension_path,
                     _call_scopes=scopes)
    try:
        exec(compile(rewrite(path.read_text()),__file__+':NVTX','exec'),namespace)
    finally:
        scopes.restore()
        output.mkdir(parents=True,exist_ok=True)
        rank = int(os.environ.get('LOCAL_RANK','0'))
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
        (output/f'rank{rank}.NVTX-scopes.json').write_text(json.dumps(dict(diagnostic=True,
            hooks_restored=not scopes.hooks and not scopes.builds,
            scope='Compressed MLP scratch/selective recipe; original MLP cache producer/VJP CPU NVTX only. No Torch profiler, extra timing events, copies or fences.'),indent=2)+'\n')
        result_path = output/'result.json'
        if rank == 0 and result_path.exists():
            result = json.loads(result_path.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; compressed MLP scratch Nsight CUDA/NVTX diagnostic, no throughput qualification'
            result_path.write_text(json.dumps(result,indent=2)+'\n')
