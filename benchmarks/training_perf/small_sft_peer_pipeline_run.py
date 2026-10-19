"""Fixed compressed recipe with complete peer FWD/BWD service overlap."""
from pathlib import Path
import json
import os
import sys
from types import FunctionType

import small_sft_async_peer_forward_run as recipe
import small_sft_shape_profile_run as seam
from small_sft_peer_pipeline_native import NativeLoop


def rewrite(source):
    apply_seam = FunctionType(seam.rewrite.__code__, {**seam.rewrite.__globals__, 'recipe': recipe})
    source = apply_seam(source)
    before = "'../small_sft_async_peer_forward.py'"
    if source.count(before) != 1:
        raise ValueError('Exact compressed receiver-forward recipe required')
    return source.replace(before, "'../small_sft_peer_pipeline.py'", 1)


if __name__ == '__main__':
    option = sys.argv.index('--compressible-extension')
    extension_path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    hooks = NativeLoop()
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension_path,
                     _shape_native=hooks.install)
    try:
        exec(compile(rewrite(path.read_text()), __file__+':recipe', 'exec'), namespace)
    finally:
        hooks.restore()
        output.mkdir(parents=True, exist_ok=True)
        rank = os.environ.get('LOCAL_RANK','0')
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        (output/f'rank{rank}.peer-pipeline-native.json').write_text(json.dumps(dict(
            source=hooks.records, gradient_averages=hooks.averages, restored=not hooks.hooks,
            scope='Original BF16 world-average gradients before native clipping/Adam. Total loop includes peer closure and averaging; forward phase clock is enqueue interval.'), indent=2)+'\n')
