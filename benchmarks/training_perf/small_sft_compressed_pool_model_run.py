"""Current qualified MLP scratch recipe with caller-thread backward storage."""
import json
import os
from pathlib import Path
import sys

import small_sft_compressed_mlp_scratch_model_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_compressed_pool_model as backward_pool\n'),
        ('embeddings(torch, gemma, enabled=True) as capacity, compressed.binding',
         'embeddings(torch, gemma, enabled=True) as capacity, backward_pool.binding(torch, output=output, library_path=_backward_pool_library) as pool_state, compressed.binding'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact qualified MLP scratch worker required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse!=source:
        raise ValueError('Backward pool worker source inverse failed')
    return changed


if __name__=='__main__':
    paths = []
    for flag in ('--compressible-extension', '--compressed-pool-library'):
        option = sys.argv.index(flag)
        paths.append(Path(sys.argv[option+1]))
        del sys.argv[option:option+2]
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path),
                     _compressed_extension=paths[0], _backward_pool_library=paths[1])
    try:
        exec(compile(rewrite(path.read_text()), __file__+':recipe', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
