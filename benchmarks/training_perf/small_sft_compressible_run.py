"""Selected R12288 recipe with allocation-only compressed attention scratch."""
from pathlib import Path
import json
import os
import sys

import small_sft_selective_schedule_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_compressible_binding as compressed\n'),
        ("'../small_sft_sparse_score_selected.py'", "'../small_sft_compressible_binding.py'"),
        ('embeddings(torch, gemma, enabled=True) as capacity, norm_rope.binding',
         'embeddings(torch, gemma, enabled=True) as capacity, compressed.binding(torch, output=output, extension_path=_compressed_extension) as compressed_state, norm_rope.binding'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before)!=1:
            raise ValueError('Exact selected worker composition required')
        changed = changed.replace(before,after,1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after,before,1)
    if inverse != source:
        raise ValueError('Compressed worker source inverse failed')
    return changed


if __name__ == '__main__':
    option = sys.argv.index('--compressible-extension')
    extension_path = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension_path)
    try:
        exec(compile(rewrite(path.read_text()),__file__+':recipe','exec'),namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
