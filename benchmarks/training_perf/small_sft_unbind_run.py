"""Current sparse-score recipe with disjoint per-layer input gradient routing."""
import json
import os
from pathlib import Path
import sys

import small_sft_sparse_score_run as recipe


def rewrite(source):
    source = recipe.rewrite(source)
    edits = [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_unbind_inputs as unbind\n'),
        ('        with embeddings(torch, gemma, enabled=True) as capacity, norm_rope.binding(torch, gemma, enabled=True):',
         '        with unbind.binding(gemma, enabled=True) as _unbind_state, embeddings(torch, gemma, enabled=True) as capacity, norm_rope.binding(torch, gemma, enabled=True):'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact qualified sparse-score worker required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Unbind recipe source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path))
    try:
        exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.unbind-inputs.json").write_text(
            json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
