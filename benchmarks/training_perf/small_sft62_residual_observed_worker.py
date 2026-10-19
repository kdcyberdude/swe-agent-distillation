"""Prepared residual/RMS recipe with the original continuous142-bracket observer."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

import small_sft62_sustained_worker as parent
import small_sft_residual_rms_binding as rms


def recipe_source(source):
    return parent.replace_exact(_original_source(source), [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_residual_rms_binding as _residual_rms\n'),
        (', embeddings(torch, gemma, enabled=True) as capacity,',
         ", _residual_rms.binding(torch, gemma, rank=int(os.environ['LOCAL_RANK'])) as _residual_state, embeddings(torch, gemma, enabled=True) as capacity,"),
    ])


_original_source = parent.recipe_source

if __name__ == '__main__':
    import sys
    output = Path(sys.argv[sys.argv.index('--output')+1])
    states = []
    original_binding = rms.binding
    @contextmanager
    def binding(*args, **kwargs):
        with original_binding(*args, **kwargs) as state:
            states.append(state)
            yield state
    rms.binding = binding
    parent.recipe_source = recipe_source
    try:
        parent.main()
    finally:
        rms.binding = original_binding
        parent.recipe_source = _original_source
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{os.environ["LOCAL_RANK"]}.residual-rms.json').write_text(
            json.dumps(dict(bindings=states, owner_restored=True), indent=2)+'\n')
