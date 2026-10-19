"""Current native training recipe with checkpoint-aware peer global attention."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_residual_rms_model_run as parent
from small_sft_head_pair_cohort import replace


def rewrite(source):
    return replace(parent.rewrite(source), [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_head_pair_model as peer_model\n', 1),
        ('compressed.binding(torch, output=output, extension_path=_compressed_extension) as compressed_state, norm_rope.binding',
         'compressed.binding(torch, output=output, extension_path=_compressed_extension) as compressed_state, peer_model.binding(torch, output=output) as _peer_state, norm_rope.binding', 1),
    ])


if __name__ == '__main__':
    assert '--export-adapters' not in sys.argv
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    rank = int(os.environ['LOCAL_RANK'])
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
        _residual_scope=lambda *args:nullcontext(dict(enabled=False, restored=True)))
    try:
        exec(compile(rewrite(path.read_text()), __file__+':model', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        (output/f'rank{rank}.residual-rms.json').write_text(json.dumps(namespace.get('_residual_state'), indent=2)+'\n')
