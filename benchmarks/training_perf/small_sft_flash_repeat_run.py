"""Native warm+1 update; isolate first-local backward, retain inputs only in RAM."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_residual_rms_model_run as parent
import small_sft_flash_repeat as diagnostic


if __name__ == '__main__':
    import torch
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    output = Path(sys.argv[sys.argv.index('--output')+1])
    output.mkdir(parents=True, exist_ok=True)
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
                     _residual_scope=lambda *args: nullcontext(dict(enabled=False, restored=True)))
    try:
        with diagnostic.binding(torch, rank=rank, output=output):
            exec(compile(parent.rewrite(path.read_text()), __file__+':native', 'exec'), namespace)
    finally:
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        if rank == 0 and (output/'result.json').exists():
            result = json.loads((output/'result.json').read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; native backward repeat/FP64/deterministic diagnostic, no performance qualification'
            (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
