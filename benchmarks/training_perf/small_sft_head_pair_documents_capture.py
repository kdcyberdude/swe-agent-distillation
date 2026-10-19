"""Capture each real global34 document once with the current native recipe."""
from contextlib import nullcontext
from functools import wraps
import json
import os
from pathlib import Path
import sys
from types import FunctionType

import small_sft_residual_rms_model_run as current
import small_sft_sparse_global_capture as capture
import small_sft_sparse_global_capture_run as original


rewrite = FunctionType(original.rewrite.__code__, {**vars(original), 'recipe':current})


def configure(main, *, torch, gemma, output, rank):
    assert rank in range(6)
    @wraps(main)
    def run():
        # The native runner's 1GiB bound covers its own reports/gradients.
        # These separately budgeted retained inputs have a sibling directory.
        inputs = output.with_name(output.name+'-inputs')
        with capture.binding(torch, gemma, inputs/f'capture-rank{rank}'):
            return main()
    return run


if __name__ == '__main__':
    assert '--export-adapters' not in sys.argv
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    rank = int(os.environ['LOCAL_RANK'])
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
        _residual_scope=lambda *args:nullcontext(dict(enabled=False, restored=True)),
        _capture_native=lambda main:configure(main, torch=torch, gemma=gemma, output=output, rank=rank))
    try:
        exec(compile(rewrite(path.read_text()), __file__+':documents', 'exec'), namespace)
    finally:
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        report = output/'result.json'
        if rank == 0 and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['diagnostic_input_directory'] = str(output.with_name(output.name+'-inputs'))
            result['measurement_scope'] += '; includes all six actual global34 document captures'
            report.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
