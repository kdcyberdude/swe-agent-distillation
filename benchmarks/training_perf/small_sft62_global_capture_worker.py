"""Current all-device RMS recipe: one actual global34 numerical fixture."""
from functools import wraps
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import small_sft_residual_rms_model_run as current
import small_sft_sparse_global_capture_run as original
import small_sft_sparse_global_capture as capture
from small_sft62_sustained_worker import evidence_only_exports, replace_exact


def rewrite(source):
    def recipe(text):
        return replace_exact(current.rewrite(text), [
            ('import small_sft_residual_rms_binding as residual_rms',
             'import small_sft62_all_rms_binding as residual_rms')])
    scope = dict(original.rewrite.__globals__, recipe=SimpleNamespace(rewrite=recipe))
    return FunctionType(original.rewrite.__code__, scope)(source)


if __name__ == '__main__':
    import torch
    import training_state
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1]); del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    rank = int(os.environ['LOCAL_RANK'])

    def configure(main):
        @wraps(main)
        def run():
            if rank != 0:
                return main()
            with capture.binding(torch, gemma, output/'capture-global34'):
                return main()
        return run

    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _compressed_extension=extension,
        _capture_native=configure,
        _residual_scope=lambda binding, torch, gemma: binding.binding(torch, gemma, rank=rank))
    try:
        with evidence_only_exports(torch, training_state, {}) as skipped:
            exec(compile(rewrite(path.read_text()), __file__+':recipe', 'exec'), namespace)
    finally:
        output.mkdir(parents=True, exist_ok=True)
        for suffix, state in [('unbind-inputs', namespace.get('_unbind_state')),
                              ('residual-rms', namespace.get('_residual_state'))]:
            (output/f'rank{rank}.{suffix}.json').write_text(json.dumps(state, indent=2)+'\n')
        (output/f'rank{rank}.binary-export-policy.json').write_text(json.dumps(dict(
            skipped=skipped, model_binaries_written=0), indent=2)+'\n')
        report = output/'result.json'
        if rank == 0 and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; actual global34 operands on current all-device RMS recipe'
            report.write_text(json.dumps(result, indent=2)+'\n')
