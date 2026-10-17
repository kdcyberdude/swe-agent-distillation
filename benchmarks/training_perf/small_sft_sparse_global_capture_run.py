"""Unchanged current recipe with one actual global34 capture on physical GPU2."""
from functools import wraps
import json
import os
from pathlib import Path
import sys

try:
    from . import small_sft_zero_reconstruction_run as recipe
    from . import small_sft_sparse_global_capture as capture
except ImportError:
    import small_sft_zero_reconstruction_run as recipe
    import small_sft_sparse_global_capture as capture


def rewrite(source):
    source = recipe.rewrite(source)
    marker = '    edits = [\n'
    before = '        return module\n'
    after = "        if path.name == 'sft.py':\n            module.main = _capture_native(module.main)\n" + before
    inserted = marker + '        ' + repr((before, after)) + ',\n'
    namespace = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure))"
    supplied = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure, _capture_native=_capture_native))"
    if source.count(marker) != 1 or source.count(namespace) != 1:
        raise ValueError('Exact qualified native-loader/runner required')
    changed = source.replace(marker, inserted, 1).replace(namespace, supplied, 1)
    if changed.replace(inserted, marker, 1).replace(supplied, namespace, 1) != source:
        raise ValueError('Sparse capture runner inverse failed')
    return changed


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    output = Path(sys.argv[sys.argv.index('--output') + 1])

    def configure(main):
        @wraps(main)
        def run():
            if int(os.environ['LOCAL_RANK']) != 2:
                return main()
            with capture.binding(torch, gemma, output / 'capture-global34'):
                return main()
        return run

    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    try:
        exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
             dict(__name__='__main__', __file__=str(path), _capture_native=configure))
    finally:
        report = output / 'result.json'
        if os.environ.get('LOCAL_RANK', '0') == '0' and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; includes global34 capture and all-global gradient-support observations'
            report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
