"""Actual local1 capture under the current sparse-score recipe; diagnostic only."""
from functools import wraps
import json
import os
from pathlib import Path
import sys
from types import FunctionType

import small_sft_sparse_global_capture_run as parent
import small_sft_sparse_score_run as recipe
import small_sft_local_capture as capture

rewrite = FunctionType(parent.rewrite.__code__, {**vars(parent), 'recipe': recipe})


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    output = Path(sys.argv[sys.argv.index('--output') + 1])

    def configure(main):
        @wraps(main)
        def run():
            if int(os.environ['LOCAL_RANK']) != 2:
                return main()
            with capture.binding(torch, gemma, output / 'capture-local1'):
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
            result['measurement_scope'] += '; includes actual local1 capture'
            report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
