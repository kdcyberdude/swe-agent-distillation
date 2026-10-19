"""Numerical gate only: full pipeline plus original-world gradient reference."""
import json
import os
from pathlib import Path
import sys


if __name__ == '__main__':
    if '--verify-cache' not in sys.argv and '--help' not in sys.argv:
        raise ValueError('Actual-gradient diagnostics require the verification cohort')
    path = Path(__file__).with_name('small_sft_peer_pipeline_run.py')
    source = path.read_text()
    before = 'from small_sft_peer_pipeline_native import NativeLoop'
    after = 'from small_sft_peer_pipeline_verify import NativeLoop'
    if source.count(before) != 1:
        raise ValueError('Exact owned pipeline worker required')
    namespace = dict(__name__='__main__', __file__=str(path))
    try:
        exec(compile(source.replace(before, after, 1), __file__+':verified_worker', 'exec'), namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1])
        output.mkdir(parents=True, exist_ok=True)
        checks = namespace['hooks'].gradient_checks if 'hooks' in namespace else []
        (output/f"rank{os.environ.get('LOCAL_RANK','0')}.gradient-mean.json").write_text(
            json.dumps(dict(diagnostic=True, warmup_checks=len(checks), checks=checks), indent=2, allow_nan=False)+'\n')
