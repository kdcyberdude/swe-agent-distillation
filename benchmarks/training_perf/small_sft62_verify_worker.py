"""One real update with original actual-operand FP32 checks and no model exports."""
import inspect
import json
import os
from pathlib import Path
import sys

import small_sft62_sustained_worker as shared

HERE = Path(__file__).resolve().parent


def configure(runner):
    source = shared.replace_exact(inspect.getsource(runner.main), [
        ('    signal.alarm(180 + 40 * (args.repeats - 1))', '    signal.alarm(420)'),
    ])
    scope = dict(runner.main.__globals__)
    exec(compile(source, __file__+':deadline', 'exec'), scope)
    runner.main = scope['main']


if __name__ == '__main__':
    if '--repeats' in sys.argv or '--profile' in sys.argv or '--verify-cache' in sys.argv:
        raise ValueError('This diagnostic has one update, fixed verification and no profiler')
    sys.argv += ['--repeats', '1', '--verify-cache']
    i = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[i+1])
    del sys.argv[i:i+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    rank = int(os.environ['LOCAL_RANK'])
    import torch
    import training_state
    namespace = dict(__name__='__main__', __file__=str(HERE/'small_sft_forward_cache_run.py'),
        _compressed_extension=extension, _install_sustained=shared.install_sustained,
        _configure_sustained=configure)
    with shared.evidence_only_exports(torch, training_state, {}) as skipped:
        try:
            source = shared.recipe_source((HERE/'small_sft_forward_cache_run.py').read_text())
            exec(compile(source, __file__+':recipe', 'exec'), namespace)
        finally:
            output.mkdir(parents=True, exist_ok=True)
            (output/f'rank{rank}.unbind-inputs.json').write_text(
                json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
            (output/f'rank{rank}.binary-export-policy.json').write_text(json.dumps(dict(
                skipped=skipped, model_binaries_written=0, diagnostic=True), indent=2)+'\n')
