"""One diagnostic update with actual local gradients and decoder boundaries."""
import argparse
import inspect
import json
import linecache
import os
from pathlib import Path
import sys

import small_sft62_sustained_worker as shared
import small_sft62_residual_observed_worker as rms_recipe
from small_sft62_local_capture import Capture

HERE = Path(__file__).resolve().parent


def configure(runner, capture):
    original = runner.load
    def selected(path,name):
        module = original(path,name)
        if path.name == 'sft.py':
            source = shared.replace_exact(inspect.getsource(module.main), [
                ('    measured_loop_start = None\n',
                 '    _local_capture.attach(parameters, parameter_names)\n'
                 '    _local_capture.attach_decoder(policy)\n    measured_loop_start = None\n'),
                ('    for repetition in range(args.repeats + 1):\n',
                 '    for repetition in range(args.repeats + 1):\n        _local_capture.set_update(repetition)\n'),
            ])
            key = __file__+':native_diagnostic'
            linecache.cache[key] = (len(source),None,source.splitlines(True),key)
            scope = dict(module.main.__globals__, _local_capture=capture)
            exec(compile(source,key,'exec'),scope)
            module.main = scope['main']
        return module
    if runner.main.__globals__ is not vars(runner):
        raise ValueError('Actual runner loader scope required')
    runner.load = selected


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--rms', action='store_true')
    a = p.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    sys.argv = [__file__, '--output', str(a.output), '--candidate', 'optimized',
        '--attention-cache', '--resident-cache', '--repeats', '1']
    import torch
    import training_state
    capture = Capture(torch,rank=rank,output=a.output)
    namespace = dict(__name__='__main__', __file__=str(HERE/'small_sft_forward_cache_run.py'),
        _compressed_extension=a.extension, _install_sustained=shared.install_sustained,
        _configure_sustained=lambda runner:configure(runner,capture))
    try:
        with shared.evidence_only_exports(torch,training_state,{}):
            source = (rms_recipe.recipe_source if a.rms else shared.recipe_source)(
                (HERE/'small_sft_forward_cache_run.py').read_text())
            exec(compile(source,__file__+':recipe','exec'),namespace)
    finally:
        capture.close()
        (a.output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
        path = a.output/'result.json'
        if rank == 0 and path.exists():
            result = json.loads(path.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; synchronized local-gradient/decoder copies, no performance qualification'
            path.write_text(json.dumps(result,indent=2)+'\n')
