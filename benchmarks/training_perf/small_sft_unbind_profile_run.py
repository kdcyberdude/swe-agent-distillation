"""Profile the current R12288 recipe on all ranks in one diagnostic cohort."""
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType

import small_sft_shape_profile_run as shape
import small_sft_unbind_run as recipe
from small_sft_zero_reconstruction_profile import CallScopes


def rewrite(source):
    private = FunctionType(shape.rewrite.__code__, {**shape.rewrite.__globals__, 'recipe': recipe})
    source = private(source)
    before = '    def configure(module):\n'
    after = before + '        module = _call_scopes.configure(module)\n'
    if source.count(before) != 1:
        raise ValueError('Exact current cache configuration required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Current profile composition source inverse failed')
    return changed


def native_scopes(module, torch, output, rank):
    from small_sft_shape_profile import ShapeScopes
    original = module.main

    class Anchors(ShapeScopes):
        def __init__(self):
            super().__init__()
            self.observed = 0
            self.anchors = []

        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            if operation not in self.operations:
                return super().__torch_dispatch__(operation, types, args, kwargs)
            self.observed += 1
            if self.observed % 200 != 1:
                return super().__torch_dispatch__(operation, types, args, kwargs)
            index = len(self.anchors)
            before = time.time_ns()
            monotonic = time.monotonic_ns()
            with torch.profiler.record_function(f'ClockAnchor/id={index}'):
                entered = time.time_ns()
                self.anchors.append(dict(id=index, wall_before_ns=before, wall_entered_ns=entered,
                                         monotonic_before_ns=monotonic))
                return super().__torch_dispatch__(operation, types, args, kwargs)

    def main():
        scopes = Anchors()
        completed = False
        try:
            with scopes:
                result = original()
            completed = True
            return result
        finally:
            output.mkdir(parents=True, exist_ok=True)
            (output/f'rank{rank}.shape-scopes.json').write_text(json.dumps(dict(
                diagnostic=True, completed=completed, counts=dict(scopes.counts), anchors=scopes.anchors,
                clock_scope='CPU annotation start lies between wall_before_ns and wall_entered_ns. '
                            'GPU-to-CPU cross-device calibration remains to be bounded from runtime launches '
                            'and existing synchronizations; same-cohort traces alone are not proof.',
                scope='Original ATen operations, no tensor references retained, copies or added CUDA fences. '
                      'Every 200th labeled operation adds a CPU wall/monotonic anchor.'), indent=2)+'\n')
    module.main = main
    return module


if __name__ == '__main__':
    if '--profile' not in sys.argv or '--profile-all' not in sys.argv or '--profile-rank' in sys.argv:
        raise ValueError('Explicit --profile --profile-all without a separate rank required')
    sys.argv.remove('--profile-all')
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    sys.argv.extend(['--profile-rank', str(rank)])
    output = Path(sys.argv[sys.argv.index('--output')+1])
    import torch
    scopes = CallScopes(torch)
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__', __file__=str(path), _call_scopes=scopes,
                     _shape_native=lambda module: native_scopes(module, torch, output, rank))
    try:
        exec(compile(rewrite(path.read_text()), __file__+':profile', 'exec'), namespace)
    finally:
        scopes.restore()
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        (output/f'rank{rank}.MLP-call-scopes.json').write_text(json.dumps(dict(
            diagnostic=True, hooks_restored=not scopes.hooks and not scopes.builds,
            scope='Same-cohort all-rank profile of current R12288 unbind/sparse-score/cache recipe; '
                  'CPU operand, peer/own and clock annotations only. No throughput qualification.'), indent=2)+'\n')
