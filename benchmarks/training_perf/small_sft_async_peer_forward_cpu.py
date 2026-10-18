"""Bounded receiver-stream protocol, cache-lifetime and worker regressions."""
import inspect

import small_sft_layer_rows_cpu as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    for before, after in [('test_small_sft_layer_rows.py', 'test_small_sft_async_peer_forward.py'),
                          ('small_sft_layer_rows_run.py', 'small_sft_async_peer_forward_run.py'),
                          ("'--output', str(output/'cli'), '--help'",
                           "'--output', str(output/'cli'), '--compressible-extension', str(root/'benchmarks/results/training_perf/small_sft70_20261016/compressible-build-v1/small_sft_compressible_ext.cpython-312-x86_64-linux-gnu.so'), '--help'")]:
        if source.count(before) != 1:
            raise ValueError('Exact CPU prerequisite runner required')
        source = source.replace(before, after, 1)
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':CPU', 'exec'), scope)
    scope['main']()
