"""Bounded event-only stage protocol, original-cost-body and CLI gate."""
import inspect

import small_sft_layer_rows_cpu as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    for before, after in [('test_small_sft_layer_rows.py', 'test_small_sft_head_pair_full_marker.py'),
                          ('small_sft_layer_rows_run.py', 'small_sft_head_pair_full_marker_probe.py')]:
        if source.count(before) != 1:
            raise ValueError('Exact CPU prerequisite runner required')
        source = source.replace(before, after, 1)
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(source, __file__+':CPU', 'exec'), scope)
    scope['main']()
