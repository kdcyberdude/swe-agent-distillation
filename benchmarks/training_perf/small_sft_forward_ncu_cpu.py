"""Bounded original-call/NVTX command checks and probe CLI before hardware use."""
import inspect

import small_sft_layer_rows_cpu as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    for before,after in [('test_small_sft_layer_rows.py','test_small_sft_forward_ncu.py'),
                         ('small_sft_layer_rows_run.py','small_sft_forward_ncu_probe.py')]:
        assert source.count(before) == 1
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':CPU','exec'),scope)
    scope['main']()
