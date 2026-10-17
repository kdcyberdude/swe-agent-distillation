"""Queue-owned grouped-query source, address, output and weighted-VJP checks."""
import inspect

import small_sft_layer_rows_cpu as parent


def main():
    source = inspect.getsource(parent.main)
    for before, after in [('test_small_sft_layer_rows.py','test_small_sft_forward_gqa_rows.py'),
                          ('small_sft_layer_rows_run.py','small_sft_forward_gqa_rows_probe.py')]:
        if source.count(before) != 1:
            raise ValueError('Exact bounded CPU runner required')
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':CPU','exec'),scope)
    scope['main']()


if __name__ == '__main__':
    main()
