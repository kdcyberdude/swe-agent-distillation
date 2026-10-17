"""Queue-bounded compression integration tests and native CLI restoration."""
import inspect

import small_sft_layer_rows_cpu as parent


def main():
    source = inspect.getsource(parent.main)
    for before, after in [
        ("str(root/'benchmarks/training_perf/test_small_sft_layer_rows.py'),",
         "str(root/'benchmarks/training_perf/test_small_sft_gradient_layout.py'), str(root/'benchmarks/training_perf/test_small_sft_compressible_binding.py'),"),
        ('small_sft_layer_rows_run.py','small_sft_compressible_run.py'),
        ("'--help'],", "'--compressible-extension',str(root/'benchmarks/results/training_perf/small_sft70_20261016/compressible-build-v1/small_sft_compressible_ext.cpython-312-x86_64-linux-gnu.so'),'--help'],"),
    ]:
        if source.count(before)!=1:
            raise ValueError('Exact CPU test runner required')
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':CPU','exec'),scope)
    scope['main']()


if __name__ == '__main__':
    main()
