"""Source/body invariants, CLI and four explicit-target compile-only cases."""
import inspect

import small_sft_layer_rows_cpu as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    for before, after in [
        ('test_small_sft_layer_rows.py','test_small_sft_forward_pipeline.py'),
        ('small_sft_layer_rows_run.py','small_sft_forward_pipeline_probe.py'),
        ('    rows = []',
         "    commands.append([str(root/'benchmarks/.venv/bin/python'), str(root/'benchmarks/results/training_perf/small_sft70_20261016/offline_forward_pipeline_v1.py')])\n    rows = []"),
        ('timeout=45,','timeout=110,'),
    ]:
        if source.count(before) != 1:
            raise ValueError('Exact CPU prerequisite runner required')
        source = source.replace(before,after,1)
    namespace = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':CPU','exec'),namespace)
    namespace['main']()
