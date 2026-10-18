"""Source/dtype/ownership regressions, CLI and full useful-product compile proof."""
import inspect

import small_sft_layer_rows_cpu as parent


if __name__ == '__main__':
    source = inspect.getsource(parent.main)
    for before,after in [
        ('test_small_sft_layer_rows.py','test_small_sft_qk_replay_half.py'),
        ('small_sft_layer_rows_run.py','small_sft_qk_replay_half_probe.py'),
        ('    rows = []',"    commands.append([str(root/'benchmarks/.venv/bin/python'), str(root/'benchmarks/results/training_perf/small_sft70_20261016/qk_replay_half_offline_v3.py')])\n    rows = []"),
        ('timeout=45,','timeout=150,'),
    ]:
        if source.count(before) != 1:
            raise ValueError('Exact bounded CPU runner required')
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':CPU','exec'),scope)
    scope['main']()
