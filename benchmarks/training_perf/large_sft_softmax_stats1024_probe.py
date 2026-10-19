"""Match model no-fill allocation policy and test cached1024-thread rows."""
import argparse
import inspect
import linecache
from pathlib import Path

try:
    from . import large_sft_softmax_stats_probe as parent
    from . import large_sft_native_softmax_stats1024 as stats
except ImportError:
    import large_sft_softmax_stats_probe as parent
    import large_sft_native_softmax_stats1024 as stats

SEAMS = (
    ('    torch.use_deterministic_algorithms(True)\n',
     '    torch.use_deterministic_algorithms(True)\n'
     '    torch.utils.deterministic.fill_uninitialized_memory = False\n'),
    ("    report = dict(schema='large_sft_cached_softmax_operation_screen_v1',physical_gpu=card,\n",
     "    report = dict(schema='large_sft_cached_softmax1024_operation_screen_v1',physical_gpu=card,\n"
     '        fill_uninitialized_memory=torch.utils.deterministic.fill_uninitialized_memory,\n'))


def source():
    original = inspect.getsource(parent.run)
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return changed


def run(plan,output):
    changed = source()
    filename = __file__+':screen'
    linecache.cache[filename] = (len(changed),None,changed.splitlines(True),filename)
    namespace = {**vars(parent),'stats':stats,'__doc__':__doc__}
    exec(compile(changed,filename,'exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(parent.base.read(args.plan),args.output)
