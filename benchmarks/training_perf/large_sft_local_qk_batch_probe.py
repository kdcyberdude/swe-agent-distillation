"""Strict full-output byte gate before retained full-coordinate FP64 screening."""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_local_batched_forward_probe as parent
    from . import large_sft_local_qk_batch as candidate
except ImportError:
    import large_sft_local_batched_forward_probe as parent
    import large_sft_local_qk_batch as candidate

base = parent.base


def run(plan,output):
    original = inspect.getsource(parent.run)
    before = '    for start in range(0,total,128):\n'
    after = '''    assert report['full_forward_BF16_bytes_equal'], 'Strict QK-batching full forward BF16 byte gate'
    for start in range(0,total,128):
'''
    assert original.count(before) == 1
    changed = original.replace(before,after)
    assert changed.replace(after,before) == original
    namespace = {**vars(parent),'candidate':candidate}
    exec(compile(changed,__file__+':strict_then_full_FP64','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
