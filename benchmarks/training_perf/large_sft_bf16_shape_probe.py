"""1024-row VJP dispatch screen using repeated retained actual gradient rows.

This is an operation-only shape test. Repeat/crop the same represented rows
for both native and candidate, and retain all-coordinate fixed FP64 gates.
It is not a capture of additional tokens or useful32K training evidence.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_bf16_linear_probe as parent
except ImportError:
    import large_sft_bf16_linear_probe as parent

BEFORE = "        original = tensors['native_gradient'].cuda()\n"
AFTER = BEFORE+'''        if incoming.shape[0] < 1024:
            repeats = (1024+incoming.shape[0]-1)//incoming.shape[0]
            incoming = incoming.repeat(repeats,1)[:1024].contiguous()
            original = original.repeat(repeats,1)[:1024].contiguous()
'''


def render_run(source):
    source = parent.render_run(source)
    assert source.count(BEFORE) == 1
    changed = source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == source
    return changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = parent.base.read(args.plan)
    assert plan['tile'] == [64,128,32]
    namespace = {**vars(parent.parent),'mm':parent.mm,'__doc__':__doc__}
    exec(compile(render_run(inspect.getsource(parent.parent.run)),__file__+':run','exec'),namespace)
    namespace['run'](plan,args.output)
