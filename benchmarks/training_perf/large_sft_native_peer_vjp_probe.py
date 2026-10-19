"""Native BF16/FP32-accumulation VJPs on the peer GPU, actual captured inputs."""
import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_actual_vjp_probe as parent
except ImportError:
    import large_sft_actual_vjp_probe as parent

SEAMS = (("plan['physical_gpu'] == 2","plan['physical_gpu'] in (2,5)"),
    ("os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[2]",
     "os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[plan['physical_gpu']]"))


def transform(source):
    changed = source
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == source
    return changed


def matmul(torch,left,right,ignored,*,tile):return left@right


def run(plan,output):
    native = SimpleNamespace(operand_scale=lambda *args:None,matmul=matmul)
    namespace = {**vars(parent),'mm':native}
    exec(compile(transform(inspect.getsource(parent.run)),__file__+':native_peer','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(parent.base.read(args.plan),args.output)
