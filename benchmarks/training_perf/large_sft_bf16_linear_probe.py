"""Actual frozen-gradient BF16/FP32 GEMM tiling screen with unchanged FP64 gates.

Every captured coordinate is checked. No FP16 accumulation, scaling, model
updates or MFU qualification. Timing scope remains captured<=1024 rows.
"""
import argparse
import inspect
import os
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_actual_vjp_probe as parent
    from . import large_sft_bf16_linear as mm
except ImportError:
    import large_sft_actual_vjp_probe as parent
    import large_sft_bf16_linear as mm

base = parent.base


def render_run(source):
    before = 'tile=(64,128,32)'
    after = "tile=plan['tile']"
    assert source.count(before) == 2
    changed = source.replace(before,after)
    assert changed.replace(after,before) == source
    return changed


def run(plan,output):
    assert tuple(plan['tile']) in mm.CONFIGS
    namespace = {**vars(parent),'mm':mm,'__doc__':__doc__}
    exec(compile(render_run(inspect.getsource(parent.run)),__file__+':run','exec'),namespace)
    namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    if 'members' in plan:
        from gpu_queue import UUIDS
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
        for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest,path
        args.output.mkdir(parents=True,exist_ok=False)
        for member in plan['members']:
            selected = base.read(member)
            label = 'tile'+'x'.join(map(str,selected['tile']))
            subprocess.run([sys.executable,__file__,'--plan',member,'--output',str(args.output/label)],
                env=dict(os.environ),timeout=150,check=True)
    else:run(plan,args.output)
