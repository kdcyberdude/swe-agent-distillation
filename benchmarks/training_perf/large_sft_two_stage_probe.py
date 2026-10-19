"""Screen two-stage linear contractions with fixed native/FP64 accuracy gates.

Real retained QKV inputs and decoded BF16 QAT weights are unchanged. Seeded
MLP/down/o and incoming-gradient cases are operation screens, not training
qualification. A failed numerical or speed screen forbids model integration.
"""
import inspect
import os
from pathlib import Path
import re
import subprocess
import sys

try:
    from . import large_sft_fp16_accum_probe as parent
    from . import large_sft_two_stage_mm as mm
except ImportError:
    import large_sft_fp16_accum_probe as parent
    import large_sft_two_stage_mm as mm

base = parent.base


def arithmetic_present(ptx):
    return ('mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16' in ptx
            and re.search(r'\badd(?:\.[a-z0-9]+)*\.f32(?:x2)?\b',ptx) is not None)


def render_run(source):
    source = parent.render_run(source)
    before = "split_k=plan['fp16_split_k'], timing=timings,"
    after = "tile=plan['tile'], timing=timings,"
    assert source.count(before) == 1
    return source.replace(before,after,1)


def run(plan,output):
    import torch
    assert tuple(plan['tile']) in mm.TILES
    cache = {}
    captured = set()
    def record(compiled,shape):
        if shape in captured:return
        ptx = compiled.asm['ptx']
        output.mkdir(parents=True,exist_ok=True)
        name = 'x'.join(map(str,shape))
        (output/(name+'.ptx')).write_text(ptx)
        assert arithmetic_present(ptx)
        base.write(output/(name+'.kernel.json'),dict(shape=shape,tile=plan['tile'],
            registers=compiled.n_regs,spills=compiled.n_spills,
            shared_bytes=compiled.metadata.shared,FP16_MMA_FP32_external_accumulator=True))
        captured.add(shape)
    def candidate(left,right):
        key = (right.data_ptr(),right._version,tuple(right.shape),tuple(right.stride()))
        if key not in cache:
            assert len(cache) < 2
            cache[key] = mm.operand_scale(torch,right)
        return mm.matmul(torch,left,right,cache[key],tile=plan['tile'],record=record)
    namespace = {**vars(parent.parent),'_candidate':candidate,
                 '_clear_cache':cache.clear,'_scope':__doc__}
    exec(compile(render_run(inspect.getsource(parent.parent.run)),__file__+':run','exec'),namespace)
    namespace['run'](plan,output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    if 'members' in plan:
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
        for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest,path
        args.output.mkdir(parents=True,exist_ok=False)
        for member in plan['members']:
            selected = base.read(member)
            assert selected['gpu'] in (2,5) and selected['uuid'] == plan['GPU_UUIDs'][selected['gpu']]
            label = 'gpu'+str(selected['gpu'])+'-tile'+'x'.join(map(str,selected['tile']))
            subprocess.run([sys.executable,__file__,'--plan',member,'--output',str(args.output/label)],
                env={**os.environ,'CUDA_VISIBLE_DEVICES':selected['uuid']},timeout=180,check=True)
    else:
        run(plan,args.output)
