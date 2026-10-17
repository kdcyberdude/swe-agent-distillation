"""Diagnose cross-SM MLP drift separately from unchanged FP64 accuracy gates.

The strict byte-identity screen is retained as failed. This diagnostic does not
admit training; full-model prospective gradient and quality gates remain needed.
"""
import argparse
import inspect
import linecache
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_mlp_peer_probe as parent
except ImportError:
    import large_sft_mlp_peer_probe as parent

SEAMS = (
    ("            reference_path = output/f'layer{layer}.{name}.gpu2.safetensors'\n",
     "            reference_path = Path(plan['control_directory'])/f'layer{layer}.{name}.gpu2.safetensors'\n"),
    ('            same = {}\n', '            same,drift = {},{}\n'),
    ('            checks = {}\n',
     '                for key,value in tensors.items():\n'
     '                    current = value.double()\n'
     '                    control = original[key].cuda().double()\n'
     '                    error = current-control\n'
     '                    norm = control.norm()\n'
     '                    rms = control.square().mean().sqrt()\n'
     '                    drift[key] = dict(relative_L2=float(error.norm()/norm.clamp_min(1e-300)),\n'
     '                        max_absolute_over_control_RMS=float(error.abs().max()/rms.clamp_min(1e-300)),\n'
     '                        differing_elements=int((current != control).sum()),elements=value.numel())\n'
     '                    del current,control,error,norm,rms\n'
     '            checks = {}\n'),
    ('            passed = all(same.values()) and all(c[\'finite\'] and c[\'relative_L2\'] <= .005\n',
     '            passed = all(c[\'finite\'] and c[\'relative_L2\'] <= .005\n'),
    ('                comparisons=checks,reuse=reuse_stats,passed=passed))\n',
     '                comparisons=checks,cross_SM_drift=drift,reuse=reuse_stats,passed=passed))\n'),
    ("            assert passed,'Cross-SM MLP byte or fixed FP64 primitive gate failed'\n",
     "            assert passed,'Fixed FP64 primitive gate failed; no training admission'\n"))


def source():
    original = inspect.getsource(parent.member)
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return changed


def member(plan,output,card):
    assert card == 5
    for path,digest in plan['control_tensors'].items():assert parent.base.sha(path) == digest
    changed = source()
    filename = __file__+':diagnostic'
    linecache.cache[filename] = (len(changed),None,changed.splitlines(True),filename)
    namespace = {**vars(parent),'__doc__':__doc__}
    exec(compile(changed,filename,'exec'),namespace)
    return namespace['member'](plan,output,card)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--member',type=int,choices=(5,))
    args = parser.parse_args()
    plan = parent.base.read(args.plan)
    if args.member is not None:member(plan,args.output,args.member)
    else:
        for path,digest in plan['source_sha256'].items():assert parent.base.sha(path) == digest
        subprocess.run([sys.executable,__file__,'--plan',str(args.plan),'--output',str(args.output),
            '--member','5'],check=True,timeout=130)
        rows = [parent.base.read(Path(plan['control_directory'])/'gpu2.result.json'),
            parent.base.read(args.output/'gpu5.result.json')]
        parent.base.write(args.output/'result.json',dict(schema='large_sft_cross_SM_MLP_numeric_diagnostic_v1',
            ranks=rows,source_sha256=plan['source_sha256'],all_fixed_FP64_primitive_gates_passed=all(
                r['passed'] and r['complete'] for r in rows),strict_byte_identity_required_for_original_candidate=True,
            training_admitted=False,MFU_qualified=False,training_quality_qualified=False))
