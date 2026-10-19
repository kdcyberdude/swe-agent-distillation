"""GPU2 actual-input FP64/cost screen of the already selected BF16/FP32 tile.

Reuse the original full-coordinate native/candidate gates, six representative
tail prefixes, zero tests, timing protocol and resource bounds. No model gain
or held-out quality follows from this operation screen.
"""
import argparse
import inspect
import json
from pathlib import Path

try:
    from . import large_sft_fresh_VJP_probe as parent
    from . import large_sft_fresh_GPU2_wait_model as capture
except ImportError:
    import large_sft_fresh_VJP_probe as parent
    import large_sft_fresh_GPU2_wait_model as capture

base=parent.base
TILES=((64,128,32),)
TAILS=parent.TAILS
POLICY=parent.POLICY


def expected_stems():return set(capture.STEMS)


def source(function,changes):
    original=inspect.getsource(function);changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


SEAMS={
    'validate_cases':[("len(rows)==16","len(rows)==19")],
    'validate_plan':[("plan['physical_gpu']==4","plan['physical_gpu']==2"),
        ("proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880",
         "proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks'] and proof['full_model_memory_admitted_for_this_short_run']"),
        ("report['rank']==4","report['rank']==2"),("report['actual_GPU4_VJP_inputs']","report['actual_GPU2_VJP_inputs']")],
    'summarize':[("len(rows)==16","len(rows)==19")],
    'run':[("os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[4]","os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[2]"),
        ("==UUIDS[4].lower()","==UUIDS[2].lower()"),("physical_gpu=4","physical_gpu=2")],
    'closed':[("['actual_GPU4_VJP_inputs']","['actual_GPU2_VJP_inputs']"),("report['physical_gpu']==4","report['physical_gpu']==2")],
}
namespace={**vars(parent),'TILES':TILES,'expected_stems':expected_stems,'__doc__':__doc__}
for name,changes in SEAMS.items():
    exec(compile(source(getattr(parent,name),changes),__file__+':same_gate_actual_GPU2_'+name,'exec'),namespace)
validate_cases=namespace['validate_cases'];validate_plan=namespace['validate_plan'];summarize=namespace['summarize']
run=namespace['run'];closed_operation=namespace['closed']


def closed(directory):
    return {**closed_operation(directory),'schema':'large_sft_fresh_GPU2_VJP_readout_v1','physical_gpu':2,
        'selected_tile_only':list(TILES[0]),'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
