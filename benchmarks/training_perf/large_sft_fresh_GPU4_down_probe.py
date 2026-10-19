"""Original full-coordinate FP64/cost protocol for seven actual down VJPs.

This geometry has incoming width5376 and output width21504. Require its own
actual warm operands; the gate/up operation proof cannot admit this dispatch.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_fresh_VJP_probe as parent
    from . import large_sft_fresh_GPU2_VJP_probe as seams
    from . import large_sft_fresh_GPU4_down_capture as capture
except ImportError:
    import large_sft_fresh_VJP_probe as parent
    import large_sft_fresh_GPU2_VJP_probe as seams
    import large_sft_fresh_GPU4_down_capture as capture

base=parent.base
TILES=parent.TILES
TAILS=parent.TAILS
POLICY=parent.POLICY


def expected_stems():return set(capture.STEMS)


SEAMS={
    'validate_cases':[("len(rows)==16","len(rows)==7"),
        ("n==(16384 if '.self_attn.' in spec['stem'] else 21504) and k==5376","n==5376 and k==21504")],
    'validate_plan':[("proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880",
        "proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks'] and proof['full_model_memory_admitted_for_this_short_run']"),
        ("not report['selective_fast_VJP']","report['selective_fast_VJP']"),
        ("report['actual_GPU4_VJP_inputs']","report['actual_GPU4_down_VJP_inputs']")],
    'summarize':[("len(rows)==16","len(rows)==7")],
    'closed':[("['actual_GPU4_VJP_inputs']","['actual_GPU4_down_VJP_inputs']")],
}
namespace={**vars(parent),'expected_stems':expected_stems,'__doc__':__doc__}
for name,changes in SEAMS.items():
    exec(compile(seams.source(getattr(parent,name),changes),__file__+':same_gates_actual_down_'+name,'exec'),namespace)
validate_cases=namespace['validate_cases'];validate_plan=namespace['validate_plan'];summarize=namespace['summarize']
run=FunctionType(parent.run.__code__,namespace,'run')
closed_operation=namespace['closed']


def closed(directory):
    return {**closed_operation(directory),'schema':'large_sft_fresh_GPU4_down_VJP_readout_v1','physical_gpu':4,
        'geometry':dict(incoming_width=5376,output_width=21504),'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
