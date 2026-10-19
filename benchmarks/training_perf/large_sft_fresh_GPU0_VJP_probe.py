"""RTX5090 tile screen using the nineteen retained GPU2 BF16 operand pairs.

The operands are actual GPU2 training inputs, reused as representatives of two
frozen-VJP matrix geometries. They are not captured GPU0 inputs or evidence for
all target layers. Keep original FP64, zero, tail-prefix and cost gates.
"""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_fresh_GPU2_VJP_probe as gpu2
except ImportError:
    import large_sft_fresh_GPU2_VJP_probe as gpu2

parent=gpu2.parent
base=parent.base
TILES=parent.TILES
TAILS=parent.TAILS
POLICY=parent.POLICY
expected_stems=gpu2.expected_stems
SEAMS={name:list(changes) for name,changes in gpu2.SEAMS.items()}
SEAMS['validate_plan']=[(before,after.replace("plan['physical_gpu']==2","plan['physical_gpu']==0")) for before,after in SEAMS['validate_plan']]
SEAMS['run']=[("os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[4]","os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[0]"),
    ("==UUIDS[4].lower()","==UUIDS[0].lower()"),("physical_gpu=4","physical_gpu=0")]
SEAMS['closed']=[("['actual_GPU4_VJP_inputs']","['actual_GPU2_VJP_inputs']"),("report['physical_gpu']==4","report['physical_gpu']==0")]
namespace={**vars(parent),'TILES':TILES,'expected_stems':expected_stems,'__doc__':__doc__}
for name,changes in SEAMS.items():
    exec(compile(gpu2.source(getattr(parent,name),changes),__file__+':same_gates_representative_GPU2_inputs_on_GPU0_'+name,'exec'),namespace)
validate_cases=namespace['validate_cases'];validate_plan=namespace['validate_plan'];summarize=namespace['summarize']
run=namespace['run'];closed_operation=namespace['closed']


def closed(directory):
    return {**closed_operation(directory),'schema':'large_sft_fresh_GPU0_representative_VJP_readout_v1','physical_gpu':0,
        'operand_capture_physical_gpu':2,'operands_are_actual_target_GPU0_inputs':False,
        'all_target_layer_inputs_qualified':False,'scope':__doc__}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
