"""Same original TRAIN49 controls with an explicit forecast-backed1GiB output cap."""
import argparse
from pathlib import Path
from types import FunctionType

previous=__import__('baseline32k-small-grpo-task49-controls-v1')
HERE=previous.HERE
PREP=HERE/'baseline32k-small-grpo-task49-continuation-readiness-PREP-v2.json'
BOUNDS=dict(previous.BOUNDS,output_bytes=2**30)
scope=dict(previous.scope,__file__=__file__,PREP=PREP,BOUNDS=BOUNDS)
gate=FunctionType(previous.gate.__code__,scope,previous.gate.__name__)
work=FunctionType(previous.work.__code__,scope,previous.work.__name__)
code=previous.controls.__code__;before='baseline32k-small-grpo-task49-controls-v1';after='baseline32k-small-grpo-task49-controls-v2'
if code.co_consts.count(before)!=1:raise ValueError('One actual owned controls prefix')
changed=code.replace(co_consts=tuple(after if v==before else v for v in code.co_consts))
if changed.replace(co_consts=tuple(before if v==after else v for v in changed.co_consts))!=code:raise ValueError('Exact controller-prefix inverse')
controls=FunctionType(changed,scope,previous.controls.__name__)
scope.update(gate=gate,work=work,controls=controls)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--controls',action='store_true');mode.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--after-receipt');parser.add_argument('--after-receipt-sha256')
    args=parser.parse_args()
    if not args.controls and not args.worker:print('{"default_off":true,"original_controls_source_inverse":true,"explicit_output_cap_bytes":1073741824,"GPU_Docker_framework_network_calls":0}')
    else:
        previous.old.require(args.output is not None and args.after_receipt and args.after_receipt_sha256,'Root-coordinated exact owned output/current receipt')
        (controls if args.controls else work)(args)
