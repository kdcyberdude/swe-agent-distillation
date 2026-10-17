"""Capture the proven native pilot's first gradients before AVG, clip or Adam.

Keep its original three genuine updates, providers and acceptance gates. A
read-only CPU copy supplies the missing common-checkpoint diagnostic control.
"""
import argparse
import hashlib
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_native_gelu_product_run as parent
except ImportError:
    import large_sft_native_gelu_product_run as parent

base=parent.base


def capture(namespace):
    if namespace['repetition']!=0:return
    from safetensors.torch import save_file
    torch=namespace['torch'];plan=namespace['plan'];rank=namespace['rank']
    assert namespace['initial_digest']==plan['diagnostic_initial_adapter_sha256']
    parameters=namespace['selected'];names=namespace['parameter_names']
    assert len(parameters)==len(names)==220
    tensors={};rows=[]
    for index,(name,parameter) in enumerate(zip(names,parameters)):
        gradient=parameter.grad
        assert gradient is not None and gradient.dtype==torch.bfloat16
        value=gradient.detach().cpu().contiguous().clone()
        assert bool(torch.isfinite(value).all())
        key=f'gradient_{index:03d}';tensors[key]=value
        rows.append(dict(name=name,key=key,shape=list(value.shape),
            sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()))
    assert sum(value.numel() for value in tensors.values())==43827200
    path=namespace['output']/f'rank{rank}.warm_gradients.safetensors'
    assert not path.exists();save_file(tensors,str(path))
    base.write(namespace['output']/f'rank{rank}.warm_gradients.json',dict(rank=rank,repetition=0,
        stage='Before original NCCL AVG, clipping or Adam; one original full document on native data rank',
        initial_adapter_sha256=namespace['initial_digest'],input_ids_sha256=hashlib.sha256(namespace['ids'].detach().cpu().numpy().tobytes()).hexdigest(),
        loss_start=namespace['example']['loss_start'],global_target_tokens=2027,loss_world_size_scale=6,
        tensors=dict(path=str(path),sha256=base.sha(path)),parameters=rows,source_sha256=plan['source_sha256']))


def rank_main(plan,output):
    original=base.capture_local_gradients;base.capture_local_gradients=capture
    try:return parent.rank_main(plan,output)
    finally:
        assert base.capture_local_gradients is capture
        base.capture_local_gradients=original


def validate_plan(plan):
    checked=parent.validate_plan(plan)
    assert plan['capture_native_warm_gradient_bytes'] is True
    assert plan['diagnostic_initial_adapter_sha256']=='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8'
    assert plan['updates']==2 and plan['capture_local_gradients'] is False
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    if args.rank:rank_main(validate_plan(base.read(args.plan)),args.output)
    else:
        controller=FunctionType(base.controller.__code__,{**vars(base),'validate_plan':validate_plan,
            'ENTRY':Path(__file__).absolute()},'controller')
        controller(args.plan.absolute(),args.output)


if __name__=='__main__':main()
