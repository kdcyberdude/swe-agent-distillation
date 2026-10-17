"""Capture/replay joined GEMMs below native QKV and gate/up source forks."""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_actual_local9_frozen_forward as parent
except ImportError:
    import large_sft_actual_local9_frozen_forward as parent

base=parent.base
SHAPES={(16384,5376),(5376,8192),(43008,5376),(5376,21504)}


def signature(value):
    return (value.data_ptr(),tuple(value.shape),tuple(value.stride()),value._version,str(value.dtype),str(value.device))


@contextmanager
def group_binding(torch,marlin,store):
    original=marlin.apply_gptq_marlin_linear;prepared={}
    def forward(inputs,weight,scales,*args,**kwargs):
        n,k=kwargs['output_size_per_partition'],kwargs['input_size_per_partition']
        assert (n,k) in SHAPES and kwargs['use_fp32_reduce'] is True and kwargs['input_dtype']==torch.bfloat16
        stamp=(signature(weight),signature(scales))
        if stamp not in prepared:
            prepared[stamp]=dict(packed_weight_sha256=hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                scale_sha256=hashlib.sha256(scales.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
        descriptor=dict(layer=9,stem=f'groupN{n}K{k}',shape=[n,k],**prepared[stamp])
        return store.operation(lambda value,spec:original(value,weight,scales,*args,**kwargs),inputs,descriptor)
    marlin.apply_gptq_marlin_linear=forward
    try:yield
    finally:
        assert marlin.apply_gptq_marlin_linear is forward;marlin.apply_gptq_marlin_linear=original


@contextmanager
def binding(native,store):
    # Install only after the original worker maps its single CUDA device.
    import qat_bf16_recomputed_policy_v25 as factory
    original=factory.make_policy;scope=None
    def make_policy(*args,**kwargs):
        nonlocal scope
        assert scope is None and native.torch.cuda.is_initialized()
        policy=original(*args,**kwargs)
        from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
        scope=group_binding(native.torch,marlin,store);scope.__enter__()
        return policy
    factory.make_policy=make_policy
    try:yield
    finally:
        assert factory.make_policy is make_policy;factory.make_policy=original
        if scope is not None:scope.__exit__(None,None,None)


def run(plan,output):
    reference=plan.get('frozen_forward_reference')
    if reference is not None:
        assert base.sha(reference['path'])==reference['sha256']
        saved=base.read(reference['path'])
        assert saved['cache_granularity']=='joined_native_projection_groups' and saved['all4_group_shapes_present']
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    selected=FunctionType(parent.run.__code__,{**vars(parent),'binding':binding,'__doc__':__doc__},'run')
    try:return selected(plan,output)
    finally:
        path=output/'frozen_forward_cache.json'
        if path.exists():
            report=base.read(path);shapes={r['stem'] for r in report['records']}
            all4=shapes=={f'groupN{n}K{k}' for n,k in SHAPES}
            report.update(cache_granularity='joined_native_projection_groups',all4_group_shapes_present=all4)
            report['complete']=report['complete'] and all4;base.write(path,report)
            result=output/'result.json'
            if result.exists():
                data=base.read(result);data.update(joined_GEMM_hook_restored=True,all4_group_shapes_present=all4)
                base.write(result,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
