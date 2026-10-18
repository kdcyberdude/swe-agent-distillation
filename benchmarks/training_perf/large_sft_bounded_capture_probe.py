"""Small native CUDA correlation/byte canary for bounded CPU trace collection."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

try:
    from . import large_sft_bounded_transport_capture as bounded
    from . import large_sft_transport_trace_analysis as analysis
    from .large_sft_marlin_resource_prepare import identity
except ImportError:
    import large_sft_bounded_transport_capture as bounded
    import large_sft_transport_trace_analysis as analysis
    from large_sft_marlin_resource_prepare import identity

base=bounded.parent.base


def validate_plan(plan):
    assert plan['physical_gpu']==3 and plan['worker_seconds']==90 and plan['rows']==1024
    assert plan['tagged_calls']==8 and plan['untagged_calls_before']==plan['untagged_calls_after']==3
    assert plan['layer']==20 and plan['projection']=='mlp.gate_proj'
    assert plan['checkpoint_identity']['stat']==identity(plan['checkpoint_identity'])['stat']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(base.read(args.plan))
    assert 'torch' not in sys.modules
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']=os.environ['CUDA_DEVICE_MAX_COPY_CONNECTIONS']='8'
    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded90s capture canary')));signal.alarm(90)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(3)
    props=torch.cuda.get_device_properties(3)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][3].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(2**30/props.total_memory,3)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    prefix='model.language_model.layers.20.mlp.gate_proj'
    with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
        raw=reader.get_tensor(prefix+'.weight_packed').cuda(3);scales=reader.get_tensor(prefix+'.weight_scale').cuda(3)
    n,kp=raw.shape;k=kp*8;assert (n,k)==(21504,5376)
    packed=ops.gptq_marlin_repack(raw.t().contiguous(),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
    permuted=marlin.marlin_permute_scales(scales.t().contiguous(),size_k=k,size_n=n,group_size=32,is_a_8bit=False)
    del raw,scales
    x=(torch.randn((1024,k),generator=torch.Generator().manual_seed(732),dtype=torch.bfloat16)*.01).cuda(3)
    workspace=marlin.marlin_make_workspace_new(x.device,max_blocks_per_sm=4)
    def operation(inputs,spec):
        return ops.marlin_gemm(inputs,None,packed,None,permuted,None,None,None,workspace,
            scalar_types.uint4b8,1024,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
    for _ in range(3):reference=operation(x,{})
    torch.cuda.synchronize(3);args.output.mkdir(parents=True,exist_ok=False)
    native=SimpleNamespace(_native_forward=operation);spec=dict(group_shape=(n,k),layer=20,stem=prefix)
    capture=bounded.Capture(dict(torch=torch,native=native,rank=3,output=args.output))
    def check():
        actual=native._native_forward(x,spec)
        assert torch.equal(actual.view(torch.int16),reference.view(torch.int16)) and bool(torch.isfinite(actual).all())
    for _ in range(3):check()
    with capture.CPU_window():
        for _ in range(8):check()
    for _ in range(3):check()
    torch.cuda.synchronize(3);proof=capture.finish();signal.alarm(0)
    assert native._native_forward is operation and proof['bytes']<8*2**20
    peak=torch.cuda.max_memory_reserved(3);assert peak<=2**30
    base.write(args.output/'GPU_checks.json',dict(all14_native_outputs_exact=True,
        trace=proof,peak_GPU_reserved_bytes=peak,native_forward_restored=True))
    parsed=analysis.analyze(base.read(proof['path']),3,range(20,21),8)
    assert parsed['CUDA_Marlin_kernels']==14 and parsed['native_CPU_dispatches']==8
    assert parsed['matched_CUDA_Marlin_kernels']==8 and len(parsed['unmatched_CUDA_Marlin_kernels'])==6
    assert parsed['all_native_CPU_dispatches_have_correlated_Marlin'] and parsed['native_annotations_without_CPU_dispatch']==0
    report=dict(complete=True,passed=True,all14_native_outputs_exact=True,
        all8_tagged_dispatches_and6_outside_window_kernels_accounted=True,trace=proof,
        parsed={k:parsed[k] for k in ('CUDA_Marlin_kernels','native_CPU_dispatches','matched_CUDA_Marlin_kernels','native_annotations_without_CPU_dispatch')},
        peak_GPU_reserved_bytes=peak,actual_SFT_FLOPs_credited=0,model_profile_admitted=False,MFU_qualified=False)
    assert report['peak_GPU_reserved_bytes']<=2**30;base.write(args.output/'result.json',report)


if __name__=='__main__':main()
