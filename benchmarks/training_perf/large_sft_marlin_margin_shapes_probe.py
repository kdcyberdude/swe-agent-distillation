"""Six actual checkpoint group geometries and all six natural tails on GPU3.

Seeded BF16 input proxies establish forward numerical/ABI semantics and cost,
not current model-input accuracy or MFU. Native/public and128/124 use the same
represented operands and original fixed FP64/excess/finite/outlier policy.
"""
import argparse
import gc
import os
from pathlib import Path
import resource
import signal
import statistics
import time

try:
    from . import large_sft_run as base,large_sft_marlin_margin_shapes as candidate
    from .large_sft_marlin_resource_prepare import identity
    from .large_sft_marlin_resource_probe import measure
    from .large_sft_marlin_fused_vjp_probe import accurate,POLICY
except ImportError:
    import large_sft_run as base,large_sft_marlin_margin_shapes as candidate
    from large_sft_marlin_resource_prepare import identity
    from large_sft_marlin_resource_probe import measure
    from large_sft_marlin_fused_vjp_probe import accurate,POLICY

CASES=((22,'local_QKV',('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj')),
    (23,'global_QKK',('self_attn.q_proj','self_attn.k_proj','self_attn.k_proj')),
    (22,'local_O',('self_attn.o_proj',)),(23,'global_O',('self_attn.o_proj',)),
    (22,'gate_up',('mlp.gate_proj','mlp.up_proj')),(22,'down',('mlp.down_proj',)))


def validate_plan(plan):
    assert plan['physical_gpu']==3 and plan['rows']==list(candidate.ROWS) and plan['shapes']==[list(s) for s in candidate.SHAPES]
    assert plan['policy']==POLICY and plan['SM_counts']==[128,124] and plan['worker_seconds']==180
    assert plan['GPU_cap_bytes']==6*2**30 and plan['host_bound_GiB']==8 and plan['updates']==0
    assert plan['CUDA_DEVICE_MAX_CONNECTIONS']==8 and plan['CUDA_DEVICE_MAX_COPY_CONNECTIONS']==8
    assert plan['pairs']==12 and plan['sleep_cycles']==60_000_000
    assert identity(plan['checkpoint_identity'])==plan['checkpoint_identity']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(base.read(args.plan))
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8';os.environ['CUDA_DEVICE_MAX_COPY_CONNECTIONS']='8'
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s full geometry SM margin screen')))
    signal.alarm(plan['worker_seconds']);started=time.monotonic()
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    try:
        from . import large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_rmsnorm_oracle as metrics
    raw=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','margin_shapes_original_BF16_weight')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    torch.cuda.set_device(3);props=torch.cuda.get_device_properties(3)
    assert props.multi_processor_count==128 and str(props.uuid).lower().removeprefix('gpu-')==UUIDS[3].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,3)
    adapter=candidate.Adapter(plan['adapter_library'],plan['vllm_library']);blocker=torch.cuda.Stream(device=3)
    with torch.cuda.stream(blocker):torch.cuda._sleep(1)
    torch.cuda.synchronize(3);args.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_Marlin_full_geometry_SM_margin_operation_v1',complete=False,passed=False,cases=[],
        policy=POLICY,source_sha256=plan['source_sha256'],updates=0,actual_SFT_FLOPs_credited=0,
        current_model_inputs_checked=False,NCCL_executed=False,model_integration_admitted=False,MFU_qualified=False,
        training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-started,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_Torch_reserved_bytes=torch.cuda.max_memory_reserved(3))
        assert report['peak_host_RSS_bytes']<=plan['host_bound_GiB']*2**30 and report['peak_Torch_reserved_bytes']<=plan['GPU_cap_bytes']
        base.write(args.output/'result.json',report)
    try:
        for index,(layer,label,stems) in enumerate(CASES):
            prefix=f'model.language_model.layers.{layer}.'
            with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
                q=torch.cat([reader.get_tensor(prefix+s+'.weight_packed') for s in stems]).cuda(3)
                s=torch.cat([reader.get_tensor(prefix+s+'.weight_scale') for s in stems]).cuda(3)
            n,kp=q.shape;k=kp*8;assert (n,k)==candidate.SHAPES[index]
            packed=ops.gptq_marlin_repack(q.T.contiguous(),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
            scales=marlin.marlin_permute_scales(s.T.contiguous(),k,n,32,is_a_8bit=False)
            weight=raw.decode_weight(q,s);del q,s
            locks=marlin.marlin_make_workspace_new(torch.device('cuda',3),max_blocks_per_sm=4)
            temporary=torch.empty(candidate.SCRATCH,device='cuda:3',dtype=torch.float32)
            for m in candidate.ROWS:
                values=(torch.randn((m,k),generator=torch.Generator().manual_seed(730+index+m),dtype=torch.bfloat16)*.01).cuda(3)
                output=torch.empty((m,n),device='cuda:3',dtype=torch.bfloat16)
                def public():return ops.marlin_gemm(values,None,packed,None,scales,None,None,None,locks,scalar_types.uint4b8,
                    m,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
                operation=lambda sms:adapter.run(torch,values,packed,scales,locks,output,temporary,sms)
                native=public();torch.cuda.synchronize(3)
                assert torch.equal(operation(128).view(torch.int16),native.view(torch.int16)),'Default-SM ABI changed public result'
                reference=values.double()@weight.double().T
                checks={};differences={}
                for sms in (128,124):
                    actual=operation(sms);checks[str(sms)]=metrics.metric(torch,actual,reference)
                    differences[str(sms)]=int((actual.view(torch.int16)!=native.view(torch.int16)).sum())
                row=dict(name=label,layer=layer,stems=stems,shape=[m,n,k],seeded_input_proxy=True,
                    all_output_coordinates_checked=True,native128_ABI_all_output_words_exact=True,checks=checks,
                    different_native_BF16_words=differences,numerical_passed=accurate(checks))
                report['cases'].append(row);publish()
                if not row['numerical_passed']:
                    path=args.output/'first_numerical_difference.safetensors'
                    save_file(dict(candidate=actual.cpu().contiguous(),native=native.cpu().contiguous(),FP64=reference.cpu().contiguous()),str(path))
                    row['failure_tensors']=dict(path=str(path),sha256=base.sha(path));publish()
                    raise AssertionError('Original fixed FP64/excess/finite/outlier gate')
                del reference,native,actual
                saved=values.clone();values.zero_();values[0,0]=1;values[1,k-1]=-1
                for sms in (128,124):
                    actual=operation(sms)
                    assert torch.equal(actual[0],weight[:,0]) and torch.equal(actual[1],-weight[:,-1])
                    assert not bool(actual[2:].count_nonzero()),'Zero incoming rows changed'
                row['zero_and_basis_SM_counts']=[128,124];values.copy_(saved);del saved,actual
                # Existing same five M1024 finite-holder controls stay retained.
                # Only the three previously missing grouped/global shapes need new timings.
                if m==1024 and label in ('global_QKK','global_O','gate_up'):
                    for _ in range(3):operation(128);operation(124)
                    samples=[]
                    for rep in range(12):
                        order=[(128,False),(124,False),(128,True),(124,True)]
                        if rep%2:order.reverse()
                        for sms,blocked in order:
                            actual,ms,window=measure(torch,lambda:operation(sms),blocker,blocked,plan['sleep_cycles'])
                            samples.append(dict(repetition=rep,sms=sms,blocked=blocked,milliseconds=ms,finite_holder_window=window))
                    timings={(r['repetition'],r['sms'],r['blocked']):r['milliseconds'] for r in samples}
                    row.update(timing=samples,paired_holder_speedup=statistics.median(timings[r,128,True]/timings[r,124,True] for r in range(12)),
                        paired_alone_slowdown=statistics.median(timings[r,124,False]/timings[r,128,False] for r in range(12)))
                publish();del operation,public,values,output
                gc.collect();torch.cuda.empty_cache()
            del weight,packed,scales,locks,temporary
            gc.collect();torch.cuda.empty_cache()
        assert len(report['cases'])==42
        report.update(complete=True,passed=True,all42_fixed_FP64_and_semantic_cases_passed=True,
            missing_group_geometries_cost_passed=all(r['paired_holder_speedup']>=1.5 and r['paired_alone_slowdown']<=1.1 for r in report['cases'] if 'timing' in r))
        publish()
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0)


if __name__=='__main__':main()
