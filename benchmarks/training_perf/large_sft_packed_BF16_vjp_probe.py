"""Actual-input proof and cost screen of packed-BF16 Marlin input gradients.

Reuse current1024 VJP providers and fixed FP64 gates. Weight words and all
output coordinates are checked. Repeated rows measure geometry, not SFT work.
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
    from . import large_sft_BF16_row_batch_probe as parent
    from . import large_sft_marlin_BF16_decode_vjp as candidate
except ImportError:
    import large_sft_BF16_row_batch_probe as parent
    import large_sft_marlin_BF16_decode_vjp as candidate

base=parent.base


@candidate.triton.jit
def _decode(Q,S,SP,W,K:candidate.tl.constexpr,GROUP_N:candidate.tl.constexpr,OFFSET:candidate.tl.constexpr):
    first_n=candidate.tl.program_id(0)*64
    first_k=candidate.tl.program_id(1)*128
    weight=candidate._weight_tile(Q,S,SP,first_n+OFFSET,first_k,GROUP_N)
    ns=first_n+candidate.tl.arange(0,64);ks=first_k+candidate.tl.arange(0,128)
    candidate.tl.store(W+ns[:,None]*K+ks[None,:],weight)


def validate_plan(plan):
    assert candidate.triton.__version__=='3.7.1'
    assert plan['devices']==[3,0] and plan['worker_seconds']==180 and plan['GPU_cap_bytes']==8*2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0 and plan['timing_rotations']==7 and plan['calls_per_sample']==8
    assert plan['policy']==parent.gates.parent.POLICY and len(plan['captures'])==13
    assert plan['early_two_primary_regression_speedup']==.9 and plan['minimum_case_speedup']==1.05
    assert plan['rows']==['actual',1024] and plan['first_two']==['layer59.gate_proj','layer59.down_proj']
    assert parent.prepare.identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    try:
        from . import large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    original=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','packed_BF16_original_effective_weight')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s packedBF16 VJP operation screen')));signal.alarm(180)
    output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(schema='large_sft_packed_BF16_VJP_operation_v1',cases=[],complete=False,passed=False,
        source_sha256=plan['source_sha256'],policy=plan['policy'],actual_SFT_FLOPs_credited=0,
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__,
        Torch_version=torch.__version__,Triton_version=candidate.triton.__version__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_GPU_reserved_bytes={str(card):torch.cuda.max_memory_reserved(card) for card in plan['devices']})
        assert report['peak_CPU_RSS_bytes']<=8*2**30 and all(v<=8*2**30 for v in report['peak_GPU_reserved_bytes'].values())
        base.write(output/'result.json',report)
    try:
        for card in plan['devices']:
            torch.cuda.set_device(card);device=torch.device('cuda',card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,card)
            indices=decoder.tables(torch,device);primary=[]
            for number,path in enumerate(plan['captures']):
                capture=base.read(path);assert base.sha(capture['path'])==capture['sha256'];spec=capture['spec']
                if number<2:assert f'layer{spec["layer"]}.{spec["stem"].rsplit(".",1)[-1]}'==plan['first_two'][number]
                assert spec['path']==plan['checkpoint_identity']['path'] and spec['checkpoint_stat'][1:]==plan['checkpoint_identity']['stat'][1:]
                retained=load_file(capture['path']);incoming=retained['incoming'].to(device);old=retained['native_gradient'].to(device)
                assert incoming.dtype==old.dtype==torch.bfloat16 and incoming.ndim==2 and 0<incoming.shape[0]<=1024
                with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                    raw=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in spec['group_stems']]).to(device)
                    scales=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in spec['group_stems']]).to(device)
                n,k=spec['shape'];group_n=spec['group_shape'][0];offset,end=spec['output_slice']
                assert raw.shape==(group_n,k//8) and scales.shape==(group_n,k//32) and end-offset==n
                # The operation is qualified only for represented normal-or-zero
                # checkpoint scales; no activation or weight requantization.
                valid=torch.isfinite(scales)&((scales==0)|(scales.abs()>=torch.finfo(torch.bfloat16).tiny))
                assert bool(valid.all());del valid
                packed=ops.gptq_marlin_repack(raw.T.contiguous(),size_k=k,size_n=group_n,num_bits=4,is_a_8bit=False)
                permuted=marlin.marlin_permute_scales(scales.T.contiguous(),size_k=k,size_n=group_n,group_size=32,is_a_8bit=False)
                arguments=dict(n=n,k=k,group_n=group_n,offset=offset)
                weight=decoder.decode(packed,permuted,indices,**arguments)
                decoded=torch.empty_like(weight)
                _decode[(n//64,k//128)](packed,permuted,indices[1],decoded,k,group_n,offset,num_warps=4,num_stages=2,
                    enable_fp_fusion=False,enable_reflect_ftz=False)
                source_weight=original.decode_weight(raw[offset:end].contiguous(),scales[offset:end].contiguous())
                assert torch.equal(decoded.view(torch.int16),weight.view(torch.int16)) and torch.equal(decoded.view(torch.int16),source_weight.view(torch.int16))
                del decoded,source_weight,raw,scales
                reference=incoming.double()@weight.double();current=parent.operation(torch,spec,card)
                controls={name:metrics.metric(torch,value,reference) for name,value in (('captured',old),('current',current(incoming,weight)))}
                assert all(parent.gates.passed(c) for c in controls.values()),'Original fixedFP64 control failure'
                row=dict(physical_gpu=card,capture=path,stem=spec['stem'],shape=spec['shape'],group_shape=spec['group_shape'],
                    output_slice=spec['output_slice'],all_BF16_weight_words_exact=True,normal_or_zero_scales=True,controls=controls,geometries=[])
                report['cases'].append(row);publish()
                for rows in dict.fromkeys((incoming.shape[0],1024)):
                    actual=parent.repeated(incoming,rows);ref=parent.repeated(reference,rows)
                    value=candidate.matmul(actual,packed,permuted,indices,**arguments);check=metrics.metric(torch,value,ref)
                    zero=candidate.matmul(torch.zeros_like(actual),packed,permuted,indices,**arguments);zero_exact=not bool(zero.count_nonzero())
                    entry=dict(rows=rows,repeated_rows_geometry_proxy=rows!=incoming.shape[0],FP64=check,zero_exact=zero_exact,passed=parent.gates.passed(check) and zero_exact)
                    row['geometries'].append(entry);publish()
                    if not entry['passed']:
                        failure=output/'first_numerical_failure.safetensors';save_file(dict(candidate=value.cpu(),reference=ref.cpu()),str(failure))
                        entry['failure']=dict(path=str(failure),sha256=base.sha(failure));publish();raise AssertionError('Original fixedFP64/zero/outlier gate failed')
                    del value,zero
                    if rows==1024:
                        calls=dict(current_decode_VJP=lambda:current(actual,decoder.decode(packed,permuted,indices,**arguments)),
                            packed_BF16_VJP=lambda:candidate.matmul(actual,packed,permuted,indices,**arguments))
                        for call in calls.values():value=call();del value
                        torch.cuda.synchronize();timings={name:[] for name in calls}
                        for rotation in range(7):
                            for name in (list(calls) if rotation%2==0 else list(reversed(calls))):
                                first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True);first.record()
                                for _ in range(8):value=calls[name]()
                                last.record();last.synchronize();del value
                                timings[name].append(first.elapsed_time(last)/8000)
                        medians={name:statistics.median(values) for name,values in timings.items()}
                        gain=medians['current_decode_VJP']/medians['packed_BF16_VJP']
                        entry.update(timings=timings,median_seconds=medians,complete_decode_VJP_speedup=gain,case_cost_shortlisted=gain>=1.05)
                        primary.append(gain);publish();del calls,call
                    del actual,ref
                del incoming,old,weight,reference,current,retained,packed,permuted
                gc.collect();torch.cuda.empty_cache()
                if number==1 and max(primary)<.9:
                    report.update(early_cost_rejection=True,decision='Both primary1024 geometries regress by morethan10percent; retain all evidence and stop before further cases/devices.')
                    publish();return
            del indices;gc.collect();torch.cuda.empty_cache()
        report.update(complete=True,passed=True,decision='Numericaloperation proof only; use case costs and actual fixedschedule for budget before any stage/model admission.')
        validate_plan(plan);publish()
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
