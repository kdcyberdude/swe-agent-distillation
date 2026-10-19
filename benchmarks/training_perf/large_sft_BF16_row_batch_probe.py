"""Bounded row-batching screen of the current prepared-decode/frozen VJP.

Repeated retained incoming gradients are geometry proxies, not extra tokens.
Compare two/four unchanged1024-row calls with one2048/4096-row call. Include
the production grouped Marlin decoder; no model integration or MFU credit.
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
    from . import large_sft_bf16_vjp as dispatch
    from . import large_sft_BF16_VJP_tiles_probe as gates
    from . import large_sft_marlin_resource_prepare as prepare
except ImportError:
    import large_sft_bf16_vjp as dispatch
    import large_sft_BF16_VJP_tiles_probe as gates
    import large_sft_marlin_resource_prepare as prepare

base=gates.base


def validate_plan(plan):
    assert plan['physical_gpu'] in (3,0) and len(plan['captures']) in (5,8)
    assert plan['rows']==[2048,4096] and plan['packet_rows']==1024
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==8*2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0
    assert plan['policy']==gates.parent.POLICY and plan['minimum_decode_VJP_speedup']==1.05
    assert prepare.identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def operation(torch,spec,card):
    # Choose the SAME provider as an original1024-row packet. Passing the new
    # row count to selected() would silently change4090s back to native cuBLAS.
    if card in (2,3,4) and dispatch.selected(spec,1024):
        return lambda incoming,weight:dispatch.mm.matmul(torch,incoming,weight,None,tile=(64,128,32))
    return lambda incoming,weight:incoming.matmul(weight)


def repeated(value,rows):
    assert value.ndim==2 and 0<value.shape[0]<=rows
    return value.repeat((rows+value.shape[0]-1)//value.shape[0],1)[:rows].contiguous()


def geometry_metric(torch,metrics,value,reference):
    # Every represented reference packet is identical, so each chunk has the
    # full geometry's RMS. Max chunk relativeL2 is conservative for the whole.
    assert value.ndim==reference.ndim==2 and value.shape[1]==reference.shape[1]
    assert value.shape[0]%reference.shape[0]==0
    checks=[metrics.metric(torch,part,reference) for part in value.split(reference.shape[0])]
    return dict(finite=all(c['finite'] for c in checks),relative_L2=max(c['relative_L2'] for c in checks),
        max_representation_excess_over_RMS=max(c['max_representation_excess_over_RMS'] for c in checks),
        significant_outlier_count=sum(c['significant_outlier_count'] for c in checks),
        relative_L2_is_conservative_max_chunk=True,all_output_rows_checked=value.shape[0],chunk_checks=checks)


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    try:
        from . import large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_marlin_weight_decode_v3 as decoder,large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    original=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','row_batch_original_weight')
    indices=decoder.tables(torch,torch.device('cuda',0));output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();report=dict(schema='large_sft_BF16_row_batch_screen_v1',cases=[],complete=False,passed=False,
        physical_gpu=card,runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],policy=plan['policy'],
        actual_SFT_FLOPs_credited=0,model_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s row-batch operation screen')));signal.alarm(180)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_GPU_reserved_bytes']<=8*2**30 and report['peak_CPU_RSS_bytes']<=8*2**30
        base.write(output/'result.json',report)
    try:
        for path in plan['captures']:
            capture=base.read(path);assert base.sha(capture['path'])==capture['sha256'];spec=capture['spec']
            assert spec['path']==plan['checkpoint_identity']['path'] and spec['checkpoint_stat'][1:]==plan['checkpoint_identity']['stat'][1:]
            retained=load_file(capture['path']);actual=retained['incoming'].cuda();old=retained['native_gradient'].cuda()
            assert actual.dtype==old.dtype==torch.bfloat16 and actual.ndim==2 and 0<actual.shape[0]<=1024
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                raw=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in spec['group_stems']]).cuda()
                scales=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in spec['group_stems']]).cuda()
            group_n,packed_k=raw.shape;n,k=spec['shape'];offset,end=spec['output_slice']
            assert end-offset==n and list(raw.shape)==[spec['group_shape'][0],k//8] and packed_k*8==k
            packed=ops.gptq_marlin_repack(raw.t().contiguous(),size_k=k,size_n=group_n,num_bits=4,is_a_8bit=False)
            permuted=marlin.marlin_permute_scales(scales.t().contiguous(),size_k=k,size_n=group_n,group_size=32,is_a_8bit=False)
            decode=lambda:decoder.decode(packed,permuted,indices,n=n,k=k,group_n=group_n,offset=offset)
            weight=decode();original_weight=original.decode_weight(raw[offset:end].contiguous(),scales[offset:end].contiguous())
            assert torch.equal(weight.view(torch.int16),original_weight.view(torch.int16));del raw,scales,original_weight
            reference=actual.double()@weight.double();mm=operation(torch,spec,card)
            controls={name:metrics.metric(torch,value,reference) for name,value in (('captured',old),('current',mm(actual,weight)))}
            assert all(gates.passed(check) for check in controls.values()),'Original fixedFP64 controls failed'
            incoming1024=repeated(actual,1024);reference1024=repeated(reference,1024)
            row=dict(capture=path,capture_sha256=capture['sha256'],stem=spec['stem'],shape=spec['shape'],
                group_shape=spec['group_shape'],output_slice=spec['output_slice'],all_BF16_weight_words_exact=True,controls=controls,geometries=[])
            report['cases'].append(row);publish();del reference,old
            for rows in plan['rows']:
                incoming=repeated(incoming1024,rows);parts=incoming.split(1024)
                value=mm(incoming,weight);check=geometry_metric(torch,metrics,value,reference1024)
                separate=mm(incoming1024,weight);correspondence=geometry_metric(torch,metrics,value,separate.double())
                zero=mm(torch.zeros_like(incoming),weight);zero_exact=not bool(zero.count_nonzero())
                numeric=gates.passed(check) and zero_exact
                entry=dict(rows=rows,packets=rows//1024,FP64=check,chunked_correspondence=correspondence,zero_exact=zero_exact,passed=numeric)
                row['geometries'].append(entry);publish();assert numeric,'Original fixedFP64/zero/outlier gate failed'
                del value,separate,zero
                def chunked(with_decode):
                    for part in parts:value=mm(part,decode() if with_decode else weight)
                    return value
                calls=dict(chunked_cached=lambda:chunked(False),batched_cached=lambda:mm(incoming,weight),
                    chunked_decode_VJP=lambda:chunked(True),batched_decode_VJP=lambda:mm(incoming,decode()))
                for call in calls.values():value=call();del value
                torch.cuda.synchronize();timings={name:[] for name in calls}
                for rotation in range(5):
                    for name in (list(calls) if rotation%2==0 else list(reversed(calls))):
                        first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True);first.record()
                        for _ in range(8):value=calls[name]()
                        last.record();last.synchronize();del value
                        timings[name].append(first.elapsed_time(last)/8000)
                medians={name:statistics.median(values) for name,values in timings.items()}
                entry.update(timings=timings,median_seconds=medians,cached_speedup=medians['chunked_cached']/medians['batched_cached'],
                    decode_VJP_speedup=medians['chunked_decode_VJP']/medians['batched_decode_VJP']);publish()
                del incoming,parts,calls,call
            del actual,weight,retained,reference1024,incoming1024,packed,permuted,mm,decode
            gc.collect();torch.cuda.empty_cache()
        report.update(complete=True,passed=True,
            operation_shortlisted=any(g['decode_VJP_speedup']>=1.05 for row in report['cases'] for g in row['geometries']))
        validate_plan(plan);publish()
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
