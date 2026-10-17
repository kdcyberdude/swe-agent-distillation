"""Actual attention high/residual products: native bytes, selected FP64, speed."""
import argparse
import os
from pathlib import Path
import signal
import statistics
import time

try:
    from . import large_sft_capture_oracle_probe as raw
    from . import large_sft_native_dual_product as fused
    from . import large_sft_rmsnorm_oracle as metrics
except ImportError:
    import large_sft_capture_oracle_probe as raw
    import large_sft_native_dual_product as fused
    import large_sft_rmsnorm_oracle as metrics

POLICY = dict(relative_L2_max=.005,representation_excess_over_RMS_max=.02,
    significant_outlier_count=0,full_FP32_native_bytes_required=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=raw.json.loads(args.plan.read_text());assert plan['policy']==POLICY
    for path,digest in plan['source_sha256'].items():assert raw.numeric.sha(path)==digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    gpu=plan['physical_gpu'];assert gpu in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[gpu]
    assert not args.output.exists();args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('220second screen bound')))
    signal.alarm(220);began=time.monotonic()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    manifest,(window,total,kv),evidence,initial=raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    assert window is None and total==32212 and kv==4
    values=[]
    for name in ('Q','K','V','gO'):
        meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
        values.append(raw.rebuild(torch,cpu,meta,'cuda'));del cpu
    q,k,v,go=values;torch.manual_seed(7)
    report=dict(schema='large_sft_native_dual_product_screen_v1',physical_gpu=gpu,
        evidence_sha256=evidence,source_sha256=plan['source_sha256'],policy=POLICY,
        MFU_qualification=False,training_quality_qualified=False,cases=[])
    def screen(name,a,b,batched):
        high=a.to(torch.bfloat16);low=(a-high.float()).to(torch.bfloat16)
        if batched:high,low,b=(x.unsqueeze(0) for x in (high,low,b))
        mm=torch.bmm if batched else torch.mm
        def native():return mm(high,b,out_dtype=torch.float32)+mm(low,b,out_dtype=torch.float32)
        def candidate():return fused.product(torch,high,low,b)
        versions=[x._version for x in (high,low,b)]
        expected=native();actual=candidate()
        flat_a,flat_l=(x[0] if batched else x for x in (high,low))
        flat_b=b[0] if batched else b
        selected=sorted({0,1,flat_a.shape[0]//2,flat_a.shape[0]-2,flat_a.shape[0]-1})
        reference=flat_a[selected].double()@flat_b.double()+flat_l[selected].double()@flat_b.double()
        comparisons={label:metrics.metric(torch,(result[0] if batched else result)[selected],reference)
            for label,result in [('native',expected),('candidate',actual)]}
        same=bool(torch.equal(actual.view(torch.int32),expected.view(torch.int32)))
        row=dict(case=name,shape=[*flat_a.shape,flat_b.shape[-1]],batched=batched,
            FP32_product_bytes_equal=same,BF16_product_bytes_equal=bool(torch.equal(actual.to(torch.bfloat16).view(torch.int16),expected.to(torch.bfloat16).view(torch.int16))),
            comparisons=comparisons,operands_unmutated=versions==[x._version for x in (high,low,b)])
        row['passed']=same and row['operands_unmutated'] and all(m['finite'] and m['relative_L2']<=.005
            and m['max_representation_excess_over_RMS']<=.02 and m['significant_outlier_count']==0 for m in comparisons.values())
        del actual,expected,reference
        zeros=fused.product(torch,torch.zeros_like(high),torch.zeros_like(low),b)
        row['zero_pass']=not bool(zeros.count_nonzero());del zeros
        times={}
        for label,call in [('native',native),('epilogue_add',candidate)]:
            value=call();del value;torch.cuda.synchronize();samples=[]
            for _ in range(5):
                first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                first.record();value=call();last.record();last.synchronize();del value
                samples.append(first.elapsed_time(last)/1000)
            times[label]=dict(samples=samples,median_seconds=statistics.median(samples))
        row.update(timing=times,speedup=times['native']['median_seconds']/times['epilogue_add']['median_seconds'])
        row['passed'] &= row['zero_pass'];report['cases'].append(row)
        report.update(passed=all(x['passed'] for x in report['cases']),seconds=time.monotonic()-began,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        (args.output/'result.json').write_text(raw.json.dumps(report,indent=2)+'\n')
    for end in (16384,32212):
        start=(end-1)//256*256;length=end-start
        query=q[0,:8,start:end].reshape(8*length,512)
        key=k[0,0,:end];value=v[0,0,:end]
        p=torch.mm(query,key.T,out_dtype=torch.float32).reshape(8,length,end)
        mask=torch.arange(end,device='cuda')[None,:]<=torch.arange(start,end,device='cuda')[:,None]
        p=p.masked_fill_(~mask,-float('inf')).softmax(-1)
        screen(f'PV_end{end}',p.reshape(8*length,end),value,False)
        for kind,incoming in [('actual',go[0,start:end,:8]),
                              ('seeded_dense',torch.randn((length,8,512),device='cuda',dtype=torch.bfloat16))]:
            incoming=incoming.transpose(0,1).reshape(8*length,512)
            dp=torch.mm(incoming,value.T,out_dtype=torch.float32).reshape_as(p)
            ds=p*(dp-(p*dp).sum(-1,keepdim=True))
            screen(f'DQ_{kind}_end{end}',ds.reshape(8*length,end),key,True)
            screen(f'DK_{kind}_end{end}',ds.reshape(8*length,end).T,query,True)
            screen(f'DV_{kind}_end{end}',p.reshape(8*length,end).T,incoming,True)
            del dp,ds,incoming
        del p,mask,query,key,value
    signal.alarm(0)


if __name__=='__main__':main()
