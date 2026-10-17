"""Kernel profile of the current cached-statistics global attention provider.

Retain its full four-KV native control, original contractions and persistent
packing. Seed or consume statistics outside the profiled operation. All0-5
leases are required; only the declared physical card computes. No MFU claim.
"""
import argparse
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_attention_kernel_profile as historical
    from . import large_sft_global_token_layer as production
    from . import large_sft_run as base
except ImportError:
    import large_sft_attention_kernel_profile as historical
    import large_sft_global_token_layer as production
    import large_sft_run as base


class Calls:
    def __init__(self,core,tensors):
        self.core,self.tensors=core,tensors;self.ready=False
        self.preparation_forward=self.preparation_vjp=0

    def prepare(self,label):
        assert label in ('forward','vjp')
        if label=='forward' and self.ready:
            self.call('vjp');self.preparation_vjp+=1
        elif label=='vjp' and not self.ready:
            self.call('forward');self.preparation_forward+=1

    def call(self,label):
        q,k,v,incoming=self.tensors
        if label=='forward':
            assert not self.ready
            result=self.core.forward(q,k,v,None);self.ready=True
        else:
            assert label=='vjp' and self.ready
            result=self.core.vjp(q,k,v,incoming,None);self.ready=False
        return result


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];assert card in (2,5)
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second current global profile')))
    signal.alarm(240);began=time.monotonic()
    manifest,(window,total,kv),evidence,initial=historical.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']).resolve(),59)
    assert window is None and total==32212 and kv==4
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    properties=torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    cap=12*2**30;torch.cuda.set_per_process_memory_fraction(cap/properties.total_memory)
    tensors=[]
    for name in ('Q','K','V','gO'):
        record=manifest['tensors'][name];assert base.sha(record['path'])==record['sha256']
        cpu=load_file(record['path'])[name];tensors.append(historical.raw.rebuild(torch,cpu,record,'cuda'));del cpu
    layer=SimpleNamespace(index=59,mode='control')
    core,_=production.provider(layer,torch,total,torch.device('cuda',0));calls=Calls(core,tensors)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_current_global_kernel_profile_v1',physical_gpu=card,runtime_uuid=str(properties.uuid),
        source_sha256=plan['source_sha256'],actual_tokens=total,KV_heads=kv,evidence_sha256=evidence,
        initial_adapter_sha256=initial['initial_adapter_sha256'],provider='large_sft_global_token_layer.provider/control',
        operations={},complete=False,instrumented=True,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)
        assert report['peak_GPU_reserved_bytes']<=cap
        base.write(output/'result.json',report)
    for label in ('forward','vjp'):
        reference=None
        for _ in range(2):
            calls.prepare(label);value=calls.call(label);torch.cuda.synchronize()
            values=(value,) if label=='forward' else value
            if reference is None:reference=tuple(x.detach().clone() for x in values)
            else:assert all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip(values,reference))
            del value,values
        calls.prepare(label);torch.cuda.synchronize();start=time.monotonic()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False) as profile:
            value=calls.call(label);torch.cuda.synchronize()
        elapsed=time.monotonic()-start;values=(value,) if label=='forward' else value
        bits=all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip(values,reference))
        assert bits,'Profiled current-provider values differ from warm native control'
        trace=output/(label+'.trace.json');profile.export_chrome_trace(str(trace))
        report['operations'][label]=dict(trace=dict(path=str(trace),sha256=base.sha(trace)),
            instrumented_wall_seconds=elapsed,all_warm_and_profiled_output_bytes_equal=bits,
            key_averages=[dict(name=x.key,calls=x.count,self_device_seconds=x.self_device_time_total/1e6,
                total_device_seconds=x.device_time_total/1e6,self_CPU_seconds=x.self_cpu_time_total/1e6)
                for x in profile.key_averages()])
        del value,values,reference;publish()
    assert not calls.ready
    control,stream=layer.statistics;control.finish()
    assert not stream.values and stream.context is None and stream.bytes==stream.stored==stream.consumed==0
    report.update(complete=True,statistics_consumed_and_closed=True,control_statistics=control.report(),
        preparation_forward_calls=calls.preparation_forward,preparation_vjp_calls=calls.preparation_vjp,
        full_four_KV_control_not_heterogeneous_model_timing=True)
    publish();signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
