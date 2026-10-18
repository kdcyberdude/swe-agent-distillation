"""Native Marlin with a finite one-CTA resource holder on another stream.

Use actual checkpoint matrices and explicit1024-row BF16 operation proxies.
This changes no arithmetic. Exact outputs and a small CUPTI overlap witness
precede any interpretation of timing. No NCCL, model update or SFT credit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import sys
import time

CASES=(('QKV',('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj')),
    ('O',('self_attn.o_proj',)),('gate',('mlp.gate_proj',)),
    ('up',('mlp.up_proj',)),('down',('mlp.down_proj',)))


def validate_plan(plan):
    assert plan['physical_gpu']==3 and plan['layer']==20
    assert plan['rows']==1024 and plan['pairs']==12
    assert plan['sleep_cycles']==60_000_000 and plan['worker_seconds']==180
    assert len(plan['GPU_UUIDs'])==6
    return plan


def measure(torch,operation,blocker,blocked,cycles,pause=time.sleep):
    first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    if blocked:
        with torch.cuda.stream(blocker):
            begin.record();torch.cuda._sleep(cycles);end.record()
        # Give the finite holder time to become resident. The separate CUPTI
        # witness validates actual overlap; this host delay alone is not proof.
        pause(.001);torch.cuda.current_stream().wait_event(begin)
    first.record();result=operation();last.record();last.synchronize()
    if blocked:
        end.synchronize()
        witness=dict(holder_ms=begin.elapsed_time(end),
            compute_start_from_holder_begin_ms=begin.elapsed_time(first),
            compute_end_from_holder_begin_ms=begin.elapsed_time(last))
        assert 0<=witness['compute_start_from_holder_begin_ms']<=witness['compute_end_from_holder_begin_ms']<=witness['holder_ms']
    else:witness=None
    return result,first.elapsed_time(last),witness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    assert 'torch' not in sys.modules
    if os.environ.get('LARGE_SFT_MARLIN_HOLDER_READY')!='32':
        env={**os.environ,'CUDA_DEVICE_MAX_CONNECTIONS':'32','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'32',
            'LARGE_SFT_MARLIN_HOLDER_READY':'32','LARGE_SFT_MARLIN_HOLDER_PID':str(os.getpid())}
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),'--output',str(args.output)],env)
    assert os.getpid()==int(os.environ['LARGE_SFT_MARLIN_HOLDER_PID'])
    identity=plan['checkpoint_identity'];checkpoint=Path(identity['path']);before=checkpoint.stat()
    signature=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
    assert signature(before)==identity['stat'] and before.st_size==identity['bytes']
    with checkpoint.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];assert 0<n<=2**20;header=f.read(n)
    assert len(header)==n and hashlib.sha256(header).hexdigest()==identity['header_sha256'] and signature(checkpoint.stat())==signature(before)
    import torch
    from safetensors import safe_open
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s nativeMarlin resource proof')))
    signal.alarm(180);began=time.monotonic();card=plan['physical_gpu'];torch.cuda.set_device(card)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    props=torch.cuda.get_device_properties(card)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(6*2**30/props.total_memory,card)
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    import pynvml as nv
    nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByUUID(plan['GPU_UUIDs'][card])
    def hardware():
        return dict(sm_clock_mhz=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM),
            temperature_C=nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU),
            board_power_mW=nv.nvmlDeviceGetPowerUsage(handle))
    blocker=torch.cuda.Stream(device=card);assert blocker.cuda_stream!=torch.cuda.current_stream().cuda_stream
    with torch.cuda.stream(blocker):torch.cuda._sleep(1)
    torch.cuda.synchronize(card)
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,passed=False,cases=[],physical_gpu=card,runtime_uuid=str(props.uuid),SMs=props.multi_processor_count,
        actual_SFT_FLOPs_credited=0,NCCL_executed=False,arithmetic_changed=False,scope=__doc__,source_sha256=plan['source_sha256'])
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(card),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(card))
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for index,(label,stems) in enumerate(CASES):
            with safe_open(str(checkpoint),framework='pt',device='cpu') as reader:
                prefix=f'model.language_model.layers.20.'
                raw=torch.cat([reader.get_tensor(prefix+s+'.weight_packed') for s in stems],dim=0).cuda(card)
                scales=torch.cat([reader.get_tensor(prefix+s+'.weight_scale') for s in stems],dim=0).cuda(card)
            columns,packed_k=raw.shape;inner=packed_k*8
            assert tuple(scales.shape)==(columns,inner//32) and scales.dtype==torch.bfloat16
            packed=ops.gptq_marlin_repack(raw.t().contiguous(),size_k=inner,size_n=columns,num_bits=4,is_a_8bit=False)
            permuted=marlin.marlin_permute_scales(scales.t().contiguous(),size_k=inner,size_n=columns,group_size=32,is_a_8bit=False)
            del raw,scales
            values=(torch.randn((1024,inner),generator=torch.Generator().manual_seed(730+index),dtype=torch.bfloat16)*.01).cuda(card)
            workspace=marlin.marlin_make_workspace_new(values.device,max_blocks_per_sm=4)
            def operation():
                return ops.marlin_gemm(values,None,packed,None,permuted,None,None,None,workspace,
                    scalar_types.uint4b8,1024,columns,inner,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
            for _ in range(3):reference=operation()
            torch.cuda.synchronize(card);assert bool(torch.isfinite(reference).all())
            rows=[]
            for repetition in range(12):
                for blocked in ((False,True) if repetition%2==0 else (True,False)):
                    before=hardware()
                    actual,ms,witness=measure(torch,operation,blocker,blocked,plan['sleep_cycles'])
                    after=hardware()
                    assert torch.equal(actual.view(torch.int16),reference.view(torch.int16)) and bool(torch.isfinite(actual).all())
                    rows.append(dict(repetition=repetition,blocked=blocked,milliseconds=ms,finite_holder_window=witness,
                        hardware_before=before,hardware_after=after,all_output_bytes_exact=True));del actual
            case=dict(name=label,shape=[1024,columns,inner],rows=rows,all24_outputs_exact=True)
            if label=='gate':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False) as capture:
                    actual,_,_=measure(torch,operation,blocker,True,plan['sleep_cycles'])
                torch.cuda.synchronize(card);assert torch.equal(actual.view(torch.int16),reference.view(torch.int16));del actual
                trace=args.output/'gate_resource_overlap.cuda_trace.json';capture.export_chrome_trace(str(trace));assert trace.stat().st_size<8*2**20
                with trace.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                case['diagnostic_trace']=dict(path=str(trace),sha256=digest,bytes=trace.stat().st_size,excluded_from_timing=True)
            report['cases'].append(case);publish()
            del operation,values,workspace,packed,permuted,reference
            torch.cuda.synchronize(card);torch.cuda.empty_cache()
        report.update(complete=True,passed=True)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish();nv.nvmlShutdown()


if __name__=='__main__':main()
