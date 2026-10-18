"""Bounded, operation-only Marlin SM-margin screen with the pinned host ABI.

First reproduce public native outputs at128SMs. Then test124SMs against the
same fixed FP64/semantic gates and balanced timings, alone/with one finite
holder. A positive result licenses further NCCL/stage work, not SFT admission.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time

try:
    from .large_sft_marlin_resource_probe import CASES,measure
    from .large_sft_marlin_resource_prepare import identity
except ImportError:
    from large_sft_marlin_resource_probe import CASES,measure
    from large_sft_marlin_resource_prepare import identity


def validate_plan(plan):
    assert plan['physical_gpu']==3 and plan['layer']==20 and plan['rows']==1024
    assert plan['pairs']==12 and plan['SM_counts']==[128,124]
    assert plan['worker_seconds']==180 and plan['sleep_cycles']==60_000_000
    assert len(plan['GPU_UUIDs'])==6
    assert plan['relative_L2_limit']==.01 and plan['outlier_RMS']==.05 and plan['outlier_relative']==.02
    return plan


def errors(torch,actual,reference):
    x=actual.double();delta=(x-reference).abs();rms=reference.square().mean().sqrt()
    norm=float(reference.norm());relative=float(delta.norm())/norm if norm else (float('inf') if bool(delta.any()) else 0.)
    finite=bool(torch.isfinite(x).all() and torch.isfinite(reference).all())
    outliers=int((delta>.05*rms+.02*reference.abs()).sum())
    return dict(finite=finite,relative_L2=relative,significant_outliers=outliers,
        maximum_absolute_error=float(delta.max()),maximum_error_over_RMS=float(delta.max()/rms) if float(rms) else 0.,
        passed=finite and relative<=.01 and outliers==0)


class Adapter:
    def __init__(self,path,library):
        self.library=ctypes.CDLL(str(path));self.error=ctypes.create_string_buffer(4096)
        self.library.margin_init.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_size_t]
        self.library.margin_init.restype=ctypes.c_int
        self.library.margin_run.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t]
        self.library.margin_run.restype=ctypes.c_int
        assert self.library.margin_init(os.fsencode(library),self.error,len(self.error))==0,self.error.value

    def run(self,torch,a,b,scales,locks,c,temporary,sms):
        m,k=a.shape;n=c.shape[1]
        assert (m,n,k) in ((1024,16384,5376),(1024,5376,8192),(1024,21504,5376),(1024,5376,21504))
        assert all(t.device==a.device and t.is_contiguous() for t in (b,scales,locks,c,temporary))
        assert a.dtype==c.dtype==scales.dtype==torch.bfloat16 and b.dtype==locks.dtype==torch.int32
        assert a.is_contiguous() and temporary.dtype==torch.float32 and a.device.index==3
        # The dispatcher's public wrapper uses at most256 columns per block.
        # Reserve512 conservatively; this scratch is not a dense weight cache.
        assert temporary.numel()>=128*64*512 and locks.numel()>=128*4
        code=self.library.margin_run(*(t.data_ptr() for t in (a,b,c,temporary,scales,locks)),
            m,n,k,3,torch.cuda.current_stream(3).cuda_stream,sms,self.error,len(self.error))
        assert code==0,self.error.value
        return c


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    assert identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    assert 'torch' not in sys.modules
    if os.environ.get('LARGE_SFT_MARLIN_MARGIN_READY')!='32':
        env={**os.environ,'CUDA_DEVICE_MAX_CONNECTIONS':'32','CUDA_DEVICE_MAX_COPY_CONNECTIONS':'32',
            'LARGE_SFT_MARLIN_MARGIN_READY':'32','LARGE_SFT_MARLIN_MARGIN_PID':str(os.getpid())}
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),'--output',str(args.output)],env)
    assert int(os.environ['LARGE_SFT_MARLIN_MARGIN_PID'])==os.getpid()
    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    import pynvml as nv
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    torch.cuda.set_device(3);props=torch.cuda.get_device_properties(3)
    assert props.multi_processor_count==128 and str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][3].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(6*2**30/props.total_memory,3)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s Marlin margin proof')));signal.alarm(180)
    adapter=Adapter(plan['adapter_library'],plan['vllm_library'])
    nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByUUID(plan['GPU_UUIDs'][3])
    def hardware():return dict(sm_clock_mhz=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM),temperature_C=nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU))
    blocker=torch.cuda.Stream(device=3)
    with torch.cuda.stream(blocker):torch.cuda._sleep(1)
    torch.cuda.synchronize(3);args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(complete=False,passed=False,cases=[],source_sha256=plan['source_sha256'],scope=__doc__,
        actual_SFT_FLOPs_credited=0,NCCL_executed=False,model_integration_admitted=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(3))
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for index,(label,stems) in enumerate(CASES):
            prefix='model.language_model.layers.20.'
            with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
                raw=torch.cat([reader.get_tensor(prefix+s+'.weight_packed') for s in stems],dim=0).cuda(3)
                scales=torch.cat([reader.get_tensor(prefix+s+'.weight_scale') for s in stems],dim=0).cuda(3)
            n,kp=raw.shape;k=kp*8
            assert tuple(scales.shape)==(n,k//32) and scales.dtype==torch.bfloat16
            packed=ops.gptq_marlin_repack(raw.t().contiguous(),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
            permuted=marlin.marlin_permute_scales(scales.t().contiguous(),size_k=k,size_n=n,group_size=32,is_a_8bit=False)
            # Independent original-axis decode, including the model's BF16 weight boundary.
            shifts=torch.arange(8,device='cuda:3',dtype=torch.int32)*4
            signed=(((raw[:,:,None]>>shifts)&15)-8).reshape(n,k)
            weight=(signed.reshape(n,k//32,32).float()*scales[:,:,None].float()).reshape(n,k).bfloat16()
            del signed,raw,scales,shifts
            values=(torch.randn((1024,k),generator=torch.Generator().manual_seed(730+index),dtype=torch.bfloat16)*.01).cuda(3)
            locks=marlin.marlin_make_workspace_new(values.device,max_blocks_per_sm=4)
            output=torch.empty((1024,n),device='cuda:3',dtype=torch.bfloat16)
            temporary=torch.empty(128*64*512,device='cuda:3',dtype=torch.float32)
            def public():return ops.marlin_gemm(values,None,packed,None,permuted,None,None,None,locks,scalar_types.uint4b8,1024,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
            native=public();torch.cuda.synchronize(3)
            operation=lambda sms:adapter.run(torch,values,packed,permuted,locks,output,temporary,sms)
            assert torch.equal(operation(128).view(torch.int16),native.view(torch.int16)),'Default-SM ABI must exactly reproduce public native'
            # FP64 reference covers every output coordinate with full represented operands.
            reference=values.double()@weight.double().T
            numerical={}
            for sms in (128,124):
                actual=operation(sms);torch.cuda.synchronize(3)
                numerical[str(sms)]=errors(torch,actual,reference)
                numerical[str(sms)]['different_native_words']=int((actual.view(torch.int16)!=native.view(torch.int16)).sum())
                assert numerical[str(sms)]['passed'],(label,sms,numerical[str(sms)])
            del reference,native
            saved=values.clone();values.zero_();values[0,0]=1;values[1,k-1]=-1
            semantic=[]
            for sms in (128,124):
                actual=operation(sms);torch.cuda.synchronize(3)
                assert torch.equal(actual[0],weight[:,0])
                assert torch.equal(actual[1],-weight[:,-1])
                assert not bool(actual[2:].count_nonzero());semantic.append(sms)
            values.copy_(saved);del saved,weight
            for _ in range(3):operation(124);operation(128)
            torch.cuda.synchronize(3);rows=[]
            for rep in range(12):
                order=[(128,False),(124,False),(128,True),(124,True)]
                if rep%2:order.reverse()
                for sms,blocked in order:
                    before=hardware();actual,ms,window=measure(torch,lambda:operation(sms),blocker,blocked,plan['sleep_cycles']);after=hardware()
                    assert bool(torch.isfinite(actual).all())
                    rows.append(dict(repetition=rep,sms=sms,blocked=blocked,milliseconds=ms,finite_holder_window=window,hardware_before=before,hardware_after=after))
            case=dict(name=label,shape=[1024,n,k],native128_ABI_all_output_words_exact=True,FP64=numerical,semantic_SM_counts=semantic,rows=rows)
            timings={(r['repetition'],r['sms'],r['blocked']):r['milliseconds'] for r in rows}
            case['paired_holder_speedup']=statistics.median(timings[r,128,True]/timings[r,124,True] for r in range(12))
            case['paired_alone_slowdown']=statistics.median(timings[r,124,False]/timings[r,128,False] for r in range(12))
            if label=='gate':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as capture:
                    measure(torch,lambda:operation(124),blocker,True,plan['sleep_cycles'])
                trace=args.output/'gate_margin124.cuda_trace.json';capture.export_chrome_trace(str(trace));assert trace.stat().st_size<8*2**20
                with trace.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
                case['diagnostic_trace']=dict(path=str(trace),sha256=digest,excluded_from_timing=True)
            report['cases'].append(case);publish()
            del operation,public,values,locks,output,temporary,packed,permuted,actual
            torch.cuda.synchronize(3);torch.cuda.empty_cache()
        gate=next(c for c in report['cases'] if c['name']=='gate')
        report.update(complete=True,passed=True,resource_screen_shortlisted=gate['paired_holder_speedup']>=1.5 and gate['paired_alone_slowdown']<=1.1)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish();nv.nvmlShutdown()


if __name__=='__main__':main()
