"""Default-off bounded synthetic native/cuBLAS vs fused B1 operation screen."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import sys
import time
from types import ModuleType
from uuid import UUID

H=Path(__file__).resolve().parent
P='e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-'
GPU_UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
BUDGET=dict(CPU_threads=3,math_threads=1,RAM_bytes=4*2**30,GPU_reserved_bytes=2*2**30,wall_seconds=240,artifact_bytes=2*2**20)
TIMING=dict(graph_operations_hot=32,graph_operations_flush_stress=1,warm_replays=6,balanced_pairs=12,flush_bytes=256*2**20)

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical_device_uuid(value,native_type):
    text=str(value)
    require(type(value) is str or type(value) is native_type,'String or actual Torch _CUuuid object only')
    require(re.fullmatch(r'(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',text) is not None,'Full hardware UUID syntax, no aliases')
    bare=text[4:] if text.startswith('GPU-') else text
    canonical=str(UUID(bare))
    if type(value) is native_type:
        data=value.bytes
        require(type(data) is list and len(data)==16 and all(type(n) is int and 0<=n<=255 for n in data),'Actual native 16-byte UUID')
        from_bytes=str(UUID(bytes=bytes(data)))
        require(text==from_bytes==canonical,'Pinned native lowercase formatter agrees with all16 bytes')
    return 'GPU-'+canonical

def source_module(path):
    module=ModuleType('_e2b_B1_screen_'+path.stem);module.__file__=str(path);sys.modules[module.__name__]=module
    exec(compile(path.read_bytes(),str(path),'exec'),vars(module));return module

def gamma(length):
    e=2**-24;return length*e/(1-length*e)

def numerical_bound(base,adapter,base_sum_abs,adapter_sum_abs,k):
    # BF16 u=2^-8: product rounding followed by final add/store contributes
    # (2u+u^2)*(|base|+|adapter|). Two FP32 gamma terms cover each reduction
    # and the higher-precision represented-input reference reduction.
    u=2**-8
    return (2*u+u*u)*(base.abs()+adapter.abs())+(1+u)**2*(2*gamma(k)*base_sum_abs+2*gamma(32)*adapter_sum_abs)+2**-132

def admission(plan_path,output):
    require(plan_path.is_absolute() and 0<plan_path.stat().st_size<=2**20,'Bounded absolute root plan')
    plan=json.loads(plan_path.read_bytes())
    require(plan['schema']=='root_admitted_e2b_B1_base_gemv_fusion_operation_v1' and plan['root_admitted'] is True
            and plan['independent_source_review_passed'] is True and plan['default_off'] is False,'Explicit independent/root operation admission')
    require(plan['budget']==BUDGET and plan['timing']==TIMING and plan['GPU_UUID']==GPU_UUID,'Exact bounded operation/resources')
    prep_path=H/(P+'preparation-v2.json');require(sha(prep_path)==plan['preparation_sha256'],'Exact frozen preparation')
    prep=json.loads(prep_path.read_bytes());require(plan['source_sha256']==prep['source_sha256'],'Exact complete prepared source map')
    require(plan['cases']==prep['cases'] and plan['fixture_modes']==['random','paired_cancellation'],'Only six represented synthetic cases/two numerical modes')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUID and len(os.sched_getaffinity(0))==3
            and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Root leased one UUID/three CPUs/math1')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Prepared source changed: '+path)
    ref=plan['independent_review'];p=Path(ref['path']);require(p.is_absolute() and p.stat().st_size==ref['bytes']<=2**20 and sha(p)==ref['sha256'],'Bounded independent review pin')
    review=json.loads(p.read_bytes());require(review['source_review_passed'] is True and review['blockers']==[]
        and all(review['reviewed_source_sha256'].get(path)==digest for path,digest in prep['source_sha256'].items()),'Published complete provider review')
    require(output.is_absolute() and output.parent.is_dir() and not output.exists() and not output.with_suffix('.failure.json').exists(),'Create-only retained operation outcome')
    return plan,prep

def run(plan_path,output):
    plan,prep=admission(plan_path,output);began=time.monotonic();device_uuid=None
    def alarm(signum,frame):raise TimeoutError('Bounded operation wall limit')
    prior=signal.signal(signal.SIGALRM,alarm);signal.alarm(BUDGET['wall_seconds'])
    try:
        import torch
        import triton
        from vllm.lora.ops.triton_ops import lora_expand_op as native
        from vllm.lora.ops.triton_ops import LoRAKernelMeta
        require(torch.__version__=='2.13.0+cu130' and triton.__version__=='3.7.1','Pinned installed framework/compiler versions')
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0),'One root-leased SM120')
        properties=torch.cuda.get_device_properties(0);actual_uuid=properties.uuid
        device_uuid=dict(raw_type=type(actual_uuid).__module__+'.'+type(actual_uuid).__qualname__,raw_text=str(actual_uuid),normalized=None)
        device_uuid['normalized']=canonical_device_uuid(actual_uuid,torch._C._CUuuid)
        require(device_uuid['normalized']==GPU_UUID,'Actual device UUID joins root lease')
        candidate=source_module(H/(P+'candidate-v1.py'))
        require([[name,k,list(widths),list(active)] for name,k,widths,active in candidate.CASES]==plan['cases'],'Exact candidate cases')
        require(candidate.make(native._lora_expand) is native._lora_expand,'Default-off original identity')
        fused=candidate.make(native._lora_expand,enabled=True,capability=(12,0))
        meta=LoRAKernelMeta.make(max_loras=1,max_num_tokens=1,device='cuda')
        meta.prepare_tensors(torch.tensor([0],dtype=torch.int64,device='cuda'));args=meta.meta_args(1,False)
        torch.manual_seed(731731);rng=random.Random(731731);records=[]
        flush=torch.empty(TIMING['flush_bytes'],dtype=torch.uint8,device='cuda')
        def deadline():require(time.monotonic()-began<BUDGET['wall_seconds'],'Operation wall cap')
        for case in candidate.CASES:
            name,k,widths,active=case;n=sum(widths)
            for mode in plan['fixture_modes']:
                deadline();torch.cuda.reset_peak_memory_stats()
                x=(torch.randn((1,k),device='cuda')*.1).bfloat16();w=(torch.randn((n,k),device='cuda')*.1).bfloat16()
                scratch=(torch.randn((len(widths),1,32),device='cuda')*.1).float() if any(active) else None
                weights=[(torch.randn((1,1,width,32),device='cuda')*.1).bfloat16() if enabled else torch.zeros((1,1,width,32),dtype=torch.bfloat16,device='cuda')
                         for width,enabled in zip(widths,active)] if any(active) else []
                if mode=='paired_cancellation':
                    x[:,1::2]=x[:,::2];w[:,1::2]=-w[:,::2]
                    w[:,0]=(w[:,0].float()+2**-10).bfloat16()
                    if scratch is not None:
                        scratch[:,:,1::2]=scratch[:,:,::2]
                        for weight in weights:
                            weight[...,1::2]=-weight[...,::2]
                packed=torch.cat([weight[0,0] for weight in weights]) if weights else None
                out=torch.empty((1,n),dtype=torch.bfloat16,device='cuda');state={}
                base=torch.nn.functional.linear(x.float(),w.float())
                base_abs=torch.nn.functional.linear(x.float().abs(),w.float().abs())
                if weights:
                    adapter=torch.cat([scratch[i,0].bfloat16().float()@weight[0,0].float().T for i,weight in enumerate(weights)]).unsqueeze(0)
                    adapter_abs=torch.cat([scratch[i,0].bfloat16().float().abs()@weight[0,0].float().abs().T for i,weight in enumerate(weights)]).unsqueeze(0)
                else:adapter=torch.zeros_like(base);adapter_abs=torch.zeros_like(base)
                exact_math=base+adapter;staged=(base.bfloat16()+adapter.bfloat16()).bfloat16()
                bound=numerical_bound(base,adapter,base_abs,adapter_abs,k)
                def baseline():
                    value=torch.nn.functional.linear(x,w)
                    if weights:native._lora_expand(scratch,weights,value,*args,offset_start=0,add_inputs=True)
                    state['native']=value;return value
                def modified():
                    value=fused(case,x,w,scratch,packed,out);state['candidate']=value;return value
                methods=dict(native=baseline,candidate=modified)
                pointers=[t.data_ptr() for t in [x,w,out]+([scratch,packed]+weights if weights else [])+list(args) if hasattr(t,'data_ptr')]
                def check(values=None):
                    values=state if values is None else values
                    errors={}
                    for arm,value in values.items():
                        delta=(value.float()-exact_math).abs();normalized=delta/bound.clamp_min(torch.finfo(torch.float32).tiny)
                        require(torch.isfinite(value).all().item() and torch.isfinite(bound).all().item() and (bound>=0).all().item()
                                and (delta<=bound).all().item() and delta.square().mean().sqrt().item()<=bound.square().mean().sqrt().item(),
                                'Predeclared BF16/FP32 conditioning error gate: '+arm)
                        quantiles=torch.quantile(normalized.flatten(),torch.tensor([.5,.95,.99],device='cuda'))
                        errors[arm]=dict(max_abs=delta.max().item(),rms_abs=delta.square().mean().sqrt().item(),outliers=(delta>bound).sum().item(),
                            max_bound_ratio=normalized.max().item(),bound_ratio_p50_p95_p99=quantiles.tolist(),
                            staged_reference_max_abs=(value.float()-staged.float()).abs().max().item())
                    pair=(values['native'].float()-values['candidate'].float()).abs()
                    require(pointers==[t.data_ptr() for t in [x,w,out]+([scratch,packed]+weights if weights else [])+list(args) if hasattr(t,'data_ptr')],'Persistent input/metadata pointers')
                    return dict(errors=errors,native_candidate_max_abs=pair.max().item(),native_candidate_unequal=(pair!=0).sum().item())
                for method in methods.values():
                    for _ in range(6):method()
                torch.cuda.synchronize();numerical=check();graphs={};graph_values={}
                for cache_mode,count in (('hot',32),('flush_stress',1)):
                    graphs[cache_mode]={};graph_values[cache_mode]={}
                    for arm,method in methods.items():
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for _ in range(count):method()
                        graphs[cache_mode][arm]=graph
                        graph_values[cache_mode][arm]=state[arm]
                        for _ in range(TIMING['warm_replays']):graph.replay()
                    torch.cuda.synchronize();check(graph_values[cache_mode])
                trials=[]
                for cache_mode,count in (('hot',32),('flush_stress',1)):
                    orders=[('native','candidate'),('candidate','native')]*6;rng.shuffle(orders)
                    for order in orders:
                        deadline();trial=dict(cache_mode=cache_mode,operations=count,order=list(order))
                        for arm in order:
                            if cache_mode=='flush_stress':flush.zero_();torch.cuda.synchronize()
                            first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                            first.record();graphs[cache_mode][arm].replay();last.record();last.synchronize()
                            trial[arm+'_milliseconds_per_operation']=first.elapsed_time(last)/count
                        check(graph_values[cache_mode]);trials.append(trial)
                peak=torch.cuda.max_memory_reserved();require(peak<=BUDGET['GPU_reserved_bytes'],'CUDA reserved cap')
                medians={mode:{arm:statistics.median(t[arm+'_milliseconds_per_operation'] for t in trials if t['cache_mode']==mode) for arm in methods} for mode in ('hot','flush_stress')}
                records.append(dict(name=name,K=k,widths=list(widths),active_LoRA_slices=list(active),fixture_mode=mode,
                    input_shape=[1,k],weight_shape=[n,k],base_weight_bytes=2*n*k,adapter_weight_bytes=2*n*32 if weights else 0,
                    dtype='BF16 base/input/B; scaled FP32 scratch cast BF16 before product',numerical=numerical,
                    trials=trials,medians=medians,peak_reserved_CUDA_bytes=peak,
                    cache_scope='Hot same-weight CUDA graph vs 256MiB pre-trial flush stress; actual coldness/actor transport unknown',
                    saved_base_intermediate_write_read_bytes=4*n if weights else 0))
                torch.cuda.synchronize()
                del graphs,graph_values,graph,methods,method,baseline,modified,check,state,weights,x,w,scratch,packed,out,base,base_abs,adapter,adapter_abs,exact_math,staged,bound
                torch.cuda.empty_cache()
        result=dict(schema='e2b_B1_base_gemv_fusion_operation_screen_v1',passed=True,plan_sha256=sha(plan_path),source_sha256=plan['source_sha256'],
            GPU_UUID=GPU_UUID,actual_device_uuid=device_uuid,device_name=properties.name,capability=[12,0],cases=records,wall_seconds=time.monotonic()-began,
            no_model_loaded=True,no_actor_binding=True,shrink_already_computed_and_scaled=True,shrink_time_excluded=True,
            arithmetic_cohort='Changed FP32 base/adapter reduction trees; original BF16 product/add boundaries preserved',
            energy_joules=None,actor_fit_sampling_quality_fullcycle_performance_qualified=False)
        raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();require(len(raw)<=BUDGET['artifact_bytes'],'Bounded operation report')
        with output.open('xb') as stream:stream.write(raw)
    except BaseException as error:
        failure=(json.dumps(dict(schema='e2b_B1_base_gemv_fusion_operation_failure_v1',passed=False,error=repr(error),actual_device_uuid=device_uuid,wall_seconds=time.monotonic()-began),indent=2)+'\n').encode()
        require(len(failure)<=BUDGET['artifact_bytes'],'Compact retained failure')
        with output.with_suffix('.failure.json').open('xb') as stream:stream.write(failure)
        raise
    finally:signal.alarm(0);signal.signal(signal.SIGALRM,prior)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        require(args.plan is None and args.output is None,'Default-off without inputs');print('HELD default-off B1 operation screen');return
    require(args.plan is not None and args.output is not None,'Root admitted plan/output');run(args.plan,args.output)

if __name__=='__main__':main()
