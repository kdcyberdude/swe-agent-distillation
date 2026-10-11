"""Root-admitted synthetic QKV norm/RoPE numerical screen; no actor/Marlin/KV mutation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import threading
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--gpu-uuid');p.add_argument('--build-output',type=Path);args=p.parse_args()
    if not args.run:print('{"default_off":true,"GPU_calls":0,"compiled":false}');return
    if not args.gpu_uuid or not args.gpu_uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or ',' in args.gpu_uuid:raise ValueError('Root single UUID lease/export required')
    if not args.build_output or not args.build_output.is_absolute():raise ValueError('Fresh absolute root-owned build path')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s operation deadline')));signal.alarm(180)
    stop=threading.Event()
    def ram_watch():
        while not stop.wait(.1):
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1])*1024>4*2**30:os.write(2,b'4GiB hostRSS cap exceeded\n');os._exit(137)
    threading.Thread(target=ram_watch,daemon=True).start()
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    path=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-qkv-candidate-v1.py');spec=importlib.util.spec_from_file_location('held_qkv',path);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(20261011)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    assert torch.cuda.device_count()==1
    cap=4*2**30;torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory,0)
    cc=torch.cuda.get_device_capability(0);compile_receipt=candidate.compile_candidate(args.build_output,arch='sm_'+str(cc[0])+str(cc[1]),enabled=True)
    from vllm import _custom_ops as native
    from vllm.ir.ops.layernorm import rms_norm
    native_rms=rms_norm.impls['native'].impl_fn
    operation=candidate.bind(torch,args.build_output,enabled=True)
    criteria=dict(atol=.0078125,rtol=.015625,relative_RMS=.004,reference_spread_allowance_ratio=.25,
        rationale='Preserve nativeIR BF16 normalization and learned-weight rounds; allow2BF16 relative steps plus cancellation floor, tighterRMS and bounded independentFP32 reduction spread.',exact_native_bytes='diagnostic only')
    def compare(a,b):
        d=(a.float()-b.float()).abs();bf=b.float();rms=float(d.square().mean().sqrt()/bf.square().mean().sqrt().clamp_min(1e-6));ratio=float((d/(criteria['atol']+criteria['rtol']*bf.abs())).max())
        return dict(max_abs=float(d.max()),relative_RMS=rms,max_allowance_ratio=ratio,passed=rms<=criteria['relative_RMS'] and ratio<=1)
    caches={}
    for R in (128,256):
        angles=torch.arange(32768,device='cuda',dtype=torch.float32)[:,None]*(torch.arange(R//2,device='cuda',dtype=torch.float32)[None,:]+1)*.0001
        caches[R]=torch.cat((angles.cos(),angles.sin()),dim=-1).to(torch.bfloat16);del angles
    timing_path=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-qkv-timing-v2.py')
    timing_spec=importlib.util.spec_from_file_location('qkv_timing',timing_path);timing=importlib.util.module_from_spec(timing_spec);timing_spec.loader.exec_module(timing)
    cases=[];timings=[]
    for Q,KV,D,R in candidate.GEOMETRIES:
        for M in (1,2):
            for scale in (.0001,.25,2.):
                x=torch.randn((M,(Q+2*KV)*D),device='cuda',dtype=torch.bfloat16)*scale
                qw=(torch.randn((D,),device='cuda',dtype=torch.bfloat16)*.1+1);kw=(torch.randn((D,),device='cuda',dtype=torch.bfloat16)*.1+1)
                poslist=[32767] if M==1 else [0,32767]
                if scale==.0001:poslist=[1023] if M==1 else [1,1024]
                positions=torch.tensor(poslist,device='cuda',dtype=torch.int64);cache=caches[R]
                qo=torch.empty((M,Q*D),device='cuda',dtype=torch.bfloat16);ko=torch.empty((M,KV*D),device='cuda',dtype=torch.bfloat16);vo=torch.empty_like(ko)
                q,k,v=x.split((Q*D,KV*D,KV*D),dim=-1)
                def native_control():
                    nq=native_rms(q.reshape(M,Q,D),qw,1e-6).reshape(M,Q*D)
                    nk=native_rms(k.reshape(M,KV,D),kw,1e-6).reshape(M,KV*D)
                    nv=native_rms(v.reshape(M,KV,D),None,1e-6).reshape(M,KV*D)
                    native.rotary_embedding(positions,nq,nk,D,cache,True)
                    return nq,nk,nv
                def reference(grouped):
                    def norm(a,w,heads):
                        f=a.reshape(M,heads,D).float();sq=f*f
                        variance=(sq.reshape(M,heads,D//32,32).sum(-1).sum(-1) if grouped else sq.sum(-1))/D
                        n=(f*torch.rsqrt(variance[...,None]+1e-6)).to(torch.bfloat16)
                        return (n*w).to(torch.bfloat16) if w is not None else n
                    def rope(a):
                        rot=a[...,:R].float();cos,sin=cache.index_select(0,positions).float().chunk(2,-1);cos=cos[:,None,:];sin=sin[:,None,:]
                        left,right=rot.chunk(2,-1)
                        rotated=torch.cat((left*cos-right*sin,right*cos+left*sin),-1).to(torch.bfloat16)
                        return torch.cat((rotated,a[...,R:]),-1).reshape(M,-1)
                    return rope(norm(q,qw,Q)),rope(norm(k,kw,KV)),norm(v,None,KV).reshape(M,-1)
                actual=operation(x,qw,kw,cache,positions,qo,ko,vo,Q=Q,KV=KV,D=D,R=R)
                stock=native_control();ref=reference(False);ref2=reference(True);torch.cuda.synchronize()
                assert all(bool(torch.isfinite(a).all()) for pair in (actual,stock,ref,ref2) for a in pair)
                metrics={name:[compare(a,b) for a,b in zip(pair,ref)] for name,pair in (('candidate',actual),('native',stock),('reference_spread',ref2))}
                cases.append(dict(Q=Q,KV=KV,D=D,R=R,M=M,scale=scale,positions=poslist,finite=True,
                    exact_native=[bool(torch.equal(a,b)) for a,b in zip(actual,stock)],metrics=metrics,
                    distinct_K_V_inputs=not bool(torch.equal(k,v)),global_unrotated_tail_checked=R<D))
                if scale==.25 and all(item['passed'] for name in ('candidate','native') for item in metrics[name]) and all(item['max_allowance_ratio']<=.25 for item in metrics['reference_spread']):
                    def candidate_control():
                        return operation(x,qw,kw,cache,positions,qo,ko,vo,Q=Q,KV=KV,D=D,R=R)
                    measured,retained=timing.matched_graph_timing(torch,native_control,candidate_control)
                    torch.cuda.synchronize()
                    replay_metrics={name:[compare(a,b) for a,b in zip(retained[name][3],ref)] for name in ('native','candidate')}
                    timings.append(dict(Q=Q,KV=KV,D=D,R=R,M=M,scale=scale,positions=poslist,timing=measured,replay_metrics=replay_metrics))
                    del retained
    passed=all(all(item['passed'] for name in ('candidate','native') for item in c['metrics'][name]) and all(item['max_allowance_ratio']<=.25 for item in c['metrics']['reference_spread']) for c in cases)
    replay_passed=len(timings)==8 and all(item['passed'] for entry in timings for values in entry['replay_metrics'].values() for item in values)
    report=dict(schema='native_IR_QKV_CUDA_RoPE_operation_v2',completed=True,operation_numerical_screen_passed=passed,
        compile_receipt=compile_receipt,criteria=criteria,cases=cases,gpu_uuid=args.gpu_uuid,
        native_control='actual rms_norm.impls[native].impl_fn plus standard _C.rotary_embedding NeoX withBF16cache',
        candidate_contract='nativeIR twoBF16normrounds plus standard CUDA FP32RoPE products/sum thenBF16output',
        actual_actor_rotary_binding_verified=False,synthetic_operands_and_cache=True,model_cache_replay=False,
        graph=bool(timings),timings=timings,graph_replay_numerical_screen_passed=replay_passed,performance_qualified=False,actor_bound=False,Marlin_changed=False,KV_writes=0,TP_collectives=0,
        allocator_cap_bytes=cap,host_RSS_cap_bytes=4*2**30,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    assert report['peak_reserved_bytes']<=cap
    stop.set();signal.alarm(0);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
