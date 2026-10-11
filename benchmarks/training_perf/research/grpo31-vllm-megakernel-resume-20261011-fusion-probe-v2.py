"""Root-admitted represented-input norm-chain correctness/performance operation screen."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import threading
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--gpu-uuid')
    p.add_argument('--build-output',type=Path)
    args=p.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"compiled":false}');return
    if not args.gpu_uuid or not args.gpu_uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES')!=args.gpu_uuid or ',' in args.gpu_uuid:
        raise ValueError('Root must lease and export one exact GPU UUID')
    if not args.build_output or not args.build_output.is_absolute():
        raise ValueError('Root must retain a fresh absolute build output')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s screen deadline')))
    signal.alarm(180)
    stop=threading.Event()
    def ram_watch():
        while not stop.wait(.1):
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1])*1024>4*2**30:
                    os.write(2,b'4GiB hostRSS operation budget exceeded\n');os._exit(137)
    threading.Thread(target=ram_watch,daemon=True).start()
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1')
    path=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-fusion-candidate-v2.py')
    spec=importlib.util.spec_from_file_location('held_norm_fusion',path)
    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    graph_path=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-fusion-graphs-v2.py')
    graph_spec=importlib.util.spec_from_file_location('held_norm_graphs',graph_path)
    graph_module=importlib.util.module_from_spec(graph_spec);graph_spec.loader.exec_module(graph_module)
    graph_screen=graph_module.graph_screen
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(20261011)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    assert torch.cuda.device_count()==1
    cap=4*2**30
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory,0)
    cc=torch.cuda.get_device_capability(0);arch='sm_'+str(cc[0])+str(cc[1])
    compile_receipt=candidate.compile_candidate(args.build_output,arch=arch,enabled=True)
    # Import existing native op registration; no model/config/weight load.
    from vllm import _custom_ops as native
    operation=candidate.bind(torch,args.build_output,enabled=True)
    criteria=dict(pointwise_atol=0.0078125,pointwise_rtol=0.015625,relative_rms_limit=0.004,
        reference_spread_ratio_limit=0.25,
        rationale='Two mandatory BF16 intermediate roundings retained. Allow2BF16-scale relative steps plus small absolute cancellation floor; enforce tighter aggregate error and independently bound FP32 reduction spread.',
        exact_native_is_diagnostic=True)
    def reference(x,r,w1,w2,grouped):
        def norm(a,w):
            f=a.float();square=f*f
            variance=(square.reshape(a.shape[0],672,8).sum(-1).sum(-1) if grouped else square.sum(-1))/5376
            return (f*torch.rsqrt(variance[:,None]+1e-6)*w.float()).to(torch.bfloat16)
        summed=(norm(x,w1).float()+r.float()).to(torch.bfloat16)
        return norm(summed,w2),summed
    def error(a,b):
        delta=(a.float()-b.float()).abs();bf=b.float()
        allowance=criteria['pointwise_atol']+criteria['pointwise_rtol']*bf.abs()
        relative_rms=float(torch.sqrt((delta*delta).mean())/torch.sqrt((bf*bf).mean()).clamp_min(1e-6))
        ratio=float((delta/allowance).max())
        return dict(max_abs=float(delta.max()),rms=float(torch.sqrt((delta*delta).mean())),relative_rms=relative_rms,
            max_allowance_ratio=ratio,passed=ratio<=1 and relative_rms<=criteria['relative_rms_limit'])
    gen=torch.Generator(device='cuda').manual_seed(20261011)
    cases=[]
    for rows in (1,2):
        for scale in (0.0001,0.25,2.0):
            x=torch.randn((rows,5376),device='cuda',dtype=torch.bfloat16,generator=gen)*scale
            r=torch.randn_like(x)*scale
            w1=(torch.randn((5376,),device='cuda',dtype=torch.bfloat16,generator=gen)*.1+1).contiguous()
            w2=(torch.randn((5376,),device='cuda',dtype=torch.bfloat16,generator=gen)*.1+1).contiguous()
            out,rr=torch.empty_like(x),torch.empty_like(x)
            normed,nativesum,nativeout=torch.empty_like(x),torch.empty_like(x),torch.empty_like(x)
            def baseline():
                native.rms_norm(normed,x,w1,1e-6)
                torch.add(normed,r,out=nativesum)
                native.rms_norm(nativeout,nativesum,w2,1e-6)
                return nativeout,nativesum
            def fused():return operation(x,r,w1,w2,out,rr)
            actual=fused();stock=baseline();ref=reference(x,r,w1,w2,False);ref2=reference(x,r,w1,w2,True)
            torch.cuda.synchronize()
            assert all(bool(torch.isfinite(t).all()) for pair in (actual,stock,ref,ref2) for t in pair)
            comparison={name:[error(a,b) for a,b in zip(values,ref)] for name,values in (('candidate',actual),('native',stock),('reference_spread',ref2))}
            exact=[bool(torch.equal(a,b)) for a,b in zip(actual,stock)]
            # Only representative scale gets a short matched operation screen.
            timing=None;graph_timing=None
            if scale==0.25:
                for _ in range(20):baseline();fused()
                samples={'native':[],'candidate':[]}
                for block in range(6):
                    order=(('native',baseline),('candidate',fused)) if block%2==0 else (('candidate',fused),('native',baseline))
                    for name,fn in order:
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(200):fn()
                        end.record();end.synchronize()
                        samples[name].append(start.elapsed_time(end)*1000/200)
                medians={k:statistics.median(v) for k,v in samples.items()}
                timing=dict(samples_us=samples,median_us=medians,speedup=medians['native']/medians['candidate'],
                    graph=False,iterations_per_sample=200,native_chain_is_three_explicit_calls=True,
                    actual_actor_compiler_fusion_unknown=True,host_enqueue_gaps_included=True)
                graph_timing=graph_screen(torch,baseline,fused,stock,actual)
            cases.append(dict(rows=rows,scale=scale,finite=True,exact_native=exact,comparison=comparison,timing=timing,graph_timing=graph_timing))
    qualified=all(all(m['passed'] for key in ('candidate','native') for m in c['comparison'][key]) and
                  all(m['max_allowance_ratio']<=criteria['reference_spread_ratio_limit'] for m in c['comparison']['reference_spread']) for c in cases)
    report=dict(schema='native31b_norm_chain_fusion_operation_v2',completed=True,criteria=criteria,cases=cases,
        compile_receipt=compile_receipt,gpu_uuid=args.gpu_uuid,architecture=arch,allocator_cap_bytes=cap,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        synthetic_represented_inputs=True,retained_M1_replay=False,operation_numerical_screen_passed=qualified,
        native_tree_equivalence_claim=False,actor_bound=False,actor_gain_qualified=False,whole_cycle_gain_qualified=False,
        graph="matched_eager_and_captured_operation_only",host_RSS_cap_bytes=4*2**30,queue_RAM_cap_bytes=4*2**30,
        model_weights_loaded=False,KV_cache_changed=False)
    assert report['peak_reserved_bytes']<=cap
    stop.set();signal.alarm(0);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
