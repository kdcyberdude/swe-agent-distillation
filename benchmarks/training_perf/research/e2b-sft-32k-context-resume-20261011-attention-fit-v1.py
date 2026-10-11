"""Explicitly enabled one-card E2B32768 forward/VJP fit probe, not numerical qualification."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--scope', choices=('local','global'), default='local')
    parser.add_argument('--gpu-uuid')
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0}'); return
    if not args.gpu_uuid or not args.gpu_uuid.startswith('GPU-') or os.environ.get('CUDA_VISIBLE_DEVICES') != args.gpu_uuid or ',' in args.gpu_uuid:
        raise ValueError('Root must lease/export exactly one UUID before startup')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Original deterministic cuBLAS workspace required')
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s operation deadline')))
    signal.alarm(180)
    stop = threading.Event()
    def ram_watch():
        while not stop.wait(.1):
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1]) * 1024 > 4 * 2**30:
                    os.write(2,b'RAM watchdog exceeded4GiB\n'); os._exit(137)
    threading.Thread(target=ram_watch, daemon=True).start()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    assert torch.cuda.device_count() == 1
    cap = 8 * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory,0)
    path = Path(__file__).with_name('e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py')
    spec = importlib.util.spec_from_file_location('held_e2b32k_attention',path)
    candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
    core = candidate.create(torch,enabled=True)
    dim,window = (256,512) if args.scope == 'local' else (512,None)
    gen = torch.Generator(device='cuda').manual_seed(32768)
    def operand(heads):
        return torch.randn((1,32768,heads,dim),dtype=torch.bfloat16,device='cuda',generator=gen).mul_(.03125).transpose(1,2)
    q,k,v = operand(8),operand(1),operand(1)
    go = torch.randn((1,32768,8,dim),dtype=torch.bfloat16,device='cuda',generator=gen).mul_(.03125)
    assert q.stride() == (32768*8*dim,dim,8*dim,1)
    assert k.stride() == v.stride() == (32768*dim,dim,dim,1)
    def finite(tensor,axis):
        return all(bool(torch.isfinite(part).all().item()) for part in tensor.split(256,dim=axis))
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); began=time.monotonic()
    with torch.no_grad():
        y = core.forward(q,k,v,window)
        torch.cuda.synchronize(); forward_seconds=time.monotonic()-began
        assert y.shape == (1,32768,8,dim) and y.dtype == torch.bfloat16 and finite(y,1)
        del y
        began_backward=time.monotonic()
        gradients=core.vjp(q,k,v,go,window)
        torch.cuda.synchronize(); backward_seconds=time.monotonic()-began_backward
        assert [g.shape for g in gradients] == [q.shape,k.shape,v.shape]
        assert all(g.dtype == torch.bfloat16 and finite(g,2) for g in gradients)
    blocks=32 if window else 128
    expected=dict(forward_mm=3*blocks,backward_mm=36*blocks,FP32_output_mm=39*blocks,
        BF16_input_mm=39*blocks,analytic_one_key_rows=8,KV_group_adds=14*blocks,outer_KV_adds=2*blocks)
    assert core.ledger == expected
    assert core.packing_ledger['forward_pack_calls'] == blocks
    assert core.packing_ledger['backward_pack_calls'] == 2*blocks
    assert core.fused_ledger['launches'] == blocks
    assert core.fill_ledger['entries'] == core.fill_ledger['completed'] == core.fill_ledger['restored'] == 2
    report=dict(schema='e2b32768_attention_fit_v1',passed=True,scope=args.scope,T=32768,Q_heads=8,KV_heads=1,
        head_dim=dim,groups=8,window=window,scaling=1.0,dtype='bfloat16',gpu_uuid=args.gpu_uuid,
        qkv_strides=[list(x.stride()) for x in (q,k,v)],incoming_stride=list(go.stride()),
        forward_seconds=forward_seconds,backward_seconds=backward_seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        allocator_cap_bytes=cap,host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        graph=False,cache=False,training_bound=False,synthetic_represented_inputs=True,
        numerical_qualified=False,training_quality_qualified=False,performance_promoted=False,
        ledger=core.ledger,packing_ledger=core.packing_ledger,fused_ledger=core.fused_ledger,fill_ledger=core.fill_ledger,
        candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert report['peak_reserved_bytes'] <= cap and report['host_peak_rss_bytes'] <= 4*2**30
    stop.set(); signal.alarm(0)
    print(json.dumps(report),flush=True)


if __name__ == '__main__': main()
