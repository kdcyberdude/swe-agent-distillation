"""Bounded current-provider kernel profile on one retained actual32K capture.

Instrumented operator/kernel times diagnose compute and memory costs. They do
not measure training throughput, useful MFU or model quality.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_capture_oracle_probe as raw
    from . import large_sft_fused_local_vjp as current
except ImportError:
    import large_sft_capture_oracle_probe as raw
    import large_sft_fused_local_vjp as current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-job',type=Path,required=True)
    parser.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    parser.add_argument('--layer',type=int,choices=(0,59),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[args.physical_gpu]
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second profile bound')))
    signal.alarm(240)
    started = time.monotonic()
    manifest,(window,total,kv),evidence,initial = raw.load_diagnostic_metadata(args.diagnostic_job.resolve(),args.layer)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[args.physical_gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/properties.total_memory)
    tensors = []
    for name in ('Q','K','V','gO'):
        meta = manifest['tensors'][name]
        cpu = load_file(meta['path'])[name]
        tensors.append(raw.rebuild(torch,cpu,meta,'cuda'));del cpu
    q,k,v,incoming = tensors
    core = current.create(torch,enabled=True)
    report = dict(schema='large_sft_attention_kernel_profile_v1',instrumented=True,
        MFU_qualification=False,training_quality_qualified=False,physical_gpu=args.physical_gpu,
        layer=args.layer,actual_tokens=total,KV_heads=kv,evidence_sha256=evidence,
        initial_adapter_sha256=initial['initial_adapter_sha256'],operations={})
    for label,call in [('forward',lambda:core.forward(q,k,v,window)),
                       ('vjp',lambda:core.vjp(q,k,v,incoming,window))]:
        for _ in range(2):
            result = call();torch.cuda.synchronize();del result
        torch.cuda.synchronize();begin = time.monotonic()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,
                with_stack=False) as profile:
            result = call();torch.cuda.synchronize()
        elapsed = time.monotonic()-begin;del result
        rows = [dict(name=row.key,calls=row.count,self_device_seconds=row.self_device_time_total/1e6,
            total_device_seconds=row.device_time_total/1e6,self_CPU_seconds=row.self_cpu_time_total/1e6)
            for row in profile.key_averages()]
        trace = args.output/(label+'.trace.json');profile.export_chrome_trace(str(trace))
        report['operations'][label] = dict(instrumented_wall_seconds=elapsed,
            key_averages=sorted(rows,key=lambda row:row['self_device_seconds'],reverse=True),
            trace=str(trace),scope='Device self-times and nested totals overlap; do not add totals.')
        report['seconds'] = time.monotonic()-started
        report['peak_GPU_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_GPU_reserved_bytes'] = torch.cuda.max_memory_reserved()
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    signal.alarm(0)


if __name__ == '__main__':main()
