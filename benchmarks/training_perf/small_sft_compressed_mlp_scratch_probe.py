"""Current wide zero-replay VJP with three full dense products and FP32 oracle."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import small_sft_compressible as storage
import small_sft_compressed_mlp_scratch as candidate
from small_sft_forward_cache import load
from small_sft_zero_reconstruction import input_vjp as control

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s operation bound')))
    signal.alarm(120)
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from safetensors.torch import load_file
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    capability = list(torch.cuda.get_device_capability())
    assert capability in ([8,9],[12,0])
    rows,chunk = (19924,8192) if capability==[8,9] else (32212,16384)
    metadata = json.loads((args.capture/'metadata.json').read_text())
    path = args.capture/'12288.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata['12288']['completed'] and digest==metadata['12288']['sha256']
    build = json.loads((args.extension.parent/'result.json').read_text())
    assert build['passed'] and hashlib.sha256(args.extension.read_bytes()).hexdigest()==build['extension_sha256']
    extension = storage.load(args.extension)
    assert extension.stats()['live_allocations']==extension.stats()['cleanup_errors']==0
    fast = load(HERE/'research/small_sft_util50_bf16_lean_epilogues.py','compressed_scratch_math')
    metrics = load(HERE/'research/sft_mfu_20261013/attention_probe.py','compressed_scratch_metrics')
    metrics.POLICY.update(gradient_relative_L2_max=.02,gradient_max_error_over_reference_peak=.20)
    tensors = load_file(str(path))
    x,incoming = [tensors[n][:,:rows].cuda() for n in ('inputs','incoming')]
    weights = tuple(tensors[n].cuda() for n in ('gate_proj','up_proj','down_proj'))
    assert x.shape==incoming.shape==(1,rows,1536) and weights[0].shape==(12288,1536)
    reference = []
    for part,dy in zip(x.split(2048,1),incoming.split(2048,1)):
        leaf = part.detach().float().requires_grad_(True)
        wg,wu,wd = [w.float() for w in weights]
        y = torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(leaf,wg),approximate='tanh')
            *torch.nn.functional.linear(leaf,wu),wd)
        reference.append(torch.autograd.grad(y,leaf,dy.float())[0].cpu())
    oracle = torch.cat(reference,1).unsqueeze(1)
    del reference,leaf,wg,wu,wd,y,part,dy
    report = dict(GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],capability=capability,rows=rows,chunk=chunk,
        input_sha256=digest,extension_sha256=build['extension_sha256'],policy=metrics.POLICY,
        active_incoming_rows=int(incoming.ne(0).any(-1).sum()),cases={},
        scope='VJP operation only: current wide zero-row reconstruction, original full dense dMiddle/dXgate/dXup GEMMs. Only gate/up/dMiddle/dX scratch storage and equivalent contiguous mm(out=) API differ. Primal/cache/partition unchanged; no model or MFU qualification.')
    original_product,compressed_product = fast.product,candidate.product
    for label in ('control_before','compressed','control_after'):
        arena = storage.Arena(extension)
        calls = []
        def observe(value,weight):
            calls.append(dict(rows=value.shape[1],pointer=weight.data_ptr(),shape=list(weight.shape),stride=list(weight.stride())))
        def observed_native(t,value,weight):
            observe(value,weight)
            return original_product(t,value,weight)
        def observed_compressed(t,value,weight,out):
            observe(value,weight)
            return compressed_product(t,value,weight,out)
        def execute():
            with torch.no_grad():
                if label=='compressed':
                    pieces = [candidate.input_vjp(torch,fast,a,b,weights,arena=arena,capacity=chunk)
                              for a,b in zip(x.split(chunk,1),incoming.split(chunk,1))]
                else:
                    pieces = [control(torch,fast,a,b,weights) for a,b in zip(x.split(chunk,1),incoming.split(chunk,1))]
                return torch.cat(pieces,1)
        torch.cuda.reset_peak_memory_stats()
        fast.product,candidate.product = observed_native,observed_compressed
        value = execute()
        comparison = metrics.metrics(torch,value.cpu().unsqueeze(1),oracle,'dX')
        del value
        coverage = {}
        for name,weight in zip(('dX_gate','dX_up','dMiddle'),weights):
            coverage[name] = sum(c['rows'] for c in calls if c['pointer']==weight.data_ptr()
                and c['shape']==list(weight.T.shape) and c['stride']==list(weight.T.stride()))
        assert set(coverage.values())=={rows}
        fast.product,candidate.product = original_product,compressed_product
        row = dict(comparison=comparison,full_VJP_rows=coverage)
        events,walls = [],[]
        if comparison['passed']:
            for _ in range(2):execute()
            torch.cuda.synchronize()
            for _ in range(7):
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start = time.perf_counter();begin.record();value = execute();end.record();end.synchronize()
                events.append(begin.elapsed_time(end)/1000);walls.append(time.perf_counter()-start)
                del value
        stats = torch.cuda.memory_stats()
        before_close = dict(extension.stats())
        peak = before_close['peak_bytes'] if label=='compressed' else 0
        assert max(stats['allocated_bytes.all.peak'],stats['reserved_bytes.all.peak'])+peak<=12*2**30
        row.update(event_seconds=events,wall_seconds=walls,compressed_allocator=before_close,
            torch_allocated_peak=stats['allocated_bytes.all.peak'],torch_reserved_peak=stats['reserved_bytes.all.peak'])
        start = time.perf_counter();arena.close();gc.collect();torch.cuda.synchronize()
        row['cleanup_seconds'] = time.perf_counter()-start
        row['allocator_after_close'] = dict(extension.stats())
        assert extension.stats()['live_bytes']==extension.stats()['live_allocations']==extension.stats()['cleanup_errors']==0
        report['cases'][label] = row
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(case=label,passed=comparison['passed'],full_VJP_rows=coverage,event_seconds=events,wall_seconds=walls)),flush=True)
