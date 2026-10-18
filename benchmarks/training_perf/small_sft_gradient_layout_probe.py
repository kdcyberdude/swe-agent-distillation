"""Cheap direct full-VJP schedule comparison; full FP32 qualification follows a win."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--aligned', action='store_true')
    parser.add_argument('--pack64', action='store_true')
    args = parser.parse_args()
    if args.pack64 and args.aligned:
        raise ValueError('Packing and output-layout screens must remain separate')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU required')
    metadata = json.loads((args.capture/'metadata.json').read_text())
    path = args.capture/'operands.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == metadata['sha256'] and metadata['scale'] == 1. and metadata['dropout'] == 0.
    assert metadata['mask_is_none'] and metadata['is_causal']
    import torch
    from torch._library.custom_ops import OPDEF_TO_LIB
    from safetensors.torch import load_file
    import small_sft_gradient_layout as candidate
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cpu = load_file(str(path))

    def restore(name):
        info = metadata[name]
        result = torch.empty_strided(info['shape'], info['stride'], device='cuda', dtype=cpu[name].dtype)
        result.copy_(cpu[name])
        return result
    q, k, v, incoming = [restore(name) for name in ('query','key','value','incoming')]
    q = q.transpose(1,2)
    k, v = [t.transpose(1,2).expand_as(q) for t in (k,v)]
    assert q.shape == incoming.shape and q.shape[0] == 1 and q.shape[2:] == (8,512)
    registered = dict(OPDEF_TO_LIB)
    current = candidate.build(torch, column_output=False)
    original_accumulate = current.vjp.__globals__['_accumulate']
    changed = candidate.build(torch, column_output=not args.pack64, aligned_output=args.aligned,
                              pack_depth=64 if args.pack64 else 32)
    assert current.vjp.__globals__['_accumulate'] is original_accumulate
    if args.pack64:
        assert changed.vjp.__globals__['_accumulate'].__code__.co_code == original_accumulate.__code__.co_code
    else:
        assert changed.vjp.__globals__['_accumulate'] is candidate.accumulate_column
    assert all(OPDEF_TO_LIB[n] is value for n,value in registered.items()) and OPDEF_TO_LIB.keys() == registered.keys()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'current-vjp.py').write_text(current.source)
    (args.output/'column-vjp.py').write_text(changed.source)
    y, lse = current.forward(q,k,v)
    torch.cuda.synchronize()
    expected = current.backward(incoming,q,k,v,y,lse)
    report = dict(scope='Direct current/candidate full-VJP timing and native difference only. Independent callbacks with no global custom-op registration. Original sparse-score/fullDP/full dQ/dK/dV and query/head schedule retained. The selected output layout or packing contraction is recorded in proof and exact retained factory sources. Per-head BF16 output/cast retained. Full captured-input FP32 gates required after material speed gain; no training/quality/MFU claim.',
                  GPU_UUID=visible[0], capability=list(torch.cuda.get_device_capability()),
                  capture_sha256=digest, inputs={n:list(t.stride()) for n,t in [('query',q),('key',k),('value',v),('incoming',incoming)]},
                  current=current.proof, candidate=changed.proof, independent_implementations=True, global_registry_unchanged=True, cases={})
    started = time.monotonic()
    for name, implementation in [('control_before',current),('pack64' if args.pack64 else 'column',changed),('control_after',current)]:
        actual = implementation.backward(incoming,q,k,v,y,lse)
        torch.cuda.synchronize()
        differences = {}
        for label, a, b in zip(('dQ','dK_per_head','dV_per_head'), actual, expected):
            assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
            squares = errors = 0.
            maximum = peak = 0.
            byte_equal = True
            for head in range(8):
                x, z = a[:,:,head].float(), b[:,:,head].float()
                assert bool(torch.isfinite(x).all() & torch.isfinite(z).all())
                error = x-z
                squares += float(z.square().sum(dtype=torch.float64))
                errors += float(error.square().sum(dtype=torch.float64))
                maximum = max(maximum,float(error.abs().max())); peak = max(peak,float(z.abs().max()))
                byte_equal &= torch.equal(a[:,:,head].contiguous().view(torch.uint8), b[:,:,head].contiguous().view(torch.uint8))
            relative = (errors/squares)**.5 if squares else 0. if not errors else None
            scaled_peak = maximum/peak if peak else 0. if not maximum else None
            differences[label] = dict(finite=True, relative_L2=relative, max_error_over_reference_peak=scaled_peak, byte_equal=byte_equal)
            assert relative is not None and relative <= .02 and scaled_peak is not None and scaled_peak <= .20
        del actual, x, z, error
        samples, walls = [], []
        for _ in range(7):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            torch.cuda.synchronize(); before = time.monotonic()
            begin.record()
            result = implementation.backward(incoming,q,k,v,y,lse)
            end.record(); end.synchronize()
            samples.append(begin.elapsed_time(end)/1000); walls.append(time.monotonic()-before)
            del result
        report['cases'][name] = dict(native_differences=differences, event_seconds=samples,
            wall_seconds=walls, median_event_seconds=statistics.median(samples), median_wall_seconds=statistics.median(walls))
        report.update(seconds=time.monotonic()-started, allocator=torch.cuda.memory_stats())
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(case=name,event_seconds=statistics.median(samples),wall_seconds=statistics.median(walls),differences=differences)),flush=True)
    allocation = report['allocator']
    assert allocation['num_alloc_retries'] == allocation['num_ooms'] == 0
    assert all(allocation[n] <= 12*2**30 for n in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))
    assert all(OPDEF_TO_LIB[n] is value for n,value in registered.items()) and OPDEF_TO_LIB.keys() == registered.keys()


if __name__ == '__main__':
    main()
