"""One-layer exact MLP offload/restore gate; no SFT integration or MFU credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

try:
    from .small_sft_mlp_layout_probe import HERE, load
    from .small_sft_cached_mlp import input_vjp
except ImportError:
    from small_sft_mlp_layout_probe import HERE, load
    from small_sft_cached_mlp import input_vjp


def event(torch):
    return torch.cuda.Event(enable_timing=True)


def offload(torch, fast, x, weights, chunk):
    """Bound one layer's pinned stores; protect producer storage until D2H ends."""
    size = 2 * x.shape[0] * x.shape[1] * weights[0].shape[0] * x.element_size()
    if size > 2 * 2**30:
        raise ValueError('One-layer pinned bank exceeds 2 GiB')
    bank = [tuple(torch.empty((part.shape[0], part.shape[1], weights[0].shape[0]),
                             dtype=x.dtype, pin_memory=True) for _ in range(2))
            for part in x.split(chunk, 1)]
    stream, origin, completed = torch.cuda.Stream(), event(torch), []
    origin.record()
    for part, host_pair in zip(x.split(chunk, 1), bank):
        pair = [fast.product(torch, part, w) for w in weights[:2]]
        produced, copied = event(torch), event(torch)
        produced.record()
        with torch.cuda.stream(stream):
            stream.wait_event(produced)
            for host, device in zip(host_pair, pair):
                host.copy_(device, non_blocking=True)
                device.record_stream(stream)
            copied.record()
        completed.append(copied)
        del pair
    completed[-1].synchronize()
    return bank, dict(pinned_bytes=size, producer_D2H_seconds=origin.elapsed_time(completed[-1]) / 1000)


def restore_vjp(torch, fast, bank, incoming, weights, *, overlap, verify=False):
    """Two owned staging slots; explicit completion fences precede every overwrite."""
    current, transfer = torch.cuda.current_stream(), torch.cuda.Stream()
    shape = bank[0][0].shape
    slots = [tuple(torch.empty(shape, dtype=incoming.dtype, device=incoming.device)
                   for _ in range(2)) for _ in range(2)]
    released, ready, copies, computes = [None, None], {}, [], []
    origin = event(torch)
    origin.record()
    transfer.wait_event(origin)

    def prefetch(index, fence=None):
        slot = index % 2
        start, stop = event(torch), event(torch)
        with torch.cuda.stream(transfer):
            if released[slot] is not None:
                transfer.wait_event(released[slot])
            if fence is not None:
                transfer.wait_event(fence)
            start.record()
            for dst, src in zip(slots[slot], bank[index]):
                dst[:, :src.shape[1]].copy_(src, non_blocking=True)
            stop.record()
        ready[index] = stop
        copies.append((start, stop))

    prefetch(0)
    pieces = []
    offset = 0
    for index, host_pair in enumerate(bank):
        current.wait_event(ready.pop(index))
        rows = host_pair[0].shape[1]
        pair = tuple(t[:, :rows] for t in slots[index % 2])
        if verify:
            for actual, expected in zip(pair, host_pair):
                if not torch.equal(actual.cpu().view(torch.uint8), expected.view(torch.uint8)):
                    raise ValueError('Restored gate/up differs in raw bytes')
        if overlap and index + 1 < len(bank):
            prefetch(index + 1)
        start, stop = event(torch), event(torch)
        start.record()
        pieces.append(input_vjp(torch, fast, pair, incoming[:, offset:offset + rows], weights))
        stop.record()
        released[index % 2] = stop
        computes.append((start, stop))
        offset += rows
        if not overlap and index + 1 < len(bank):
            prefetch(index + 1, stop)
    if offset != incoming.shape[1] or ready:
        raise ValueError('Exactly one reconstruction per incoming chunk required')
    actual, end = torch.cat(pieces, 1), event(torch)
    end.record()
    end.synchronize()
    intervals = lambda pairs: [[origin.elapsed_time(a), origin.elapsed_time(b)] for a, b in pairs]
    h2d, compute = intervals(copies), intervals(computes)
    overlap_ms = sum(max(0., min(b, d) - max(a, c)) for a, b in h2d for c, d in compute)
    return actual, dict(seconds=origin.elapsed_time(end) / 1000,
                        H2D_intervals_ms=h2d, VJP_intervals_ms=compute,
                        observed_H2D_VJP_overlap_ms=overlap_ms,
                        restored_bytes=sum(t.numel() * t.element_size() for pair in bank for t in pair),
                        staging_bytes=sum(t.untyped_storage().nbytes() for pair in slots for t in pair))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU UUID required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('260s offload gate')))
    signal.alarm(260)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(args.output / 'triton-cache')
    os.environ['CUDA_CACHE_PATH'] = str(args.output / 'cuda-cache')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    fast = load(HERE / 'research/small_sft_util50_bf16_lean_epilogues.py', 'offload_math')
    metrics = load(HERE / 'research/sft_mfu_20261013/attention_probe.py', 'offload_metrics')
    metrics.POLICY.update(forward_relative_L2_max=.01, gradient_relative_L2_max=.02,
                          forward_max_error_over_reference_peak=.1, gradient_max_error_over_reference_peak=.2)
    path = args.capture / '12288.safetensors'
    meta = json.loads((args.capture / 'metadata.json').read_text())['12288']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not meta['completed'] or digest != meta['sha256']:
        raise ValueError('Complete pinned wide MLP capture required')
    cpu = load_file(str(path))
    x, incoming = [cpu[n].to('cuda') for n in ('inputs', 'incoming')]
    weights = tuple(cpu[n].to('cuda') for n in ('gate_proj', 'up_proj', 'down_proj'))
    reference = []
    for part, dy in zip(x.split(2048, 1), incoming.split(2048, 1)):
        z = part.float().requires_grad_(True)
        wg, wu, wd = [w.float() for w in weights]
        y = torch.nn.functional.linear(torch.nn.functional.gelu(
            torch.nn.functional.linear(z, wg), approximate='tanh') * torch.nn.functional.linear(z, wu), wd)
        reference.append(torch.autograd.grad(y, z, dy.float())[0].cpu())
    oracle = torch.cat(reference, 1).unsqueeze(1)
    del reference, y, z, wg, wu, wd
    report = dict(GPU_UUID=visible[0], capture_sha256=digest, policy=metrics.POLICY, cases={},
                  scope='One-layer wide-MLP component. Producer/D2H reported separately. VJP timings include H2D, native three GEMMs, epilogue and final concatenation. Immutable host bank reused only within this diagnostic; training must regenerate every update. No wholemodel overlap, memory, MFU or quality claim.')
    chunks = (2048, 8192) if torch.cuda.get_device_capability()[0] == 8 else (4096, 16384)
    for chunk in chunks:
        row = report['cases'][str(chunk)] = {}
        try:
            bank, row['bank'] = offload(torch, fast, x, weights, chunk)
            row['bank']['raw_bytes_verified'] = 0
            for part, pair in zip(x.split(chunk, 1), bank):
                for host, w in zip(pair, weights[:2]):
                    expected = fast.product(torch, part, w).cpu()
                    if not torch.equal(host.view(torch.uint8), expected.view(torch.uint8)):
                        raise ValueError('D2H gate/up differs in raw bytes')
                    row['bank']['raw_bytes_verified'] += host.numel() * host.element_size()
            for mode in ('native_before', 'serial', 'overlap', 'native_after'):
                def execute(verify=False):
                    if mode.startswith('native'):
                        return torch.cat([fast.input_vjp(torch, part, dy, *weights) for part, dy in
                                          zip(x.split(chunk, 1), incoming.split(chunk, 1))], 1), None
                    return restore_vjp(torch, fast, bank, incoming, weights,
                                       overlap=mode == 'overlap', verify=verify)
                actual, _ = execute(verify=True)
                comparison = metrics.metrics(torch, actual.cpu().unsqueeze(1), oracle, 'dX')
                native = torch.cat([fast.input_vjp(torch, part, dy, *weights) for part, dy in
                                    zip(x.split(chunk, 1), incoming.split(chunk, 1))], 1)
                exact = torch.equal(actual.view(torch.uint8), native.view(torch.uint8))
                del actual, native
                mode_row = row[mode] = dict(comparison=comparison, native_bit_exact=exact, samples=[])
                if not comparison['passed'] or not exact:
                    raise ValueError('Original FP32/native MLP gate failed')
                for _ in range(2):
                    begin, end = event(torch), event(torch)
                    started = time.monotonic()
                    begin.record()
                    actual, intervals = execute()
                    end.record()
                    end.synchronize()
                    mode_row['samples'].append(dict(seconds=begin.elapsed_time(end) / 1000,
                                                     CPU_seconds=time.monotonic() - started,
                                                     transfer=intervals))
                    del actual
                (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            del bank
        except Exception as error:
            row['failed'] = type(error).__name__ + ': ' + str(error)
        report['allocator'] = {k: torch.cuda.memory_stats().get(k) for k in
                               ('allocated_bytes.all.peak', 'num_alloc_retries', 'num_ooms')}
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(chunk=chunk, failed=row.get('failed'))), flush=True)
        if row.get('failed'):
            raise RuntimeError(row['failed'])


if __name__ == '__main__':
    main()
