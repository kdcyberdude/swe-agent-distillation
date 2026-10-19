"""Cheap generated-input cost screen, before any actual-model RMS candidate."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def worker(physical, output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[physical]
    import torch
    import small_sft_rmsnorm as native
    import small_sft_late_rms as candidate
    from small_sft_flash_repeat import metric, GRAD_LIMITS, Y_LIMITS
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(283)
    tokens = 32140 if physical == 0 else 32212
    count = 436 if physical == 0 else 47
    start, stop = tokens-count-1, tokens-1
    values = torch.randn(1, tokens, 1536, device='cuda', dtype=torch.bfloat16)*.2
    weight = torch.randn(1536, device='cuda', dtype=torch.bfloat16)
    incoming = torch.zeros_like(values)
    incoming[:, start:stop].normal_(std=.01)
    operation = native.create(torch, enabled=True)
    original = lambda inputs: operation(inputs, weight, 1e-6)
    module = type('FrozenNorm', (), dict(weight=weight))()
    state = dict(replay=False)
    stats = dict(full_forward=0, replay_forward=0, backwards=0)
    sparse = candidate.forward(torch, module, original, state, (tokens, start, stop), stats)
    def execute(fn):
        inputs = values.detach().requires_grad_()
        result = fn(inputs)
        gradient, = torch.autograd.grad(result, inputs, incoming)
        return result.detach(), gradient
    native_y, native_g = execute(original)
    full_y, full_g = execute(sparse)
    assert torch.equal(native_y, full_y) and torch.equal(native_g, full_g)
    state['replay'] = True
    replay_y, replay_g = execute(sparse)
    assert torch.equal(native_y[:, start:stop], replay_y[:, start:stop])
    assert torch.equal(native_g, replay_g)
    assert not bool(native_g[:, :start].count_nonzero()) and not bool(native_g[:, stop:].count_nonzero())
    # Generated represented inputs: this is a cost screen, not model coverage.
    x, w, g = [x.double().cpu() for x in (values[:, start:stop], weight, incoming[:, start:stop])]
    x.requires_grad_()
    y = x*(x.square().mean(-1, keepdim=True)+1e-6).rsqrt()*w
    dx, = torch.autograd.grad(y, x, g)
    precision = dict(Y=metric(torch, y, native_y[:, start:stop].cpu(), Y_LIMITS),
                     gradient=metric(torch, dx, native_g[:, start:stop].cpu(), GRAD_LIMITS))
    assert all(v['passed'] for v in precision.values())
    del native_y, native_g, full_y, full_g, replay_y, replay_g, x, w, g, y, dx
    rows = {}
    for label, fn in [('native_before', original), ('sparse', sparse), ('native_after', original)]:
        warm = execute(fn)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        device, wall = [], []
        for _ in range(7):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start_wall = time.monotonic()
            begin.record()
            result = execute(fn)
            end.record()
            end.synchronize()
            wall.append(time.monotonic()-start_wall)
            device.append(begin.elapsed_time(end)/1000)
            del result
        rows[label] = dict(device_seconds=device, wall_seconds=wall,
            median_device_seconds=statistics.median(device), median_wall_seconds=statistics.median(wall),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    saving = min(rows[n]['median_wall_seconds'] for n in ['native_before', 'native_after'])-rows['sparse']['median_wall_seconds']
    output.mkdir(parents=True, exist_ok=False)
    (output/'result.json').write_text(json.dumps(dict(passed=True, GPU_UUID=UUIDS[physical],
        tokens=tokens, supported_rows=count, full_forward_and_full_input_gradient_byte_exact=True,
        replay_selected_Y_and_full_input_gradient_byte_exact=True, full_outside_gradient_zero=True,
        FP64_generated_input_precision=precision, timings=rows, conditional_100_norm_saving_seconds=100*saving,
        original_materiality_floor_seconds=.037289, clears_conditional_floor=100*saving >= .037289,
        scope='Generated BF16/F32 native D1536 row-independent RMS, naturalT shapes/support counts. '
              'Full forward exact; replay forward plus backward cost only, 100norm extrapolation conditional. '
              'Nested native RMS recomputation/zero stores/copies/autograd host cost included. '
              'No actual-model numerical coverage, end-to-end speed, MFU or training-quality claim.'),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--physical-gpu', type=int, choices=(0, 2))
    args = parser.parse_args()
    if args.physical_gpu is not None:
        worker(args.physical_gpu, args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for physical in (0, 2):
            with (args.output/f'gpu{physical}.stdout').open('x') as stdout, (args.output/f'gpu{physical}.stderr').open('x') as stderr:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--physical-gpu', str(physical),
                                '--output', str(args.output/f'gpu{physical}')], stdout=stdout, stderr=stderr,
                               check=True, timeout=40)
