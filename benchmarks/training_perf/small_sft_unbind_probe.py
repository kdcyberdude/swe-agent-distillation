"""Full32K,35-layer BF16 gradient-routing identity and bounded GPU timing."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('Exactly one queue-leased GPU required')
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(223)
    x = torch.zeros((1, 32212, 35, 256), device='cuda', dtype=torch.bfloat16, requires_grad=True)
    gradients = [torch.randn((1, 32212, 256), device='cuda', dtype=torch.bfloat16) for _ in range(35)]
    version = x._version

    def execute(unbound, indices):
        outputs = x.unbind(2) if unbound else tuple(x[:, :, i, :] for i in range(35))
        return torch.autograd.grad(tuple(outputs[i] for i in indices), x,
                                   tuple(gradients[i] for i in indices))[0]

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, indices in [('all_layers', list(range(35))), ('three_layers', [0, 17, 34])]:
        reference = torch.zeros_like(x)
        for index in indices:
            reference[:, :, index].copy_(gradients[index])
        values = [execute(variant, indices) for variant in (False, True)]
        passed = all(torch.equal(value, reference) and bool(torch.isfinite(value).all()) for value in values)
        byte_equal = torch.equal(values[0].view(torch.uint8), values[1].view(torch.uint8))
        del values, reference
        samples = {}
        if passed:
            for variant in (False, True):
                times = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    result = execute(variant, indices)
                    torch.cuda.synchronize()
                    times.append(time.monotonic()-started)
                    del result
                samples['unbind' if variant else 'native_slices'] = times
        row = dict(case=name, passed=passed, coordinates=x.numel(), byte_equal=byte_equal,
                   maximum_value_error=0 if passed else None, samples_seconds=samples,
                   median_seconds={k:statistics.median(v) for k,v in samples.items()})
        rows.append(row)
        (args.output/'partial.json').write_text(json.dumps(rows, indent=2)+'\n')
    assert x._version == version
    stats = torch.cuda.memory_stats()
    report = dict(passed=all(r['passed'] for r in rows), rows=rows, GPU_UUID=visible[0],
                  capability=list(torch.cuda.get_device_capability()),
                  allocator={k:stats[k] for k in ('num_alloc_retries','num_ooms','allocated_bytes.all.peak','reserved_bytes.all.peak')},
                  scope='Pure full-shape view-gradient routing only; every BF16 coordinate must equal exact disjoint placement (also exact FP32 value reference). Signed-zero bytes are diagnostic. No matrix, model, quality, sustainedMFU or70claim.')
    with (args.output/'result.json').open('x') as f:
        f.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
    if not report['passed'] or stats['num_alloc_retries'] or stats['num_ooms']:
        raise RuntimeError('Full-shape exact routing or original memory gate failed')


if __name__ == '__main__':
    main()
