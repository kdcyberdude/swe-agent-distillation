"""Match native/flat/colored backward timings and capture their launch resources."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time

import small_sft_local_gqa_probe as layout


HERE = Path(__file__).parent


def command(args):
    return ['/usr/local/cuda-13/bin/nsys', 'profile', '--trace=cuda,nvtx',
        '--sample=none', '--cpuctxsw=none', '--cuda-event-trace=false',
        '--cuda-memory-usage=false', '--cuda-flush-interval=0', '--nccl-trace=none',
        '--capture-range=nvtx', '--nvtx-capture=flash_layout.measurements',
        '--capture-range-end=stop', '--kill=none', '--wait=all', '--export=sqlite',
        '--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0', '--output='+str(args.output/'trace'),
        sys.executable, str(Path(__file__)), '--worker', '--capture', str(args.capture),
        '--colored-build', str(args.colored_build), '--flat-build', str(args.flat_build),
        '--output', str(args.output/'worker')]


def worker(args):
    parent = layout.load(HERE/'research/sft_mfu_20261013/attention_probe.py', 'layout_reference')
    metadata, _, pins = layout.inspect_actual(parent, args.capture)
    libraries = {}
    for key, folder, name in [('flat', args.flat_build, 'small_sft_flash_flat_ext'),
                              ('colored', args.colored_build, 'small_sft_flash_coloring_ext')]:
        build = json.loads((folder/'result.json').read_text())
        assert build['passed'] and parent.sha(build['library']) == build['library_sha256']
        libraries[key] = (name, build)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, fixture_pins=pins, CUDA_visible=os.environ['CUDA_VISIBLE_DEVICES'])
    def persist():
        (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    persist()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8, 9)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert not torch.are_deterministic_algorithms_enabled()
    cpu = load_file(str(args.capture/'operands.safetensors'))
    tensors = {}
    for name in ('query', 'key', 'value', 'upstream_gradient'):
        info = metadata['layer1']['incoming'] if name == 'upstream_gradient' else metadata['layer1']['inputs'][name]
        tensors[name] = torch.empty_strided(info['shape'], info['stride'], dtype=cpu[name].dtype,
                                            device='cuda').copy_(cpu[name])
    del cpu
    functions = {}
    for key, (name, build) in libraries.items():
        spec = importlib.util.spec_from_file_location(name, build['library'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        functions[key] = module.backward
    q, k, v, g = (tensors[name] for name in ('query', 'key', 'value', 'upstream_gradient'))
    def inputs(length):
        query = q[:, :, :length].transpose(1, 2)
        key, value = [t[:, :, :length].expand(-1, 8, -1, -1).transpose(1, 2).contiguous() for t in (k, v)]
        output, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
            query, key, value, None, None, length, length, 0., True, False,
            scale=1., window_size_left=511, window_size_right=0)
        return (g[:, :length], query, key, value, output, lse), (seed, offset)
    values, rng = inputs(q.shape[2])
    def native(*values):
        length = values[1].shape[1]
        return torch.ops.aten._flash_attention_backward(*values, None, None,
            length, length, 0., True, *rng, scale=1., window_size_left=511, window_size_right=0)
    functions['native'] = native
    control = native(*values)
    report['control_checks'] = {}
    for name in ('flat', 'colored'):
        actual = functions[name](*values)
        equal = {key:torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                 for key, a, b in zip(('dQ', 'dK', 'dV'), actual, control)}
        finite = all(bool(torch.isfinite(tensor).all()) for tensor in actual)
        report['control_checks'][name] = dict(native_bytes=equal, finite=finite)
        persist()
        assert finite and equal['dK'] and equal['dV']
        del actual
    del control, values
    report['timings'] = []
    for length in (2048, 8192, q.shape[2]):
        values, rng = inputs(length)
        row = dict(tokens=length, cases={})
        for name in ('native', 'flat', 'colored', 'native_after'):
            fn = functions['native' if name == 'native_after' else name]
            for _ in range(2):
                warm = fn(*values)
                del warm
            wall, events = [], []
            for _ in range(5):
                torch.cuda.synchronize()
                first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                began = time.monotonic();first.record()
                actual = fn(*values)
                last.record();last.synchronize()
                wall.append(time.monotonic()-began);events.append(first.elapsed_time(last)/1000)
                del actual
            row['cases'][name] = dict(wall=wall, events=events,
                mean_wall=statistics.mean(wall), mean_event=statistics.mean(events),
                median_wall=statistics.median(wall), median_event=statistics.median(events))
        report['timings'].append(row)
        persist()
        del values
    values, rng = inputs(q.shape[2])
    for name in ('native', 'flat', 'colored'):
        warm = functions[name](*values)
        del warm
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push('flash_layout.measurements')
    for name in ('native', 'flat', 'colored'):
        torch.cuda.nvtx.range_push(name+'_backward')
        actual = functions[name](*values)
        torch.cuda.synchronize()
        del actual
        torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    stats = torch.cuda.memory_stats()
    report.update(complete=True, allocator_retries=stats['num_alloc_retries'], OOMs=stats['num_ooms'],
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scope='Matched direct per-head backward only: same native output/LSE and actual represented '
              'input strides. Timings exclude forward/HF sum; prefixes diagnose working-set/grid '
              'effects, not useful32K throughput. Trace gives launch resources/timelines, no DRAM '
              'hardware counters. Flat guard is byte/finiteness correspondence, not new FP32 qualification.')
    persist()
    assert report['allocator_retries'] == report['OOMs'] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--colored-build', type=Path)
    parser.add_argument('--flat-build', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.inspect:
        invocation = command(args)
        assert invocation.count('--capture-range=nvtx') == 1 and '--kill=none' in invocation
        assert not any('overwrite' in value or 'clock-control' in value or 'cache-control' in value for value in invocation)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'result.json').write_text(json.dumps(dict(passed=True,
            scope='CPU-only profile command/CLI composition: one NVTX capture, no counters, '
                  'clock locking, cache flushing or process killing. Worker import stays lazy.'), indent=2)+'\n')
        return
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    invocation = command(args)
    (args.output/'invocation.json').write_text(json.dumps(invocation, indent=2)+'\n')
    process = subprocess.run(invocation, timeout=120)
    assert process.returncode == 0, process.returncode
    report = json.loads((args.output/'worker/result.json').read_text())
    assert report['complete']
    database = args.output/'trace.sqlite'
    assert database.is_file() and (args.output/'trace.nsys-rep').is_file()
    with sqlite3.connect('file:'+str(database)+'?mode=ro', uri=True) as connection:
        columns = [row[1] for row in connection.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
        required = ['start', 'end', 'gridX', 'gridY', 'gridZ', 'blockX', 'blockY', 'blockZ',
                    'registersPerThread', 'staticSharedMemory', 'dynamicSharedMemory']
        assert all(name in columns for name in required), columns
        rows = connection.execute('SELECT '+','.join('k.'+name for name in required)+',s.value '
            'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start').fetchall()
    kernels = [dict(zip(required+['name'], row)) for row in rows]
    main_kernels = [row for row in kernels if 'flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel' in row['name']
                    or 'small_sft_flat_kernels::colored' in row['name']
                    or 'small_sft_colored_kernels::colored' in row['name']]
    assert len(main_kernels) == 20, len(main_kernels)
    assert sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file()) < 128*2**20
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, kernels=kernels,
        main_kernels=main_kernels, measurements=report,
        scope='Unprofiled-within-traced-process CUDA event/wall timings and CUDA launch-resource '
              'metadata. Kernel trace is a diagnostic; no measured DRAM traffic or MFU claim.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
