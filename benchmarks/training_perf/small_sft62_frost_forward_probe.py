"""Actual global34 natural32K inputs: FP64 forward samples and full-T costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--CPU-job', type=Path, required=True)
    p.add_argument('--capture-job', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    read = lambda path: json.loads(path.read_text())
    for job in (a.CPU_job, a.capture_job):
        if read(job/'receipt.json').get('exit_code') != 0 or not read(job/'worker/result.json')['passed']:
            raise ValueError('Actual successful CPU and unchanged capture jobs required')
        for name, digest in read(job/'job.json')['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError('Pinned source changed: '+name)
    sys.path.insert(0, str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = leases.inherited_leases(leases.LAB, list(UUIDS))
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != list(UUIDS):
        raise ValueError('Exclusive canonical GPUs0-5 mapping required; noGPU6')
    import torch
    from safetensors.torch import load_file
    from small_sft62_frost_forward import forward
    from small_sft_forward_resources import native
    from small_sft62_pair_products_probe import metrics
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    if (str(prop.uuid).lower().removeprefix('gpu-') != UUIDS[0].lower().removeprefix('gpu-')
            or torch.cuda.get_device_capability(0) != (12, 0)):
        raise ValueError('Actual physical0 SM120 required')
    torch.cuda.set_per_process_memory_fraction(12*2**30/prop.total_memory, 0)
    folder = a.capture_job/'worker/native/capture-global34'
    meta = read(folder/'metadata.json')
    if (hashlib.sha256((folder/'operands.safetensors').read_bytes()).hexdigest() != meta['sha256']
            or meta['scale'] != 1. or meta['dropout'] != 0. or not meta['is_causal'] or not meta['mask_is_none']):
        raise ValueError('Actual original causal scale1 unpadded fixture required')
    tensors = load_file(str(folder/'operands.safetensors'))
    q, k, v = [tensors[name].to('cuda').transpose(1, 2).contiguous() for name in ('query', 'key', 'value')]
    if q.shape != (1, 32140, 8, 512) or k.shape != v.shape or k.shape != (1, 32140, 1, 512):
        raise ValueError('Original actual full naturalT Q8/KV1 D512 required')
    k, v = k.expand_as(q), v.expand_as(q)
    primal = native()
    functions = dict(before=lambda: primal.forward(torch, q, k, v, tile=64, columns=64, warps=8),
        candidate=lambda: forward(torch, q, k, v),
        after=lambda: primal.forward(torch, q, k, v, tile=64, columns=64, warps=8))
    report = dict(passed=False, fixture_sha256=meta['sha256'], device=0,
        scope='Component forward only: actual full natural32140 Q8/KV1 BF16 inputs, scale1 causal D512. FP64 oracle uses declared sampled query rows and every causal key/value coordinate. Timings include layout/API/output allocations and full naturalT computation; seven calls is a projected upper bound, not whole-model MFU, synchronization saving, backward or quality qualification.',
        acceptance=dict(Y_relative_L2=.01, Y_error_over_peak=.10, LSE_max_absolute=.01,
                        LSE_relative_L2=.001, projected_gain_floor_seconds=.037289),
        backward='Unchanged original full dP/dQ/dK/dV is required for any later model integration.',
        arithmetic='BF16 inputs/probability representation, FP32 QK/PV and softmax accumulators; FP64 represented-input oracle. No TF32 or BF16 reduced-precision accumulation.',
        numerical=[], timing={})
    def save():
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    native_y, native_lse = functions['before']()
    vendor_y, vendor_lse = functions['candidate']()
    torch.cuda.synchronize()
    if native_y.shape != vendor_y.shape or native_lse.shape != vendor_lse.shape:
        raise ValueError('Original output and natural-log statistics shapes required')
    support = tensors['incoming'].ne(0).any(dim=(0, 2, 3)).nonzero().flatten()
    anchors = list(range(4))+[31, 32, 63, 64, 127, 128, 255, 256, 1023, 1024]
    anchors += torch.linspace(0, q.shape[1]-1, 32).long().tolist()
    if support.numel():
        anchors += support[torch.linspace(0, support.numel()-1, 16).long()].tolist()
    rows = torch.tensor(sorted(set(anchors)), device=q.device)
    reference_y, reference_lse = [], []
    positions = torch.arange(q.shape[1], device=q.device)
    for head in range(8):
        scores = q[0, rows, head].double() @ k[0, :, head].double().T
        scores.masked_fill_(positions[None, :] > rows[:, None], -torch.inf)
        reference_lse.append(torch.logsumexp(scores, dim=-1))
        reference_y.append(torch.softmax(scores, dim=-1) @ v[0, :, head].double())
    ref_y = torch.stack(reference_y, dim=1)
    ref_lse = torch.stack(reference_lse)
    report.update(sampled_query_rows=rows.cpu().tolist(), incoming_nonzero_query_rows=support.numel(),
                  native_candidate_full_output_difference=metrics(torch, vendor_y, native_y))
    for name, y, lse in [('native', native_y, native_lse), ('candidate', vendor_y, vendor_lse)]:
        forward_check = metrics(torch, y[0, rows], ref_y)
        lse_value = lse[0, :, rows].double()
        difference = lse_value-ref_lse
        max_abs = float(difference.abs().max())
        relative = float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(ref_lse))
        stats_check = dict(finite=bool(torch.isfinite(lse).all()), max_absolute=max_abs,
            relative_L2=relative, passed=bool(torch.isfinite(lse).all()) and max_abs <= .01 and relative <= .001)
        row = dict(mode=name, forward=forward_check, natural_log_LSE=stats_check,
            full_output_finite=bool(torch.isfinite(y).all()))
        report['numerical'].append(row); save()
        if not forward_check['passed'] or not stats_check['passed'] or not row['full_output_finite']:
            raise ValueError('Original represented-input FP64 forward/statistics tolerance failed')
    del native_y, native_lse, vendor_y, vendor_lse, reference_y, reference_lse, ref_y, ref_lse, scores
    for name, fn in functions.items():
        for _ in range(3):
            value = fn(); del value
        torch.cuda.synchronize(); event, wall = [], []
        for _ in range(7):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start = time.monotonic(); begin.record()
            for _ in range(4):
                value = fn(); del value
            end.record(); end.synchronize()
            event.append(begin.elapsed_time(end)/4000)
            wall.append((time.monotonic()-start)/4)
        report['timing'][name] = dict(event_seconds=event, wall_seconds=wall); save()
    projected = {}
    for clock in ('event', 'wall'):
        for name, reduce in [('mean', statistics.mean), ('median', statistics.median)]:
            totals = {mode:7*reduce(value[clock+'_seconds']) for mode, value in report['timing'].items()}
            gain = min(totals['before'], totals['after'])-totals['candidate']
            drift = abs(totals['before']-totals['after'])
            projected[clock+'_'+name] = dict(seven_global_calls_seconds=totals, saving_seconds=gain,
                control_drift_seconds=drift, material=gain > max(.037289, drift))
    stats = torch.cuda.memory_stats(0)
    if stats['num_alloc_retries'] or stats['num_ooms'] or stats['reserved_bytes.all.peak'] > 12*2**30:
        raise ValueError('Original12GiB component cap/noOOM required')
    report.update(passed=True, projected=projected,
        eligible_for_model_screen=all(row['material'] for row in projected.values()),
        allocator={k:stats[k] for k in ('reserved_bytes.all.peak', 'num_alloc_retries', 'num_ooms')})
    save()
