"""CPU-only independent readout of the sealed gate/up component screen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def readout(job):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    checks = []
    def require(value, name):
        if not value:
            raise ValueError(name)
        checks.append(name)
    report_path = job / 'worker/gate-up-operation.json'
    data = json.loads(report_path.read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    launch = json.loads((job / 'launch.json').read_text())
    manifest = json.loads((job / 'job.json').read_text())
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed', 'clean parent completion')
    require(receipt['gpus'] == launch['gpus'] == [2] and launch['uuids'] == ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'], 'physical GPU2 provenance')
    require(manifest['source_sha256'] == launch['source_sha256'], 'launch source pins equal admitted manifest')
    for path, sha in data['source_sha256'].items():
        require(launch['source_sha256'].get(path) == sha and digest(path) == sha, 'retained/current source digest ' + path)
    array_details = {}
    with safe_open(job / 'worker/control.safetensors', framework='pt', device='cpu') as a, safe_open(job / 'worker/candidate.safetensors', framework='pt', device='cpu') as b:
        require(a.keys() == b.keys(), 'same retained tensor names')
        for name in a.keys():
            x, y = a.get_tensor(name), b.get_tensor(name)
            require(x.shape == y.shape and x.dtype == y.dtype and torch.equal(x.view(torch.uint8), y.view(torch.uint8)), 'raw bytes exact ' + name)
            require(torch.isfinite(x).all().item() and torch.count_nonzero(x).item() > 0, 'finite nonzero ' + name)
            array_details[name] = {'shape': list(x.shape), 'dtype': str(x.dtype), 'bytes': x.numel() * x.element_size(), 'byte_exact': True}
    for path, sha in data['retained_arrays_sha256'].items():
        require(digest(path) == sha, 'retained array SHA ' + path)
    trace = data['paired_entry_trace']
    trace_counts = {}
    for mode in ('control', 'candidate'):
        rows = [r for r in trace if r['implementation'] == mode]
        require(len(rows) == 12, 'four actual checkpoint chunks, three projections ' + mode)
        require([r['shape'][1] for r in rows[::3]] == [1024, 603, 603, 1024], 'forward/replay chunk ordering ' + mode)
        for i in range(0, 12, 3):
            gate, up, down = rows[i:i + 3]
            require(gate['stem'].endswith('gate_proj') and up['stem'].endswith('up_proj') and down['stem'].endswith('down_proj'), 'actual projection order ' + mode)
            require(all(gate[k] == up[k] for k in ('input_python_id', 'shape', 'stride', 'version', 'storage_identity', 'offset')), 'actual input identity ' + mode)
        trace_counts[mode] = {'native_calls': sum(r['kernel_calls_delta'] for r in rows), 'hits': sum(r['reuse_hits_delta'] for r in rows)}
    require(trace_counts == {'control': {'native_calls': 12, 'hits': 0}, 'candidate': {'native_calls': 8, 'hits': 4}} and data['actual_reuse_hits'] == 4, 'actual 12 to 8 calls / four reuse hits')
    require([r['name'] for r in data['fallback']] == ['inplace_mutation', 'different_view_identity_same_values', 'different_stream_with_explicit_ordering'] and all(r['exact'] for r in data['fallback']), 'mutation/view/stream fallback exact diagnostics')
    for mode, cache in data['cache'].items():
        require(cache['CPU_prepared_bytes'] == cache['CPU_peak_prepared_bytes'] == 0 and not cache['CPU_prepared_mirror_enabled'], 'zero prepared CPU mirrors ' + mode)
        require(cache['CPU_input_layout_cache_enabled'] and cache['CPU_input_peak_layout_bytes'] <= 306561024 and cache['GPU_peak_layer_bytes'] <= 306561024, 'original host/GPU prepared limits ' + mode)
        require(cache['GPU_gate_up_output_bytes'] == 0 and cache['GPU_gate_up_output_peak_bytes'] <= 88080384, 'consumed/cleared bounded output cell ' + mode)
        require(cache['GPU_gate_up_output_reuse_enabled'] == (mode == 'candidate'), 'default off / candidate opt in ' + mode)
    require(data['peak_NVML_total_bytes'] <= 4 * 2**30 and data['peak_Torch_allocated_bytes'] <= 2.5 * 2**30 and data['peak_host_RSS_bytes'] <= 8 * 2**30, 'actual resource peaks within worker/queue caps')
    require(data['wall_seconds'] < 75 and receipt['wall_seconds'] < manifest['timeout_seconds'], 'bounded completion')
    timings = data['timings']
    require(len(timings) == 12, 'three complete ABBA timing blocks')
    blocks = []
    for index in range(3):
        rows = timings[4 * index:4 * index + 4]
        require([r['implementation'] for r in rows] == ['control', 'candidate', 'candidate', 'control'] and all(r['repetition'] == index and r['complete_seconds'] > 0 for r in rows), 'ABBA block ' + str(index))
        a = statistics.mean(r['complete_seconds'] for r in rows if r['implementation'] == 'control')
        b = statistics.mean(r['complete_seconds'] for r in rows if r['implementation'] == 'candidate')
        blocks.append({'repetition': index, 'control_mean_seconds': a, 'candidate_mean_seconds': b, 'component_time_reduction_pct': 100 * (1 - b / a)})
    medians = {mode: statistics.median(r['complete_seconds'] for r in timings if r['implementation'] == mode) for mode in ('control', 'candidate')}
    require(medians == data['median_complete_seconds'], 'median recomputation exact')
    require(data['whole_training_speedup'] is None and data['training_quality'] == 'unmeasured', 'component scope preserved')
    evidence = {str(p): digest(p) for p in [report_path, job / 'receipt.json', job / 'launch.json', job / 'job.json', job / 'worker/control.safetensors', job / 'worker/candidate.safetensors', Path(__file__)]}
    return {'status': 'PASS', 'checks': checks, 'arrays': array_details, 'actual_entry': trace_counts, 'ABBA_blocks': blocks, 'median_complete_seconds': medians, 'component_time_reduction_pct': 100 * (1 - medians['candidate'] / medians['control']), 'component_speed_increase_pct': 100 * (medians['control'] / medians['candidate'] - 1), 'cache': data['cache'], 'resource_peaks': {k: data[k] for k in ('peak_host_RSS_bytes', 'peak_NVML_total_bytes', 'peak_Torch_allocated_bytes', 'wall_seconds')}, 'scope': data['scope'], 'decision': 'Prepare a fresh same-wrapper six-GPU one-reset-update pair; retain operation numerics as diagnostics, not whole-training qualification.', 'whole_training_speedup': None, 'training_quality': 'unmeasured', 'evidence_sha256': evidence, 'GPU_calls': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    started = time.monotonic()
    output = readout(args.job.resolve())
    output['CPU_readout_wall_seconds'] = time.monotonic() - started
    with args.output.open('x') as f:
        json.dump(output, f, indent=2); f.write('\n')
    print(json.dumps({k: output[k] for k in ('status', 'actual_entry', 'median_complete_seconds', 'component_time_reduction_pct', 'CPU_readout_wall_seconds')}))
