"""Bounded component probe; no model/FSDP integration or training-quality claim."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
PLAN = HERE / 'sft31-custom-w4-input-vjp-component-v1-plan.json'
STEM = 'model.language_model.layers.4.mlp.gate_proj'
UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def rounded_bf16(value):
    import torch
    _, exponent = torch.frexp(value.abs())
    spacing = torch.pow(2., (exponent - 8).clamp_min(-133).double())
    return torch.copysign(torch.round(value.abs() / spacing) * spacing, value).to(torch.bfloat16)


def selection(m, k):
    generator = random.Random(1709)
    rows = list(range(m)) if m == 13 else [0, 1, 31, 32, 511, 512, 1023]
    while len(rows) < min(m, 16):
        x = generator.randrange(m)
        if x not in rows:
            rows.append(x)
    columns = [0, 1, 31, 32, 63, 64, 127, 128, k - 1]
    while len(columns) < 64:
        x = generator.randrange(k)
        if x not in columns:
            columns.append(x)
    return rows, columns


def difference(actual, reference):
    import torch
    x, y = actual.double(), reference.double()
    d = x - y
    return {'byte_exact': torch.equal(actual.view(torch.uint8), reference.view(torch.uint8)),
        'unequal_elements': int((actual != reference).sum()), 'finite': bool(torch.isfinite(actual).all()),
        'max_abs': float(d.abs().max()), 'error_RMS': float(d.square().mean().sqrt()),
        'reference_RMS': float(y.square().mean().sqrt()),
        'relative_l2': float(d.norm() / y.norm()) if y.norm() else None}


def accuracy(reference, actual, rows, columns):
    import torch
    floor = rounded_bf16(reference)
    ulp = torch.pow(2., torch.floor(torch.log2(floor.double().abs())).clamp_min(-126) - 7)
    rms = float(reference.square().mean().sqrt())
    error = (actual.double() - reference).abs()
    limit = 1.5 * ulp + 1e-6 * rms
    row_rms = reference.square().mean(-1).sqrt()
    row_error = error.square().mean(-1).sqrt()
    positions = (error > limit).nonzero().tolist()
    row_bad = (row_error > .0045 * row_rms + 1e-6 * rms).nonzero().flatten().tolist()
    return {'passes_predeclared_sampled_component_budget': bool(torch.isfinite(actual).all()) and not positions and not row_bad,
        'sampled_elements': reference.numel(), 'reference_sample_global_RMS': rms,
        'absolute_error_max': float(error.max()), 'error_RMS': float(error.square().mean().sqrt()),
        'error_BF16_ULP_max': float((error / ulp).max()),
        'correct_rounding_floor_abs_error_max': float((floor.double() - reference).abs().max()),
        'element_outliers': [{'row': rows[r], 'column': columns[c], 'reference_FP64': float(reference[r, c]), 'actual': float(actual[r, c]), 'absolute_error': float(error[r, c]), 'limit': float(limit[r, c])} for r, c in positions],
        'row_outliers': [rows[r] for r in row_bad],
        'row_RMSE': [{'row': rows[r], 'reference_RMS': float(row_rms[r]), 'error_RMS': float(row_error[r]), 'limit': float(.0045 * row_rms[r] + 1e-6 * rms)} for r in range(len(rows))],
        'near_zero_count': int((reference.abs() <= 1e-6 * rms).sum()),
        'whole_output_highprecision_assessed': False}


def main(output):
    import torch
    import pynvml as nvml
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    import sft31_w4_input_vjp_v1 as prototype
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID, 'Exactly root-allocated physical GPU2 required')
    plan = json.loads(PLAN.read_text())
    for path, expected in plan['source_sha256'].items():
        require(sha(path) == expected, 'Predeclared source/fixture changed: ' + path)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(UUID)
    began = time.monotonic()
    peak = {'NVML_total_bytes': 0, 'host_RSS_bytes': 0}
    stop = threading.Event()
    active_compute_start = [None]
    def guard():
        while not stop.wait(.03):
            peak['NVML_total_bytes'] = max(peak['NVML_total_bytes'], nvml.nvmlDeviceGetMemoryInfo(handle).used)
            rss = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))) * 1024
            peak['host_RSS_bytes'] = max(peak['host_RSS_bytes'], rss)
            compute_budget_exceeded = active_compute_start[0] is not None and time.monotonic() - active_compute_start[0] > 30
            if peak['NVML_total_bytes'] > 4 * 2**30 or rss > 8 * 2**30 or time.monotonic() - began > 75 or compute_budget_exceeded:
                os._exit(86)
    monitor = threading.Thread(target=guard, daemon=True); monitor.start()
    output.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'Actual checkpoint gate projection/retained incoming gradient; isolated CUDA component only, no fullSFT/FSDP/PCIe/quality claim.', 'plan_sha256': sha(PLAN), 'prototype_sha256': sha(HERE / 'sft31_w4_input_vjp_v1.py'), 'worker_sha256': sha(__file__), 'GPU': 2, 'UUID': UUID, 'torch': torch.__version__, 'torch_git': torch.version.git_version, 'cuda': torch.version.cuda, 'triton': prototype.triton.__version__, 'BF16_reduced_precision_reduction': False, 'operations': {}, 'training_quality': 'unmeasured'}
    try:
        base = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
        config = json.loads((base / 'config.json').read_text())
        scheme = QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
        st = (base / 'model.safetensors').stat()
        require([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == [66308, 64768465, 23265352448, 1780676363000000000], 'Immutable checkpoint stat changed')
        cold = time.perf_counter()
        with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as reader:
            state = {key: reader.get_tensor(STEM + '.' + key) for key in ('weight_packed', 'weight_scale', 'weight_shape')}
        weight_cpu = PackedQuantizationCompressor.decompress(state, scheme)['weight'].to(torch.bfloat16).contiguous()
        weight_digest = hashlib.sha256(memoryview(weight_cpu.view(torch.uint8).numpy()).cast('B')).hexdigest()
        require(weight_digest == plan['actual_inputs']['represented_dense_weight_sha256'], 'Original represented dense weight differs from retained trace')
        report['CPU_read_and_dense_materialization_seconds'] = time.perf_counter() - cold
        start = time.perf_counter()
        weight = weight_cpu.to('cuda'); torch.cuda.synchronize()
        report['native_dense_H2D_seconds'] = time.perf_counter() - start
        start = time.perf_counter()
        packed, scales = state['weight_packed'].to('cuda'), state['weight_scale'].to('cuda')
        torch.cuda.synchronize()
        report['candidate_original_packed_scales_H2D_seconds'] = time.perf_counter() - start
        active_compute_start[0] = time.monotonic()
        start = time.perf_counter()
        decoded = prototype.decode_weight(packed, scales)
        torch.cuda.synchronize()
        report['debug_dequant_first_compile_and_execution_seconds'] = time.perf_counter() - start
        decoded_cpu = decoded.cpu()
        require(torch.equal(decoded_cpu.view(torch.uint8), weight_cpu.view(torch.uint8)), 'GPU represented dequant BF16 bytes differ')
        report['represented_weight_byte_exact'] = True
        report['represented_weight_sha256'] = weight_digest
        del decoded, decoded_cpu
        fixture = load_file(plan['actual_inputs']['fixture_path'])
        for case in ('full1024', 'tail13'):
            go = fixture[case + '.gO'].reshape(-1, weight.shape[0]).to('cuda').contiguous()
            native = go.matmul(weight)
            torch.cuda.synchronize()
            start = time.perf_counter()
            candidate = prototype.input_vjp(go, packed, scales)
            torch.cuda.synchronize()
            first_candidate_seconds = time.perf_counter() - start
            a, b = native.cpu(), candidate.cpu()
            recorded = fixture[case + '.gI'].reshape_as(a)
            metrics = {'fresh_native_vs_recorded': difference(a, recorded), 'candidate_vs_fresh_native': difference(b, a)}
            rows, columns = selection(go.shape[0], weight.shape[1])
            selected_go, selected_weight = go[rows].double(), weight[:, columns].double()
            reference = selected_go.matmul(selected_weight).cpu()
            assessments = {name: accuracy(reference, value[rows][:, columns], rows, columns) for name, value in [('native', a), ('candidate', b)]}
            worst = (b.double() - a.double()).abs().flatten().topk(8).indices.tolist()
            coords = [(i // a.shape[1], i % a.shape[1]) for i in worst]
            coords += [(rows[i % len(rows)], columns[i % len(columns)]) for i in range(8)]
            checks = []
            for row, column in coords:
                g = fixture[case + '.gO'].reshape(-1, weight.shape[0])[row].double()
                w = weight_cpu[:, column].double()
                exact_sum = math.fsum((g * w).tolist())
                gpu_sum = float(go[row].double().dot(weight[:, column].double()))
                floor = rounded_bf16(torch.tensor(exact_sum, dtype=torch.float64))
                ulp = 2.**(max(-126, math.floor(math.log2(abs(float(floor))))) - 7) if floor else 2.**-133
                limit = 1.5 * ulp + 1e-6 * float(reference.square().mean().sqrt())
                checks.append({'row': row, 'column': column, 'CPU_fsum': exact_sum, 'GPU_FP64': gpu_sum, 'FP64_absolute_difference': abs(exact_sum - gpu_sum), 'FP64_correct_rounding_agrees': bool(floor == rounded_bf16(torch.tensor(gpu_sum, dtype=torch.float64))), 'native_absolute_error': abs(float(a[row, column]) - exact_sum), 'candidate_absolute_error': abs(float(b[row, column]) - exact_sum), 'limit': limit})
            proof = output / (case + '.proof.safetensors')
            save_file({'native16': a, 'candidate16': b, 'recorded_native16': recorded.contiguous(),
                'represented_gO16_selected': fixture[case + '.gO'].reshape(-1, weight.shape[0])[rows].contiguous(),
                'represented_W16_selected': weight_cpu[:, columns].contiguous(),
                'reference64_sample': reference, 'sampled_native16': a[rows][:, columns].contiguous(),
                'sampled_candidate16': b[rows][:, columns].contiguous()}, str(proof))
            report['operations'][case] = {'geometry': {'M': go.shape[0], 'N': go.shape[1], 'K': weight.shape[1]}, 'full_diagnostics': metrics, 'sample_rows': rows, 'sample_columns': columns, 'sampled_FP64_accuracy': assessments, 'CPU_fsum_checks': checks, 'candidate_first_compile_and_execution_seconds': first_candidate_seconds, 'ABBA_timings': [], 'proof_path': str(proof), 'proof_sha256': sha(proof)}
            require(all(x['FP64_correct_rounding_agrees'] and x['native_absolute_error'] <= x['limit'] and x['candidate_absolute_error'] <= x['limit'] for x in checks) and all(x['passes_predeclared_sampled_component_budget'] for x in assessments.values()), 'Predeclared component accuracy budget failed')
            timing = []
            for fn in (lambda: go.matmul(weight), lambda: prototype.input_vjp(go, packed, scales)):
                for _ in range(2):
                    fn()
            torch.cuda.synchronize()
            for repeat in range(3):
                for mode in ('native', 'candidate', 'candidate', 'native'):
                    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start = time.perf_counter(); start_event.record()
                    value = go.matmul(weight) if mode == 'native' else prototype.input_vjp(go, packed, scales)
                    end_event.record(); torch.cuda.synchronize()
                    timing.append({'repetition': repeat, 'mode': mode, 'CUDA_seconds': start_event.elapsed_time(end_event) / 1000, 'synchronized_wall_seconds': time.perf_counter() - start})
                    del value
            report['operations'][case]['ABBA_timings'] = timing
            del go, native, candidate, selected_go, selected_weight
        report['active_component_window_seconds'] = time.monotonic() - active_compute_start[0]
        report['status'] = 'component_complete'
    except Exception as error:
        report['status'] = 'failed_component_probe'
        report['error'] = repr(error)
        raise
    finally:
        stop.set(); monitor.join(); nvml.nvmlShutdown()
        report.update(peak, wall_seconds=time.monotonic() - began,
            peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(),
            whole_training_speedup=None, whole_training_DRAM_bytes=None)
        with (output / 'w4-input-vjp-component.json').open('x') as f:
            json.dump(report, f, indent=2); f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output)
