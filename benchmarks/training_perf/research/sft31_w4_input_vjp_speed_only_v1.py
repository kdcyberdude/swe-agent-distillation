"""Provisional full1024 timing only; retained absolute accuracy failure stays failed."""
import argparse
import json
import os
from pathlib import Path
import statistics
import threading
import time

from sft31_w4_input_vjp_probe_v2 import ROOT, HERE, STEM, UUID, sha, require

PLAN = HERE / 'sft31-w4-input-vjp-speed-only-v1-plan.json'


def main(output):
    import torch
    import pynvml as nvml
    from safetensors import safe_open
    from safetensors.torch import load_file
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    import sft31_w4_input_vjp_v1 as prototype
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID, 'Exactly root-allocated physical GPU2 required')
    plan = json.loads(PLAN.read_text())
    for path, digest in plan['evidence_sha256'].items():
        require(sha(path) == digest, 'Retained evidence/source changed: ' + path)
    old = json.loads(Path(plan['old_component_report']).read_text())
    require(old['status'] == 'failed_component_probe', 'Original accuracy failure must remain retained')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(UUID)
    began = time.monotonic()
    active = [None]
    peak = {'NVML_total_bytes': 0, 'host_RSS_bytes': 0}
    stop = threading.Event()
    def guard():
        while not stop.wait(.03):
            peak['NVML_total_bytes'] = max(peak['NVML_total_bytes'], nvml.nvmlDeviceGetMemoryInfo(handle).used)
            peak['host_RSS_bytes'] = max(peak['host_RSS_bytes'], int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))) * 1024)
            if peak['NVML_total_bytes'] > 4 * 2**30 or peak['host_RSS_bytes'] > 8 * 2**30 or time.monotonic() - began > 35 or active[0] is not None and time.monotonic() - active[0] > 15:
                os._exit(86)
    monitor = threading.Thread(target=guard, daemon=True); monitor.start()
    output.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'Provisional isolated full1024 original-axis W4 dX timing; saved full-array native equivalence proof reused. No new FP64 assessment, tail13, SFT, PCIe or quality promotion.', 'plan_sha256': sha(PLAN), 'worker_sha256': sha(__file__), 'prototype_sha256': sha(HERE / 'sft31_w4_input_vjp_v1.py'), 'GPU': 2, 'UUID': UUID, 'original_absolute_accuracy_budget': 'FAILED for both native and candidate; unchanged', 'training_quality': 'unmeasured', 'ABBA_timings': [], 'whole_training_speedup': None, 'whole_training_DRAM_bytes': None}
    try:
        base = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
        st = (base / 'model.safetensors').stat()
        require([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == plan['checkpoint_stat'], 'Checkpoint changed')
        config = json.loads((base / 'config.json').read_text())
        scheme = QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
        cold = time.perf_counter()
        with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as reader:
            state = {key: reader.get_tensor(STEM + '.' + key) for key in ('weight_packed', 'weight_scale', 'weight_shape')}
        weight_cpu = PackedQuantizationCompressor.decompress(state, scheme)['weight'].to(torch.bfloat16).contiguous()
        import hashlib
        require(hashlib.sha256(memoryview(weight_cpu.view(torch.uint8).numpy()).cast('B')).hexdigest() == old['represented_weight_sha256'], 'Represented weight changed')
        report['CPU_read_and_dense_materialization_seconds'] = time.perf_counter() - cold
        start = time.perf_counter(); weight = weight_cpu.to('cuda'); torch.cuda.synchronize()
        report['native_dense_H2D_seconds'] = time.perf_counter() - start
        start = time.perf_counter(); packed, scales = state['weight_packed'].to('cuda'), state['weight_scale'].to('cuda'); torch.cuda.synchronize()
        report['candidate_original_packed_scales_H2D_seconds'] = time.perf_counter() - start
        fixture = load_file(plan['fixture_path'])
        go = fixture['full1024.gO'].reshape(1024, 21504).to('cuda').contiguous()
        proof = load_file(plan['proof_path'])
        active[0] = time.monotonic()
        start = time.perf_counter(); a = go.matmul(weight); b = prototype.input_vjp(go, packed, scales); torch.cuda.synchronize()
        report['cold_native_and_candidate_execution_seconds'] = time.perf_counter() - start
        require(torch.equal(a.cpu().view(torch.uint8), proof['native16'].view(torch.uint8)) and torch.equal(b.cpu().view(torch.uint8), proof['candidate16'].view(torch.uint8)), 'Fresh outputs differ from saved full1024 proof')
        report['fresh_outputs_byte_exact_saved_full1024'] = True
        del a, b
        for _ in range(2):
            go.matmul(weight); prototype.input_vjp(go, packed, scales)
        torch.cuda.synchronize()
        for repeat in range(3):
            block = []
            for mode in ('native', 'candidate', 'candidate', 'native'):
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start = time.perf_counter(); start_event.record()
                value = go.matmul(weight) if mode == 'native' else prototype.input_vjp(go, packed, scales)
                end_event.record(); torch.cuda.synchronize()
                entry = {'block': repeat, 'mode': mode, 'CUDA_seconds': start_event.elapsed_time(end_event) / 1000, 'synchronized_wall_seconds': time.perf_counter() - start}
                report['ABBA_timings'].append(entry); block.append(entry)
                del value
            ratio = statistics.median(x['CUDA_seconds'] for x in block if x['mode'] == 'candidate') / statistics.median(x['CUDA_seconds'] for x in block if x['mode'] == 'native')
            if repeat == 0 and ratio > 1.2:
                report['status'] = 'stopped_slower_than_native'; report['first_block_candidate_native_ratio'] = ratio
                break
        else:
            report['status'] = 'provisional_speed_screen_complete'
        report['active_component_window_seconds'] = time.monotonic() - active[0]
    except Exception as error:
        report['status'] = 'failed_provisional_speed_screen'; report['error'] = repr(error)
        raise
    finally:
        stop.set(); monitor.join(); nvml.nvmlShutdown()
        report.update(peak, wall_seconds=time.monotonic() - began, peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated())
        with (output / 'w4-input-vjp-provisional-speed.json').open('x') as stream:
            json.dump(report, stream, indent=2); stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
