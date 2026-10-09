"""Default-off all60 packed-layout equality diagnostic; no training/model load."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
PLAN = HERE / 'sft31-gpu-layout-all-groups-probe-v1-plan.json'
OPERATION = HERE / 'sft31_gpu_input_layout_operation_v1.py'


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def header(path):
    with Path(path).open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        require(0 < size <= 16 * 1024**2, 'Bounded checkpoint header required')
        raw = stream.read(size)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def expected_groups(entries):
    """Original checkpoint axes and q/k/(v or k), gate/up grouping, all60 layers."""
    groups, projection_count = [], 0
    for layer in range(60):
        prefix = f'model.language_model.layers.{layer}.'
        q, k, v = [prefix + 'self_attn.' + name for name in ('q_proj', 'k_proj', 'v_proj')]
        has_v = v + '.weight_packed' in entries
        projection_count += 7 if has_v else 6
        gate, up = [prefix + 'mlp.' + name for name in ('gate_proj', 'up_proj')]
        for stems in ((q, k, v if has_v else k), (prefix + 'self_attn.o_proj',),
                      (gate, up), (prefix + 'mlp.down_proj',)):
            shapes = [entries[stem + '.weight_packed']['shape'] for stem in stems]
            n, width = sum(shape[0] for shape in shapes), shapes[0][1] * 8
            require(all(shape[1] * 8 == width for shape in shapes), 'Grouped K differs')
            require(all(entries[stem + '.weight_packed']['dtype'] == 'I32'
                and entries[stem + '.weight_scale']['dtype'] == 'BF16'
                and entries[stem + '.weight_scale']['shape'] == [shape[0], width // 32]
                for stem, shape in zip(stems, shapes, strict=True)), 'Original q/scales axes changed')
            groups.append({'layer': layer, 'group_stems': list(stems), 'group_shape': [n, width]})
    require(projection_count == 410 and len(groups) == 240
        and sum(g['group_shape'][0] * g['group_shape'][1] * 9 // 16 for g in groups) == 16535715840,
        'Exactly410 projections/240 groups/original bytes required')
    return groups


def preflight():
    plan = json.loads(PLAN.read_text())
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned source changed: ' + path)
    path = BASE / 'model.safetensors'
    st = path.stat()
    require([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == plan['checkpoint_identity']['stat'],
        'Immutable checkpoint stat changed')
    entries, digest = header(path)
    require(digest == plan['checkpoint_identity']['header_sha256'], 'Checkpoint header changed')
    require(expected_groups(entries) == plan['groups'], 'All60 original group metadata changed')
    return plan


def main(args):
    plan = preflight()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'groups': len(plan['groups']),
            'Torch_imports': 0, 'GPU_calls': 0}))
        return
    uuid = plan['allowed_GPUs'][str(args.physical_gpu)]
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == uuid, 'Only selected physicalGPU UUID allowed')
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import pynvml as nvml
    sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'benchmarks')]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(2 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    nvml.nvmlInit()
    device = nvml.nvmlDeviceGetHandleByUUID(uuid)
    began, stop, peaks = time.monotonic(), threading.Event(), {'RSS_bytes': 0, 'NVML_total_bytes': 0}
    baseline = nvml.nvmlDeviceGetMemoryInfo(device).used
    def guard():
        while not stop.wait(.1):
            peaks['RSS_bytes'] = max(peaks['RSS_bytes'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            peaks['NVML_total_bytes'] = max(peaks['NVML_total_bytes'], nvml.nvmlDeviceGetMemoryInfo(device).used)
            if peaks['RSS_bytes'] > 8 * 1024**3 or peaks['NVML_total_bytes'] > 3 * 1024**3 or time.monotonic() - began > 285:
                os._exit(87)
    guardian = threading.Thread(target=guard, daemon=True)
    guardian.start()
    spec = importlib.util.spec_from_file_location('_frozen_layout_operation_helpers', OPERATION)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    import qat_bf16_recomputed_policy_v25 as factory
    policy = factory.make_policy(BASE)  # Metadata only: init_policy is never called.
    selected = [dict(s) for _, s in helper.specs(policy)]
    require(len(selected) == 410 and all(p.is_meta for p in policy.parameters()), 'Original metadata factory changed')
    unique = list({tuple(s['group_stems']): s for s in selected}.values())
    actual = [{'layer': s['layer'], 'group_stems': list(s['group_stems']), 'group_shape': list(s['group_shape'])} for s in unique]
    require(actual == plan['groups'], 'Actual meta native specs differ from original checkpoint groups')
    del policy, selected
    control, candidate = helper.load_native('_all_groups_control'), helper.load_native('_all_groups_candidate')
    handler = helper.load_prototype().install(candidate)
    def raw(tensor):
        cpu = tensor.detach().contiguous().view(torch.uint8).cpu()
        result = {'dtype': str(tensor.dtype), 'shape': list(tensor.shape), 'stride': list(tensor.stride()),
            'bytes': tensor.numel() * tensor.element_size(), 'sha256': hashlib.sha256(memoryview(cpu.numpy())).hexdigest()}
        return result
    def check(left, right, name):
        require(left.dtype == right.dtype and tuple(left.shape) == tuple(right.shape)
            and left.is_contiguous() and right.is_contiguous(), name + ' dtype/shape/contiguity differs')
        require(torch.equal(left.to('cuda').view(torch.uint8), right.view(torch.uint8)), name + ' raw bytes differ')
        records = [raw(left), raw(right)]
        require(records[0]['sha256'] == records[1]['sha256'], name + ' retained raw digests differ')
        return {'byte_exact': True, 'reference': records[0], 'candidate': records[1]}
    records = []
    with (args.output / 'checks.jsonl').open('x') as log:
        for current in unique:
            left, right = control._cpu_input_layout(current), candidate._cpu_input_layout(current)
            layouts = {name: check(a, b, name) for name, a, b in zip(('q_layout', 'scale_layout'), left, right, strict=True)}
            del left, right
            left, right = [n._native_prepared(current, torch.device('cuda', 0)) for n in (control, candidate)]
            prepared = {name: check(a, b, name) for name, a, b in zip(('q_prepared', 'scales_prepared'), left, right, strict=True)}
            hit = candidate._native_prepared(current, torch.device('cuda', 0))
            require(all(a is b for a, b in zip(hit, right, strict=True)), 'Original prepared hit changed tensor lifetime')
            record = {'layer': current['layer'], 'group_stems': list(current['group_stems']),
                'group_shape': list(current['group_shape']), 'layouts': layouts, 'prepared': prepared,
                'prepared_hit_preserves_tensor_identity': True}
            log.write(json.dumps(record, allow_nan=False) + '\n'); log.flush()
            records.append(record)
            del left, right, hit
    caches = {'control': control.cache_readout(), 'candidate': candidate.cache_readout(), 'rowmajor': handler.readout()}
    control.clear_native_marlin_caches(); candidate.clear_native_marlin_caches()
    cleared = {'control': control.cache_readout(), 'candidate': candidate.cache_readout(), 'rowmajor': handler.readout()}
    require(all(cleared[key]['GPU_projection_entries'] == cleared[key]['CPU_input_layout_bytes']
        == cleared[key]['CPU_prepared_bytes'] == 0 for key in ('control', 'candidate'))
        and cleared['rowmajor']['host_rowmajor_bytes'] == 0, 'Final original/row cache clear failed')
    torch.cuda.synchronize()
    stop.set(); guardian.join(); nvml.nvmlShutdown()
    report = {'schema': 'sft31_gpu_layout_all_groups_probe_v1', 'status': 'all240_layout_prepared_byte_checks_passed',
        'physical_gpu': args.physical_gpu, 'UUID': uuid, 'layers': 60, 'frozen_projections': 410, 'group_checks': len(records),
        'records': records, 'cache_before_clear': caches, 'cache_after_clear': cleared, 'resources': dict(peaks,
            baseline_NVML_bytes=baseline, elapsed_seconds=time.monotonic()-began,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), torch_peak_reserved_bytes=torch.cuda.max_memory_reserved()),
        'source_sha256': plan['source_sha256'], 'plan_sha256': sha(PLAN), 'checks_sha256': sha(args.output/'checks.jsonl'),
        'diagnostic_timing': True, 'training_quality': None, 'training_bandwidth': None,
        'scope': 'All original60 layers/410 projections/240 ordered groups: actual checkpoint layouts and original prepared q/scales only. Metadata factory, no dense weights/FSDP/native GEMM/backward/optimizer/quality.',
        'limits': 'Comparisons/CPU digest copies synchronize CUDA. Passing cannot rule out asynchronous FSDP/saved-tensor lifetime or SDPA schedule effects. Digests/checks retained, large raw weight arrays not exported. No performance claim.'}
    with (args.output/'all-groups-layout.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': report['status'], 'group_checks': len(records), 'resources': report['resources']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--physical-gpu', type=int, choices=(3, 4), default=3)
    parser.add_argument('--output', type=Path, default=Path('unadmitted-all-group-probe'))
    main(parser.parse_args())
