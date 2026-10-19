"""Counter-only native Marlin replay on retained E2B QAT projection inputs."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess

from inference_adk_qat_attention_probe import IMAGE, sha, validate_device_identity

NCU = Path('/opt/nvidia/nsight-compute/2026.1.1')
COUNTS = (640, 8192)
COMMON_METRICS = (
    'gpu__time_duration.sum', 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'lts__t_bytes.sum', 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',
    'smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',
)


def metrics(gpu):
    if gpu not in (0, 2):
        raise ValueError('Use the canonical GPU0/SM120 or GPU2/SM89 diagnostic')
    # GDDR7/Blackwell renamed these counters; the installed chip query confirms it.
    dram = 'dram__bytes_op_' if gpu == 0 else 'dram__bytes_'
    tensor = 'sm__pipe_tensor_cycles_active' + ('' if gpu == 0 else '_v2')
    return (*COMMON_METRICS, dram + 'read.sum', dram + 'write.sum',
            tensor + '.avg.pct_of_peak_sustained_elapsed')


def parse_raw(data, expected_metrics, expected_ranges, kernel_prefixes=('void marlin::Marlin<',)):
    rows = list(csv.DictReader(io.StringIO(data)))
    if len(rows) < 2 or rows[0].get('gpu__time_duration.sum') != 'ns':
        raise ValueError('Require raw wide CSV with a nanosecond units row')
    units, groups = rows[0], {}
    for name in expected_metrics:
        expected_unit = 'ns' if name == 'gpu__time_duration.sum' else 'byte' if 'bytes' in name else '%'
        if units.get(name) != expected_unit:
            raise ValueError('Missing counter or unexpected units: ' + name)
    for row in rows[1:]:
        name, separator, kernel = row['Kernel Name'].partition('/')
        if name not in expected_ranges or separator != '/' or not kernel.startswith(kernel_prefixes):
            raise ValueError('Kernel has no declared native Marlin/NVTX operation range: ' + row['Kernel Name'])
        values = {key: float(row[key].replace(',', '')) for key in expected_metrics}
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError('Nonfinite or negative counter')
        if values['gpu__time_duration.sum'] <= 0:
            raise ValueError('Nonpositive kernel duration')
        passes = float(row['profiler__replayer_passes'].replace(',', ''))
        if not math.isfinite(passes) or passes < 1 or passes != int(passes):
            raise ValueError('Missing replay-pass count')
        groups.setdefault(name, []).append(dict(id=row['ID'], kernel=kernel,
            replay_passes=int(passes), metrics=values))
    if set(groups) != set(expected_ranges):
        raise ValueError('Missing declared operation ranges')
    return groups


def worker(capture, reference, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256
    from inference_adk_qat_projection_probe import (
        configure_precision, original_weights, prepared_kernel, replica_world, scored_error)
    from inference_adk_qat_projection_reference import fingerprint
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    from vllm import envs

    visible = os.environ['CUDA_VISIBLE_DEVICES']
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop, visible)
    assert torch.cuda.device_count() == 1 and USE_FP32_REDUCE_DEFAULT
    assert not envs.VLLM_MARLIN_USE_ATOMIC_ADD
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / prop.total_memory)
    configure_precision()
    model = Path('/model')
    original = json.loads((capture / 'manifest.json').read_text())
    manifest = json.loads((reference / 'manifest.json').read_text())
    assert manifest['completed'] and manifest['cases'] == 12
    assert sha(model / 'config.json') == CONFIG_SHA256
    assert sha(model / 'model.safetensors') == CHECKPOINT_SHA256
    assert sha(capture / 'manifest.json') == manifest['original_capture_manifest_sha256']
    assert sha(capture / 'projection_inputs.safetensors') == original['tensor_file_sha256']
    assert sha(reference / 'projection_FP64.safetensors') == manifest['FP64_file_sha256']
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'projection_FP64.safetensors')
    output.mkdir()
    cases, samples = [], {}
    with replica_world(output.parent / 'world1_init'), torch.inference_mode(), \
            safe_open(model / 'model.safetensors', framework='pt', device='cpu') as file:
        for matrix in manifest['matrices']:
            name = matrix['name']
            packed, scales = original_weights(file, name)
            assert fingerprint(packed) == matrix['packed_sha256']
            assert fingerprint(scales) == matrix['scales_sha256']
            assert fingerprint(inputs[name]) == matrix['input_sha256']
            native, layer = prepared_kernel(MarlinLinearKernel, packed, scales)
            for count in COUNTS:
                key = name + f'.M{count}'
                oracle = name + f'.M{8192 if count == 8192 else 128}'
                rows, fp64 = exact[oracle + '.rows'], exact[oracle + '.FP64']
                assert 0 <= int(rows.min()) <= int(rows.max()) < count
                x = inputs[name][:count].cuda()
                control = native.apply_weights(layer, x).clone()
                for _ in range(3):
                    native.apply_weights(layer, x)
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                try:
                    torch.cuda.nvtx.range_push(key)
                    try:
                        value = native.apply_weights(layer, x)
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.nvtx.range_pop()
                finally:
                    torch.cuda.profiler.stop()
                equal = torch.equal(value.view(torch.int16), control.view(torch.int16))
                selected = value[rows.cuda()].cpu()
                error = scored_error(fp64, selected, rows)
                samples[key] = selected
                case = dict(name=key, shape=[count, *matrix['weight_shape']], reference_key=oracle,
                    full_finite=bool(torch.isfinite(value).all()), full_words_equal_unprofiled=equal,
                    error=error, reference_rows=rows.tolist())
                cases.append(case)
                with (output / 'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(case) + '\n')
                assert equal and case['full_finite'] and error['passed']
                del control, value, x
            del native, layer, packed, scales
    save_file(samples, output / 'sampled_outputs.safetensors')
    result = dict(passed=len(cases) == 12, cases=cases, GPU_UUID=visible,
        GPU_name=prop.name, capability=[prop.major, prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        sampled_outputs_sha256=sha(output / 'sampled_outputs.safetensors'),
        scope='Twelve unchanged native Marlin operations only. Real BF16 activations, W4/group32 '
              'checkpoint, FP32 non-atomic accumulation; original64-row/all-column FP64 gates. '
              'Full finite and unprofiled/profiled output-word checks. NCU cold-cache serialized '
              'kernel replay changes timing/cache behavior; no serving speed, quality or MFU claim.')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


def run(spec, output, *, worker_script=None, kernel_regex='marlin::Marlin',
        kernel_prefixes=('void marlin::Marlin<',)):
    from gpu_queue import UUIDS
    gpu = spec['gpu']
    selected_metrics = metrics(gpu)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUIDS[gpu]
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    assert sha(NCU / 'target/linux-desktop-glibc_2_11_3-x64/ncu') == spec['ncu_sha256']
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    output.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=False)
    command = ['docker', 'run', '--rm', '--pull=never', '--name', spec['container'],
        '--network=none', '--gpus', 'device=' + UUIDS[gpu], '--cap-add=SYS_ADMIN',
        '--cpus=4', '--memory=22g', '--memory-swap=22g', '--shm-size=2g', '--pids-limit=512',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0))))]
    for source, target in ((Path(__file__).parent, '/code'), (NCU, '/ncu'),
            (Path(spec['capture']), '/capture'), (Path(spec['reference']), '/reference'),
            (Path(spec['model']), '/model')):
        command += ['--mount', f'type=bind,src={source},dst={target},readonly']
    command += ['--mount', f'type=bind,src={work},dst=/work', '--workdir=/work']
    environment = dict(CUDA_VISIBLE_DEVICES=UUIDS[gpu], PYTHONPATH='/code',
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        VLLM_MARLIN_USE_ATOMIC_ADD='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        CUDA_CACHE_PATH='/work/cache/cuda', TRITON_CACHE_DIR='/work/cache/triton',
        VLLM_CACHE_ROOT='/work/cache/vllm', XDG_CACHE_HOME='/work/cache')
    for key, value in environment.items():
        command += ['--env', key + '=' + value]
    command += ['--entrypoint=/ncu/ncu', IMAGE, '--profile-from-start=off', '--nvtx',
        '--kernel-name-base=demangled', '--kernel-name=regex:' + kernel_regex,
        '--cache-control=all', '--clock-control=none', '--replay-mode=kernel',
        '--metrics=' + ','.join(selected_metrics), '--export=/work/counters',
        '/usr/bin/python3', '/code/' + (worker_script or Path(__file__).name), '--worker',
        '--capture=/capture', '--reference=/reference', '--output=/work/results']
    (output / 'launch.json').write_text(json.dumps(dict(command=command, spec=spec), indent=2) + '\n')
    def stop(signum, frame):
        raise KeyboardInterrupt('Counter diagnostic stopped by queue')
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (output / 'profile.log').open('x') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=540, check=True)
        result = json.loads((work / 'results/results.json').read_text())
        assert result['passed'] and result['GPU_UUID'] == UUIDS[gpu]
        report = work / 'counters.ncu-rep'
        export = [str(NCU / 'ncu'), '--import', str(report), '--csv', '--page=raw', '--print-units=base']
        for label, extra in (('native', []), ('ranges', ['--print-nvtx-rename=kernel'])):
            with (output / (label + '.csv')).open('x') as stream:
                subprocess.run(export + extra, stdout=stream, stderr=subprocess.PIPE, timeout=30, check=True)
        groups = parse_raw((output / 'ranges.csv').read_text(), selected_metrics,
                           {case['name'] for case in result['cases']}, kernel_prefixes)
        (output / 'completion.json').write_text(json.dumps(dict(passed=True, worker=result,
            native_report=str(report), native_report_sha256=sha(report),
            metrics=selected_metrics, per_operation=groups,
            scope=result['scope']), indent=2) + '\n')
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['container']], capture_output=True, timeout=20)
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output)
