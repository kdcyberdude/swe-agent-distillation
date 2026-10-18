"""Bounded native Triton/FlashInfer comparison on the same original BF16 inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
from uuid import UUID

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_device_identity(properties, expected):
    actual = UUID(str(properties.uuid).removeprefix('GPU-'))
    allocated = UUID(expected.removeprefix('GPU-'))
    if actual != allocated or (properties.major, properties.minor) not in ((8, 9), (12, 0)):
        raise ValueError('Actual GPU differs from the admitted SM89/SM120 UUID')
    return str(actual)


def native_runner(q, k, v, metadata):
    import torch
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    tokens, heads, width = q.shape
    block_size = 16
    keys = k.reshape(tokens // block_size, block_size, k.shape[1], width)
    values = v.reshape_as(keys)
    table = torch.arange(tokens // block_size, dtype=torch.int32, device=q.device)[None]
    lengths = torch.tensor([tokens], dtype=torch.int32, device=q.device)
    cumulative = torch.tensor([0, tokens], dtype=torch.int32, device=q.device)
    output = torch.empty_like(q)
    def call():
        unified_attention(q=q, k=keys, v=values, out=output, cu_seqlens_q=cumulative,
            max_seqlen_q=tokens, seqused_k=lengths, max_seqlen_k=tokens,
            softmax_scale=metadata['scale'], causal=True,
            window_size=tuple(metadata['sliding_window']), block_table=table,
            softcap=metadata['logits_soft_cap'], q_descale=None, k_descale=None, v_descale=None)
        return output
    return call


def candidate_runner(q, k, v, metadata):
    from flashinfer import single_prefill_with_kv_cache
    def call():
        return single_prefill_with_kv_cache(q, k, v, causal=True, kv_layout='NHD',
            pos_encoding_mode='NONE', use_fp16_qk_reduction=False,
            sm_scale=metadata['scale'], window_left=metadata['sliding_window'][0],
            logits_soft_cap=metadata['logits_soft_cap'], backend='fa2')
    return call


def worker(capture, reference, output):
    import torch
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_bf16_budget import metrics as bf16_metrics
    from inference_adk_qat_numeric import error_metrics
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require exactly one explicit leased GPU UUID')
    manifest = json.loads((capture / 'manifest.json').read_text())
    control = json.loads((reference / 'audit.json').read_text())
    if (not control['passed'] or sha(capture / 'manifest.json') != control['original_capture_manifest_sha256']
            or sha(capture / 'projection_inputs.safetensors') != control['original_capture_tensor_sha256']
            or sha(reference / 'attention_FP64.safetensors') != control['FP64_file_sha256']):
        raise ValueError('Require unchanged original capture and passed native FP64 control')
    prop = torch.cuda.get_device_properties(0)
    (output.parent / 'device_identity.json').write_text(json.dumps(dict(
        expected_UUID=visible, actual_UUID_string=str(prop.uuid), actual_UUID_repr=repr(prop.uuid),
        actual_UUID_type=type(prop.uuid).__name__, name=prop.name,
        capability=[prop.major, prop.minor]), indent=2) + '\n')
    validate_device_identity(prop, visible)
    inputs = load_file(capture / 'projection_inputs.safetensors', device='cpu')
    exact = load_file(reference / 'attention_FP64.safetensors', device='cpu')
    output.mkdir(parents=True, exist_ok=False)
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device='cuda')
    reports, saved = [], {}
    for name, metadata in manifest['attention'].items():
        tokens, heads, kv_heads, width = (8192, metadata['num_heads'], metadata['num_kv_heads'], metadata['head_size'])
        q, k, v = [inputs[name + '.' + part].reshape(tokens, count, width).cuda()
                   for part, count in (('q', heads), ('k', kv_heads), ('v', kv_heads))]
        calls = dict(native=native_runner(q, k, v, metadata), flashinfer=candidate_runner(q, k, v, metadata))
        rows, fp64 = exact[name + '.rows'], exact[name + '.FP64']
        samples, errors = {}, {}
        for backend, call in calls.items():
            value = call()
            if value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                raise ValueError('Nonfinite or changed-precision attention output')
            samples[backend] = value[rows.to('cuda')].reshape(len(rows), -1).cpu()
            errors[backend] = bf16_metrics(fp64, samples[backend])
            largest = (samples[backend].double() - fp64).abs().flatten().topk(16)
            errors[backend]['largest_errors'] = [dict(row=int(rows[int(index) // fp64.shape[1]]),
                column=int(index) % fp64.shape[1], absolute_error=float(error),
                reference=float(fp64.flatten()[index]), actual=float(samples[backend].flatten()[index]))
                for error, index in zip(largest.values, largest.indices, strict=True)]
            saved[name + '.' + backend] = samples[backend]
        difference = error_metrics(samples['native'].double(), samples['flashinfer'])
        timings = {backend: dict(warm=[], evicted_256MiB=[]) for backend in calls}
        for state in ('warm', 'evicted_256MiB'):
            for repeat in range(10):
                for backend in (list(calls) if repeat % 2 == 0 else list(reversed(calls))):
                    if state == 'evicted_256MiB':
                        flush.fill_(repeat)
                    torch.cuda.synchronize()
                    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    began = time.monotonic_ns()
                    start.record(); value = calls[backend](); stop.record()
                    torch.cuda.synchronize()
                    timings[backend][state].append(dict(GPU_ms=start.elapsed_time(stop),
                        wall_ms=(time.monotonic_ns() - began) / 1e6))
        passed = all(row['passed'] for row in errors.values())
        passed &= difference['normalized_RMS_error'] <= .015625
        row = dict(name=name, metadata=metadata, passed=bool(passed), errors=errors,
            candidate_to_native=difference,
            native_replay_to_captured=error_metrics(inputs[name + '.output'][rows].double(), samples['native']),
            timings=timings, median_native_over_candidate_GPU_ratio={state:
                statistics.median(t['GPU_ms'] for t in timings['native'][state]) /
                statistics.median(t['GPU_ms'] for t in timings['flashinfer'][state])
                for state in ('warm', 'evicted_256MiB')})
        reports.append(row)
        with (output / 'cases.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
    save_file(saved, output / 'sampled_outputs.safetensors')
    result = dict(passed=len(reports) == 2 and all(row['passed'] for row in reports), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        original_FP64_audit_sha256=sha(reference / 'audit.json'),
        sampled_outputs_sha256=sha(output / 'sampled_outputs.safetensors'),
        scope='Forward operation diagnostic only. Same represented original Q/K/V, scale1.0, '
              'causal/window/softcap. Native Triton paged NHD/block16 replay versus FlashInferFA2 '
              'single fresh-prefix prefill, BF16 with FP32 QK reduction. Startup/first warmup excluded '
              'from10warm/10evicted calls; alternating backend order. No whole ADK, quality or MFU promotion.')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Prospective native/candidate FP64 attention gate failed')


def run(spec, output, *, projection=False, decode=False, worker_script=None):
    from gpu_queue import UUIDS
    if projection and decode:
        raise ValueError('Choose one operation')
    if spec['gpu'] not in (0, 2):
        raise ValueError('Require physicalGPU0 orGPU2 only')
    expected = UUIDS[spec['gpu']]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected:
        raise ValueError('Require the declared single physicalGPU0 orGPU2 lease')
    if any(sha(path) != digest for path, digest in spec['source_sha256'].items()):
        raise ValueError('Operation source/control changed')
    work = Path(spec['work'])
    if not work.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Keep generated operation results/caches on the artifact disk')
    output.mkdir(parents=True, exist_ok=False); work.mkdir(parents=True, exist_ok=False)
    command = ['docker', 'run', '--rm', '--name', spec['container'], '--network', 'none',
        '--gpus', 'device=' + expected, '--cpus', '4', '--memory', '22g', '--memory-swap', '22g',
        '--cpuset-cpus', ','.join(str(i) for i in sorted(os.sched_getaffinity(0))),
        '--shm-size', '2g', '--pids-limit', '512',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["capture"]},dst=/capture,readonly',
        '--mount', f'type=bind,src={spec["reference"]},dst=/reference,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--workdir', '/work']
    if projection:
        command += ['--mount', f'type=bind,src={spec["model"]},dst=/model,readonly']
    env = dict(CUDA_VISIBLE_DEVICES=expected, PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MAX_JOBS='1',
        TORCHINDUCTOR_COMPILE_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TRITON_CACHE_DIR='/work/cache/triton', CUDA_CACHE_PATH='/work/cache/cuda',
        XDG_CACHE_HOME='/work/cache', FLASHINFER_WORKSPACE_BASE='/work/cache/flashinfer')
    for key, value in env.items():
        command += ['--env', key + '=' + value]
    script = worker_script or ('inference_adk_qat_projection_probe.py' if projection else
              'inference_adk_qat_decode_probe.py' if decode else Path(__file__).name)
    command += ['--entrypoint', '/usr/bin/python3', IMAGE,
        '/code/' + script, '--worker', '--capture', '/capture',
        '--reference', '/reference', '--output', '/work/results']
    (output / 'launch.json').write_text(json.dumps(dict(command=command, spec=spec), indent=2) + '\n')
    def stop(signum, frame):
        raise KeyboardInterrupt('Operation stopped by queue')
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with (output / 'operation.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=380, check=True)
        result = json.loads((work / 'results/results.json').read_text())
        if not result['passed'] or result['GPU_UUID'] != expected:
            raise ValueError('Missing successful operation/UUID receipt')
        if decode and (result.get('operation') != 'decode' or result.get('batch') != 128):
            raise ValueError('Missing original batch128 decode operation receipt')
        (output / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')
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
