"""Native-only batch geometry diagnostic on retained original 31B QAT inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

from inference_adk_qat_attention_probe import IMAGE, sha, validate_device_identity
from inference_adk_qat_projection_probe import configure_precision, prepared_kernel, replica_world
from inference_adk_qat_numeric import error_metrics, unpack_w4a16

BATCHES = (1, 2, 6, 16, 24, 32, 64, 2048, 8192)
KEYS = ('15', '15-o', '35', '35-o', '55', '55-o')


def prefix(key):
    if key not in KEYS:
        raise ValueError('Undeclared original projection')
    layer = key.split('-')[0]
    part = 'self_attn.o_proj' if key.endswith('-o') else 'mlp.down_proj'
    return f'model.language_model.layers.{layer}.{part}'


def compare(base, actual):
    import torch
    if (base.dtype != torch.bfloat16 or actual.dtype != torch.bfloat16
            or base.shape != (1, 5376) or actual.ndim != 2 or actual.shape[1] != 5376
            or not torch.isfinite(base).all() or not torch.isfinite(actual).all()):
        raise ValueError('Require finite original BF16 projection outputs')
    return dict(first_row_mismatches=int((actual[:1] != base).sum()),
        all_rows_mismatches_to_M1=int((actual != base).sum()),
        intra_batch_mismatches=int((actual != actual[:1]).sum()),
        max_absolute_difference_to_M1=float((actual.float()-base.float()).abs().max()))


def reference(x, packed, scales):
    import torch
    values = []
    for start in range(0, packed.shape[0], 256):
        weights = unpack_w4a16(packed[start:start+256], scales[start:start+256])
        values.append(x.double() @ weights.t())
    result = torch.cat(values, dim=1)
    # Independent scalar summation verifies represented-weight decoding and BLAS.
    columns = sorted(set([0, 1, 17, 255, 256, 5375] + result.abs().topk(8).indices[0].tolist()))
    checks = []
    for column in columns:
        weights = unpack_w4a16(packed[column:column+1], scales[column:column+1])[0]
        products = (x[0].double()*weights).tolist()
        scalar = math.fsum(products)
        bound = 8*torch.finfo(torch.float64).eps*x.shape[1]*math.fsum(abs(v) for v in products)
        error = abs(scalar-float(result[0, column]))
        if error > bound:
            raise ValueError('FP64 reference differs from independent scalar sum')
        checks.append(dict(column=column, scalar=scalar, absolute_error=error, bound=bound))
    return result, checks


def worker(spec, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    from vllm import envs
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible != spec['gpu_uuid'] or not USE_FP32_REDUCE_DEFAULT or envs.VLLM_MARLIN_USE_ATOMIC_ADD:
        raise ValueError('Preserve leased UUID and native FP32 reduction without atomic accumulation')
    prop = torch.cuda.get_device_properties(0); validate_device_identity(prop, visible)
    model = Path('/model')
    metadata = [dict(name=p.name, bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                for p in sorted(model.glob('*.safetensors'))]
    if sha(model/'config.json') != spec['model_config_sha256'] or metadata != spec['weights']:
        raise ValueError('Original checkpoint changed')
    configure_precision(); torch.set_num_threads(4)
    output.mkdir(exist_ok=False)
    samples, reports = {}, []
    flush = torch.empty(256*1024**2, device='cuda', dtype=torch.uint8)
    with replica_world(output.parent/'world_init'), torch.inference_mode(), \
            safe_open(model/'model.safetensors', framework='pt', device='cpu') as file:
        for key in KEYS:
            path = Path('/inputs')/f'layer{key}.pt'
            if sha(path) != spec['inputs_sha256'][path.name]:
                raise ValueError('Captured BF16 input changed')
            capture = torch.load(path, weights_only=True, map_location='cpu')
            x = capture['x']; name = prefix(key)
            packed, scales = [file.get_tensor(name+suffix) for suffix in ('.weight_packed', '.weight_scale')]
            if x.shape != (1, packed.shape[1]*8) or x.dtype != torch.bfloat16:
                raise ValueError('Require original M1 represented BF16 activation')
            exact, scalar_checks = reference(x, packed, scales)
            samples[key+'.FP64'] = exact; samples[key+'.captured'] = capture['native']
            native, layer = prepared_kernel(MarlinLinearKernel, packed, scales)
            base = native.apply_weights(layer, x.cuda()).cpu()
            samples[key+'.M1'] = base
            native_error = error_metrics(exact, base)
            # Retain the failed historical 0.1 outlier gate; no new backend is qualified here.
            old_gate = (native_error['normalized_RMS_error'] <= .01 and
                        native_error['max_absolute_error_over_reference_RMS'] <= .1)
            for count in BATCHES:
                batch = x.cuda().repeat(count, 1)
                call = lambda: native.apply_weights(layer, batch)
                first = call(); values = first.cpu(); repeated = call().cpu()
                geometry = compare(base, values)
                if not torch.equal(values, repeated):
                    raise ValueError('Native repeated operation is unstable at fixed geometry')
                # Same input in every row: inspect every output, retain distinct rows and all first rows.
                rows = sorted(set([0, count-1] + torch.where((values != values[:1]).any(dim=1))[0][:16].tolist()))
                samples[key+f'.M{count}.rows'] = torch.tensor(rows)
                samples[key+f'.M{count}.outputs'] = values[rows].contiguous()
                times = []
                for repeat in range(5):
                    flush.fill_(repeat); torch.cuda.synchronize()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    started = time.monotonic_ns(); begin.record(); call(); end.record(); torch.cuda.synchronize()
                    times.append(dict(GPU_ms=begin.elapsed_time(end), wall_ms=(time.monotonic_ns()-started)/1e6))
                row = dict(key=key, batch=count, input_K=x.shape[1], output_N=5376,
                    **geometry, repeat_stable=True, scalar_checks=scalar_checks if count==1 else None,
                    sampled_FP64_error=error_metrics(exact.expand(len(rows),-1), values[rows]),
                    captured_M1_difference=compare(capture['native'], base) if count==1 else None,
                    historical_native_gate_passed=old_gate, timings_evicted_256MiB=times,
                    median_GPU_ms=statistics.median(v['GPU_ms'] for v in times))
                reports.append(row)
                with (output/'cases.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
                del batch, first, values, repeated, call
            del native, layer, packed, scales
    save_file(samples, output/'samples.safetensors')
    result = dict(completed=len(reports)==len(KEYS)*len(BATCHES), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        samples_sha256=sha(output/'samples.safetensors'),
        scope=spec['scope'], native_only=True, model_quality_qualified=False, useful_32K_MFU_qualified=False)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def launch(spec, output):
    from gpu_queue import UUIDS
    if (spec['gpu'] not in range(6) or spec['gpu_uuid'] != UUIDS[spec['gpu']]
            or os.environ.get('CUDA_VISIBLE_DEVICES') != spec['gpu_uuid']):
        raise ValueError('Require exactly the declared physical GPU lease')
    if any(sha(p)!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('Frozen diagnostic sources changed')
    work = Path(spec['work'])
    if not work.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Generated artifacts belong on the artifact disk')
    work.mkdir(exist_ok=False); output.mkdir(parents=True,exist_ok=False)
    (work/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    command = ['docker','run','--rm','--name',spec['container'],'--network','none',
        '--gpus','device='+spec['gpu_uuid'],'--cpus','4','--memory','12g','--memory-swap','12g',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--shm-size','1g','--pids-limit','512','--workdir','/work']
    for source,dest in [(spec['bundle'],'/code'),(spec['model'],'/model'),(spec['inputs'],'/inputs')]:
        command += ['--mount',f'type=bind,src={source},dst={dest},readonly']
    command += ['--mount',f'type=bind,src={work},dst=/work']
    environment = dict(CUDA_VISIBLE_DEVICES=spec['gpu_uuid'], PYTHONPATH='/code', PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MAX_JOBS='1',
        VLLM_MARLIN_USE_ATOMIC_ADD='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        VLLM_CACHE_ROOT='/work/cache/vllm', TRITON_CACHE_DIR='/work/cache/triton',
        CUDA_CACHE_PATH='/work/cache/cuda', XDG_CACHE_HOME='/work/cache')
    for key,value in environment.items(): command += ['--env',key+'='+value]
    command += ['--entrypoint','/usr/bin/python3',IMAGE,'/code/'+Path(__file__).name,
                '--worker','--spec','/work/spec.json','--output','/work/results']
    (output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n')
    def stop(signum, frame): raise KeyboardInterrupt('Diagnostic stopped by queue')
    previous = signal.signal(signal.SIGTERM,stop)
    try:
        with (output/'operation.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=500,check=True)
        result=json.loads((work/'results/result.json').read_text())
        if not result['completed'] or result['GPU_UUID']!=spec['gpu_uuid']:
            raise ValueError('Incomplete native-only diagnostic')
        (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        subprocess.run(['docker','rm','-f',spec['container']],capture_output=True,timeout=20)
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    (worker if args.worker else launch)(spec,args.output)
