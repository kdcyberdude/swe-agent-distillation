"""Bounded original-QAT Marlin/Triton/BF16-weight-cache operation comparison."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import time

from inference_adk_qat_attention_probe import run, sha, validate_device_identity


def original_weights(file, name):
    import torch
    prefix, part = name.rsplit('.', 1)
    parts = {'qkv_proj': ('q', 'k', 'v'), 'gate_up_proj': ('gate', 'up'), 'down_proj': ('down',)}[part]
    names = [f'model.language_model.{prefix}.{part}_proj' for part in parts]
    return tuple(torch.cat([file.get_tensor(n + suffix) for n in names])
                 for suffix in ('.weight_packed', '.weight_scale'))


def configure_precision():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def scored_error(fp64, actual, rows):
    from inference_adk_qat_bf16_budget import metrics
    result = metrics(fp64, actual)
    largest = (actual.double()-fp64).abs().flatten().topk(min(16, fp64.numel()))
    result['largest_errors'] = [dict(row=int(rows[int(index)//fp64.shape[1]]),
        column=int(index)%fp64.shape[1], absolute_error=float(error),
        reference=float(fp64.flatten()[index]), actual=float(actual.flatten()[index]))
        for error,index in zip(largest.values,largest.indices,strict=True)]
    return result


@contextmanager
def replica_world(path):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
        destroy_model_parallel, destroy_distributed_environment)
    config = VllmConfig(device_config=DeviceConfig(device='cuda'))
    with set_current_vllm_config(config):
        try:
            init_distributed_environment(world_size=1, rank=0, local_rank=0,
                distributed_init_method='file://' + str(path), backend='nccl')
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def prepared_kernel(kernel_class, packed, scales):
    import torch
    from vllm.model_executor.kernels.linear.mixed_precision import MPLinearLayerConfig
    from vllm.model_executor.parameter import GroupQuantScaleParameter, PackedvLLMParameter
    from vllm.scalar_type import scalar_types
    n, k = packed.shape[0], packed.shape[1]*8
    config = MPLinearLayerConfig(full_weight_shape=(k, n), partition_weight_shape=(k, n),
        weight_type=scalar_types.uint4b8, act_type=torch.bfloat16, group_size=32, zero_points=False)
    eligible, reason = kernel_class.can_implement(config)
    if not eligible:
        raise ValueError(reason)
    kernel = kernel_class(config, 'weight_packed', 'weight_scale')
    layer = torch.nn.Module()
    loader = lambda *args: None  # Actual checkpoint data already loaded; metadata only.
    layer.weight_packed = PackedvLLMParameter(data=packed.cuda().clone(), input_dim=1, output_dim=0,
        packed_dim=1, packed_factor=8, weight_loader=loader)
    layer.weight_scale = GroupQuantScaleParameter(data=scales.cuda().clone(), input_dim=1, output_dim=0,
        weight_loader=loader)
    kernel.process_weights_after_loading(layer)
    return kernel, layer


def timing(calls, flush):
    import torch
    values = {name: dict(warm=[], evicted_256MiB=[]) for name in calls}
    for state in ('warm', 'evicted_256MiB'):
        for repeat in range(10):
            names = list(calls)
            names = names[repeat % len(names):] + names[:repeat % len(names)]
            for name in names:
                if state == 'evicted_256MiB':
                    flush.fill_(repeat)
                torch.cuda.synchronize()
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                began = time.monotonic_ns()
                start.record(); value = calls[name](); stop.record()
                torch.cuda.synchronize()
                values[name][state].append(dict(GPU_ms=start.elapsed_time(stop), wall_ms=(time.monotonic_ns()-began)/1e6))
    return values


def worker(capture, reference, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256
    from inference_adk_qat_numeric import error_metrics, unpack_w4a16
    from inference_adk_qat_projection_reference import fingerprint
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require exactly one admitted GPU UUID')
    prop = torch.cuda.get_device_properties(0)
    (output.parent / 'device_identity.json').write_text(json.dumps(dict(expected_UUID=visible,
        actual_UUID_string=str(prop.uuid), capability=[prop.major, prop.minor], name=prop.name), indent=2)+'\n')
    validate_device_identity(prop, visible)
    model = Path('/model')
    manifest = json.loads((reference / 'manifest.json').read_text())
    original = json.loads((capture / 'manifest.json').read_text())
    if (not manifest['completed'] or manifest['cases'] != 12 or
            sha(model / 'config.json') != CONFIG_SHA256 or sha(model / 'model.safetensors') != CHECKPOINT_SHA256 or
            sha(capture / 'manifest.json') != manifest['original_capture_manifest_sha256'] or
            sha(capture / 'projection_inputs.safetensors') != original['tensor_file_sha256'] or
            sha(reference / 'projection_FP64.safetensors') != manifest['FP64_file_sha256']):
        raise ValueError('Original checkpoint, actual input or FP64 reference changed')
    configure_precision()
    os.environ['VLLM_MARLIN_USE_ATOMIC_ADD'] = '0'
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import TritonW4A16LinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    from vllm import envs
    if not USE_FP32_REDUCE_DEFAULT or envs.VLLM_MARLIN_USE_ATOMIC_ADD:
        raise ValueError('Require original native Marlin FP32 reduction without atomic accumulation')
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'projection_FP64.safetensors')
    output.mkdir(exist_ok=False)
    reports, samples = [], {}
    flush = torch.empty(256*1024**2, dtype=torch.uint8, device='cuda')
    with replica_world(output.parent / 'world1_init'), torch.inference_mode(), \
            safe_open(model / 'model.safetensors', framework='pt', device='cpu') as file:
        for matrix in manifest['matrices']:
            name = matrix['name']; packed, scales = original_weights(file, name)
            if fingerprint(packed) != matrix['packed_sha256'] or fingerprint(scales) != matrix['scales_sha256']:
                raise ValueError('Original fused quantized matrix changed')
            if fingerprint(inputs[name]) != matrix['input_sha256']:
                raise ValueError('Original BF16 projection input changed')
            native, native_layer = prepared_kernel(MarlinLinearKernel, packed, scales)
            triton, triton_layer = prepared_kernel(TritonW4A16LinearKernel, packed, scales)
            # Extra weight rounding is explicit and checked against original
            # int4*BF16-scale FP64; the reference never uses this cache.
            cached = unpack_w4a16(packed, scales).to(torch.bfloat16).cuda()
            for count in (128, 8192):
                key = name + f'.M{count}'; x = inputs[name][:count].cuda()
                calls = dict(marlin=lambda: native.apply_weights(native_layer, x),
                    triton=lambda: triton.apply_weights(triton_layer, x), bf16_cache=lambda: torch.mm(x, cached.t()))
                rows, fp64 = exact[key+'.rows'], exact[key+'.FP64']
                errors, selected = {}, {}
                for backend, call in calls.items():
                    value = call()
                    selected[backend] = value[rows.cuda()].cpu()
                    errors[backend] = scored_error(fp64, selected[backend], rows)
                    samples[key+'.'+backend] = selected[backend]
                differences = {b:error_metrics(selected['marlin'].double(), selected[b]) for b in ('triton','bf16_cache')}
                times = timing(calls, flush)
                row = dict(name=name, rows=count, errors=errors, candidate_to_native=differences,
                    native_passed=errors['marlin']['passed'],
                    candidate_passed={b:errors['marlin']['passed'] and errors[b]['passed'] and differences[b]['normalized_RMS_error']<=.015625 for b in differences},
                    timings=times, medians={b:{s:statistics.median(v['GPU_ms'] for v in vv) for s,vv in states.items()} for b,states in times.items()})
                reports.append(row)
                with (output/'cases.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
            del native, native_layer, triton, triton_layer, cached, x, calls, packed, scales
    save_file(samples, output/'sampled_outputs.safetensors')
    result = dict(passed=len(reports)==12 and all(r['native_passed'] for r in reports), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major,prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        original_FP64_manifest_sha256=sha(reference/'manifest.json'), sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        scope='Original int4/group32 weights and BF16 actual inputs. Native Marlin FP32-reduce control, '
        'native TritonW4A16 and explicit BF16-rounded represented-weight cache. FP32 accumulation, no TF32/FP16 reduction. '
        'Twelve forward-operation cases only,64 actual rows/all output columns per FP64 check. '
        '10 warm/10 evicted256MiB timings, rotated backend order; preparation/first warmup excluded. '
        'No full model, quality, ADK MFU or memory-capacity qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']: raise RuntimeError('Native projection control failed; no candidate qualification')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker: worker(args.capture,args.reference,args.output)
    else: run(json.loads(args.spec.read_text()),args.output,projection=True)
