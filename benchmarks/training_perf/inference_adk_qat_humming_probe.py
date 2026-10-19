"""Compare installed Humming and native Marlin on retained QAT projection inputs."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import inference_adk_qat_projection_probe as original
from inference_adk_qat_attention_probe import run, sha, validate_device_identity


def configure_precision():
    original.configure_precision()
    os.environ['VLLM_HUMMING_USE_F16_ACCUM'] = '0'
    os.environ['VLLM_BATCH_INVARIANT'] = '0'
    from vllm.model_executor.layers.quantization.utils.humming_utils import get_humming_linear_compute_config
    config = json.loads(get_humming_linear_compute_config())
    if config != dict(use_batch_invariant=False, use_f16_accum=False, gemm_type='dense'):
        raise ValueError('Require original non-invariant BF16 inputs and Humming FP32 accumulation')
    return config


def output_partitions(file, name):
    prefix, projection = name.rsplit('.', 1)
    parts = {'qkv_proj': ('q', 'k', 'v'), 'gate_up_proj': ('gate', 'up'), 'down_proj': ('down',)}[projection]
    return [file.get_slice(f'model.language_model.{prefix}.{part}_proj.weight_packed').get_shape()[0]
            for part in parts]


def prepare_humming(packed, scales, partitions):
    import torch
    from vllm.model_executor.kernels.linear.mixed_precision.humming import HummingLinearKernel
    if (packed.dtype != torch.int32 or scales.dtype != torch.bfloat16
            or scales.shape != (packed.shape[0], packed.shape[1] // 4)
            or any(type(n) is not int or n <= 0 for n in partitions)
            or sum(partitions) != packed.shape[0]):
        raise ValueError('Require original fused int4/group32 matrices and BF16 scales')

    class WithLayerMetadata(HummingLinearKernel):
        def process_weights_after_loading(self, layer):
            layer.input_size_per_partition = packed.shape[1] * 8
            layer.output_partition_sizes = list(partitions)
            layer.params_dtype = torch.bfloat16
            layer.has_bias = False
            super().process_weights_after_loading(layer)

    kernel, layer = original.prepared_kernel(WithLayerMetadata, packed, scales)
    if json.loads(kernel.compute_config) != dict(use_batch_invariant=False, use_f16_accum=False, gemm_type='dense'):
        raise ValueError('Humming prepared a changed accumulation/input policy')
    return kernel, layer


def worker(capture, reference, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_projection_reference import fingerprint
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require exactly one admitted GPU UUID')
    properties = torch.cuda.get_device_properties(0)
    validate_device_identity(properties, visible)
    (output.parent/'device_identity.json').write_text(json.dumps(dict(expected_UUID=visible,
        actual_UUID_string=str(properties.uuid), capability=[properties.major, properties.minor],
        name=properties.name), indent=2)+'\n')
    model = Path('/model')
    manifest = json.loads((reference/'manifest.json').read_text())
    captured = json.loads((capture/'manifest.json').read_text())
    if (not manifest['completed'] or manifest['cases'] != 12
            or sha(model/'config.json') != CONFIG_SHA256
            or sha(model/'model.safetensors') != CHECKPOINT_SHA256
            or sha(capture/'manifest.json') != manifest['original_capture_manifest_sha256']
            or sha(capture/'projection_inputs.safetensors') != captured['tensor_file_sha256']
            or sha(reference/'projection_FP64.safetensors') != manifest['FP64_file_sha256']):
        raise ValueError('Original checkpoint, represented input or FP64 oracle changed')
    compute_config = configure_precision()
    os.environ['VLLM_MARLIN_USE_ATOMIC_ADD'] = '0'
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    from vllm import envs
    if not USE_FP32_REDUCE_DEFAULT or envs.VLLM_MARLIN_USE_ATOMIC_ADD:
        raise ValueError('Require original native Marlin FP32 reduction without atomics')
    inputs = load_file(capture/'projection_inputs.safetensors')
    exact = load_file(reference/'projection_FP64.safetensors')
    output.mkdir(exist_ok=False)
    reports, samples = [], {}
    flush = torch.empty(256*1024**2, dtype=torch.uint8, device='cuda')
    with original.replica_world(output.parent/'world1_init'), torch.inference_mode(), \
            safe_open(model/'model.safetensors', framework='pt', device='cpu') as file:
        for matrix in manifest['matrices']:
            name = matrix['name']
            packed, scales = original.original_weights(file, name)
            partitions = output_partitions(file, name)
            if (fingerprint(packed) != matrix['packed_sha256']
                    or fingerprint(scales) != matrix['scales_sha256']
                    or fingerprint(inputs[name]) != matrix['input_sha256']):
                raise ValueError('Original fused matrix, scales or BF16 inputs changed')
            began = time.monotonic()
            native, native_layer = original.prepared_kernel(MarlinLinearKernel, packed, scales)
            candidate, candidate_layer = prepare_humming(packed, scales, partitions)
            preparation_seconds = time.monotonic()-began
            for count in (128, 8192):
                key = name+f'.M{count}'
                x = inputs[name][:count].cuda()
                calls = dict(marlin=lambda: native.apply_weights(native_layer, x),
                    humming=lambda: candidate.apply_weights(candidate_layer, x))
                rows, fp64 = exact[key+'.rows'], exact[key+'.FP64']
                errors, selected = {}, {}
                for backend, call in calls.items():
                    value = call()
                    if value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                        raise ValueError('Nonfinite or changed-precision projection output')
                    selected[backend] = value[rows.cuda()].cpu()
                    errors[backend] = original.scored_error(fp64, selected[backend], rows)
                    samples[key+'.'+backend] = selected[backend]
                difference = error_metrics(selected['marlin'].double(), selected['humming'])
                passed = all(e['passed'] for e in errors.values()) and difference['normalized_RMS_error'] <= .015625
                times = original.timing(calls, flush) if passed else {}
                row = dict(name=name, rows=count, output_partition_sizes=partitions,
                    preparation_seconds=preparation_seconds, errors=errors,
                    candidate_to_native=difference, passed=passed, timings=times,
                    medians={b:{state:statistics.median(v['GPU_ms'] for v in values)
                        for state,values in states.items()} for b,states in times.items()})
                reports.append(row)
                with (output/'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
            del native, native_layer, candidate, candidate_layer, packed, scales, x, calls
    save_file(samples, output/'sampled_outputs.safetensors')
    result = dict(passed=len(reports)==12 and all(r['passed'] for r in reports), cases=reports,
        GPU_UUID=visible, GPU_name=properties.name, capability=[properties.major,properties.minor],
        humming_compute_config=compute_config, max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        original_FP64_manifest_sha256=sha(reference/'manifest.json'),
        sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        scope='Twelve original six-matrix M128/M8192 forward operations only,64 actual rows/all columns. '
              'Unchanged represented int4/group32 weights and BF16 inputs against the original FP64 oracle. '
              'Native Marlin and installed Humming with FP32 accumulation; no activation requantization. '
              'Original rounding-aware FP64 thresholds and candidate/native RMS<=.015625. '
              '10 warm/10 evicted256MiB synchronized timings only for passing numerical cases; '
              'preparation and first invocation excluded. No CUDA-graph, full-model, accuracy or ADK MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:
        raise RuntimeError('Original prospective native/Humming FP64 projection gate failed')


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
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)
