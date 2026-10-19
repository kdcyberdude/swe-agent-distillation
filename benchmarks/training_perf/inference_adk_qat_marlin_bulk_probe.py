"""Transport-only SM120 Marlin screen using original FP64 and graph gates."""
import argparse
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import sha, validate_device_identity
import inference_adk_qat_marlin_operation_run as runtime
import inspect


def run(spec, output, **kwargs):
    if spec['gpu'] != 0:
        raise ValueError('Bulk prototype admits physicalGPU0/SM120 only')
    source = inspect.getsource(runtime.run)
    assert source.count('timeout=380') == 1
    changed = source.replace('timeout=380', 'timeout=140')
    assert changed.replace('timeout=140', 'timeout=380') == source
    namespace = dict(vars(runtime))
    exec(compile(changed, '<bounded-bulk-operation-host>', 'exec'), namespace)
    namespace['run'](spec, output, **kwargs)
from inference_adk_qat_projection_probe import (configure_precision, original_weights,
    prepared_kernel, replica_world, scored_error, timing)


def graph_call(torch, call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    def replay():
        graph.replay()
        return output
    return replay


def worker(capture, reference, output):
    import torch
    import vllm
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256
    from inference_adk_qat_marlin_launch import Adapter
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_projection_reference import fingerprint

    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require exactly one admitted GPU UUID')
    prop = torch.cuda.get_device_properties(0)
    (output.parent / 'device_identity.json').write_text(json.dumps(dict(
        expected_UUID=visible, actual_UUID_string=str(prop.uuid),
        capability=[prop.major, prop.minor], name=prop.name), indent=2) + '\n')
    validate_device_identity(prop, visible)
    assert (prop.major, prop.minor) == (12, 0)
    assert prop.multi_processor_count == 170
    manifest = json.loads((reference / 'manifest.json').read_text())
    original = json.loads((capture / 'manifest.json').read_text())
    adapter_directory = Path('/adapter')
    build = json.loads((adapter_directory / 'build.json').read_text())
    native_library = Path(vllm.__file__).parent / '_C_stable_libtorch.abi3.so'
    model = Path('/model')
    if (not manifest['completed'] or manifest['cases'] != 12 or
            sha(model / 'config.json') != CONFIG_SHA256 or
            sha(model / 'model.safetensors') != CHECKPOINT_SHA256 or
            sha(capture / 'manifest.json') != manifest['original_capture_manifest_sha256'] or
            sha(capture / 'projection_inputs.safetensors') != original['tensor_file_sha256'] or
            sha(reference / 'projection_FP64.safetensors') != manifest['FP64_file_sha256'] or
            not build['passed'] or build['CUDA_initialized'] or
            sha(adapter_directory / 'adapter.so') != build['adapter_sha256'] or
            sha(native_library) != build['native_library_sha256'] or
            sha(Path(__file__).with_name('inference_adk_qat_marlin_bulk.cu')) != build['source_sha256']):
        raise ValueError('Original checkpoint/input/FP64 reference or built native adapter changed')
    configure_precision()
    os.environ['VLLM_MARLIN_USE_ATOMIC_ADD'] = '0'
    from vllm import envs
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    if not USE_FP32_REDUCE_DEFAULT or envs.VLLM_MARLIN_USE_ATOMIC_ADD:
        raise ValueError('Require original FP32 reduction and non-atomic Marlin')
    # Loading the native operator above precedes RTLD_NOLOAD lookup in Adapter.
    adapter = Adapter(adapter_directory / 'adapter.so', native_library)
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'projection_FP64.safetensors')
    output.mkdir(exist_ok=False)
    reports, samples = [], {}
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device='cuda')
    scratch = torch.empty(prop.multi_processor_count * 64 * 512, dtype=torch.float32, device='cuda')
    locks = torch.zeros(prop.multi_processor_count * 4, dtype=torch.int32, device='cuda')
    modes = dict(compiled_cp_async=0, bulk_B=1)
    with replica_world(output.parent / 'world1_init'), torch.inference_mode(), \
            safe_open(model / 'model.safetensors', framework='pt', device='cpu') as file:
        for matrix in manifest['matrices']:
            name = matrix['name']; packed, scales = original_weights(file, name)
            if (fingerprint(packed) != matrix['packed_sha256'] or
                    fingerprint(scales) != matrix['scales_sha256'] or
                    fingerprint(inputs[name]) != matrix['input_sha256']):
                raise ValueError('Original fused quantized matrix or BF16 input changed')
            native, layer = prepared_kernel(MarlinLinearKernel, packed, scales)
            for count in (128, 8192):
                key = name + f'.M{count}'
                x = inputs[name][:count].cuda()
                n, k = matrix['weight_shape']
                candidate_output = torch.empty((count, n), dtype=torch.bfloat16, device='cuda')
                def custom(mode):
                    return adapter.run(torch, x, layer.weight_packed, layer.weight_scale,
                        locks, candidate_output, scratch, prop.multi_processor_count, mode)
                control = native.apply_weights(layer, x)
                abi = custom(0).clone()
                public_words_exact = torch.equal(abi.view(torch.int16), control.view(torch.int16))
                bulk = custom(1)
                if not torch.equal(abi.view(torch.int16), bulk.view(torch.int16)):
                    save_file(dict(compiled_cp_async=abi.cpu(), bulk_B=bulk.cpu()),
                        output / 'first_transport_failure.safetensors')
                    raise AssertionError('Transport-only variant must reproduce every compiled-control word')
                del bulk
                calls = dict(native=lambda: native.apply_weights(layer, x))
                calls.update({label: (lambda mode=mode: custom(mode)) for label, mode in modes.items()})
                rows, fp64 = exact[key + '.rows'], exact[key + '.FP64']
                errors, selected, finite, residency = {}, {}, {}, {}
                for label, call in calls.items():
                    value = call()
                    finite[label] = bool(torch.isfinite(value).all())
                    residency[label] = adapter.library.launch_last_resident_blocks() if label in modes else None
                    selected[label] = value[rows.cuda()].cpu()
                    errors[label] = scored_error(fp64, selected[label], rows)
                    samples[key + '.' + label] = selected[label]
                differences = {label: error_metrics(selected['native'].double(), selected[label]) for label in modes}
                eager = timing(calls, flush)
                graph_calls = {label: graph_call(torch, call) for label, call in calls.items()}
                for label, replay in graph_calls.items():
                    eager_value = calls[label]().clone()
                    graph_value = replay()
                    if not torch.equal(eager_value.view(torch.int16), graph_value.view(torch.int16)):
                        save_file(dict(eager=eager_value[rows.cuda()].cpu(),
                            graph=graph_value[rows.cuda()].cpu()), output / 'first_graph_failure.safetensors')
                        raise AssertionError('Every graph output word must match its own eager operation')
                    del eager_value, graph_value
                graphed = timing(graph_calls, flush)
                row = dict(name=name, rows=count, shape=[count, n, k],
                    compiled_control_public_native_words_exact=public_words_exact, transport_all_output_words_exact=True, errors=errors,
                    all_graph_output_words_match_eager=True, all_outputs_finite=finite,
                    measured_min_resident_blocks=residency,
                    candidate_to_native=differences,
                    native_passed=finite['native'] and errors['native']['passed'],
                    candidate_passed={label: finite['native'] and finite[label] and
                        errors['native']['passed'] and errors[label]['passed'] and
                        differences[label]['normalized_RMS_error'] <= .015625 for label in modes},
                    timings=dict(eager=eager, graph=graphed),
                    medians={execution: {label: {state: statistics.median(r['GPU_ms'] for r in values)
                        for state, values in states.items()} for label, states in times.items()}
                        for execution, times in (('eager', eager), ('graph', graphed))})
                reports.append(row)
                with (output / 'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                del graph_calls, calls, control, abi, candidate_output, x
            del native, layer, packed, scales
    save_file(samples, output / 'sampled_outputs.safetensors')
    result = dict(passed=len(reports) == 12 and all(r['native_passed'] and
        all(r['candidate_passed'].values()) for r in reports), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        adapter_build_sha256=sha(adapter_directory / 'build.json'),
        original_FP64_manifest_sha256=sha(reference / 'manifest.json'),
        sampled_outputs_sha256=sha(output / 'sampled_outputs.safetensors'),
        scope='Original actual BF16 inputs and signedW4/group32 weights/scales, native dequantization '
              'and FP32 MMA/non-atomic reduction. Compiled cp.async and bulk_B must match every '
              'output word; public-native word identity is descriptive and both compiled variants '
              'must independently pass unchanged FP64/native tolerances. Every graph output word '
              'matches its own eager result.12cases atM128/8192,64actual rows/all columns versus '
              'the original FP64 inputs. Ten rotated warm/256MiB-evicted eager/graph samples. '
              'SM120 only; no new model, ADK MFU, intermediate geometry or task-quality qualification.')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Original native/candidate operation accuracy gate failed')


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
        run(json.loads(args.spec.read_text()), args.output,
            projection=True, worker_script=Path(__file__).name)
