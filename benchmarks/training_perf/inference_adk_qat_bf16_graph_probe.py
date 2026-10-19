"""Native Marlin versus represented-BF16 weights at speculative graph row sizes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_marlin_launch_probe import graph_call
from inference_adk_qat_projection_probe import (configure_precision, original_weights,
    prepared_kernel, replica_world, scored_error, timing)

COUNTS = (128, 320, 512, 640, 8192)


def worker(capture, reference, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256
    from inference_adk_qat_numeric import error_metrics, unpack_w4a16
    from inference_adk_qat_projection_reference import fingerprint
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert visible.startswith('GPU-') and ',' not in visible
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop, visible)
    assert (prop.major, prop.minor) == (12, 0)
    (output.parent / 'device_identity.json').write_text(json.dumps(dict(expected_UUID=visible,
        actual_UUID_string=str(prop.uuid), capability=[prop.major, prop.minor], name=prop.name), indent=2) + '\n')
    model = Path('/model')
    manifest = json.loads((reference / 'manifest.json').read_text())
    original = json.loads((capture / 'manifest.json').read_text())
    assert manifest['completed'] and manifest['cases'] == 12
    assert sha(model / 'config.json') == CONFIG_SHA256 and sha(model / 'model.safetensors') == CHECKPOINT_SHA256
    assert sha(capture / 'manifest.json') == manifest['original_capture_manifest_sha256']
    assert sha(capture / 'projection_inputs.safetensors') == original['tensor_file_sha256']
    assert sha(reference / 'projection_FP64.safetensors') == manifest['FP64_file_sha256']
    configure_precision()
    os.environ['VLLM_MARLIN_USE_ATOMIC_ADD'] = '0'
    from vllm import envs
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
    from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
    assert USE_FP32_REDUCE_DEFAULT and not envs.VLLM_MARLIN_USE_ATOMIC_ADD
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'projection_FP64.safetensors')
    output.mkdir()
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device='cuda')
    reports, saved = [], {}
    with replica_world(output.parent / 'world1_init'), torch.inference_mode(), \
            safe_open(model / 'model.safetensors', framework='pt', device='cpu') as file:
        for matrix in manifest['matrices']:
            name = matrix['name']
            packed, scales = original_weights(file, name)
            assert fingerprint(packed) == matrix['packed_sha256']
            assert fingerprint(scales) == matrix['scales_sha256']
            assert fingerprint(inputs[name]) == matrix['input_sha256']
            native, layer = prepared_kernel(MarlinLinearKernel, packed, scales)
            cached = unpack_w4a16(packed, scales).to(torch.bfloat16).cuda()
            for count in COUNTS:
                key = name + f'.M{count}'
                # Matrix rows are independent. Reuse the exact original64-row
                # M128 oracle for intermediate heights; no new oracle rounding.
                reference_key = name + f'.M{8192 if count == 8192 else 128}'
                rows, fp64 = exact[reference_key + '.rows'], exact[reference_key + '.FP64']
                assert int(rows.min()) >= 0 and int(rows.max()) < count
                x = inputs[name][:count].cuda()
                calls = dict(native=lambda x=x, native=native, layer=layer: native.apply_weights(layer, x),
                    bf16_cache=lambda x=x, cached=cached: torch.mm(x, cached.t()))
                selected, errors, finite = {}, {}, {}
                for label, call in calls.items():
                    value = call()
                    assert value.dtype == torch.bfloat16
                    finite[label] = bool(torch.isfinite(value).all())
                    selected[label] = value[rows.cuda()].cpu()
                    errors[label] = scored_error(fp64, selected[label], rows)
                    saved[key + '.' + label] = selected[label]
                difference = error_metrics(selected['native'].double(), selected['bf16_cache'])
                graphs = {label: graph_call(torch, call) for label, call in calls.items()}
                for label, replay in graphs.items():
                    eager = calls[label]().clone()
                    graphed = replay()
                    if not torch.equal(eager.view(torch.int16), graphed.view(torch.int16)):
                        save_file(dict(eager=eager.cpu(), graph=graphed.cpu()), output / 'first_graph_failure.safetensors')
                        raise AssertionError('Every graph output word must match its own eager operation')
                    del eager, graphed
                measurements = timing(graphs, flush)
                native_passed = finite['native'] and errors['native']['passed']
                passed = native_passed and finite['bf16_cache'] and errors['bf16_cache']['passed']
                passed &= difference['normalized_RMS_error'] <= .015625
                row = dict(name=name, rows=count, native_passed=native_passed, passed=bool(passed),
                    reference_key=reference_key, reference_rows=rows.tolist(), shape=[count, *matrix['weight_shape']],
                    errors=errors, candidate_to_native=difference, all_outputs_finite=finite,
                    all_graph_output_words_match_eager=True,
                    cache_bytes=cached.numel() * cached.element_size(), timings=measurements,
                    median_native_over_candidate={state: statistics.median(v['GPU_ms'] for v in measurements['native'][state]) /
                        statistics.median(v['GPU_ms'] for v in measurements['bf16_cache'][state])
                        for state in ('warm', 'evicted_256MiB')})
                reports.append(row)
                with (output / 'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                del value, graphs, replay, calls, call, x
            del native, layer, cached, packed, scales
    save_file(saved, output / 'sampled_outputs.safetensors')
    result = dict(passed=len(reports) == 30 and all(r['passed'] for r in reports), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        original_FP64_manifest_sha256=sha(reference / 'manifest.json'),
        sampled_outputs_sha256=sha(output / 'sampled_outputs.safetensors'),
        scope='Original six captured matrices/weights, represented BF16 cache and strict FP32 accumulation. '
            'Thirty graph cases at128/320/512/640/8192rows. Intermediate heights reuse the unchanged '
            '64actual M128 reference rows/all output columns; remaining rows are finite-checked only. '
            'Every full graph output must equal its own eager operation. Ten rotated warm/evicted256MiB '
            'measurements; no new arithmetic implementation, model integration,32K occupancy, '
            'same-window power/bandwidth, task quality or MFU qualification.')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Native/candidate operation precision gate failed')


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
        spec = json.loads(args.spec.read_text())
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
        run(spec, args.output, projection=True, worker_script=Path(__file__).name)
