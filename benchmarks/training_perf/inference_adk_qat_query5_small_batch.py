"""Screen retained native q5 attention paths at the observed near32K batch sizes."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity

COUNTS = (8, 16, 24, 32)
BACKENDS = ('native', 'query5_M32', 'query5_native_split2')


def geometry(contexts, tokens=31485):
    if contexts not in COUNTS or tokens != 31485:
        raise ValueError('Require the declared small-batch original near32K geometry')
    lengths = [tokens] * contexts
    rows = list(range(tokens - 5, tokens)) * contexts
    return lengths, rows


def worker(capture, reference, output):
    import torch
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call, timings
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_query5_probe import calls
    from inference_adk_qat_query5_tile import build as build_m32
    from inference_adk_qat_query5_segments import build as build_split2
    from inference_adk_qat_query5_segments_probe import calls as split_calls
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    visible = os.environ['CUDA_VISIBLE_DEVICES']
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop, visible)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(8 * 2**30 / prop.total_memory)
    manifest = json.loads((capture / 'manifest.json').read_text())
    prior = json.loads((reference / 'results.json').read_text())
    assert prior['passed'] and prior['operation'] == 'global_five_query_M32'
    assert sha(capture / 'manifest.json') == prior['capture_manifest_sha256']
    assert sha(capture / 'projection_inputs.safetensors') == manifest['tensor_file_sha256']
    assert sha(reference / 'tail_FP64.safetensors') == prior['tail_FP64_sha256']
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'tail_FP64.safetensors')
    name, metadata = next((n, m) for n, m in manifest['attention'].items()
                          if m['sliding_window'][0] == -1)
    assert (metadata['head_size'], metadata['num_heads'], metadata['num_kv_heads']) == (512, 8, 1)
    q0, k0, v0 = [inputs[name + '.' + part] for part in ('q', 'k', 'v')]
    assert len(k0) == 31485 and exact['rows'].tolist() == list(range(31421, 31485))
    page_count = (31485 + 15) // 16

    def pages(value):
        padded = torch.cat([value, value.new_full((page_count * 16 - 31485, 512), float('nan'))])
        return padded.reshape(page_count, 16, 1, 512).repeat(32, 1, 1, 1).cuda()

    key, value = pages(k0), pages(v0)
    table = torch.arange(32 * page_count, dtype=torch.int32, device='cuda').reshape(32, -1)
    flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device='cuda')
    m32, split2 = build_m32(unified_attention), build_split2(unified_attention)
    output.mkdir()
    reports = []
    for contexts in COUNTS:
        lengths, row_ids = geometry(contexts)
        rows = torch.tensor(row_ids)
        expected = exact['FP64'][rows - 31421]
        query = q0[rows].reshape(-1, 8, 512).cuda()
        eager = calls(query, key, value, table[:contexts], lengths, [5] * contexts,
                      metadata, unified_attention, m32)
        split = split_calls(query, key, value, table[:contexts], lengths, [5] * contexts,
                            metadata, unified_attention, split2)
        eager['query5_native_split2'] = split['query5_native_split2']
        del split
        modes = dict(eager=eager, cuda_graph={name: graph_call(call) for name, call in eager.items()})
        saved, errors = {}, {}
        for mode, backends in modes.items():
            samples = {name: call().reshape(contexts * 5, -1).cpu() for name, call in backends.items()}
            assert all(t.dtype == torch.bfloat16 and bool(torch.isfinite(t).all()) for t in samples.values())
            errors[mode] = {name: metrics(expected, tensor) for name, tensor in samples.items()}
            errors[mode]['candidate_to_native'] = {name: error_metrics(samples['native'].double(), samples[name])
                for name in BACKENDS[1:]}
            saved.update({mode + '.' + name: tensor for name, tensor in samples.items()})
        sample_path = output / f'outputs_c{contexts}.safetensors'
        save_file(saved, sample_path)
        sample_path.chmod(0o644)
        passed = all(errors[mode][name]['passed'] for mode in modes for name in BACKENDS)
        passed &= all(errors[mode]['candidate_to_native'][name]['normalized_RMS_error'] <= .015625
                      for mode in modes for name in BACKENDS[1:])
        measured = {mode: timings(backends, flush) for mode, backends in modes.items()} if passed else {}
        medians = {mode: {name: {state: statistics.median(x['GPU_ms'] for x in values)
            for state, values in states.items()} for name, states in backends.items()}
            for mode, backends in measured.items()}
        row = dict(contexts=contexts, lengths=lengths, original_query_rows=row_ids,
            passed=bool(passed), errors=errors, timings=measured, medians=medians,
            native_over_candidate={mode: {name: {state: medians[mode]['native'][state] / medians[mode][name][state]
                for state in medians[mode]['native']} for name in BACKENDS[1:]} for mode in medians},
            physically_disjoint_contexts=True, minimum_valid_KV_bytes=4 * 512 * sum(lengths),
            outputs_sha256=sha(sample_path))
        reports.append(row)
        with (output / 'cases.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        if not passed:
            raise RuntimeError('Original FP64/BF16 q5 numerical gate failed; retain partials')
        del modes, eager, query
        gc.collect()
    result = dict(passed=len(reports) == 4 and all(r['passed'] for r in reports), cases=reports,
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        capture_manifest_sha256=sha(capture / 'manifest.json'),
        original_tail_FP64_sha256=sha(reference / 'tail_FP64.safetensors'),
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        scope='Operation screen at8/16/24/32 physically separate31485-token contexts. '
              'Original represented BF16 global512/8Q/1KV tail5 queries and complete FP64 oracle. '
              'Native, retained M32 and retained native split2 host paths; kernel bodies unchanged. '
              'Unused physical slots contain NaNs; numerical/finite gates precede10 alternating '
              'warm/256MiB-evicted eager/graph timings including segment reduction. '
              'No serving policy, model output, task quality, useful MFU or energy qualification.')
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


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
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
        run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name)
