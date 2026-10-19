"""Native/M32 global attention counters on original near32K BF16 inputs."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_qat_attention_probe import sha, validate_device_identity
from inference_adk_qat_marlin_counters import run

KERNEL_PREFIXES = ('kernel_unified_attention', 'reduce_segments')


def geometry(contexts, queries, tokens=31485):
    if contexts not in (64, 80, 128) or queries not in (1, 5) or tokens != 31485:
        raise ValueError('Require the original near32K q1/q5 attention geometry')
    lengths = [tokens - 59 + (i % 60) for i in range(contexts)]
    rows = [row for length in lengths for row in range(length - queries, length)]
    assert min(rows) >= tokens - 64 and max(rows) < tokens
    return lengths, rows


def worker(capture, reference, output):
    import torch
    from safetensors.torch import load_file, save_file
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_query5_probe import calls
    from inference_adk_qat_query5_tile import build
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    visible = os.environ['CUDA_VISIBLE_DEVICES']
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop, visible)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / prop.total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    manifest = json.loads((capture / 'manifest.json').read_text())
    original = json.loads((reference / 'results.json').read_text())
    assert original['passed'] and original['operation'] == 'global_five_query_M32'
    assert sha(capture / 'manifest.json') == original['capture_manifest_sha256']
    assert sha(capture / 'projection_inputs.safetensors') == manifest['tensor_file_sha256']
    assert sha(reference / 'tail_FP64.safetensors') == original['tail_FP64_sha256']
    inputs = load_file(capture / 'projection_inputs.safetensors')
    exact = load_file(reference / 'tail_FP64.safetensors')
    attention = [(name, meta) for name, meta in manifest['attention'].items()
                 if meta['sliding_window'][0] == -1]
    assert len(attention) == 1
    name, metadata = attention[0]
    assert (metadata['head_size'], metadata['num_heads'], metadata['num_kv_heads']) == (512, 8, 1)
    q0, k0, v0 = [inputs[name + '.' + part] for part in ('q', 'k', 'v')]
    tokens = len(k0)
    assert tokens == 31485 and exact['rows'].tolist() == list(range(tokens - 64, tokens))
    candidate = build(unified_attention)
    pages_per_context = (tokens + 15) // 16
    def pages(value):
        padded = torch.cat([value, value.new_full((pages_per_context * 16 - tokens, 512), float('nan'))])
        return padded.reshape(pages_per_context, 16, 1, 512).repeat(128, 1, 1, 1).cuda()
    key, value = pages(k0), pages(v0)
    table = torch.arange(128 * pages_per_context, dtype=torch.int32, device='cuda').reshape(128, -1)
    output.mkdir()
    cases, saved = [], {}
    for contexts, queries in ((64, 5), (80, 5), (128, 5), (128, 1)):
        lengths, row_indices = geometry(contexts, queries, tokens)
        rows = torch.tensor(row_indices)
        query = q0[rows].reshape(-1, 8, 512).cuda()
        expected = exact['FP64'][rows - (tokens - 64)]
        backends = calls(query, key, value, table[:contexts], lengths, [queries] * contexts,
                         metadata, unified_attention, candidate)
        if queries == 1:
            backends = {'native': backends['native']}
        controls = {backend: call().clone() for backend, call in backends.items()}
        for tensor in controls.values():
            assert tensor.dtype == torch.bfloat16 and bool(torch.isfinite(tensor).all())
        if queries == 5:
            difference = error_metrics(controls['native'].double(), controls['query5_M32'])
            assert difference['normalized_RMS_error'] <= .015625
        else:
            difference = None
        errors = {backend: metrics(expected, tensor.reshape(len(query), -1).cpu())
                  for backend, tensor in controls.items()}
        assert all(error['passed'] for error in errors.values())
        for backend, call in backends.items():
            label = f'q{queries}_c{contexts}_{backend}'
            for _ in range(3):
                call()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                torch.cuda.nvtx.range_push(label)
                try:
                    actual = call()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
            same = torch.equal(actual.view(torch.int16), controls[backend].view(torch.int16))
            assert same and bool(torch.isfinite(actual).all())
            saved[label] = actual.reshape(len(query), -1).cpu()
            case = dict(name=label, contexts=contexts, queries_per_context=queries,
                valid_lengths=lengths, original_query_rows=row_indices, backend=backend,
                full_words_equal_unprofiled=same, full_finite=True,
                error=errors[backend], candidate_to_native=difference,
                native_M32_full_words_equal=(torch.equal(controls['native'].view(torch.int16),
                    controls['query5_M32'].view(torch.int16)) if queries == 5 else None),
                minimum_valid_KV_bytes_per_query_group=4 * 512 * sum(lengths),
                physically_disjoint_contexts=True)
            cases.append(case)
            with (output / 'cases.jsonl').open('a') as stream:
                stream.write(json.dumps(case) + '\n')
            save_file(saved, output / 'outputs.safetensors')
        del backends, controls, query, actual
    result = dict(passed=len(cases) == 7, cases=cases, GPU_UUID=visible,
        GPU_name=prop.name, capability=[prop.major, prop.minor],
        capture_manifest_sha256=sha(capture / 'manifest.json'),
        original_tail_FP64_sha256=sha(reference / 'tail_FP64.safetensors'),
        outputs_sha256=sha(output / 'outputs.safetensors'),
        max_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        scope='Seven counter-only global attention operations. Original controlled-retrieval '
              'post-norm/RoPE BF16 Q/K/V,31426..31485 valid KV positions and physically disjoint '
              'NHD/block16 contexts. Native/M32 q5 at64/80/128 contexts plus native q1 at128. '
              'Original tail FP64 references cover every output row/column; unchanged gates, '
              'native/profiled full-word equality and finite output despite unused-slot NaNs. '
              'NCU serialized cold-cache replay excludes serving waits; no model, ADK task '
              'quality, new prefill/output speed, same-window power or useful MFU claim.')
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
        run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name,
            kernel_regex='kernel_unified_attention|reduce_segments', kernel_prefixes=KERNEL_PREFIXES)
