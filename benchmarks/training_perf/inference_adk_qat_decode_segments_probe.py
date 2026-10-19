"""Screen native global decode segmentation on retained BF16 operands and FP64 targets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run, sha, validate_device_identity
from inference_adk_qat_decode_probe import graph_call, paged_inputs, timings

SEGMENTS = (16, 4, 8, 32)
NATIVE_SOURCE_SHA = '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def validate_layout(batch, query_heads, kv_heads, head_size, segments, metadata):
    if (batch not in (64, 128) or query_heads != 8 or kv_heads != 1 or head_size != 512
            or segments not in SEGMENTS or metadata['sliding_window'] != [-1, -1]
            or metadata['scale'] != 1. or metadata['logits_soft_cap'] != 0):
        raise ValueError('Require original64/128 independent global512 decode queries and fixed segment candidates')


def segmented_call(q, k, v, table, lengths, metadata, segments):
    import torch
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    validate_layout(len(q), q.shape[1], k.shape[2], q.shape[2], segments, metadata)
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)) or k.shape != v.shape or k.shape[1] != 16:
        raise ValueError('Require the original represented BF16 operands and16-token cache pages')
    cu = torch.arange(len(q)+1, dtype=torch.int32, device=q.device)
    output = torch.empty_like(q)
    maximum = int(lengths.max())
    scratch = dict(seq_threshold_3D=128, num_par_softmax_segments=segments,
        softmax_segm_output=torch.empty((128, 8, segments, 512), dtype=torch.float32, device=q.device),
        softmax_segm_max=torch.empty((128, 8, segments), dtype=torch.float32, device=q.device),
        softmax_segm_expsum=torch.empty((128, 8, segments), dtype=torch.float32, device=q.device))

    def call():
        unified_attention(q=q, k=k, v=v, out=output, cu_seqlens_q=cu, max_seqlen_q=1,
            seqused_k=lengths, max_seqlen_k=maximum, softmax_scale=metadata['scale'], causal=True,
            window_size=tuple(metadata['sliding_window']), block_table=table,
            softcap=metadata['logits_soft_cap'], q_descale=None, k_descale=None, v_descale=None, **scratch)
        return output
    return call


def worker(capture, reference, output):
    import torch
    from safetensors.torch import load_file, save_file
    import vllm.v1.attention.ops.triton_unified_attention as native
    from inference_adk_qat_projection_probe import scored_error
    from inference_adk_qat_numeric import error_metrics
    if hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() != NATIVE_SOURCE_SHA:
        raise ValueError('Require the pinned unchanged native attention implementation')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    prop = torch.cuda.get_device_properties(0)
    validate_device_identity(prop, visible)
    manifest = json.loads((capture/'manifest.json').read_text())
    control = json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json') != control['original_capture_manifest_sha256']
            or sha(capture/'projection_inputs.safetensors') != control['original_capture_tensor_sha256']
            or sha(reference/'attention_FP64.safetensors') != control['FP64_file_sha256']):
        raise ValueError('Original represented operands or declared FP64 reference changed')
    output.mkdir(exist_ok=False)
    inputs = load_file(capture/'projection_inputs.safetensors')
    exact = load_file(reference/'attention_FP64.safetensors')
    names = [name for name, metadata in manifest['attention'].items() if metadata['sliding_window'] == [-1, -1]]
    if len(names) != 1:
        raise ValueError('Require exactly one retained global attention case')
    name = names[0]
    metadata = manifest['attention'][name]
    tokens = inputs[name+'.k'].shape[0]
    operands = [inputs[name+'.'+part].reshape(tokens, heads, metadata['head_size'])
        for part, heads in (('q', metadata['num_heads']), ('k', metadata['num_kv_heads']), ('v', metadata['num_kv_heads']))]
    flush = torch.empty(256*1024**2, dtype=torch.uint8, device='cuda')
    reports = []
    for batch in (64, 128):
        rows = exact[name+'.rows'].repeat(batch//64)
        fp64 = exact[name+'.FP64'].repeat(batch//64, 1)
        q, k, v, table, lengths, ptr, last = [t.cuda() for t in paged_inputs(*operands, rows)]
        eager = {str(segments): segmented_call(q, k, v, table, lengths, metadata, segments) for segments in SEGMENTS}
        modes = dict(eager=eager, cuda_graph={key: graph_call(call) for key, call in eager.items()})
        errors, selected, measured = {}, {}, {}
        for mode, calls in modes.items():
            samples = {key: call().reshape(batch, -1).cpu() for key, call in calls.items()}
            errors[mode] = {}
            for key, sample in samples.items():
                if not torch.isfinite(sample).all():
                    raise ValueError('Nonfinite native decode output')
                score = scored_error(fp64, sample, rows)
                score['candidate_to_native'] = error_metrics(samples['16'].double(), sample)
                score['passed'] &= score['candidate_to_native']['normalized_RMS_error'] <= .015625
                errors[mode][key] = score
                selected[mode+'.segments'+key] = sample
            measured[mode] = timings(calls, flush)
        target = output/f'global_batch{batch}.safetensors'
        save_file(selected, target)
        medians = {mode: {key: {state: statistics.median(row['GPU_ms'] for row in records)
            for state, records in states.items()} for key, states in values.items()} for mode, values in measured.items()}
        row = dict(batch=batch, unique_original_rows=64, min_context=int(lengths.min()), max_context=int(lengths.max()),
            physically_disjoint_KV_pages=True, passed=all(score['passed'] for values in errors.values() for score in values.values()),
            errors=errors, timings=measured, medians=medians, output_sha256=sha(target),
            median_native_over_candidate_GPU_ratio={mode: {key: {state: medians[mode]['16'][state]/time
                for state, time in states.items()} for key, states in values.items()} for mode, values in medians.items()})
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        del modes, eager, q, k, v, table, lengths, ptr, last
    result = dict(passed=all(row['passed'] for row in reports), operation='global_decode_segments',
        GPU_UUID=visible, GPU_name=prop.name, capability=[prop.major, prop.minor],
        native_attention_sha256=NATIVE_SOURCE_SHA, native_segments=16, candidate_segments=list(SEGMENTS[1:]),
        original_FP64_audit_sha256=sha(reference/'audit.json'), cases=reports,
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Forward operation screen only,64/128 independent contexts from original64 BF16 Q/K/V rows. '
            'Original valid lengths, causal/global mask, scale1, BF16 outputs and FP32 scratch/reduction. '
            'Change only the segment count passed to unchanged native Triton3D,16 control versus4/8/32. '
            'Fixed represented-input FP64 RMS/excess error and candidate/native RMS budgets are unchanged. '
            'Complete operation including final segment reduction is timed in eager and native CUDA graphs; '
            'ten warm/ten256MiB-evicted repetitions alternate candidate order. Scratch construction and '
            'compilation excluded, matching native persistent allocation. No local attention, model integration, '
            'ADK task quality, throughput, power/energy improvement or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['passed']:
        raise RuntimeError('Fixed native/candidate FP64 decode budget failed')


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
        run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name)
