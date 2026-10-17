"""Two real captured GELU operations; no model or timing qualification."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
SOURCE = ART / 'compiled_gelu_runtime_v33/source'
LAYERS = ((0, 6144), (15, 12288))
POLICY = 'bf16-nearest-rounding-excess/v1'
NATIVE_RECORDS = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_previous_copy_v45')
NATIVE_PAYLOAD = ART / 'e2b_native_previous_copy_v45/generation/materialized_BF16.pt'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def validate(path, expected):
    if sha(path) != expected: raise ValueError('Admitted GELU spec changed')
    spec = json.loads(Path(path).read_text())
    if spec['schema'] != 'e2b-two-compiled-gelu/v51' or spec['uuid'] != UUID or spec['source'] != str(SOURCE):
        raise ValueError('Only the original E2B mode10 GPU1 operation screen')
    if spec['numerical_policy'] != POLICY or spec['relative_l2_limit'] != .01 or spec['max_rounding_excess_over_rms_limit'] != .1 or not spec['native_BF16_bits_required']:
        raise ValueError('Declared rounding-aware numerical gates required')
    if not Path(spec['output']).resolve().is_relative_to(ART): raise ValueError('Private run output required')
    for name, digest in spec['source_sha256'].items():
        if sha(name) != digest: raise ValueError('Frozen operation evidence/source changed: ' + name)
    validate_capture_evidence(spec)
    retained = Path(spec['native_audit']).parent
    required = (str(Path(__file__).resolve()), spec['native_audit'], str(retained / 'retention.json'),
        spec['native_capture_payload'], spec['native_floor'], spec['policy_receipt'], str(SOURCE.parent / 'sealed_manifest.json'), spec['dependency_manifest'])
    if any(name not in spec['source_sha256'] for name in required):
        raise ValueError('Worker, native capture/floor and source/dependency manifests must be pinned')
    dependencies = json.loads(Path(spec['dependency_manifest']).read_text())
    if dependencies['private_copy'] != spec['dependencies']: raise ValueError('Wrong private Python dependencies')
    for name, digest in dependencies['files'].items():
        if sha(Path(spec['dependencies']) / name) != digest: raise ValueError('Private Python dependency changed')
    manifest = json.loads((SOURCE.parent / 'sealed_manifest.json').read_text())
    for name, digest in manifest['files_sha256'].items():
        if sha(SOURCE / name) != digest: raise ValueError('Sealed mode10 runtime changed')
    floor=json.loads(Path(spec['native_floor']).read_text())
    policy=json.loads(Path(spec['policy_receipt']).read_text())
    for row in (floor,policy):
        if (row['policy'],row['relative_l2_limit'],row['max_rounding_excess_over_rms_limit'],row['native_BF16_bits_required'])!=(POLICY,.01,.1,True):
            raise ValueError('Declared rounding-aware policy must match native preflight')
    if floor['payload_sha256'] != spec['source_sha256'][spec['native_capture_payload']]:
        raise ValueError('Native preflight must bind actual captured BF16 bytes')
    if not floor['passed']:
        raise ValueError('Actual native FP64 gate fails before GPU admission')
    return spec



def validate_capture_evidence(spec):
    retained=Path(spec['native_audit']).parent
    if Path(spec['native_audit'])!=NATIVE_RECORDS/'closed_audit.json':
        raise ValueError('Only the independently closed V45 native capture')
    audit=json.loads(Path(spec['native_audit']).read_text())
    if not (audit['passed'] and audit['native335_exact'] and audit['replay_count']==334 and audit['materialized_boundaries']==6 and audit['registered_model_tensors_equal']==621 and audit['observed_extra_count']==335) or audit['Mirage_executed']:
        raise ValueError('Independent original335/334/six-boundary native closure required')
    record_path=retained/'retention.json';records=json.loads(record_path.read_text())
    pinned=spec['source_sha256']
    for path in (Path(spec['native_audit']),record_path):
        if pinned.get(str(path))!=sha(path):raise ValueError('Native closure/retention record changed')
    by_name={r['stored_path']:r for r in records['files']}
    for name in ('generation/outputs.jsonl','generation/bindings.json'):
        path=retained/name
        if by_name[name]['sha256']!=sha(path) or pinned.get(str(path))!=sha(path):
            raise ValueError('Native response/binding record changed')
    payloads=records['external_tensor_payloads']
    if len(payloads)!=1:raise ValueError('Exactly one external native activation payload required')
    payload=payloads[0];path=Path(spec['native_capture_payload'])
    if path!=NATIVE_PAYLOAD or path.is_symlink() or payload['path']!=str(path) or path.stat().st_size!=payload['bytes'] or payload['sha256']!=sha(path) or pinned.get(str(path))!=sha(path):
        raise ValueError('Actual external native activation payload changed')
    return records

def read_capture(spec):
    validate_capture_evidence(spec)
    import torch
    retained = Path(spec['native_audit']).parent / 'generation'
    rows = [json.loads(line) for line in (retained / 'outputs.jsonl').read_text().splitlines()]
    if len(rows) != 9 or rows[-1]['call'] != 4 or len(rows[-1]['token_ids']) != 335:
        raise ValueError('Original nine-response/335 target history required')
    target = rows[-1]
    # The final captured decode consumes output333 and predicts output334.
    history = target['actual_prompt_token_ids'] + target['token_ids'][:-2]
    position = len(history)
    values = torch.load(spec['native_capture_payload'], map_location='cpu', weights_only=True)
    for layer, width in LAYERS:
        for kind, columns in (('gate_output', 2 * width), ('gelu_output', width)):
            row = values[f'layer{layer}.{kind}']; value = row['value']
            if value.dtype != torch.bfloat16 or tuple(value.shape) != (1, columns) or not value.is_contiguous() or not torch.isfinite(value).all().item():
                raise ValueError('Actual native represented BF16 capture required')
            if row['count'] != 334 or row['epoch'] != 1 or row['position'] != position or not row['captured'] or row['armed_host_calls'] >= row['count'] or row['observed_count'] != 335 or row['observed_position'] != position + 1:
                raise ValueError('Actual original request/replay binding differs')
    return values, history, target['token_ids'][-2]


def compare(candidate, native, gate_up):
    import torch
    if candidate.dtype != torch.bfloat16 or candidate.shape != native.shape:
        raise ValueError('Candidate must preserve original BF16 output shape')
    gate, up = gate_up.to(torch.float64).chunk(2, dim=-1)
    reference = .5 * gate * (1 + torch.tanh(math.sqrt(2 / math.pi) * (gate + .044715 * gate ** 3))) * up
    denominator = torch.linalg.vector_norm(reference)
    if not denominator.item(): raise ValueError('Nonzero represented native reference required')
    error = candidate.to(torch.float64) - reference
    relative = (torch.linalg.vector_norm(error) / denominator).item()
    maximum = (error.abs().max() / reference.square().mean().sqrt()).item()
    nearest = reference.to(torch.bfloat16).to(torch.float64)
    floor = (nearest - reference).abs()
    excess = (error.abs() - floor).clamp_min(0)
    excess_maximum = (excess.max() / reference.square().mean().sqrt()).item()
    mismatches = int((candidate.view(torch.int16) != native.view(torch.int16)).sum())
    finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all() and torch.isfinite(nearest).all())
    return dict(passed=finite and mismatches == 0 and relative <= .01 and excess_maximum <= .1,
        finite=finite, native_BF16_mismatches=mismatches, relative_l2=relative, max_error_over_reference_rms=maximum,
        BF16_rounding_floor_max_error_over_reference_rms=(floor.max() / reference.square().mean().sqrt()).item(),
        rounding_excess_max_error_over_reference_rms=excess_maximum, numerical_policy=POLICY,
        output_elements=candidate.numel())


def worker(path, expected):
    spec = validate(path, expected)
    if os.environ.get('ADK_MPK_ADMITTED') != spec['label'] or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        raise PermissionError('Exact primary single-GPU admission required')
    sys.path[:0] = [str(SOURCE / 'python'), spec['dependencies']]
    import torch
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel
    from mirage.mpk.kv_planner import KVGroupSpec
    from mirage.mpk import profiler_persistent
    if not Path(mirage.__file__).resolve().is_relative_to(SOURCE): raise ValueError('Wrong Mirage runtime')
    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or 'GPU-' + str(props.uuid).removeprefix('GPU-') != UUID or (props.major, props.minor) != (12, 0):
        raise ValueError('Actual GPU1 identity differs')
    values, history, token = read_capture(spec)
    out = Path(spec['output']); out.mkdir(exist_ok=False)
    p = len(history); pages = (p + 31) // 32
    stream = torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        meta = dict(step=torch.tensor([p], dtype=torch.int32, device='cuda'),
            tokens=torch.zeros((1, 32768), dtype=torch.int64, device='cuda'),
            input_tokens=torch.tensor([token], dtype=torch.int64, device='cuda'),
            output_tokens=torch.zeros(1, dtype=torch.int64, device='cuda'),
            num_new_tokens=torch.ones(1, dtype=torch.int32, device='cuda'),
            prompt_lengths=torch.tensor([p], dtype=torch.int32, device='cuda'),
            qo_indptr_buffer=torch.tensor([0, 1], dtype=torch.int32, device='cuda'),
            paged_kv_indptr_buffer_0=torch.tensor([0, pages], dtype=torch.int32, device='cuda'),
            paged_kv_indices_buffer_0=torch.arange(1024, dtype=torch.int32, device='cuda'),
            paged_kv_last_page_len_buffer_0=torch.tensor([(p - 1) % 32 + 1], dtype=torch.int32, device='cuda'),
            paged_kv_indices_snapshot_0=torch.zeros(1024, dtype=torch.int32, device='cuda'))
        meta['tokens'][0, :p] = torch.tensor(history, dtype=torch.int64, device='cuda')
        meta['tokens'][0, p] = token
        profiler = torch.zeros(1 + 2 * 128 * 5, dtype=torch.uint64, device='cuda')
        inputs = {layer: values[f'layer{layer}.gate_output']['value'].to('cuda') for layer, _ in LAYERS}
        outputs = {layer: torch.full((1, n), float('nan'), dtype=torch.bfloat16, device='cuda') for layer, n in LAYERS}
        profiler_persistent.event_name_list[125] = 'TASK_GEMMA4_ELEMENTWISE'
        runtime = PersistentKernel(mode='onepass', world_size=1, mpi_rank=0, num_workers=4,
            num_local_schedulers=4, num_remote_schedulers=0, max_seq_length=32768,
            max_num_batched_requests=1, max_num_batched_tokens=1, max_num_pages=1024,
            meta_tensors=meta, profiler_tensor=profiler, trace_name=str(out / 'actual_two_gelu'),
            spec_decode_config=None, use_cutlass_kernel=False, eos_token_id=-1, test_mode=False,
            do_sample=False, sampling_seed=42, kv_groups=[KVGroupSpec(block_size=32)], max_tokens_per_request=1)
        try:
            for layer, n in LAYERS:
                x = runtime.attach_input(inputs[layer], name=f'native_gate_up_{n}')
                y = runtime.attach_input(outputs[layer], name=f'compiled_gelu_up_{n}')
                runtime.gemma4_elementwise_layer(10, x, y)
            if not runtime._gemma4_compiled_gelu: raise ValueError('Precise compiler policy required')
            runtime.compile(output_dir=str(out / 'compiled'))
            runtime(default_stream=stream); stream.synchronize(); runtime.wait()
            saved = {layer: value.cpu() for layer, value in outputs.items()}
            torch.save(dict(outputs=saved, raw_profiler=profiler.cpu()), out / 'actual_outputs.pt')
            results = {str(layer): compare(saved[layer], values[f'layer{layer}.gelu_output']['value'], values[f'layer{layer}.gate_output']['value']) for layer, _ in LAYERS}
            tasks = list(csv.DictReader((out / 'actual_two_gelu.csv').open()))
            actual = [r for r in tasks if int(r['task_type_id']) == 125]
            trace_passed = len(actual) == 2 and all(int(r['duration_ns']) > 0 for r in actual)
            passed = trace_passed and all(r['passed'] for r in results.values())
            write(out / 'completion.json', dict(passed=passed, results=results, uuid=UUID,
                trace_paired_mode10_tasks=len(actual), trace_passed=trace_passed,
                original335_capture_bound=True, full_model=False, full_quality=False, speed_qualified=False))
            if not passed: raise ValueError('Original native bits/FP64/raw trace gate failed')
        finally:
            runtime.wait(); runtime.finalize()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--spec-sha256', required=True); parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '': raise ValueError('CPU capture check requires no visible GPU')
        spec = validate(args.spec, args.spec_sha256); values, _, _ = read_capture(spec)
        floors = {str(layer): compare(values[f'layer{layer}.gelu_output']['value'],
            values[f'layer{layer}.gelu_output']['value'], values[f'layer{layer}.gate_output']['value']) for layer, _ in LAYERS}
        if not all(row['passed'] for row in floors.values()): raise ValueError('Actual native FP64 gate fails before GPU admission')
        print(json.dumps(dict(passed=True, CUDA_calls=0, original335_capture_bound=True, actual_native_FP64=floors)))
    else: worker(args.spec, args.spec_sha256)
