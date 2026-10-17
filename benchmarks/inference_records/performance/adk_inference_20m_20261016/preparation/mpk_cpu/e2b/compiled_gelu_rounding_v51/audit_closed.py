"""Independently close two actual GPU outputs; preserve raw evidence."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
LABEL = 'adk-e2b-compiled-gelu-rounding-20261017-v51'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only closure')
    spec_path = ART / 'e2b_compiled_gelu_rounding_candidate_v51/spec.json'
    assert sha(spec_path) == 'a309d403642a5166eb58c9496b433b9b5c878da47e165c7554720023027dac6e'
    spec = json.loads(spec_path.read_text())
    assert all(sha(name) == digest for name, digest in spec['source_sha256'].items())
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    receipt = json.loads((job / 'receipt.json').read_text())
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert receipt['gpus'] == [1]
    run = ART / 'e2b_compiled_gelu_rounding_v51'
    generation = run / 'generation'
    completion = json.loads((generation / 'completion.json').read_text())
    assert completion['uuid'] == 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
    actual = generation / 'actual_outputs.pt'
    native = Path(spec['native_capture_payload'])
    payload_hashes = {str(p): sha(p) for p in (actual, native)}
    import torch
    saved = torch.load(actual, map_location='cpu', weights_only=True)
    values = torch.load(native, map_location='cpu', weights_only=True)
    results = {}
    for layer, width in ((0, 6144), (15, 12288)):
        candidate = saved['outputs'][layer]
        expected = values[f'layer{layer}.gelu_output']['value']
        gate, up = values[f'layer{layer}.gate_output']['value'].double().chunk(2, -1)
        assert candidate.dtype == expected.dtype == torch.bfloat16
        assert candidate.shape == expected.shape == (1, width)
        # Python scalar math is independent of the worker's Torch FP64 formula.
        reference = torch.tensor([
            .5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + .044715 * x ** 3))) * y
            for x, y in zip(gate.flatten().tolist(), up.flatten().tolist())
        ], dtype=torch.float64).reshape(1, width)
        error = (candidate.double() - reference).abs()
        floor = (reference.bfloat16().double() - reference).abs()
        rms = reference.square().mean().sqrt()
        relative = (error.norm() / reference.norm()).item()
        excess = ((error - floor).clamp_min(0).max() / rms).item()
        mismatches = int((candidate.view(torch.int16) != expected.view(torch.int16)).sum())
        finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all())
        assert finite and mismatches == 0 and relative <= .01 and excess <= .1
        results[str(layer)] = dict(elements=width, native_BF16_mismatches=mismatches,
            finite=finite, relative_l2=relative, raw_max_error_over_reference_rms=(error.max() / rms).item(),
            BF16_rounding_floor_max_error_over_reference_rms=(floor.max() / rms).item(),
            rounding_excess_max_error_over_reference_rms=excess)
    rows = list(csv.DictReader((generation / 'actual_two_gelu.csv').open()))
    tasks = [row for row in rows if int(row['task_type_id']) == 125]
    assert len(tasks) == 2 and {int(row['block_idx']) for row in tasks} == {0, 1}
    assert all(int(row['end_ts']) - int(row['begin_ts']) == int(row['duration_ns']) > 0 for row in tasks)
    assert saved['raw_profiler'].dtype == torch.uint64 and saved['raw_profiler'].numel() == 1281
    assert all(sha(name) == digest for name, digest in payload_hashes.items())
    out = REC / 'e2b_compiled_gelu_rounding_v51'
    out.mkdir(exist_ok=False)
    copies = [(job / name, 'queue/' + name) for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    copies += [(run / name, name) for name in ('launch.json', 'outer_receipt.json')]
    copies += [(generation / name, 'generation/' + name) for name in
        ('completion.json', 'actual_two_gelu.csv', 'actual_two_gelu.perfetto-trace')]
    copies += [(generation / 'compiled' / name, 'generation/compiled/' + name) for name in
        ('test_rank0.cu', 'kernel_metadata_rank0.json', 'task_graph_rank0.json')]
    copies += [(path, 'queue/sources/' + path.name) for path in (job / 'sources').iterdir() if path.is_file()]
    records = []
    for source, name in copies:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)
        records.append(dict(source_path=str(source), stored_path=name, sha256=sha(target), bytes=target.stat().st_size))
    external = [dict(path=str(path), sha256=digest, bytes=Path(path).stat().st_size)
        for path, digest in payload_hashes.items()]
    binary = generation / 'compiled/mpk_launcher_rank0.cpython-312-x86_64-linux-gnu.so'
    external.append(dict(path=str(binary), sha256=sha(binary), bytes=binary.stat().st_size))
    write(out / 'retention.json', dict(files=records, external_tensor_payloads=external[:2],
        external_runtime_binaries=external[2:]))
    write(out / 'closed_audit.json', dict(passed=True, scope='Two actual mode10 GELU operations only',
        independent_reference='Python scalar math in FP64 on actual represented BF16 inputs',
        results=results, exact_native_BF16_elements=18432, trace_paired_mode10_tasks=2,
        policy=spec['numerical_policy'], original_absolute_policy_passed=False,
        full_model=False, full_quality=False, speed_qualified=False, final600s_comparison=False,
        queue_wall_seconds=receipt['wall_seconds'], source_sha256=sha(__file__),
        retained_files=len(records), external_payloads=len(external)))
    print(json.dumps(dict(passed=True, exact_native_BF16_elements=18432, paired_GPU_tasks=2,
        retained_files=len(records), full_model=False, speed_qualified=False)))


if __name__ == '__main__':
    main()
