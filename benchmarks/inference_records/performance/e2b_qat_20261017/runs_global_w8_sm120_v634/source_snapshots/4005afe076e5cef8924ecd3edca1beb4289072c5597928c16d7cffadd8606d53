"""Independently close the two fixed near32K full-value operation attempts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
BACKENDS = ('native', 'tile32_w4_s3', 'SMALL16')
STATES = {'warm', 'evicted_256MiB'}
LABELS = ['four31k_contexts_q2048', 'eight31k_contexts_q1024',
          'causal_boundary_context64', 'causal_boundary_context257']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_inputs(expected):
    assert all(sha(Path(path)) == digest for path, digest in expected.items())


def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    elif type(left) is float:
        assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-14)
    else:
        assert left == right


def timing_ratios(row):
    assert set(row['timings']) == {'eager', 'cuda_graph'}
    ratios = {}
    for mode, backends in row['timings'].items():
        assert set(backends) == set(BACKENDS)
        medians = {}
        for backend, states in backends.items():
            assert set(states) == STATES
            medians[backend] = {}
            for state, values in states.items():
                assert len(values) == 10
                assert all(math.isfinite(x[key]) and x[key] > 0
                           for x in values for key in ('GPU_ms', 'wall_ms'))
                medians[backend][state] = statistics.median(x['GPU_ms'] for x in values)
        same(medians, row['medians'][mode])
        ratios[mode] = {state: medians['tile32_w4_s3'][state] / medians['SMALL16'][state]
                        for state in sorted(STATES)}
    return ratios


def numeric_worker():
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
    raw, capture = Path('/results'), Path('/capture')
    artifacts = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                 for p in raw.iterdir() if p.is_file()}
    required = ['cases.jsonl', 'sampled_outputs.safetensors', 'prefill_FP64.safetensors']
    if not all((raw / name).exists() for name in required):
        return dict(numerical_available=False, complete_numerical_gate_passed=False,
                    raw_artifacts=artifacts, CUDA_initialized=False)
    manifest = read(capture / 'manifest.json')
    assert sha(capture / 'projection_inputs.safetensors') == manifest['tensor_file_sha256']
    name, metadata = next((name, item) for name, item in manifest['attention'].items()
                          if item['sliding_window'][0] == -1)
    with safe_open(capture / 'projection_inputs.safetensors', framework='pt', device='cpu') as stream:
        q, k, v = [stream.get_tensor(name + '.' + part) for part in ('q', 'k', 'v')]
    n = len(k)
    assert n == 31485
    rows = torch.linspace(n - 2048, n - 1, 64, dtype=torch.float64).round().long()
    fresh = reference(q, k, v, rows, metadata)
    saved = load_file(raw / 'prefill_FP64.safetensors')
    assert torch.equal(saved['rows'], rows)
    assert torch.allclose(saved['FP64'], fresh, rtol=1e-12, atol=1e-12)
    samples = load_file(raw / 'sampled_outputs.safetensors')
    cases = [json.loads(line) for line in (raw / 'cases.jsonl').read_text().splitlines()]
    assert [row['label'] for row in cases] == LABELS[:len(cases)] and len(cases) <= 4
    checked = []
    for index, row in enumerate(cases):
        contexts, count, length = [(4, 2048, n), (8, 1024, n), (1, 64, 64), (1, 64, 257)][index]
        assert (row['contexts'], row['query_count_per_context'], row['context']) == (contexts, count, length)
        if index == 0:
            expected = fresh.repeat(contexts, 1)
        elif index == 1:
            expected = fresh[rows >= n - 1024].repeat(contexts, 1)
        else:
            expected = reference(q, k, v, torch.arange(length - 64, length), metadata)
        errors, identical = {}, {}
        for mode in ('eager', 'cuda_graph'):
            values = {backend: samples[row['label'] + '.' + mode + '.' + backend] for backend in BACKENDS}
            assert all(t.dtype == torch.bfloat16 and t.shape == expected.shape for t in values.values())
            errors[mode] = {backend: metrics(expected, value) for backend, value in values.items()}
            errors[mode]['candidate_to_native'] = {
                backend: error_metrics(values['native'].double(), values[backend]) for backend in BACKENDS[1:]}
            identical[mode] = {backend: torch.equal(values['native'], values[backend]) for backend in BACKENDS[1:]}
        same(errors, row['errors'])
        assert identical == row['native_bit_equality_diagnostic']
        passed = all(errors[mode][backend]['passed'] for mode in errors for backend in BACKENDS)
        passed &= all(item['normalized_RMS_error'] <= .015625 for mode in errors.values()
                      for item in mode['candidate_to_native'].values())
        assert bool(passed) == row['passed']
        assert row['all_full_outputs_finite'] and row['own_graph_eager_output_words_exact']
        assert not row['timings'] or index < 2 and passed
        assert index >= 2 or not passed or row['timings']
        ratios = timing_ratios(row) if row['timings'] else {}
        checked.append(dict(label=row['label'], passed=bool(passed), errors=errors,
                            native_bit_equality_diagnostic=identical, M32_over_SMALL16_GPU_ratio=ratios))
    result = read(raw / 'results.json') if (raw / 'results.json').exists() else None
    if result:
        assert result['cases'] == cases
        assert result['passed'] == (len(cases) == 4 and all(r['passed'] for r in checked))
        assert result['max_reserved_GiB'] <= 12
    assert not torch.cuda.is_initialized()
    return dict(numerical_available=True, fresh_saved_FP64_agree=True, raw_artifacts=artifacts,
        complete_numerical_gate_passed=len(cases) == 4 and all(r['passed'] for r in checked),
        cases=checked, CUDA_initialized=False,
        scope='Fresh pinned-image CPU FP64 from original represented BF16 Q/K/V and all valid '
              'keys. Saved numerical metrics and timing medians are independently rederived. '
              'Full-output finite/own graph-eager equality are GPU-worker assertions backed '
              'by queued source pins; only saved sampled outputs are rechecked here. '
              'No serving, MFU or task-quality qualification.')


def close(output):
    from gpu_queue import UUIDS
    ROOT = Path(__file__).resolve().parents[2]
    BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
    PREP = BASE / 'preparation/global_attention_M16_K16_v502_cache'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    output.mkdir(parents=True, exist_ok=False)
    retained = []
    # Retain both terminal attempts before running a numerical audit of either.
    for arch in ('sm120', 'sm89'):
        manifest = read(PREP / f'{arch}_job.json')
        queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
        receipt = read(queue / 'receipt.json')
        assert read(queue / 'job.json') == manifest
        specpath = PREP / f'{arch}_spec.json'
        assert sha(specpath) == manifest['source_sha256'][str(specpath)]
        spec = read(specpath)
        runtime = {path: digest for path, digest in spec['source_sha256'].items()
                   if not Path(path).is_relative_to(ROOT)}
        assert len(runtime) == 2 and runtime == manifest['runtime_inputs_sha256']
        verify_inputs(runtime)
        if (queue / 'launch.json').exists():
            launch = read(queue / 'launch.json')
            assert launch['source_sha256'] == manifest['source_sha256']
            assert launch['gpus'] == manifest['gpus']
            assert launch['uuids'] == [UUIDS[spec['gpu']]]
        record = BASE / f'runs_global_small_{arch}_v502_cache'
        record.mkdir(exist_ok=False)
        for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
            if (queue / name).exists():
                shutil.copyfile(queue / name, record / name)
        for folder, target in [('sources', 'source_snapshots'), ('worker', 'worker')]:
            if (queue / folder).exists():
                shutil.copytree(queue / folder, record / target)
        for digest in set(manifest['source_sha256'].values()):
            assert sha(queue / 'sources' / digest) == digest
        raw = Path(spec['work']) / 'results'
        if raw.exists():
            original_results = record / 'original_results'
            original_results.mkdir()
            for path in raw.iterdir():
                if path.is_file() and path.suffix != '.safetensors':
                    shutil.copyfile(path, original_results / path.name)
                    assert sha(path) == sha(original_results / path.name)
        retained.append((arch, spec, manifest, receipt, record, raw))
    reports = []
    for arch, spec, manifest, receipt, record, raw in retained:
        numeric = None
        if raw.exists():
            container = 'e2b-small-close-' + arch + '-' + str(os.getpid())
            command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--name', container,
                '--network=none', '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=6g',
                '--memory-swap=6g', '--pids-limit=128', '--tmpfs', '/tmp:rw,size=256m',
                '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
                '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
                '-e', 'PYTHONPATH=/code', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
                '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
                '--mount', f'type=bind,src={raw},dst=/results,readonly',
                '--mount', f'type=bind,src={spec["capture"]},dst=/capture,readonly',
                '--entrypoint=/usr/bin/python3', IMAGE,
                '-B', '/code/' + Path(__file__).name, '--worker']
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=180)
            finally:
                subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=15)
            (record / 'numeric_CPU_stdout.txt').write_text(process.stdout)
            (record / 'numeric_CPU_stderr.txt').write_text(process.stderr)
            (record / 'numeric_CPU_launch.json').write_text(json.dumps(dict(command=command,
                exit_code=process.returncode), indent=2) + '\n')
            process.check_returncode()
            numeric = json.loads(process.stdout.splitlines()[-1])
            (record / 'raw_output_manifest.json').write_text(json.dumps(numeric['raw_artifacts'], indent=2) + '\n')
        result = read(raw / 'results.json') if (raw / 'results.json').exists() else None
        if result:
            assert result['GPU_UUID'] == UUIDS[spec['gpu']]
        passed = bool(receipt.get('exit_code') == 0 and receipt.get('reason') == 'completed'
            and not receipt.get('timed_out', False) and not receipt.get('resource_violation')
            and result and result['passed'] and numeric and numeric['complete_numerical_gate_passed'])
        ratios = [r['M32_over_SMALL16_GPU_ratio']['cuda_graph'][state]
                  for r in numeric['cases'][:2] for state in sorted(STATES)] if passed else []
        report = dict(architecture=arch, source_pins_verified=len(manifest['source_sha256']),
            original_GPU_receipt=receipt, operation_numerical_passed=passed, numerical_CPU=numeric,
            original_M32_graph_ratios=ratios,
            predeclared_10percent_gate_passed=bool(passed and len(ratios) == 4 and min(ratios) >= 1.10),
            whole_model_trial_admitted=False, useful_MFU_qualified=False, task_quality_qualified=False,
            raw_tensor_bytes_retained_on_Alex=True, closure_source_sha256=sha(Path(__file__)))
        (record / 'closed_audit_v502_cache.json').write_text(json.dumps(report, indent=2) + '\n')
        reports.append(report)
    combined = dict(per_architecture=reports, source_sha256=sha(Path(__file__)),
                    scope='Original component numerical/performance gates only; all failures retained. No serving or goal promotion.')
    (PREP / 'closed_operations_v502_cache.json').write_text(json.dumps(combined, indent=2) + '\n')
    (output / 'completion.json').write_text(json.dumps(dict(completed=True,
        report=str(PREP / 'closed_operations_v502_cache.json')), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(numeric_worker()))
    else:
        close(args.output)
