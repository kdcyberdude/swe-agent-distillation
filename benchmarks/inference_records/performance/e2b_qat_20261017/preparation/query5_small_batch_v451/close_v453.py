"""Independently close the small-batch q5 operation screen without CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    elif isinstance(left, float):
        assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-14)
    else:
        assert left == right


def numeric():
    from inference_adk_qat_attention_probe import sha
    import torch
    from safetensors.torch import load_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_query5_small_batch import COUNTS, BACKENDS, geometry
    capture, control, output = Path('/capture'), Path('/reference'), Path('/results')
    manifest = json.loads((capture / 'manifest.json').read_text())
    assert sha(capture / 'projection_inputs.safetensors') == manifest['tensor_file_sha256']
    inputs = load_file(capture / 'projection_inputs.safetensors')
    name, meta = next((n, m) for n, m in manifest['attention'].items() if m['sliding_window'][0] == -1)
    q, k, v = [inputs[name + '.' + part] for part in ('q', 'k', 'v')]
    fresh = reference(q, k, v, torch.arange(31480, 31485), meta)
    oracle = load_file(control / 'tail_FP64.safetensors')
    assert torch.allclose(fresh, oracle['FP64'][-5:], rtol=1e-12, atol=1e-12)
    result = json.loads((output / 'results.json').read_text())
    assert [r['contexts'] for r in result['cases']] == list(COUNTS)
    assert sha(control / 'tail_FP64.safetensors') == result['original_tail_FP64_sha256']
    checked = []
    for row in result['cases']:
        contexts = row['contexts']
        lengths, rows = geometry(contexts)
        assert row['lengths'] == lengths and row['original_query_rows'] == rows
        samples_path = output / f'outputs_c{contexts}.safetensors'
        assert sha(samples_path) == row['outputs_sha256']
        samples = load_file(samples_path)
        expected = fresh.repeat(contexts, 1)
        errors = {}
        for mode in ('eager', 'cuda_graph'):
            values = {name: samples[mode + '.' + name] for name in BACKENDS}
            assert all(t.dtype == torch.bfloat16 and t.shape == expected.shape
                       and bool(torch.isfinite(t).all()) for t in values.values())
            errors[mode] = {name: metrics(expected, value) for name, value in values.items()}
            errors[mode]['candidate_to_native'] = {name: error_metrics(values['native'].double(), values[name])
                                                 for name in BACKENDS[1:]}
        same(errors, row['errors'])
        assert row['passed'] and all(errors[m][b]['passed'] for m in errors for b in BACKENDS)
        assert all(errors[m]['candidate_to_native'][b]['normalized_RMS_error'] <= .015625
                   for m in errors for b in BACKENDS[1:])
        medians, ratios = {}, {}
        for mode in ('eager', 'cuda_graph'):
            medians[mode] = {}
            for name in BACKENDS:
                medians[mode][name] = {}
                for state in ('warm', 'evicted_256MiB'):
                    values = row['timings'][mode][name][state]
                    assert len(values) == 10 and all(math.isfinite(x[k]) and x[k] > 0
                        for x in values for k in ('GPU_ms', 'wall_ms'))
                    medians[mode][name][state] = statistics.median(x['GPU_ms'] for x in values)
            ratios[mode] = {name: {state: medians[mode]['native'][state] / medians[mode][name][state]
                for state in ('warm', 'evicted_256MiB')} for name in BACKENDS[1:]}
        same(medians, row['medians'])
        same(ratios, row['native_over_candidate'])
        checked.append(dict(contexts=contexts, passed=True, native_over_candidate=ratios,
                            medians=medians, saved_output_values=sum(t.numel() for t in samples.values())))
    assert result['passed'] and not torch.cuda.is_initialized()
    c24 = next(r for r in checked if r['contexts'] == 24)
    admitted = [b for b in BACKENDS[1:] if min(c24['native_over_candidate']['cuda_graph'][b].values()) >= 1.10]
    return dict(passed=True, CUDA_initialized=False, fresh_last5_FP64_agrees=True,
        cases=checked, shortlisted_for_model_witness=admitted,
        scope='Independent operation numerics and raw timing medians only. Same represented '
              'inputs and unchanged gates. A shortlist permits a separate model witness, '
              'without promoting serving policy, task quality, MFU or sustained performance.')


def close(output):
    from inference_adk_qat_attention_probe import IMAGE, sha
    ROOT = Path(__file__).resolve().parents[6]
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    output.mkdir(parents=True, exist_ok=False)
    prep = Path(__file__).parent
    manifest = json.loads((prep / 'sm120_job_v452.json').read_text())
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    receipt = json.loads((job / 'receipt.json').read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    for path, digest in manifest['source_sha256'].items():
        assert sha(path) == digest and sha(job / 'sources' / digest) == digest
    spec = json.loads((prep / 'sm120_spec_v452.json').read_text())
    work = Path(spec['work']) / 'results'
    runtime = json.loads((work / 'results.json').read_text())
    from gpu_queue import UUIDS
    assert runtime['GPU_UUID'] == UUIDS[0] and runtime['max_reserved_GiB'] <= 8
    temp = output / 'tmp'
    temp.mkdir()
    temp.chmod(0o1777)
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=4g', '--memory-swap=4g',
        '--pids-limit=64', '--cpuset-cpus', ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'PYTHONPATH=/code', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
        '--mount', f'type=bind,src={ROOT / "benchmarks/training_perf"},dst=/code,readonly',
        '--mount', f'type=bind,src={Path(__file__)},dst=/audit.py,readonly',
        '--mount', f'type=bind,src={spec["capture"]},dst=/capture,readonly',
        '--mount', f'type=bind,src={spec["reference"]},dst=/reference,readonly',
        '--mount', f'type=bind,src={work},dst=/results,readonly',
        '--mount', f'type=bind,src={temp},dst=/tmp',
        '--entrypoint=/usr/bin/python3', IMAGE, '/audit.py', '--worker']
    process = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (output / 'stdout.txt').write_text(process.stdout)
    (output / 'stderr.txt').write_text(process.stderr)
    (output / 'launch.json').write_text(json.dumps(dict(command=command, exit_code=process.returncode), indent=2) + '\n')
    assert process.returncode == 0
    report = json.loads(process.stdout.splitlines()[-1])
    report.update(source_pins_verified=len(manifest['source_sha256']), original_receipt=receipt)
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=report['passed'], shortlisted=report['shortlisted_for_model_witness'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(numeric()))
    else:
        close(args.output)
