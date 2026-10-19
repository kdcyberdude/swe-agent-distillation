"""Retain the terminal transport attempt, then independently recheck its FP64 samples."""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PREP = HERE / 'marlin_bulk_v380'
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
HELPER = runpy.run_path(str(HERE / 'close_humming_projection_v275.py'))
read, sha, write, copy = (HELPER[key] for key in ('read', 'sha', 'write', 'copy'))
PROVIDERS = ('native', 'compiled_cp_async', 'bulk_B')


def tensor_command(source):
    return ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--cpus=1',
        '--memory=128m', '--memory-swap=128m', '--pids-limit=32',
        '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '--mount', f'type=bind,src={source.parent},dst=/results,readonly']


def tensor_sha(source):
    try:
        return sha(source)
    except PermissionError:
        argv = tensor_command(source) + ['--entrypoint=/usr/bin/python3',
            'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
            '-c', 'import hashlib,sys;f=open(sys.argv[1],"rb");print(hashlib.file_digest(f,"sha256").hexdigest())',
            '/results/' + source.name]
        digest = subprocess.check_output(argv, text=True, timeout=30).strip()
        assert len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
        return digest


def retain(arch):
    manifest = read(PREP / f'{arch}_job_v387.json')
    spec = read(PREP / f'{arch}_spec_v387.json')
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    receipt = read(queue / 'receipt.json')
    record = BASE / f'runs_Marlin_bulk_{arch}_v387'
    record.mkdir(exist_ok=True)
    files = [copy(queue / name, record / name) for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    for directory, target in (('sources', 'source_snapshots'), ('worker', 'worker')):
        files += [copy(p, record / target / p.relative_to(queue / directory))
                  for p in (queue / directory).rglob('*') if p.is_file()]
    results = Path(spec['work']) / 'results'
    raw = []
    for source in sorted(results.iterdir()) if results.exists() else []:
        if not source.is_file():
            continue
        if source.suffix != '.safetensors':
            files.append(copy(source, record / 'results' / source.name))
            continue
        digest = tensor_sha(source)
        if source.stat().st_size > 64 * 1024**2:
            raw.append(dict(path=str(source), sha256=digest, bytes=source.stat().st_size,
                            scope='Exact large diagnostic tensor stays on the artifact disk.'))
            continue
        target = record / 'results' / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_suffix('.partial')
            with partial.open('xb') as stream:
                subprocess.run(tensor_command(source) + ['--entrypoint=/bin/cat',
                    'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
                    '/results/' + source.name], stdout=stream, check=True, timeout=30)
            assert sha(partial) == digest
            partial.rename(target)
        assert sha(target) == digest and target.stat().st_size == source.stat().st_size
        files.append(dict(source=str(source), copy=str(target), sha256=digest, bytes=target.stat().st_size))
    device = Path(spec['work']) / 'device_identity.json'
    if device.exists():
        files.append(copy(device, record / 'device_identity.json'))
    retained = dict(architecture=arch, original_receipt=receipt,
        source_pins=len(manifest['source_sha256']), files=files, large_raw_tensors=raw,
        scope='All terminal outcomes and partials retained before numerical/performance validation. '
              'Original tensor owner/mode/bytes remain unchanged. No GPU or acting-model inputs.')
    write(record / 'retention_v388.json', retained)
    return manifest, spec, queue, record, retained


def check(retained):
    import torch
    from safetensors.torch import load_file
    from inference_adk_qat_numeric import error_metrics
    from gpu_queue import UUIDS
    manifest, spec, queue, record, retention = retained
    assert read(queue / 'job.json') == manifest
    assert read(queue / 'launch.json')['source_sha256'] == manifest['source_sha256']
    assert all(sha(queue / 'sources' / digest) == digest and sha(Path(path)) == digest
               for path, digest in manifest['source_sha256'].items())
    assert all(sha(Path(path)) == digest for path, digest in spec['source_sha256'].items())
    reference = Path(spec['reference'])
    original = read(reference / 'manifest.json')
    readable = read(HERE / 'humming_projection_v273/reference_input_CPU_v283.json')
    assert readable['passed'] and readable['sha256'] == original['FP64_file_sha256']
    assert Path(readable['original']) == reference / 'projection_FP64.safetensors'
    stat = Path(readable['original']).stat()
    assert (stat.st_ino, stat.st_mtime_ns, stat.st_size) == (
        readable['original_inode'], readable['original_mtime_ns'], readable['bytes'])
    assert sha(Path(readable['readable_copy'])) == original['FP64_file_sha256']
    path = record / 'results/results.json'
    result = read(path) if path.exists() else None
    cases = []
    if result is not None:
        assert result['GPU_UUID'] == UUIDS[spec['gpu']]
        assert result['original_FP64_manifest_sha256'] == sha(reference / 'manifest.json')
        assert result['adapter_build_sha256'] == sha(Path(spec['adapter']) / 'build.json')
        assert sha(record / 'results/sampled_outputs.safetensors') == result['sampled_outputs_sha256']
        samples = load_file(record / 'results/sampled_outputs.safetensors')
        exact = load_file(readable['readable_copy'])
        expected = [(matrix['name'], count) for matrix in original['matrices'] for count in (128, 8192)]
        assert [(case['name'], case['rows']) for case in result['cases']] == expected and len(expected) == 12
        assert len(samples) == 36
        for row in result['cases']:
            key = row['name'] + f'.M{row["rows"]}'
            target = exact[key + '.FP64']; den = target.square().mean().sqrt().item()
            floor = (target.to(torch.bfloat16).double() - target).abs()
            errors, gates, timing = {}, {}, {}
            for provider in PROVIDERS:
                value = samples[key + '.' + provider]
                assert value.dtype == torch.bfloat16 and value.shape == target.shape
                assert torch.isfinite(value).all()
                delta = (value.double() - target).abs()
                values = dict(normalized_RMS_error=delta.square().mean().sqrt().item() / den,
                    max_absolute_error_over_reference_RMS=delta.max().item() / den,
                    max_excess_over_reference_RMS=(delta - floor).clamp_min(0).max().item() / den)
                for field, number in values.items():
                    assert math.isclose(number, row['errors'][provider][field], rel_tol=1e-12, abs_tol=1e-14)
                values['passed'] = values['normalized_RMS_error'] <= .0078125 and values['max_excess_over_reference_RMS'] <= .0625
                assert values['passed'] == row['errors'][provider]['passed']
                errors[provider] = values
                if provider != 'native':
                    difference = error_metrics(samples[key + '.native'].double(), value)['normalized_RMS_error']
                    assert math.isclose(difference, row['candidate_to_native'][provider]['normalized_RMS_error'], rel_tol=1e-12, abs_tol=1e-14)
                    gates[provider] = bool(errors['native']['passed'] and values['passed'] and difference <= .015625
                        and row['all_outputs_finite']['native'] and row['all_outputs_finite'][provider])
                    assert gates[provider] == row['candidate_passed'][provider]
            assert row['transport_all_output_words_exact'] and row['all_graph_output_words_match_eager']
            assert torch.equal(samples[key + '.compiled_cp_async'].view(torch.int16), samples[key + '.bulk_B'].view(torch.int16))
            assert row['native_passed'] == bool(errors['native']['passed'] and row['all_outputs_finite']['native'])
            assert row['measured_min_resident_blocks'][PROVIDERS[1]] >= 1
            assert row['measured_min_resident_blocks'][PROVIDERS[2]] >= 1
            for execution in ('eager', 'graph'):
                timing[execution] = {}
                for state in ('warm', 'evicted_256MiB'):
                    medians = {}
                    for provider in PROVIDERS:
                        records = row['timings'][execution][provider][state]
                        assert len(records) == 10
                        assert all(math.isfinite(v[k]) and v[k] > 0 for v in records for k in ('GPU_ms', 'wall_ms'))
                        medians[provider] = {k: statistics.median(v[k] for v in records) for k in ('GPU_ms', 'wall_ms')}
                        assert math.isclose(medians[provider]['GPU_ms'], row['medians'][execution][provider][state], rel_tol=1e-12)
                    timing[execution][state] = dict(medians=medians,
                        native_over_candidate={p: {k: medians['native'][k] / medians[p][k]
                            for k in ('GPU_ms', 'wall_ms')} for p in PROVIDERS[1:]},
                        compiled_control_over_bulk={k: medians['compiled_cp_async'][k] / medians['bulk_B'][k] for k in ('GPU_ms', 'wall_ms')})
            cases.append(dict(name=row['name'], rows=row['rows'], errors=errors,
                              candidate_passed=gates, timing=timing))
        assert result['passed'] == all(all(case['candidate_passed'].values()) for case in cases)
    providers = {}
    for provider in PROVIDERS[1:]:
        numerical = bool(cases) and all(c['candidate_passed'][provider] for c in cases)
        shortlisted = provider == 'bulk_B' and numerical and any(c['rows'] == 8192 and all(
            c['timing']['graph'][s]['native_over_candidate']['bulk_B']['GPU_ms'] >= 1.10 and
            c['timing']['graph'][s]['compiled_control_over_bulk']['GPU_ms'] >= 1.10
            for s in ('warm', 'evicted_256MiB')) for c in cases)
        providers[provider] = dict(numerically_qualified=numerical, graph_geometry_shortlisted=shortlisted)
    report = dict(architecture=retention['architecture'], receipt=retention['original_receipt'],
        source_snapshots_verified=len(manifest['source_sha256']),
        runtime_source_inputs_verified=len(spec['source_sha256']), complete_result_present=result is not None,
        cases=cases, providers=providers, FP64_input=readable,
        whole_model_trial_admitted=False, task_accuracy_qualified=False, CUDA_initialized=torch.cuda.is_initialized(),
        scope='Fresh independent CPU formulas recheck all saved64-row/all-column BF16 outputs and '
              'original fixed FP64/candidate-native gates. Eager/graph timing medians recomputed '
              'from retained samples. Full-output transport/finite/graph flags and residency consume '
              'the source-pinned GPU checks; CPU does not re-execute GPU kernels. No intermediate '
              'rows, full-model, ADK MFU,600s or task-quality promotion.')
    assert not report['CUDA_initialized']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', choices=('sm120',))
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Marlin closure requires no GPU devices')
    if args.worker:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        manifest = read(PREP / f'{args.worker}_job_v387.json')
        spec = read(PREP / f'{args.worker}_spec_v387.json')
        queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
        record = BASE / f'runs_Marlin_bulk_{args.worker}_v387'
        print(json.dumps(check((manifest, spec, queue, record, read(record / 'retention_v388.json')))))
    else:
        if args.output is None:
            parser.error('--output is required')
        args.output.mkdir(parents=True, exist_ok=False)
        retained = [retain(arch) for arch in ('sm120',)]
        reports = []
        for item in retained:
            record, retention = item[3], item[4]
            command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
                '--network=none', '--read-only', '--cap-drop=ALL', '--cpus=1',
                '--memory=4g', '--memory-swap=4g', '--pids-limit=64',
                '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
                '--tmpfs', '/tmp:rw,size=64m', '-e', 'CUDA_VISIBLE_DEVICES=',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
                '--mount', f'type=bind,src={ROOT},dst={ROOT},readonly',
                '--mount', 'type=bind,src=/alex/gemma_swe_artifacts,dst=/alex/gemma_swe_artifacts,readonly',
                '--entrypoint=/usr/bin/python3',
                'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
                '-B', str(Path(__file__).resolve()), '--worker', retention['architecture']]
            process = subprocess.run(command, capture_output=True, text=True, timeout=300)
            for name, data in (('numeric_CPU_stdout.txt', process.stdout), ('numeric_CPU_stderr.txt', process.stderr)):
                with (record / name).open('x') as stream:
                    stream.write(data)
            write(record / 'numeric_CPU_launch.json', dict(command=command, exit_code=process.returncode))
            if process.returncode:
                raise RuntimeError('Independent CPU numerical readout failed: ' + retention['architecture'])
            report = json.loads(process.stdout.splitlines()[-1])
            write(record / 'closed_audit_v388.json', report)
            reports.append(report)
        result = dict(completed=True, per_architecture=reports, whole_model_trial_admitted=False)
        write(PREP / 'closed_audit_v388.json', result)
        write(args.output / 'completion.json', dict(completed=True, report=str(PREP / 'closed_audit_v388.json')))
        print(json.dumps(dict(completed=True, providers=[r['providers'] for r in reports])))
