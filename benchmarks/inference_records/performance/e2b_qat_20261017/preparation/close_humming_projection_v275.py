"""Retain both terminal Humming attempts and recheck their saved FP64 samples."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(source)
    if not target.exists():
        shutil.copyfile(source, target)
    assert target.stat().st_size == source.stat().st_size and sha(target) == digest
    return dict(source=str(source), copy=str(target), bytes=source.stat().st_size, sha256=digest)


def close(arch):
    import torch
    from safetensors.torch import load_file
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    prep = HERE/'humming_projection_v273'
    manifest = read(prep/f'{arch}_job.json')
    spec = read(prep/f'{arch}_spec.json')
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt = read(queue/'receipt.json')
    record = BASE/f'runs_humming_projection_{arch}_v273'
    record.mkdir(exist_ok=True)
    copied = [copy(queue/name, record/name) for name in ('job.json','launch.json','receipt.json','log.txt')]
    for directory, target in (('sources','source_snapshots'), ('worker','worker')):
        copied += [copy(p, record/target/p.relative_to(queue/directory))
                   for p in (queue/directory).rglob('*') if p.is_file()]
    assert read(queue/'job.json') == manifest
    assert read(queue/'launch.json')['source_sha256'] == manifest['source_sha256']
    assert all(sha(queue/'sources'/digest) == digest for digest in manifest['source_sha256'].values())
    work = Path(spec['work'])
    for name in ('results.json','cases.jsonl','sampled_outputs.safetensors'):
        source = work/'results'/name
        if source.exists():
            if name == 'sampled_outputs.safetensors':
                expected = read(work/'results/results.json')['sampled_outputs_sha256']
                target = record/'results'/name
                exporter = runpy.run_path(str(HERE/'close_native_screens_v240.py'))['copy_sample']
                exporter(source,target,expected)
                copied.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,
                    sha256=expected,method='Existing read-only Docker export; original owner/mode preserved; copied SHA verified.'))
            else:
                copied.append(copy(source, record/'results'/name))
    if (work/'device_identity.json').exists():
        copied.append(copy(work/'device_identity.json',record/'device_identity.json'))
    result_path = record/'results/results.json'
    result = read(result_path) if result_path.exists() else None
    cases = []
    reference = Path(spec['reference'])
    oracle_manifest = read(reference/'manifest.json')
    if result is not None:
        assert result['original_FP64_manifest_sha256'] == sha(reference/'manifest.json')
        reference_input = read(prep/'reference_input_CPU_v283.json')
        readable_reference = Path(reference_input['readable_copy'])
        assert reference_input['passed'] and reference_input['sha256'] == oracle_manifest['FP64_file_sha256']
        assert Path(reference_input['original']) == reference/'projection_FP64.safetensors'
        original_stat = Path(reference_input['original']).stat()
        assert (original_stat.st_ino,original_stat.st_mtime_ns,original_stat.st_size) == (
            reference_input['original_inode'],reference_input['original_mtime_ns'],reference_input['bytes'])
        assert sha(readable_reference) == oracle_manifest['FP64_file_sha256']
        assert sha(record/'results/sampled_outputs.safetensors') == result['sampled_outputs_sha256']
        assert result['humming_compute_config'] == dict(use_batch_invariant=False,use_f16_accum=False,gemm_type='dense')
        samples = load_file(record/'results/sampled_outputs.safetensors')
        exact = load_file(readable_reference)
        expected = [(matrix['name'],count) for matrix in oracle_manifest['matrices'] for count in (128,8192)]
        assert [(r['name'],r['rows']) for r in result['cases']] == expected and len(expected) == 12
        from gpu_queue import UUIDS
        assert result['GPU_UUID'] == UUIDS[spec['gpu']]
        for row in result['cases']:
            key = row['name']+f'.M{row["rows"]}'
            fp64 = exact[key+'.FP64']
            errors = {}
            for backend in ('marlin','humming'):
                selected = samples[key+'.'+backend]
                assert selected.dtype == torch.bfloat16 and selected.shape == fp64.shape
                assert torch.isfinite(selected).all()
                errors[backend] = metrics(fp64,selected)
                for name in ('normalized_RMS_error','max_absolute_error_over_reference_RMS','max_excess_over_reference_RMS'):
                    assert math.isclose(errors[backend][name],row['errors'][backend][name],rel_tol=1e-10,abs_tol=1e-14)
                assert errors[backend]['passed'] == row['errors'][backend]['passed']
            difference = error_metrics(samples[key+'.marlin'].double(),samples[key+'.humming'])
            assert math.isclose(difference['normalized_RMS_error'],row['candidate_to_native']['normalized_RMS_error'],rel_tol=1e-10,abs_tol=1e-14)
            passed = all(e['passed'] for e in errors.values()) and difference['normalized_RMS_error'] <= .015625
            assert passed == row['passed']
            timings = {}
            if passed:
                for state in ('warm','evicted_256MiB'):
                    medians = {}
                    for backend in ('marlin','humming'):
                        values = row['timings'][backend][state]
                        assert len(values) == 10 and all(math.isfinite(v[k]) and v[k] > 0 for v in values for k in ('GPU_ms','wall_ms'))
                        medians[backend] = {k:statistics.median(v[k] for v in values) for k in ('GPU_ms','wall_ms')}
                        assert math.isclose(medians[backend]['GPU_ms'],row['medians'][backend][state],rel_tol=1e-12)
                    timings[state] = dict(medians=medians,
                        native_over_humming={k:medians['marlin'][k]/medians['humming'][k] for k in ('GPU_ms','wall_ms')})
            else:
                assert row['timings'] == {}
            cases.append(dict(name=row['name'],rows=row['rows'],passed=passed,errors=errors,
                candidate_to_native=difference,timing=timings))
        assert result['passed'] == all(c['passed'] for c in cases)
    report = dict(architecture=arch, terminal_attempt_retained=True,
        queue_succeeded=receipt['exit_code']==0 and not receipt['timed_out'], receipt=receipt,
        source_snapshots_verified=len(manifest['source_sha256']), copied_files=copied,
        complete_operation_result_present=result is not None,
        numerical_gate_passed=bool(cases) and all(c['passed'] for c in cases), cases=cases,
        oracle_manifest_sha256=sha(reference/'manifest.json'),
        FP64_readable_input=read(prep/'reference_input_CPU_v283.json'),
        whole_model_trial_admitted=False, task_accuracy_qualified=False,
        scope='All terminal outcomes and partial logs retained. Fresh CPU recheck of original saved BF16 samples against '
              'the unchanged represented-weight FP64 oracle and original thresholds. Eager timing medians recomputed '
              'from actual10warm/10evicted records. No CUDA-graph, serving, MFU or task-quality qualification.')
    write(record/'closed_audit.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    reports = [close(arch) for arch in ('sm120','sm89')]
    result = dict(completed=True, architectures=[r['architecture'] for r in reports],
        numerical_gate_passed=all(r['numerical_gate_passed'] for r in reports),
        per_architecture=reports, whole_model_trial_admitted=False)
    write(HERE/'humming_projection_v273/closed_audit_v275.json', result)
    write(args.output/'completion.json',dict(completed=True,numerical_gate_passed=result['numerical_gate_passed'],
        report=str(HERE/'humming_projection_v273/closed_audit_v275.json')))
    print(json.dumps(dict(completed=True,numerical_gate_passed=result['numerical_gate_passed'])))
