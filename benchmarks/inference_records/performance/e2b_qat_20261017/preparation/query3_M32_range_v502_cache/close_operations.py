"""Retain the completed independent numerical audit and verify both original operation archives."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    manifest = read(HERE/'closure_job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    assert read(job/'job.json')==manifest
    receipt = read(job/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation')
    for path,digest in manifest['source_sha256'].items():
        assert sha(Path(path))==digest and sha(job/'sources'/digest)==digest
    combined = read(HERE/'closed_operations_v502_cache.json')
    closure_source = ROOT/'benchmarks/training_perf/inference_adk_qat_query3_range_closure.py'
    assert combined['source_sha256']==sha(closure_source)==manifest['source_sha256'][str(closure_source)]
    assert {row['architecture'] for row in combined['per_architecture']}=={'sm120','sm89'}
    name = 'e2b-q3-range-readback-'+str(os.getpid())
    command = ['docker','run','--rm','--name',name,'--pull=never','--runtime=runc',
        '--network=none','--read-only','--cap-drop=ALL','--cpus=1','--memory=512m',
        '--memory-swap=512m','--pids-limit=64','--cpuset-cpus='+str(min(os.sched_getaffinity(0))),
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void']
    for arch in ('sm120','sm89'):
        raw = Path(read(HERE/f'{arch}_spec.json')['work'])/'results'
        command += ['--mount',f'type=bind,src={raw},dst=/{arch},readonly']
    program = """import hashlib,json
from pathlib import Path
print(json.dumps({arch:{path.name:dict(bytes=path.stat().st_size,sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()) for path in Path('/'+arch).iterdir() if path.is_file()} for arch in ('sm120','sm89')}))
"""
    command += ['--entrypoint=/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',program]
    try:
        process = subprocess.run(command,capture_output=True,text=True,timeout=30)
    finally:
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
    process.check_returncode()
    raw_readback = json.loads(process.stdout)
    with (HERE/'raw_output_readback.json').open('x') as stream:
        stream.write(json.dumps(dict(command=command,exit_code=process.returncode,
            generated_output_hashes=raw_readback,source_bytes_and_permissions_unchanged=True),indent=2)+'\n')
    summaries = []
    raw_checks = 0
    for row in combined['per_architecture']:
        arch = row['architecture']
        record = BASE/f'runs_query3_M32_range_{arch}_v502_cache'
        spec = read(HERE/f'{arch}_spec.json')
        gpu_manifest = read(HERE/f'{arch}_job.json')
        assert read(record/'job.json')==gpu_manifest
        assert read(record/'closed_audit_v502_cache.json')==row
        assert read(record/'receipt.json')==row['original_GPU_receipt']
        for digest in set(gpu_manifest['source_sha256'].values()):
            assert sha(record/'source_snapshots'/digest)==digest
        numeric = row['numerical_CPU']
        assert numeric and numeric['CUDA_initialized'] is False and numeric['fresh_FP64_tail_agrees']
        assert raw_readback[arch]==numeric['raw_artifacts']
        for name,metadata in numeric['raw_artifacts'].items():
            path = Path(spec['work'])/'results'/name
            assert path.stat().st_size==metadata['bytes']
            if path.suffix!='.safetensors':
                assert sha(record/'original_results'/name)==metadata['sha256']
            raw_checks += 1
        passed = row['operation_numerical_passed']
        assert passed==numeric['complete_numerical_gate_passed']
        ratios = row['original_native_graph_ratios']
        assert numeric['complete_numerical_gate_passed'] and len(numeric['cases'])==34
        assert [case['label'] for case in numeric['cases']] == [
            'current_q3_contexts'+str(count) for count in range(95,129)]
        expected = [case['native_over_candidate_GPU_ratio']['cuda_graph'][state]
            for case in numeric['cases'] for state in ('evicted_256MiB','warm')]
        assert ratios==expected
        qualifies = bool(passed and len(ratios)==68 and min(ratios)>=1.10)
        assert qualifies==row['predeclared_10percent_gate_passed']
        selected = [int(case['label'].removeprefix('current_q3_contexts'))
            for case in numeric['cases']
            if min(case['native_over_candidate_GPU_ratio']['cuda_graph'].values())>=1.10]
        parent = read(HERE.parent/'query3_M32_v502_cache/closed_operations_v502_cache.json')
        control = next(r for r in parent['per_architecture'] if r['architecture']==arch)
        if 128 in selected and 128 not in control['shortlisted_context_counts']:
            selected.remove(128)
        assert row['count128_requires_both_original_and_current_gate']
        assert selected==row['shortlisted_context_counts']
        assert not row['whole_model_trial_admitted'] and not row['useful_MFU_qualified'] and not row['task_quality_qualified']
        summaries.append(dict(architecture=arch,numerical_passed=passed,
            original_native_graph_ratios=ratios,predeclared_10percent_gate_passed=qualifies,
            case_count=len(numeric['cases']),source_pins=row['source_pins_verified'],
            shortlisted_context_counts=selected))
    spec = importlib.util.spec_from_file_location('retain_operations_CPU',HERE.parent/'retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    retained = archive.retain(manifest['label'],'runs_query3_M32_range_closure_CPU_v502_cache')
    report = dict(passed=True,CPU_source_pins_verified=len(manifest['source_sha256']),
        CPU_receipt=receipt,raw_generated_artifacts_verified=raw_checks,CPU_archive=retained,
        per_architecture=summaries,whole_model_job_admitted=False,useful_MFU_qualified=False,
        task_quality_qualified=False,closure_source_sha256=sha(Path(__file__)),
        scope='Independent CPU source/receipt and all original GPU archives, generated raw '
              'artifact hashes and unchanged numerical/per-shape timing decisions verified. '
              'Original tensors remain on Alex. No serving integration, milestone, quality '
              'or same-window whole-serving power/bandwidth result.')
    with (HERE/'complete_operation_retention.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('passed','CPU_source_pins_verified',
        'raw_generated_artifacts_verified','CPU_archive','per_architecture')}))
