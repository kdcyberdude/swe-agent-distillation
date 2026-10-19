"""Retain closed segmentation screens and the corrected same-capture CPU audit."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(source) == sha(target)
    else:
        shutil.copyfile(source, target)


def copy_tree(source, target):
    for path in source.rglob('*'):
        if path.is_file():
            copy(path, target/path.relative_to(source))


def copy_sample(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(target) == expected
        return
    partial = target.with_suffix('.partial')
    command = ['docker', 'run', '--rm', '--network=none', '--read-only', '--cap-drop=ALL',
        '--cpus=1', '--memory=128m', '--pids-limit=32',
        '--mount', f'type=bind,src={source.parent},dst=/results,readonly', '--entrypoint=/bin/cat',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399', '/results/'+source.name]
    with partial.open('xb') as stream:
        subprocess.run(command, stdout=stream, check=True, timeout=20)
    assert partial.stat().st_size == source.stat().st_size and sha(partial) == expected
    partial.rename(target)


def retain(label, record):
    job = QUEUE/label
    manifest, launch, receipt = [read(job/name) for name in ('job.json', 'launch.json', 'receipt.json')]
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert manifest['source_sha256'] == launch['source_sha256']
    assert all(sha(job/'sources'/digest) == digest and sha(Path(path)) == digest
        for path, digest in manifest['source_sha256'].items())
    record.mkdir(exist_ok=True)
    for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
        copy(job/name, record/name)
    copy_tree(job/'sources', record/'source_snapshots')
    copy_tree(job/'worker', record/'worker')
    return len(manifest['source_sha256']), receipt


if __name__ == '__main__':
    prep = HERE/'global_decode_segments_v232'
    rows = []
    for arch in ('sm120', 'sm89'):
        label = read(prep/f'{arch}_job.json')['label']
        record = BASE/f'runs_global_decode_segments_{arch}_v232'
        count, receipt = retain(label, record)
        spec = read(prep/f'{arch}_spec.json')
        results = Path(spec['work'])/'results'
        result = read(results/'results.json')
        samples = {f'global_batch{row["batch"]}.safetensors': row['output_sha256'] for row in result['cases']}
        for path in results.iterdir():
            if path.name in samples:
                copy_sample(path, record/'results'/path.name, samples[path.name])
            else:
                copy(path, record/'results'/path.name)
        assert result['passed'] and result['native_segments'] == 16
        assert result['candidate_segments'] == [4, 8, 32]
        assert [row['batch'] for row in result['cases']] == [64, 128]
        ratios = {str(row['batch']): row['median_native_over_candidate_GPU_ratio']['cuda_graph'] for row in result['cases']}
        row = dict(architecture=arch, numerical_controls_passed=True, source_pins_verified=count,
            whole_job_seconds=receipt['wall_seconds'], cuda_graph_native_over_candidate_ratios=ratios,
            integration_admitted=False, native_segments_retained=16, quality_qualified=False,
            decision='Small and inconsistent operation-time gains do not justify model integration. '
                'Keep original16 segments; no ADK throughput/MFU or task-quality claim.')
        (record/'closed_audit.json').write_text(json.dumps(row, indent=2)+'\n')
        rows.append(row)
    with (prep/'closed_audit.json').open('x') as stream:
        stream.write(json.dumps(dict(numerical_controls_passed=True, integration_admitted=False,
            per_architecture=rows), indent=2)+'\n')
    prep = HERE/'native_uni_nsys_v205'
    record = BASE/'runs_native_uni_same_capture_work_CPU_v235'
    count, receipt = retain('adk-e2b-qat-native-uni-same-capture-work-CPU-20261018-v235', record)
    shutil.copyfile(prep/'same_capture_work_v235.json', record/'same_capture_work.json')
    result = read(record/'same_capture_work.json')
    assert result['passed'] and result['clock_anchor_error_ns'] == 551
    writeout = dict(passed=True, source_pins_verified=count, whole_job_seconds=receipt['wall_seconds'],
        result_sha256=sha(record/'same_capture_work.json'), original_V231_failure_preserved=True,
        scope=result['scope'])
    (record/'closed_audit.json').write_text(json.dumps(writeout, indent=2)+'\n')
    print(json.dumps(dict(segment_numerics_passed=True, segmentation_promoted=False,
        same_capture_MFU=result['aggregate_MFU_pct'],
        conditional_no_pre_API_MFU=result['hypothetical_no_pre_API_aggregate_MFU_pct']), indent=2))
