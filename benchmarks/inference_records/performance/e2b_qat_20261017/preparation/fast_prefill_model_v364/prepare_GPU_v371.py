"""Freeze a bounded retry changing only the nullable-metadata observer."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    cpu = read(HERE / 'CPU_job_v370.json')
    queued = QUEUE / cpu['label']
    report, receipt = read(queued / 'worker/report.json'), read(queued / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert report['passed'] and report['nullable_warmup_fixture_passed']
    assert not report['CUDA_initialized'] and report['GPU_calls'] == 0
    assert read(queued / 'launch.json')['source_sha256'] == cpu['source_sha256']
    assert all(sha(path) == digest and sha(queued / 'sources' / digest) == digest
        for path, digest in cpu['source_sha256'].items())
    previous = read(HERE / 'sm120_job_v368.json')
    observer = CODE / 'inference_adk_qat_fast_prefill_worker.py'
    digest = previous['source_sha256'][str(observer)]
    original = (HERE.parents[1] / 'runs_fast_prefill_MTP4_sm120_v368/source_snapshots' / digest).read_text()
    before = '    if isinstance(metadata, KVSharingFastPrefillMetadata):'
    after = '    if isinstance(metadata, KVSharingFastPrefillMetadata) and metadata.num_logits_indices is not None:'
    assert original.count(before) == 1 and original.replace(before, after) == observer.read_text()
    regression = read(HERE / 'CPU_regression_v364.json')
    assert regression['passed'] and all(sha(path) == digest for path, digest in regression['source_sha256'].items())
    assert shutil.disk_usage('/alex').free >= 40 * 2**30
    decision = dict(
        decision='Retry V368 after fixing its observer-only nullable native warm-up metadata failure. '
            'The candidate did not previously reach responses. Preserve original native/fast/native '
            'five-control inputs, options, native model/proposal/standard verifier and private config overlay.',
        cost='Two independent GPU0/2 jobs,4CPU/22GiB Docker/24GiB queue each,380s child/420s whole. '
            'No actor workspaces; expected below4GiB each. At least40GiB free at preparation and32GiB '
            'before each phase. Queue-controlled UUID leases, no GPU6. All outputs/caches onAlex.',
        cheaper_evidence='CPU370 passes the actual-image nullable-warm-up, selected-count, forwarding and '
            'failure fixtures, native MTP/M32 imports and source guards without CUDA. Reuse unchanged '
            '12 constructor/comparison/argv regressions and exact native normalized draft-config proof. '
            'Real model/backend compatibility still requires bounded GPU execution.',
        limits='Only observer selection bookkeeping changes from V368; successful warm-up calls with no '
            'selection carry no selected-row or useful-work credit. Native and installed sources stay '
            'unchanged. No task-quality, FP64, graphs/DP6, actual32K occupancy, MFU, speed, power/bandwidth '
            'or sustained qualification. No full ADK run follows automatically.')
    write(HERE / 'GPU_admission_v371.json', decision)
    added = (Path(__file__), HERE / 'GPU_admission_v371.json', HERE / 'CPU_job_v370.json',
        queued / 'receipt.json', queued / 'worker/report.json', queued / 'worker/completion.json')
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    for arch in ('sm120', 'sm89'):
        job, spec = read(HERE / f'{arch}_job_v368.json'), read(HERE / f'{arch}_spec_v368.json')
        old_queue = QUEUE / job['label']
        assert read(old_queue / 'receipt.json')['exit_code'] == 1
        assert read(HERE.parents[1] / f'runs_fast_prefill_MTP4_{arch}_v368/closed_audit_v369.json')['completed_phases'] == 1
        assert all(sha(old_queue / 'sources' / digest) == digest for digest in job['source_sha256'].values())
        spec.update(work=spec['work'].replace('_v368/', '_v371/'),
            container=spec['container'].replace('-v368', '-v371'))
        assert not Path(spec['work']).parent.exists()
        spec['source_sha256'].update(cpu['source_sha256'])
        spec['source_sha256'].update({str(path): sha(path) for path in added})
        assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
        spec_path = HERE / f'{arch}_spec_v371.json'
        write(spec_path, spec)
        job.update(label=job['label'].replace('-v368', '-v371'),
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_fast_prefill_witness.py'),
                '--spec', str(spec_path), '--output', '{output}'], decision=' '.join(decision.values()))
        job['source_sha256'].update({path: digest for path, digest in spec['source_sha256'].items()
            if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(spec_path)] = sha(spec_path)
        validate(job)
        write(HERE / f'{arch}_job_v371.json', job)
        print(json.dumps(dict(prepared=True, label=job['label'], source_pins=len(job['source_sha256']))))
