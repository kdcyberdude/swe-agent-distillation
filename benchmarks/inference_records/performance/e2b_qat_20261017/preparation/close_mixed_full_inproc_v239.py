"""Retain both completed/failed mixed-capture witnesses before any ADK admission."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'mixed_full_inproc_v236'
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_mixed_full_witness import compare_phases


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    jobs = {arch: ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/read(PREP/f'{arch}_job.json')['label']
            for arch in ('sm120', 'sm89')}
    assert all((job/'receipt.json').exists() for job in jobs.values())
    rows = []
    for arch, job in jobs.items():
        manifest, launch, receipt = [read(job/name) for name in ('job.json', 'launch.json', 'receipt.json')]
        assert manifest['source_sha256'] == launch['source_sha256']
        assert all(sha(job/'sources'/digest) == digest and sha(Path(path)) == digest
                   for path, digest in manifest['source_sha256'].items())
        record = BASE/f'runs_mixed_full_inproc_{arch}_v236'
        record.mkdir(exist_ok=False)
        for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt', 'worker/launch.json', 'worker/operation.log', 'worker/completion.json'):
            if (job/name).exists():
                (record/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(job/name, record/name)
        shutil.copytree(job/'sources', record/'source_snapshots')
        spec = read(PREP/f'{arch}_spec.json')
        results = Path(spec['work'])/'results'
        if results.exists():
            shutil.copytree(results, record/'phases')
        passed = receipt.get('exit_code') == 0 and not receipt.get('timed_out')
        comparison = None
        if (results/'results.json').exists():
            control, candidate = [read(results/name/'phase.json') for name in ('control', 'candidate')]
            assert control['engine_core_client'] == candidate['engine_core_client'] == 'InprocClient'
            comparison = compare_phases(control, candidate)
            assert read(results/'results.json')['passed'] == comparison['passed']
            passed = comparison['passed']
        row = dict(architecture=arch, passed=passed, exit_code=receipt.get('exit_code'),
            whole_job_seconds=receipt.get('wall_seconds'), source_pins_verified=len(manifest['source_sha256']),
            comparison=comparison, task_quality_qualified=False, sustained_50pct_qualified=False,
            actual_engine_clients={name: read(results/name/'phase.json')['engine_core_client'] for name in ('control', 'candidate')},
            scope='Controlled native in-process original/cached nine-call emission and actual V2 graph replay witness on one retained actor input; no task-quality, whole ADK or MFU qualification.')
        (record/'closed_audit.json').write_text(json.dumps(row, indent=2)+'\n')
        rows.append(row)
    with (PREP/'closed_audit.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=all(r['passed'] for r in rows), per_architecture=rows), indent=2)+'\n')
    print(json.dumps(rows, indent=2))
