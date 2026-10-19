"""Retain two terminal queue jobs without qualifying the invalid MTP4 ledger."""
import hashlib
import json
from pathlib import Path
import resource
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    retain = runpy.run_path(str(HERE/'close_native_screens_v240.py'))['retain']
    jobs = (
        ('mtp4_uni_w480_m120_v281/job.json', 'runs_MTP4_screen_queue_v287'),
        ('humming_projection_v273/closure_job_v284.json', 'runs_humming_projection_closure_CPU_v284'),
    )
    for recipe, name in jobs:
        manifest = json.loads((HERE/recipe).read_text())
        record = BASE/name
        count, receipt = retain(manifest['label'], record)
        original = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
        pairs = [(original/n, record/n) for n in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
        pairs += [(p, record/'source_snapshots'/p.relative_to(original/'sources'))
                  for p in (original/'sources').rglob('*') if p.is_file()]
        pairs += [(p, record/'worker'/p.relative_to(original/'worker'))
                  for p in (original/'worker').rglob('*') if p.is_file()]
        files = []
        for source, target in pairs:
            digest = sha(source)
            assert target.stat().st_size == source.stat().st_size and sha(target) == digest
            files.append(dict(source=str(source), copy=str(target), bytes=source.stat().st_size, sha256=digest))
        report = dict(retention_passed=True, source_pins_verified=count, receipt=receipt, files=files,
            scope='Byte-exact terminal queue/source/worker retention only; no operation, useful-MFU or quality qualification.')
        if name == 'runs_MTP4_screen_queue_v287':
            measurement = json.loads((record/'worker/measurement.json').read_text())
            assert not measurement['step_work']['valid']
            report.update(step_work_valid=False,
                invalid_request_records=measurement['step_work']['invalid_requests'],
                success_audit_V285_not_enqueued=True, performance_claim_qualified=False)
        else:
            closed = HERE/'humming_projection_v273/closed_audit_v275.json'
            result = json.loads(closed.read_text())
            assert result['completed'] and not result['numerical_gate_passed']
            report.update(result_sha256=sha(closed), numerical_gate_passed=False,
                          whole_model_trial_admitted=result['whole_model_trial_admitted'])
        with (record/'retention_audit_v287.json').open('x') as stream:
            stream.write(json.dumps(report, indent=2)+'\n')
        print(json.dumps(dict(record=str(record), source_pins=count, files=len(files), retention_passed=True)))
