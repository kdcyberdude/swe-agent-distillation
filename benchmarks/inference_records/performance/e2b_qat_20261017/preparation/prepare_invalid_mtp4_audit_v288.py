"""Derive a failure-preserving V281 audit; leave the V285 success recipe intact."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE/'mtp4_uni_w480_m120_v281'
ROOT = HERE.parents[4]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    source = HERE/'retain_and_audit_v285.py'
    original = source.read_text()
    changes = [
        ("(prep / 'closed_audit.json').exists()", "(prep / 'invalid_ledger_audit_v288.json').exists()"),
        ("assert fresh == measurement['step_work'] and fresh['valid']",
         "assert fresh == measurement['step_work'] and not fresh['valid']\n    assert fresh['invalid_requests'] == 1408"),
        ("valid_short_screen=not context_failures and not task_errors,",
         "valid_short_screen=False, step_work_valid=False, performance_claim_qualified=False,\n        invalid_request_records=fresh['invalid_requests'],"),
        ("write(prep/'closed_audit.json', result)", "write(prep/'invalid_ledger_audit_v288.json', result)"),
        ("    runpy.run_path(str(BASE/'preparation/retain_and_audit_v286.py'), run_name='__main__')\n", ""),
        ("limitation='Short120s dynamic-trajectory screen after480s warmup. First-offered coverage does not prove continuous supply. No task accuracy or equivalent-work speedup claim; no600s/all-ten-minute qualification.'",
         "limitation='The original step ledger is INVALID with1408 request records. Its reported totals exclude invalid/preempted work and are not a qualified MFU result. Preserve all original measurement, partial attempts and failures. Native preemption routes and source/hardware evidence are diagnostic only. No successful-window/per-GPU conservation audit, best-result promotion, task accuracy, causal speedup or600s/all-ten-minute qualification.'"),
        ("print(json.dumps(dict(version=version, metrics=result['metrics'], host=host,",
         "print(json.dumps(dict(version=version, step_work_valid=False, performance_claim_qualified=False, metrics=result['metrics'], host=host,"),
    ]
    candidate = original
    for before, after in changes:
        assert candidate.count(before) == 1, before
        candidate = candidate.replace(before, after)
    ast.parse(candidate)
    target = HERE/'retain_and_audit_v288.py'
    with target.open('x') as stream:
        stream.write(candidate)
    derivation = PREP/'invalid_audit_derivation_v288.json'
    with derivation.open('x') as stream:
        stream.write(json.dumps(dict(source=str(source), source_sha256=sha(source),
            derived=str(target), derived_sha256=sha(target), replacements=changes,
            scope='Only failure-state guards, report path and qualification labels change. Original interval arithmetic, native counters, hardware checks and full attempt retention remain unchanged. V285/V286 success sources and recipe stay intact and unqueued.'), indent=2)+'\n')
    recipe = json.loads((PREP/'closure_job_v285.json').read_text())
    assert all(sha(Path(p)) == digest for p, digest in recipe['source_sha256'].items())
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    label = json.loads((PREP/'job.json').read_text())['label']
    receipt = json.loads((queue/label/'receipt.json').read_text())
    measurement = json.loads((queue/label/'worker/measurement.json').read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert not measurement['step_work']['valid'] and measurement['step_work']['invalid_requests'] == 1408
    recipe.update(label='adk-e2b-qat-MTP4-invalid-ledger-retention-CPU-20261018-v289',
        decision='V281 is successfully terminal but its original ledger is INVALID with1408 records. Retain all422 source pins,21 hardware artifacts, every actor attempt and native route/counter evidence without changing any measurement bytes or claiming a performance pass. Reuse the original successful-window auditor arithmetic with explicit invalid-state/report-label changes only; do not run V285/V286 success audits.1CPU/4GiB/900s, no GPU or inference, no cleanup or promotion.')
    recipe['command'][recipe['command'].index('--script')+1] = str(target)
    added = [Path(__file__), target, derivation, queue/label/'receipt.json',
        HERE/'retain_closed_mtp4_humming_v287.py',
        HERE.parent/'runs_MTP4_screen_queue_v287/retention_audit_v287.json']
    recipe['source_sha256'].update({str(p):sha(p) for p in added})
    with (PREP/'invalid_closure_job_v289.json').open('x') as stream:
        stream.write(json.dumps(recipe, indent=2)+'\n')
    print(json.dumps(dict(label=recipe['label'], source_pins=len(recipe['source_sha256']),
        original_ledger_valid=False, success_audit_enqueued=False)))
