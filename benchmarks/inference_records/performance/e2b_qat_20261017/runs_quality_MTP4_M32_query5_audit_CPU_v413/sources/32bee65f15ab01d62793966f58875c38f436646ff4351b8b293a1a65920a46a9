"""Prepare a full-corpus audit using the current declared paired-accuracy gate."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = HERE / 'quality_MTP4_M32_query5_v411'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    parent = HERE / 'audit_quality_run.py'
    original = parent.read_text()
    replacements = [
        ('from inference_adk_qat_quality import COUNTS,MODEL,inputs,payload',
         'from inference_adk_qat_quality import COUNTS,MODEL,inputs,payload\nfrom inference_adk_qat_quality_stats import assess'),
        ("    assert summary['paired_quality_passed']==(bool(reference) and not losses)",
         "    paired=assess(rows,COUNTS) if reference else None\n"
         "    assert summary['paired_quality']==paired\n"
         "    assert summary['paired_quality_passed']==bool(paired and paired['paired_quality_passed'])"),
        ("newly_incorrect_cases=losses,paired_quality_passed=bool(reference) and not losses,finish_reasons=dict(finishes)",
         "newly_incorrect_cases=losses,paired_quality=paired,paired_quality_passed=bool(paired and paired['paired_quality_passed']),finish_reasons=dict(finishes)"),
    ]
    derived = original
    for before, after in replacements:
        assert before in derived
        derived = derived.replace(before, after)
    reverse = derived
    for before, after in reversed(replacements):
        reverse = reverse.replace(after, before)
    assert reverse == original
    compile(derived, '<MTP4-full-functional-audit>', 'exec')
    target = HERE / 'audit_mtp4_quality_v413.py'
    with target.open('x') as stream:
        stream.write(derived)
    write(PREP / 'audit_derivation_v413.json', dict(passed=True, exact_inverse=True,
        original_sha256=sha(parent), derived_sha256=sha(target), replacements=replacements,
        reason='The old auditor equates zero individual losses with quality success. The human clarified '
            'accuracy rather than answer identity, and the existing paired_accuracy_v1 gate reports '
            'simultaneous zero-margin intervals. Bind that exact current gate in both summary validation '
            'and the returned verdict. Preserve all request/context/routing/cap/source/completeness guards '
            'and all individual-loss diagnostics; no grader rerun, positive loss margin or promotion.'))
    gpu = json.loads((PREP / 'job.json').read_text())
    sources = dict(gpu['source_sha256'])
    entry = ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp_quality_audit.py'
    for path in (Path(__file__), parent, target, entry, PREP / 'audit_derivation_v413.json', PREP / 'job.json'):
        sources[str(path)] = sha(path)
    job = dict(label='adk-e2b-qat-MTP4-M32-query5-quality-audit-CPU-20261019-v413', kind='cpu',
        gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=6, timeout_seconds=600,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(entry), '--output', '{output}/results'],
        source_sha256=sources, decision='Enqueue only after GPU412 completes the full frozen1501-case '
            'functional run. Independently verify all original request/token/context/routing/cap/source '
            'and grade-accounting guards; rederive current paired_accuracy_v1 statistics and report '
            'individual swaps separately. Retain all outputs and actual six-worker M32/q5 startup '
            'identities. No regrading, reference change, GPU successor or quality/MFU promotion. '
            'Incomplete/failed generation requires partial evidence retention instead of this success audit.')
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    validate(job)
    write(PREP / 'audit_job_v413.json', job)
    print(json.dumps(dict(prepared=True, enqueued=False, exact_inverse=True, source_pins=len(sources))))
