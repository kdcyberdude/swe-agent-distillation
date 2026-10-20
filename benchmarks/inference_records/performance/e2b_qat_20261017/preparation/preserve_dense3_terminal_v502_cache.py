"""Preserve the terminal failed screen and prepare its complete-attempt archive."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'


def read(path):
    return json.loads(path.read_text())


def save(path, text):
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)


if __name__ == '__main__':
    recipe = read(PREP / 'job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / recipe['label']
    receipt = read(job / 'receipt.json')
    measurement = read(job / 'worker/measurement.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert measurement['step_work']['valid'] and not measurement['campaign_error']
    assert measurement['observed_task_errors'] > 0
    assert not measurement['observed_context_failures']
    location = read(job / 'worker/campaign_location.json')
    run = Path(location['directory'])
    errors = [json.loads(line) for line in (run / 'progress.jsonl').read_text().splitlines()
              if json.loads(line)['status'] == 'error']
    assert len(errors) == 1 and errors[0]['instance_id'] == 'fastapi_14953'
    assert errors[0]['task_number'] == 82
    assert 'without calling submit_patch' in errors[0]['official_result']['error_message']
    attempts = [p for p in (run / 'prior_attempts').glob('*/*') if p.is_dir()]
    attempts += [p for p in (run / 'episodes').iterdir() if p.is_dir()]
    assert len(attempts) == 1637
    target = PREP / 'runner_terminal'
    target.mkdir(exist_ok=True)
    for name in ('receipt.json', 'launch.json', 'descriptor_admission.json', 'native_entry_binding.json',
                 'worker/measurement.json', 'worker/completion.json', 'worker/campaign_location.json'):
        source, output = job / name, target / Path(name).name
        if output.exists():
            assert output.read_bytes() == source.read_bytes()
        else:
            shutil.copyfile(source, output)
    save(target / 'task_failures.json', json.dumps(errors, indent=2) + '\n')

    source = BASE / 'preparation/audit_MTP2_archive_v502_cache.py'
    original = source.read_text()
    replacements = [
        ('native_MTP2_P32768_CG640_mem97_wm3_fd', 'native_MTP2_densegraphs_P32768_mem97_wm3_fd'),
        ('closed_audit_v502_cache.json', 'closed_failed_tasks_v502_cache.json'),
        ("assert closed['valid_short_screen'] and not closed['sustained_600seconds']",
         "assert not closed['valid_short_screen'] and not closed['sustained_600seconds']\n"
         "    assert closed['diagnostic_only'] and closed['forensic_task_failure']\n"
         "    assert not closed['performance_qualified'] and closed['positive_per_gpu_helper_not_run']"),
        ("assert not closed['measured_context_failures'] and not closed['measured_task_failures']",
         "assert not closed['measured_context_failures'] and closed['measured_task_failures']\n"
         "    assert not closed['full_campaign_context_failures']\n"
         "    assert closed['metrics']['campaign_task_errors'] > 0"),
        ('== 1675', '== 1637'),
        ('3350', '3274'),
        ('adk-e2b-qat-current-MTP2-closure-CPU-20261020-v502-cache',
         'adk-e2b-qat-MTP2-densegraphs-failed-tasks-CPU-20261020-v502-cache'),
        ('runs_MTP2_closure_CPU_v502_cache', 'runs_MTP2_dense_failed_tasks_CPU_v502_cache'),
        ('gemma-swe-MTP2-archive-v502-cache', 'gemma-swe-MTP2-dense-failed-archive-v502-cache'),
        ('Valid120s short screen only;', 'Failed-task120s diagnostic only;'),
    ]
    derived = original
    counts = []
    for before, after in replacements:
        count = derived.count(before)
        assert count > 0, before
        counts.append(count)
        derived = derived.replace(before, after)
    inverse = derived
    for (before, after), count in reversed(list(zip(replacements, counts, strict=True))):
        assert inverse.count(after) == count, after
        inverse = inverse.replace(after, before)
    assert inverse == original
    compile(derived, '<dense-failed-task-archive>', 'exec')
    output = BASE / 'preparation/audit_MTP2_dense_failed_archive_v502_cache.py'
    save(output, derived)
    report = dict(passed=True, source=str(source.relative_to(ROOT)),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        derived=str(output.relative_to(ROOT)), exact_source_inverse=True,
        expected_attempts=1637, expected_snapshots=3274, failure_mandatory=True,
        original_payload_and_complete_attempt_guards_preserved=True,
        valid_short_screen=False, performance_qualified=False,
        scope='Archive preparation only; execute after the separate queued forensic CPU audit. '
              'The original clean-screen and invalid-ledger audits remain unchanged.')
    save(PREP / 'failed_task_archive_derivation.json', json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
