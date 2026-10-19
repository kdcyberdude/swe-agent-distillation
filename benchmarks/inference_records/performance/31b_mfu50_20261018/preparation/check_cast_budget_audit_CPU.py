"""Exercise partial failure recovery against the actual retained old failure."""
import json
from pathlib import Path
import tempfile

from prepare_partition import HERE, sha, save
from audit_cast_budget import partial_quality


def check():
    spec = json.loads((HERE/'budget_canary_spec_v1.json').read_text())
    run = HERE.parent/'budget_natural_canary_v1/run'; result = partial_quality(run, spec)
    assert result['original_natural_responses'] == 7 and not result['short_canary_passed'] and not result['work_interval_recovered']
    grades = result['independent_partial_grades']
    assert all(r['candidate_passed'] for r in grades[:6]) and grades[-1]['candidate_passed'] is False and grades[-1]['index'] == 831
    with tempfile.TemporaryDirectory(prefix='gemma-cast-audit-') as name:
        temporary = Path(name); folder = temporary/'budget_canary'; folder.mkdir()
        for file in ('requests.jsonl', 'responses.jsonl', 'grades.jsonl'):
            (folder/file).write_bytes((run/'budget_canary'/file).read_bytes())
        path = folder/'requests.jsonl'; rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['payload']['max_tokens'] = 513
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        try:
            partial_quality(temporary, spec)
        except AssertionError:
            rejected = True
        else:
            rejected = False
        assert rejected
    save(HERE/'cast_budget_partial_auditor_CPU_v1.json', dict(passed=True, CPU_only=True, model_startups=0, GPU_jobs_admitted=0,
        retained_failed_prefix_regraded=True, original_first_loss=dict(dataset='gsm8k', index=831), original_exit_and_missing_interval_preserved=True,
        changed_natural_cap_rejected=True, auditor_sha256=sha(HERE/'audit_cast_budget.py'), source_sha256=sha(Path(__file__).resolve())))
    print(json.dumps(dict(passed=True, regraded_original_replies=7, changed_cap_rejected=True)))


if __name__ == '__main__':
    check()
