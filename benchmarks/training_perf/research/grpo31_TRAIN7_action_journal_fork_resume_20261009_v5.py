"""Append-only capacity-contract/source route fork; no execution or dispatch."""
from pathlib import Path

H = Path(__file__).resolve().parent


def fork(before, after, seams):
    original = (H / before).read_text()
    current = original
    for old, new in seams:
        if current.count(old) != 1:
            raise ValueError('Exactly one source seam: ' + old)
        current = current.replace(old, new)
    restored = current
    for old, new in reversed(seams):
        if restored.count(new) != 1:
            raise ValueError('Exactly one inverse seam: ' + new)
        restored = restored.replace(new, old)
    if restored != original:
        raise ValueError('Complete source inverse failed')
    target = H / after
    target.parent.mkdir(exist_ok=True)
    with target.open('x') as stream:
        stream.write(current)


SEAMS = {
    'requests': ('v2', [
        ("params.max_tokens == 16384 and (params.seed == 42) and (ids == [2] + [235] * 16383)",
         "params.max_tokens == 8 and (params.seed == 42) and (ids == [2] + [235] * 32759)"),
        ('Only first unchanged exact balanced capacity request permits 16384 outputs',
         'Only first unchanged exact full-prefill capacity request permits 8 outputs'),
        ("role = 'original_balanced_capacity'", "role = 'original_full_prefill_capacity'")]),
    'install': ('v2', [
        ('action_journal_requests_resume_20261009_v2', 'action_journal_requests_resume_20261009_v5'),
        ('TRAIN7_per_request_action_journal_runtime_admission_v2', 'TRAIN7_per_request_action_journal_runtime_admission_v5'),
        ("plan['original_capacity_output_tokens']==16384", "plan['original_capacity_output_tokens']==8")]),
    'CPU_audit': ('v2', [
        ('action_journal_requests_resume_20261009_v2', 'action_journal_requests_resume_20261009_v5'),
        ("runtime-admission-v2.json'", "runtime-admission-v5.json'"),
        ("runtime-admission-v2.json')", "runtime-admission-v5.json')"),
        ("runtime-admission-v2.json')", "runtime-admission-v5.json')"),
        ('TRAIN7_per_request_action_journal_runtime_admission_v2', 'TRAIN7_per_request_action_journal_runtime_admission_v5'),
        ("role=='original_balanced_capacity' and cap==16384", "role=='original_full_prefill_capacity' and cap==8"),
        ("b['prompt_token_count']==16384", "b['prompt_token_count']==32760"),
        ("if role=='original_balanced_capacity'", "if role=='original_full_prefill_capacity'")]),
    'service': ('v3', [
        ('grpo31-TRAIN7-epoch2-action-journal-runtime-preparation-v3.json', 'grpo31-TRAIN7-epoch2-action-journal-runtime-preparation-v5.json'),
        ("SITE=HERE/'grpo31-TRAIN7-action-journal-site-v2'", "SITE=HERE/'grpo31-TRAIN7-action-journal-site-v5'"),
        ('RESUMHEADPP1TRAIN7JOURNALE2OCT09C', 'RESUMHEADPP1TRAIN7JOURNALE2OCT09D'),
        ('RESUMFROZENTRAIN7JOURNALE2OCT09C', 'RESUMFROZENTRAIN7JOURNALE2OCT09D')]),
    'supervisor': ('v4', [
        ('action_journal_service_resume_20261009_v3', 'action_journal_service_resume_20261009_v5'),
        ("PREFIX+'-preparation-v4.json'", "PREFIX+'-preparation-v5.json'"),
        ("PREFIX+'-admitted-plan-v4.json'", "PREFIX+'-admitted-plan-v5.json'")]),
    'readout': ('v4', [
        ('action_journal_supervisor_resume_20261009_v4', 'action_journal_supervisor_resume_20261009_v5'),
        ('action_journal_CPU_audit_resume_20261009_v2', 'action_journal_CPU_audit_resume_20261009_v5'),
        ("action_journal_resume_20261009_v4'", "action_journal_resume_20261009_v5'"),
        ("PREFIX+'-manifest-preparation-v4.json'", "PREFIX+'-manifest-preparation-v5.json'"),
        ("'-admitted-plan-v4.json'", "'-admitted-plan-v5.json'"),
        ("item.value='-preparation-v4.json'", "item.value='-preparation-v5.json'")])
}


def main():
    # Repeated runtime filename occurrences are one declared route each, checked
    # by full replacement count and complete inverse rather than fragile snippets.
    for role, (version, seams) in SEAMS.items():
        if role in ('CPU_audit', 'service'):
            seams = [item for item in seams if 'runtime-admission-' not in item[0]]
            old = H / ('grpo31_TRAIN7_action_journal_' + role + '_resume_20261009_' + version + '.py')
            text = old.read_text()
            count = text.count('runtime-admission-v2.json')
            if count != (4 if role == 'CPU_audit' else 3):
                raise ValueError('Exact runtime filename route count ' + role + ': ' + str(count))
            text = text.replace('runtime-admission-v2.json', 'runtime-admission-v5.json')
            for before, after in seams:
                if text.count(before) != 1: raise ValueError('One seam ' + before)
                text = text.replace(before, after)
            restored = text
            for before, after in reversed(seams): restored = restored.replace(after, before)
            restored = restored.replace('runtime-admission-v5.json', 'runtime-admission-v2.json')
            if restored != old.read_text(): raise ValueError('Complete source inverse ' + role)
            with (H / ('grpo31_TRAIN7_action_journal_' + role + '_resume_20261009_v5.py')).open('x') as stream: stream.write(text)
        else:
            fork('grpo31_TRAIN7_action_journal_' + role + '_resume_20261009_' + version + '.py',
                 'grpo31_TRAIN7_action_journal_' + role + '_resume_20261009_v5.py', seams)
    fork('grpo31-TRAIN7-action-journal-site-v2/sitecustomize.py',
         'grpo31-TRAIN7-action-journal-site-v5/sitecustomize.py', [
             ('action_journal_install_resume_20261009_v2', 'action_journal_install_resume_20261009_v5')])


if __name__ == '__main__': main()
