"""Step 4: admission decisions from grading runs.

Admit a staged task only if the reference patch resolves and the no-op control does not, in every
grading run that covered it (later runs add stability evidence; any reference failure discards).
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def classify_failure(log: str, row: dict) -> str:
    if row.get('error') and 'apply' in str(row.get('error')).lower():
        return 'reference_patch_does_not_apply'
    if str(row.get('error') or '').startswith('Required test node did not pass') and row.get('test_exit_code') == 0:
        return 'grader_required_test_name_not_matched'
    if row.get('missing_dependencies'):
        return 'missing_dependency'
    if 'async def functions are not natively supported' in log or 'coroutine' in log and 'was never awaited' in log:
        return 'async_tests_need_repo_pytest_config'
    if re.search(r'ERROR collecting|ImportError|SyntaxError', log):
        return 'collection_error_in_scoring_env'
    if re.search(r'No passing tests|no tests ran', log, re.I):
        return 'no_tests_collected'
    if row.get('error'):
        return 'verifier_error'
    return 'reference_fails_tests_in_scoring_env'


def first_failure(log: str) -> str | None:
    for line in log.splitlines():
        if line.startswith(('FAILED ', 'ERROR ')) or 'ModuleNotFoundError' in line:
            return line[:240]
    return None


def collect(grading_root: Path, runs: list[str] | None = None) -> dict[str, dict]:
    """instance_id -> {'reference': [rows], 'noop': [rows]} across the given runs (default: all)."""
    out: dict[str, dict] = {}
    for summary in sorted(grading_root.glob('*/summary.json')):
        run = summary.parent.name
        if runs is not None and run not in runs:
            continue
        for row in json.loads(summary.read_text()):
            log_path = summary.parent / 'test_output' / row['mode'] / f"{row['instance_id']}.log"
            log = log_path.read_text(errors='replace') if log_path.exists() else ''
            row = dict(row, run=run)
            if row['mode'] == 'reference' and not row.get('resolved'):
                row['failure_class'] = classify_failure(log, row)
                row['first_failure'] = first_failure(log)
            out.setdefault(row['instance_id'], {}).setdefault(row['mode'], []).append(row)
    return out


def decide(entry: dict) -> tuple[bool, str | None]:
    refs, noops = entry.get('reference', []), entry.get('noop', [])
    if not refs or not noops:
        return False, 'not_graded'
    failed = [r for r in refs if not r.get('resolved')]
    if failed:
        return False, failed[0]['failure_class']
    if any(r.get('resolved') for r in noops):
        return False, 'noop_control_resolves'
    return True, None
