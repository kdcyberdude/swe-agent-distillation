"""Step 2b: merge pinned public SWE datasets into one Python candidate catalog with shape metrics.

The catalog keeps patches (needed later for admission) and lives only under the artifacts
work directory, never in an agent-visible location.

work/venv/bin/python benchmarks/external_eval/catalog.py --root /alex/gemma_swe_artifacts/external_eval_20261123
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from metrics import patch_stats, required_test_functions

EXCLUDED_ORGS = {'fastapi', 'tiangolo', 'textualize', 'encode', 'pydantic', 'urllib3', 'psf', 'kludex'}
EXCLUDED_NAME_PARTS = ('fastapi', 'starlette', 'pydantic', 'httpx', 'urllib3', 'httpcore', 'textual',
                       'sqlmodel', 'typer')
EXCLUDED_NAME_PREFIXES = ('requests', 'rich')
DOC_PATH = re.compile(r'(^|/)(docs?|changelog\.d|changes|news|\.github)/|(^|/)(CHANGELOG|CHANGES|HISTORY|NEWS|'
                      r'AUTHORS|CONTRIBUTORS|README)[^/]*$|\.(md|rst|txt)$', re.I)
TEST_PATH = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')


def excluded_repo(repo: str) -> str | None:
    org, _, name = repo.lower().partition('/')
    if org in EXCLUDED_ORGS:
        return f'excluded_org:{org}'
    if any(p in name for p in EXCLUDED_NAME_PARTS) or name.startswith(EXCLUDED_NAME_PREFIXES):
        return f'excluded_relative:{name}'
    return None


def split_diff(patch: str) -> list[tuple[str, str]]:
    """[(path, section_text)] for a git-style unified diff."""
    sections, current, path = [], [], None
    for line in patch.splitlines(keepends=True):
        if line.startswith('diff --git '):
            if current:
                sections.append((path, ''.join(current)))
            current, path = [line], line.split(' b/', 1)[-1].strip()
        else:
            current.append(line)
    if current:
        sections.append((path, ''.join(current)))
    return sections


def to_task_patch(patch: str) -> tuple[str, list[str]]:
    """Training-pool patches carry only code; drop docs/changelog sections (recorded)."""
    kept, dropped = [], []
    for path, text in split_diff(patch):
        if path and DOC_PATH.search(path):
            dropped.append(path)
        else:
            kept.append(text)
    return ''.join(kept), dropped


def load_sources(root: Path) -> pd.DataFrame:
    src = root / 'sources'
    frames = []
    v2 = next(src.glob('nebius__SWE-rebench-V2@*'))
    df = pd.read_parquet(next(v2.glob('data/*.parquet')))
    df = df[df.language == 'python'].copy()
    df['source'] = 'nebius/SWE-rebench-V2@' + v2.name.split('@')[1]
    frames.append(df)
    v1 = next(src.glob('nebius__SWE-rebench@*'))
    for f in sorted(v1.glob('data/*.parquet')):
        d = pd.read_parquet(f)
        d['source'] = f'nebius/SWE-rebench@{v1.name.split("@")[1]}:{f.stem.split("-")[0]}'
        frames.append(d)
    lb = next(src.glob('nebius__SWE-rebench-leaderboard@*'))
    for f in sorted(lb.glob('data/20*.parquet')):
        d = pd.read_parquet(f)
        d['source'] = f'nebius/SWE-rebench-leaderboard@{lb.name.split("@")[1]}:{f.stem.split("-")[0]}'
        frames.append(d)
    ex = next(src.glob('nebius__SWE-bench-extra@*'))
    d = pd.read_parquet(next(ex.glob('data/*.parquet')))
    d['source'] = 'nebius/SWE-bench-extra@' + ex.name.split('@')[1]
    frames.append(d)
    cols = ['instance_id', 'repo', 'base_commit', 'created_at', 'patch', 'test_patch', 'problem_statement',
            'FAIL_TO_PASS', 'PASS_TO_PASS', 'source', 'pr_description', 'meta', 'install_config', 'license',
            'license_name']
    out = pd.concat([f.reindex(columns=cols) for f in frames], ignore_index=True)
    return out


def as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        try:
            return list(json.loads(value))
        except Exception:
            return [value]
    try:
        return list(value)
    except TypeError:
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    work = args.root / 'work'
    exposure = json.loads((work / 'sft_exposure.json').read_text())
    sft_repos = {r.lower() for r in exposure['repos']}
    sft_ids = set(exposure['instance_ids'])
    df = load_sources(args.root)
    rows, reasons, seen = [], Counter(), {}
    for r in df.itertuples(index=False):
        key = r.instance_id
        why = excluded_repo(r.repo)
        if why is None and r.repo.lower() in sft_repos:
            why = 'sft_exposed_repo'
        if why is None and key in sft_ids:
            why = 'sft_exposed_task'
        f2p = as_list(r.FAIL_TO_PASS)
        if why is None and not f2p:
            why = 'no_fail_to_pass'
        if why is None and not isinstance(r.test_patch, str) or (why is None and not r.test_patch.strip()):
            why = 'no_test_patch'
        if why is None:
            test_paths = [p for p, _ in split_diff(r.test_patch)]
            code_patch, dropped = to_task_patch(r.patch)
            code_paths = [p for p, _ in split_diff(code_patch)]
            if any(TEST_PATH.search(p or '') for p in code_paths):
                why = 'reference_touches_tests'
            elif not code_paths:
                why = 'docs_only_patch'
            elif not all((p or '').endswith('.py') for p in code_paths):
                why = 'non_python_code_change'
            elif not any((p or '').endswith('.py') and TEST_PATH.search(p) for p in test_paths):
                why = 'test_patch_has_no_python_tests'
        if why:
            reasons[why.split(':')[0]] += 1
            continue
        pr_desc = r.pr_description if isinstance(r.pr_description, str) else None
        if key in seen:
            prev = rows[seen[key]]
            prev['sources'].append(r.source)
            if pr_desc and not prev['pr_description']:
                prev['pr_description'] = pr_desc
            continue
        stats = patch_stats(code_patch)
        meta = r.meta if isinstance(r.meta, dict) else {}
        llm = meta.get('llm_metadata') or {}
        ic = r.install_config if isinstance(r.install_config, dict) else {}
        seen[key] = len(rows)
        rows.append(dict(
            instance_id=key, repo=r.repo, base_commit=r.base_commit, created_at=str(r.created_at),
            sources=[r.source], pr_description=pr_desc, issue_statement=r.problem_statement,
            patch=code_patch, dropped_doc_files=dropped, test_patch=r.test_patch,
            FAIL_TO_PASS=f2p, PASS_TO_PASS=as_list(r.PASS_TO_PASS),
            patch_files=stats['files'], patch_lines=stats['lines'],
            required_tests=len(required_test_functions(r.test_patch)),
            test_files=len([p for p, _ in split_diff(r.test_patch)]),
            difficulty=llm.get('difficulty'), pr_categories=as_list(llm.get('pr_categories')),
            python_image=ic.get('base_image_name') or ic.get('python'),
            install=[str(x) for x in as_list(ic.get('install'))] + [str(x) for x in as_list(ic.get('pre_install'))],
            pip_packages=[str(x) for x in as_list(ic.get('pip_packages'))],
            license=r.license if isinstance(r.license, str) else r.license_name if isinstance(r.license_name, str) else None,
        ))
    with (work / 'catalog.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + '\n')
    repos = Counter(r['repo'] for r in rows)
    summary = dict(input_rows=len(df), candidates=len(rows), repos=len(repos), discarded=dict(reasons))
    (work / 'catalog_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
