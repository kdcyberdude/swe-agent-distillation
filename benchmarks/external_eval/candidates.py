"""Join catalog rows with fetched PR text into candidate task records (official task fields + metrics).

One candidate per (repo, PR); dataset variants of the same PR are merged into its provenance.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from metrics import task_kind, THIN_WORDS

PR_SUFFIX = re.compile(r'-(\d+)(?:_\w+)?$')


def pr_number(instance_id: str) -> int:
    return int(PR_SUFFIX.search(instance_id).group(1))


def statement_from_pr(title: str, body: str | None) -> str:
    title = (title or '').strip()
    body = (body or '').strip()
    return f'{title}\n\n{body}' if body else title


def official_id(repo: str, number: int) -> str:
    """Same shape as the training pool (fastapi_15661): <repo name>_<PR number>."""
    return f"{repo.split('/')[1].lower().replace('-', '_').replace('.', '_')}_{number}"


def load_candidates(root: Path, repos: set[str] | None = None) -> list[dict]:
    work = root / 'work'
    out, seen = [], {}
    for line in (work / 'catalog.jsonl').open():
        r = json.loads(line)
        if repos is not None and r['repo'] not in repos:
            continue
        number = pr_number(r['instance_id'])
        key = (r['repo'], number)
        if key in seen:
            prev = out[seen[key]]
            prev['provenance']['source_instance_ids'].append(r['instance_id'])
            prev['provenance']['sources'].extend(r['sources'])
            continue
        pr_path = work / 'prs' / r['repo'].replace('/', '__') / f'{number}.json'
        pr = json.loads(pr_path.read_text()) if pr_path.exists() else {}
        if pr.get('error') or not pr.get('title'):
            if not r['pr_description']:
                continue
            title, _, body = r['pr_description'].partition('\n')
            pr = dict(title=title, body=body, created_at=r['created_at'], statement_source='dataset_pr_description')
        else:
            pr['statement_source'] = 'github_pr'
        statement = statement_from_pr(pr['title'], pr.get('body'))
        words = len(statement.split())
        seen[key] = len(out)
        out.append(dict(
            instance_id=official_id(r['repo'], number), repo=r['repo'], base_commit=r['base_commit'],
            patch=r['patch'], test_patch=r['test_patch'], problem_statement=statement, hints_text='',
            created_at=pr.get('created_at') or r['created_at'],
            FAIL_TO_PASS=r['FAIL_TO_PASS'], PASS_TO_PASS=r['PASS_TO_PASS'],
            metrics=dict(statement_words=words, thin=words <= THIN_WORDS, kind=task_kind(statement),
                         patch_files=r['patch_files'], patch_lines=r['patch_lines'],
                         required_tests=r['required_tests'], test_files=r['test_files'],
                         dataset_difficulty=r['difficulty'], pr_categories=r['pr_categories']),
            provenance=dict(source_instance_ids=[r['instance_id']], sources=list(r['sources']),
                            pr_url=pr.get('html_url') or f"https://github.com/{r['repo']}/pull/{number}",
                            pr_merged_at=pr.get('merged_at'), statement_source=pr['statement_source'],
                            dropped_doc_files=r['dropped_doc_files'], license=r['license']),
        ))
    return out
