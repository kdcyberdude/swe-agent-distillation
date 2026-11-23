"""Fetch PR title/body/timestamps (GitHub API through `gh`) for catalog candidates of chosen repos.

The training pool's problem statements are "PR title\\n\\nPR body", so candidates get the same shape.

python3 benchmarks/external_eval/fetch_prs.py --root /alex/gemma_swe_artifacts/external_eval_20261123 \
  --repos marshmallow-code/marshmallow hynek/structlog
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def pr_number(instance_id: str) -> int:
    return int(re.search(r'-(\d+)(?:_\w+)?$', instance_id).group(1))


def fetch(repo: str, number: int, dest: Path):
    if dest.exists():
        return 'cached'
    res = subprocess.run(['gh', 'api', f'repos/{repo}/pulls/{number}'], capture_output=True, text=True)
    if res.returncode != 0:
        dest.write_text(json.dumps(dict(error=res.stderr.strip()[:500])) + '\n')
        return 'error'
    d = json.loads(res.stdout)
    keep = {k: d.get(k) for k in ('number', 'title', 'body', 'created_at', 'merged_at', 'html_url', 'state')}
    keep['merge_commit_sha'] = d.get('merge_commit_sha')
    keep['base_sha'] = (d.get('base') or {}).get('sha')
    keep['labels'] = [l['name'] for l in d.get('labels') or []]
    dest.write_text(json.dumps(keep) + '\n')
    return 'ok'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repos', nargs='+', required=True)
    args = parser.parse_args()
    out = args.root / 'work' / 'prs'
    jobs = []
    for line in (args.root / 'work' / 'catalog.jsonl').open():
        r = json.loads(line)
        if r['repo'] in args.repos:
            d = out / r['repo'].replace('/', '__')
            d.mkdir(parents=True, exist_ok=True)
            jobs.append((r['repo'], pr_number(r['instance_id']), d / f"{pr_number(r['instance_id'])}.json"))
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda j: fetch(*j), jobs))
    print({k: results.count(k) for k in set(results)}, len(jobs))


if __name__ == '__main__':
    main()
