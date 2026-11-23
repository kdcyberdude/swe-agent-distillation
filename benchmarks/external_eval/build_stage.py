"""Step 3c: sample candidates for a batch and materialize them in the staging area.

Staging (admission input, never mounted into an acting model's sandbox):
  stage/tasks.jsonl         official task fields (reference + test patch kept only here, as in data/tasks.jsonl)
  stage/snapshots/<id>.tgz  official snapshot layout
  stage/meta.jsonl          metrics + provenance per id
  stage/batches/<name>.json ids of the batch

work/venv/bin/python benchmarks/external_eval/build_stage.py --root /alex/gemma_swe_artifacts/external_eval_20261123 \
  --batch pilot --repos tobymao/sqlglot marshmallow-code/marshmallow hynek/structlog --n 13 --cap 5
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from candidates import load_candidates
from select_tasks import eligible, matched_sample
from snapshots import build_snapshot, ensure_mirror, fetch_missing, has_commit, tree_layout

TASK_FIELDS = ('instance_id', 'repo', 'base_commit', 'patch', 'test_patch', 'problem_statement', 'hints_text',
               'created_at')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--batch', required=True)
    parser.add_argument('--repos', nargs='+', required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--cap', type=int, default=8, help='max new tasks per repo in this batch')
    parser.add_argument('--min-created', default='2019')
    parser.add_argument('--seed', type=int, default=20261123)
    args = parser.parse_args()
    stage = args.root / 'stage'
    (stage / 'snapshots').mkdir(parents=True, exist_ok=True)
    (stage / 'batches').mkdir(exist_ok=True)
    profile = json.loads((args.root / 'profile.json').read_text())['summary']
    existing = set()
    if (stage / 'meta.jsonl').exists():
        existing = {json.loads(l)['instance_id'] for l in (stage / 'meta.jsonl').open()}
    cands = load_candidates(args.root, set(args.repos))
    reasons = Counter()
    pool = []
    for c in cands:
        why = 'already_staged' if c['instance_id'] in existing else eligible(c, profile)
        if why is None and c['created_at'][:4] < args.min_created:
            why = 'older_than_min_created'
        if why:
            reasons[why] += 1
        else:
            pool.append(c)
    picked = matched_sample(pool, args.n, profile, args.cap, seed=args.seed)
    print('eligible', len(pool), 'picked', len(picked), dict(reasons), Counter(t['repo'] for t in picked))
    mirrors = args.root / 'work' / 'mirrors'
    for repo in sorted({t['repo'] for t in picked}):
        ensure_mirror(mirrors, repo)

    def build(t):
        mirror = mirrors / (t['repo'].replace('/', '__') + '.git')
        if not has_commit(mirror, t['base_commit']):
            fetch_missing(mirror, t['repo'], t['base_commit'])
        dest = stage / 'snapshots' / f"{t['instance_id']}.tgz"
        info = build_snapshot(mirror, t['base_commit'], dest) if not dest.exists() else dict(head=t['base_commit'])
        info.update(tree_layout(mirror, t['base_commit']))
        info.pop('top', None)
        return info

    with ThreadPoolExecutor(4) as pool_ex:
        infos = list(pool_ex.map(build, picked))
    with (stage / 'tasks.jsonl').open('a') as tf, (stage / 'meta.jsonl').open('a') as mf:
        for t, info in zip(picked, infos):
            tf.write(json.dumps({k: t[k] for k in TASK_FIELDS}) + '\n')
            mf.write(json.dumps(dict(instance_id=t['instance_id'], repo=t['repo'], batch=args.batch,
                                     metrics=t['metrics'], provenance=t['provenance'], snapshot=info,
                                     FAIL_TO_PASS=t['FAIL_TO_PASS'])) + '\n')
    (stage / 'batches' / f'{args.batch}.json').write_text(json.dumps([t['instance_id'] for t in picked], indent=1) + '\n')
    print('staged', len(picked))


if __name__ == '__main__':
    main()
