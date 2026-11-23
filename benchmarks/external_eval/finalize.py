"""Step 5: choose the profile-matched admitted set and write the release directory.

<root>/tasks.jsonl, snapshots/, ids.json, admission.json, profile.json (training, from step 1),
profile_comparison.json. README.md is written by hand from these files.

work/venv/bin/python benchmarks/external_eval/finalize.py --root /alex/gemma_swe_artifacts/external_eval_20261123 --n 80 --cap 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from admit import collect, decide
from metrics import summarize
from select_tasks import matched_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--n', type=int, default=80)
    parser.add_argument('--cap', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261123)
    parser.add_argument('--image', default='gemma-swe-external-eval:20261123')
    parser.add_argument('--runs', nargs='+', help='grading runs made with the final image (default: all)')
    args = parser.parse_args()
    root, stage = args.root, args.root / 'stage'
    tasks = {json.loads(l)['instance_id']: json.loads(l) for l in (stage / 'tasks.jsonl').open()}
    meta = {json.loads(l)['instance_id']: json.loads(l) for l in (stage / 'meta.jsonl').open()}
    graded = collect(root / 'grading', args.runs)
    history = collect(root / 'grading')
    # Tasks never re-graded with the final image keep their earlier (earlier-image) discard reason.
    decisions = {i: decide(graded[i]) if i in graded else (False, decide(history.get(i, {}))[1] or 'not_regraded')
                 for i in tasks}
    audit = json.loads((stage / 'snapshot_audit.json').read_text())['problems']
    for i, issues in audit.items():
        if decisions.get(i, (False,))[0]:
            decisions[i] = (False, 'snapshot_history_contains_fix_content' if any('fix_blob' in x for x in issues)
                            else 'snapshot_audit_failed')
    admitted = [i for i, (ok, _) in decisions.items() if ok]
    profile = json.loads((root / 'profile.json').read_text())
    train = profile['summary']
    pool = [dict(meta[i], repo=meta[i]['repo']) for i in admitted]
    chosen = matched_sample(pool, args.n, train, args.cap, seed=args.seed)
    chosen_ids = sorted(t['instance_id'] for t in chosen)

    (root / 'snapshots').mkdir(exist_ok=True)
    for old in (root / 'snapshots').glob('*.tgz'):
        if old.stem not in chosen_ids:
            old.unlink()
    with (root / 'tasks.jsonl').open('w') as f:
        for i in chosen_ids:
            f.write(json.dumps(tasks[i]) + '\n')
            dest = root / 'snapshots' / f'{i}.tgz'
            if not dest.exists():
                os.link(stage / 'snapshots' / f'{i}.tgz', dest)
    (root / 'ids.json').write_text(json.dumps(chosen_ids, indent=1) + '\n')

    def rows(i):
        g = history.get(i, {})
        strip = lambda r: {k: r.get(k) for k in ('run', 'resolved', 'test_exit_code', 'error', 'missing_dependencies',
                                                  'failure_class', 'first_failure', 'seconds') if r.get(k) is not None}
        return dict(reference=[strip(r) for r in g.get('reference', [])], noop=[strip(r) for r in g.get('noop', [])])

    build = json.loads((root / 'image' / 'build.json').read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    admission = dict(
        rule='admit iff reference patch resolves and no-op control patch does not, in every final-image grading run '
             '(official swegemma verify_task, subprocess sandbox, docker network train-blackhole, no outside access)',
        image=dict(tag=build['tag'], image_id=build['image_id'], base_image=build['base_image'],
                   base_image_id=build['base_image_id'], added_packages=(build.get('installed') or {}).get('added')),
        final_image_runs=args.runs,
        noop_control='patch adding one untracked NOOP_CONTROL.txt (the official scorer marks an empty prediction '
                     'unresolved without running tests; the control runs them)',
        catalog=json.loads((root / 'work' / 'catalog_summary.json').read_text()),
        sources=json.loads((root / 'sources' / 'sources.json').read_text()),
        counts=dict(staged=len(tasks), admitted=len(admitted), selected=len(chosen_ids),
                    discarded=dict(Counter(r for ok, r in decisions.values() if not ok)),
                    admitted_by_repo=dict(Counter(meta[i]['repo'] for i in admitted).most_common()),
                    selected_by_repo=dict(Counter(meta[i]['repo'] for i in chosen_ids).most_common())),
        tasks={i: dict(selected=i in chosen_ids, admitted=decisions[i][0], discard_reason=decisions[i][1],
                       batch=meta[i]['batch'], repo=meta[i]['repo'], metrics=meta[i]['metrics'],
                       provenance=meta[i]['provenance'], snapshot=meta[i]['snapshot'],
                       snapshot_sha256=sha(stage / 'snapshots' / f'{i}.tgz'), **rows(i))
               for i in sorted(tasks)},
    )
    (root / 'admission.json').write_text(json.dumps(admission, indent=1) + '\n')

    from metrics import task_metrics
    ext_rows = [task_metrics(tasks[i]) for i in chosen_ids]
    adm_rows = [task_metrics(tasks[i]) for i in admitted]
    comparison = dict(training=train, external_selected=summarize(ext_rows), external_admitted_pool=summarize(adm_rows),
                      note='Same metric code (metrics.py) for both sides; patch metrics read from task records only.')
    (root / 'profile_comparison.json').write_text(json.dumps(comparison, indent=1) + '\n')
    print(json.dumps(admission['counts'], indent=1))
    for key in ('thin_fraction', 'kind', 'statement_words', 'patch_lines', 'patch_files', 'required_tests'):
        print(key, '\n  train', train[key], '\n  ext  ', comparison['external_selected'][key])


if __name__ == '__main__':
    main()
