"""Task rows for external OPD tasks, in the 8-field format of data/tasks.jsonl.

Reads a ranked candidate list (opd_tasks_20261125/candidates.jsonl format) and the pinned dataset shards,
and appends to OUT/tasks.jsonl (grader-only: holds reference and test patches) and
OUT/grader/tests.jsonl (dataset FAIL_TO_PASS / PASS_TO_PASS lists, grader-only). Rows already present
are kept as they are.

    uv run --no-project --with pandas --with pyarrow python benchmarks/opd/task_env/build_rows.py \
        --candidates /alex/gemma_swe_artifacts/opd_tasks_20261125/candidates.jsonl \
        --out /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks
"""
import argparse
import glob
import json
from pathlib import Path
import re

SHARDS = Path('/alex/gemma_swe_artifacts/external_eval_20261123/sources')
PRS = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/work/gh_prs')
# Same rule as the external-eval builder (catalog.DOC_PATH): training patches carry code only.
DOC_PATH = re.compile(r'(^|/)(docs?|changelog\.d|changes|news|\.github)/|(^|/)(CHANGELOG|CHANGES|HISTORY|NEWS|'
                      r'AUTHORS|CONTRIBUTORS|README)[^/]*$|\.(md|rst|txt)$', re.I)
FILES = {'nebius/SWE-rebench': 'nebius__SWE-rebench@*/data/test-*.parquet',
         'nebius/SWE-rebench-leaderboard': 'nebius__SWE-rebench-leaderboard@*/data/20*.parquet',
         'nebius/SWE-rebench-V2': 'nebius__SWE-rebench-V2@*/data/*.parquet',
         'SWE-Gym/SWE-Gym': 'SWE-Gym__*/data/*.parquet'}


def as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        try:
            return list(json.loads(value))
        except ValueError:
            return [value]
    return list(value)


def code_patch(patch):
    """Drop docs/changelog sections of a git diff; returns (patch, dropped paths)."""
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
    kept = [text for path, text in sections if not (path and DOC_PATH.search(path))]
    return ''.join(kept), [path for path, _ in sections if path and DOC_PATH.search(path)]


def sources(candidate):
    """[(dataset, source instance id)], the dataset whose image the candidate uses first."""
    pairs = [(s.split(':')[0].split('@')[0], s.rsplit(':', 1)[1]) for s in candidate['source']]
    v2 = 'swerebenchv2/' in candidate['image']
    return sorted(pairs, key=lambda pair: (pair[0] == 'nebius/SWE-rebench-V2') != v2)


def statement(candidate, rows):
    if candidate.get('statement_source') == 'dataset_pr_description':
        for row in rows:
            if row.get('pr_description'):
                return row['pr_description'].strip()
    path = PRS / candidate['repo'].replace('/', '__') / f"{candidate['pr_number']}.json"
    if path.exists():
        pr = json.loads(path.read_text())
        if pr.get('title') and not pr.get('error'):
            body = (pr.get('body') or '').strip()
            return f"{pr['title'].strip()}\n\n{body}" if body else pr['title'].strip()
    return None


def source_rows(wanted):
    """{(dataset, source instance id): row} for the wanted pairs."""
    import pandas as pd
    found = {}
    for dataset, pattern in FILES.items():
        ids = {i for d, i in wanted if d == dataset}
        if not ids:
            continue
        for path in sorted(glob.glob(str(SHARDS / pattern))):
            frame = pd.read_parquet(path)
            for row in frame[frame.instance_id.isin(ids)].to_dict('records'):
                found.setdefault((dataset, row['instance_id']), row)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (args.out / 'grader').mkdir(parents=True, exist_ok=True)
    tasks, tests = args.out / 'tasks.jsonl', args.out / 'grader/tests.jsonl'
    done = {json.loads(line)['instance_id'] for line in tasks.read_text().splitlines()} if tasks.exists() else set()
    candidates = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    todo = [c for c in candidates if c['task_id'] not in done]
    rows = source_rows({pair for c in todo for pair in sources(c)})
    missing = []
    with tasks.open('a') as task_stream, tests.open('a') as test_stream:
        for c in todo:
            found = [(pair, rows[pair]) for pair in sources(c) if pair in rows]
            text = statement(c, [row for _, row in found])
            if not found or not text:
                missing.append(c['task_id'])
                continue
            (dataset, source_id), row = found[0]
            patch, dropped = code_patch(row['patch'])
            task_stream.write(json.dumps(dict(
                instance_id=c['task_id'], repo=c['repo'], base_commit=c['base_commit'], patch=patch,
                test_patch=row['test_patch'], problem_statement=text, hints_text='',
                created_at=str(row['created_at']))) + '\n')
            test_stream.write(json.dumps(dict(
                instance_id=c['task_id'], dataset=dataset, source_instance_id=source_id,
                FAIL_TO_PASS=as_list(row['FAIL_TO_PASS']), PASS_TO_PASS=as_list(row['PASS_TO_PASS']),
                dropped_doc_files=dropped)) + '\n')
    print(json.dumps(dict(candidates=len(candidates), already=len(done), written=len(todo) - len(missing),
                          missing=missing)))


if __name__ == '__main__':
    main()
