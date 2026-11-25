"""Task rows for external OPD tasks, in the 8-field format of data/tasks.jsonl.

Reads a ranked candidate list (opd_tasks_20261125/candidates.jsonl format) and the pinned dataset shards,
and appends to OUT/tasks.jsonl (grader-only: holds reference and test patches) and
OUT/grader/tests.jsonl (dataset FAIL_TO_PASS / PASS_TO_PASS lists, grader-only). Rows already present
are kept as they are.

    uv run --no-project --with pandas --with pyarrow python benchmarks/opd/task_env/build_rows.py \
        --candidates /alex/gemma_swe_artifacts/opd_tasks_20261125/candidates.jsonl \
        --out /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks
    uv run --no-project --with polars --with pandas --with pyarrow python benchmarks/opd/task_env/build_rows.py \
        --dataset-grader --out /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks   # grader/dataset.jsonl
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


ISSUE_PREFIX = re.compile(r'^##\d+\s+')
V2_PRS = [Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/gh_prs'), PRS]


def v2_statement(row):
    """select_v2.statement: dataset PR description, else the GitHub PR, else the dataset issue text."""
    if row.get('pr_description'):
        return row['pr_description'].strip()
    for directory in V2_PRS:
        path = directory / row['repo'].replace('/', '__') / f"{row['pr_number']}.json"
        if path.exists():
            pr = json.loads(path.read_text())
            if pr.get('title') and not pr.get('error'):
                body = (pr.get('body') or '').strip()
                return f"{pr['title'].strip()}\n\n{body}" if body else pr['title'].strip()
            break
    return ISSUE_PREFIX.sub('', (row.get('issue') or '').strip())


def build_v2(candidates, pool, tasks, tests, done):
    """v2 candidates (env_recipe field): rows from the v2 grader-side pool; pool tasks are skipped."""
    todo = {(c['repo'], int(c['pr_number'])): c for c in candidates
            if c['task_id'] not in done and c.get('source') != 'training_pool'}
    found = {}
    with pool.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['repo'], int(row['pr_number']))
            if key in todo and key not in found:
                found[key] = row
    wanted = {(p['dataset'], p['source_instance_id']) for row in found.values() for p in row['provenance']
              if p['dataset'] != 'GAIR/OpenSWE'}
    shards = source_rows(wanted)
    written, missing = 0, []
    with tasks.open('a') as task_stream, tests.open('a') as test_stream:
        for key, c in todo.items():
            row = found.get(key)
            if row is None:
                missing.append(c['task_id'])
                continue
            lists = next((shards[(p['dataset'], p['source_instance_id'])] for p in row['provenance']
                          if (p['dataset'], p['source_instance_id']) in shards), None)
            task_stream.write(json.dumps(dict(
                instance_id=c['task_id'], repo=c['repo'], base_commit=c['base_commit'], patch=row['patch'],
                test_patch=row['test_patch'], problem_statement=v2_statement(row), hints_text='',
                created_at=str(row.get('created_at') or ''))) + '\n')
            test_stream.write(json.dumps(dict(
                instance_id=c['task_id'], dataset=row['src'], source_instance_id=row['instance_id'],
                FAIL_TO_PASS=as_list(lists['FAIL_TO_PASS']) if lists is not None else [],
                PASS_TO_PASS=as_list(lists['PASS_TO_PASS']) if lists is not None else [],
                dropped_doc_files=as_list(row.get('dropped_doc_files')))) + '\n')
            written += 1
    print(json.dumps(dict(candidates=len(candidates), already=len(done), written=written, missing=missing)))


OPENSWE = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/download/openswe/openswe_oss.jsonl')
# SWE-Gym's harness constants (SWE-Gym/SWE-Bench-Fork swebench/harness/constants.py): test_cmd per repository.
GYM_TEST_CMD = {'getmoto/moto': 'pytest -n0 -rA', 'conan-io/conan': 'pytest -n0 -rA', 'dask/dask': 'pytest -n0 -rA  --color=no',
                'Project-MONAI/MONAI': 'pytest -rA ', 'iterative/dvc': 'pytest -rA', 'bokeh/bokeh': 'pytest -rA -n0',
                'modin-project/modin': 'pytest -n0 -rA', 'pydantic/pydantic':
                'pytest -rA --tb=short -vv -o console_output_style=classic --no-header',
                'pandas-dev/pandas': 'pytest -rA --tb=long', 'facebookresearch/hydra': 'pytest -rA --tb=long'}
GYM_EVAL_COMMANDS = {'conan-io/conan': ['export PYTHONPATH=${PYTHONPATH:-}:$(pwd)']}


def read_parquet(path):
    try:  # Some shards (V2, leaderboard) fail in pyarrow ("Repetition level histogram size mismatch").
        import polars
        return polars.read_parquet(path).to_pandas()
    except ImportError:
        import pandas as pd
        return pd.read_parquet(path)


def dataset_rows(tests, out):
    """OUT/grader/dataset.jsonl (grader-only): each task's official test procedure, for the dataset-grader path
    of entry.py validate. SWE-rebench v1/leaderboard: install_config.test_cmd + test files (SWE-bench-fork);
    V2: install_config.test_cmd list in the repository (SWE-rebench-V2 scripts/eval.py); SWE-Gym: the fork's
    per-repository test_cmd; OpenSWE: the row's eval_script. Gold patches are not copied here."""
    done = {json.loads(line)['instance_id'] for line in out.read_text().splitlines()} if out.exists() else set()
    wanted = {}
    for line in tests.read_text().splitlines():
        row = json.loads(line)
        if row['instance_id'] not in done and row['instance_id'] not in wanted:
            wanted[row['instance_id']] = (row['dataset'], row['source_instance_id'])
    found = {}
    by_source = {}
    for task, pair in wanted.items():
        by_source.setdefault(pair, []).append(task)
    openswe = {i for d, i in by_source if d == 'GAIR/OpenSWE'}
    if openswe:
        with OPENSWE.open() as stream:  # 3 GB: only matching lines are parsed.
            for line in stream:
                match = re.search(r'"instance_id": "([^"]+)"', line[:300])
                if match and match.group(1) in openswe:
                    row = json.loads(line)
                    found[('GAIR/OpenSWE', row['instance_id'])] = dict(kind='openswe', eval_script=row['eval_script'])
    for dataset, pattern in FILES.items():
        ids = {i for d, i in by_source if d == dataset}
        for path in sorted(glob.glob(str(SHARDS / pattern))) if ids else ():
            frame = read_parquet(path)
            for row in frame[frame.instance_id.isin(ids)].to_dict('records'):
                if dataset == 'SWE-Gym/SWE-Gym':
                    if row['repo'] in GYM_TEST_CMD:
                        found[(dataset, row['instance_id'])] = dict(
                            kind='swebench', test_cmd=GYM_TEST_CMD[row['repo']], log_parser='parse_log_pytest',
                            eval_commands=GYM_EVAL_COMMANDS.get(row['repo'], []))
                    continue
                config = row['install_config']
                config = json.loads(config) if isinstance(config, str) else dict(config)
                command = config.get('test_cmd')
                if dataset == 'nebius/SWE-rebench-V2':
                    found[(dataset, row['instance_id'])] = dict(
                        kind='v2', test_cmd=as_list(command), log_parser=config.get('log_parser'))
                else:
                    found[(dataset, row['instance_id'])] = dict(
                        kind='swebench', test_cmd=' '.join(command) if isinstance(command, (list, tuple)) else command,
                        log_parser=config.get('log_parser'), eval_commands=as_list(config.get('eval_commands')))
    written = 0
    with out.open('a') as stream:
        for task, pair in wanted.items():
            if pair in found:
                stream.write(json.dumps(dict(found[pair], instance_id=task, dataset=pair[0],
                                             source_instance_id=pair[1])) + '\n')
                written += 1
    print(json.dumps(dict(wanted=len(wanted), written=written)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pool', type=Path, help='v2 grader-side pool (v2/work/pool.jsonl) for v2 candidates')
    parser.add_argument('--dataset-grader', action='store_true',
                        help='only append OUT/grader/dataset.jsonl (official test procedures) for OUT/grader/tests.jsonl')
    args = parser.parse_args()
    (args.out / 'grader').mkdir(parents=True, exist_ok=True)
    if args.dataset_grader:
        return dataset_rows(args.out / 'grader/tests.jsonl', args.out / 'grader/dataset.jsonl')
    if not args.candidates:
        parser.error('--candidates is required')
    tasks, tests = args.out / 'tasks.jsonl', args.out / 'grader/tests.jsonl'
    done = {json.loads(line)['instance_id'] for line in tasks.read_text().splitlines()} if tasks.exists() else set()
    candidates = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    if args.pool:
        return build_v2(candidates, args.pool, tasks, tests, done)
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
