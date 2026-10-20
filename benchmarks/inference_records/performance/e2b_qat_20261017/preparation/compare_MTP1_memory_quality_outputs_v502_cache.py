"""Compare complete retained outputs without selecting examples from their grades."""
import collections
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'MTP1_quality_mem96_goal45_v502_cache'
COUNTS = dict(gsm8k=1319, humaneval=164, retrieval=18)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def outputs(prep):
    spec = read(HERE / prep / 'run_spec.json')
    paths = list(Path(spec['records']).glob('*/functional/outputs.jsonl'))
    assert len(paths) == 1, paths
    return paths[0]


def rows(path):
    values = [json.loads(line) for line in path.read_text().splitlines()]
    result = {(r['dataset'], r['index']): r for r in values}
    assert len(result) == len(values) == 1501
    assert dict(collections.Counter(r['dataset'] for r in values)) == COUNTS
    assert all(type(r['passed']) is bool for r in values)
    return result


def compare(left, right):
    assert left.keys() == right.keys()
    result = {}
    for dataset in COUNTS:
        changed, prefix_lengths, gained, lost = [], [], 0, 0
        by_rank = collections.Counter()
        for key in sorted(k for k in left if k[0] == dataset):
            a, b = left[key], right[key]
            for field in ('rank', 'model', 'prompt_token_ids', 'request', 'checkpoint_sha256'):
                assert a[field] == b[field], (key, field)
            x, y = a['reply']['choices'][0]['token_ids'], b['reply']['choices'][0]['token_ids']
            if x != y:
                changed.append(key)
                prefix_lengths.append(next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))))
                by_rank[a['rank']] += 1
            gained += b['passed'] and not a['passed']
            lost += a['passed'] and not b['passed']
        result[dataset] = dict(total=COUNTS[dataset], token_changed=len(changed),
            changed_by_rank=dict(by_rank), gained=gained, lost=lost,
            equal_prefix_tokens_median=statistics.median(prefix_lengths) if prefix_lengths else None)
    return result


def main():
    paths = {name: outputs(prep) for name, prep in [
        ('native_old', 'quality_native_AA_energy_goal45_v502_cache'),
        ('native_fresh', 'quality_native_AA_energy_mem96_goal45_v502_cache'),
        ('MTP1_mem97', 'quality_MTP1_energy_goal45_v502_cache'),
        ('MTP1_mem96', 'quality_MTP1_energy_mem96_goal45_v502_cache')]}
    data = {name: rows(path) for name, path in paths.items()}
    pairs = [('native_old', 'native_fresh'), ('MTP1_mem97', 'MTP1_mem96'),
             ('native_fresh', 'MTP1_mem96')]
    comparisons = {a + '_to_' + b: compare(data[a], data[b]) for a, b in pairs}
    report = dict(passed=True, complete_items_per_run=1501,
        all_requests_prompts_ranks_checkpoints_identical=True,
        files={name: dict(path=str(path), sha256=sha(path)) for name, path in paths.items()},
        comparisons=comparisons, source_sha256=sha(Path(__file__)),
        independent_full_CPU_audits_pending=True,
        scope='Descriptive complete-output comparison only. No new generation, selective example '
              'selection, regrading, retry, reference replacement or quality promotion. Different '
              'independent serving launches and dynamic batches prevent causal attribution to the '
              'memory fraction alone. Existing head-operation evidence does not identify the first '
              'divergent MTP1 tensor or establish a deployable precision fix.')
    with (PLAN / 'complete_output_comparison.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, comparisons=comparisons)))


if __name__ == '__main__':
    main()
