"""Profile-matched sampling: pick tasks whose statement-length, patch-size, patch-file, required-test
and kind mixes track the training-pool profile, under per-repo caps.

Greedy: each step adds the candidate that most reduces the summed L1 gap between the selected
marginals and the target marginals; ties broken by a seeded shuffle.
"""
from __future__ import annotations

import random
from collections import Counter

from metrics import FILE_EDGES, LINE_EDGES, TEST_EDGES, WORD_EDGES, bucket

AXES = (
    ('words', lambda m: bucket(m['statement_words'], WORD_EDGES), 'statement_words_buckets', 1.0),
    ('lines', lambda m: bucket(m['patch_lines'], LINE_EDGES), 'patch_lines_buckets', 1.0),
    ('kind', lambda m: m['kind'], 'kind', 1.0),
    ('files', lambda m: bucket(m['patch_files'], FILE_EDGES), 'patch_files_buckets', 0.5),
    ('tests', lambda m: bucket(m['required_tests'], TEST_EDGES), 'required_tests_buckets', 0.5),
)


def eligible(task: dict, train_summary: dict) -> str | None:
    m = task['metrics']
    if m['required_tests'] < 1:
        return 'no_required_test_functions'
    if m['patch_lines'] > train_summary['patch_lines']['max'] or m['patch_files'] > train_summary['patch_files']['max']:
        return 'patch_larger_than_training_max'
    if m['test_files'] > 5:
        return 'too_many_test_files'
    if m['statement_words'] > train_summary['statement_words']['max']:
        return 'statement_longer_than_training_max'
    return None


def matched_sample(cands: list[dict], n: int, summary: dict, per_repo_cap: dict | int, seed: int = 0,
                   fixed: list[dict] = ()) -> list[dict]:
    rng = random.Random(seed)
    pool = list(cands)
    rng.shuffle(pool)
    keys = [{name: fn(t['metrics']) for name, fn, _, _ in AXES} for t in pool]
    targets = {name: summary[skey] for name, _, skey, _ in AXES}
    counts = {name: Counter() for name, _, _, _ in AXES}
    repo_counts = Counter()
    chosen, used = list(fixed), set()
    for t in fixed:
        for name, fn, _, _ in AXES:
            counts[name][fn(t['metrics'])] += 1
        repo_counts[t['repo']] += 1

    def cap(repo):
        return per_repo_cap if isinstance(per_repo_cap, int) else per_repo_cap.get(repo, per_repo_cap.get('*', 0))

    def gap(extra_keys, size):
        total = 0.0
        for name, _, _, weight in AXES:
            c = counts[name].copy()
            if extra_keys is not None:
                c[extra_keys[name]] += 1
            labels = set(targets[name]) | set(c)
            total += weight * sum(abs(c[l] / size - targets[name].get(l, 0.0)) for l in labels)
        return total

    while len(chosen) < n:
        best, best_gap = None, None
        for i, t in enumerate(pool):
            if i in used or repo_counts[t['repo']] >= cap(t['repo']):
                continue
            g = gap(keys[i], len(chosen) + 1)
            if best_gap is None or g < best_gap - 1e-12:
                best, best_gap = i, g
        if best is None:
            break
        used.add(best)
        chosen.append(pool[best])
        repo_counts[pool[best]['repo']] += 1
        for name in counts:
            counts[name][keys[best][name]] += 1
    return chosen
