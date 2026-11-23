"""Task-shape metrics shared by the training-pool profile and the external candidates.

Every measurement here reads only task records in memory. Reference and test patches are
counted, never copied to agent-visible locations.
"""
from __future__ import annotations

import re

THIN_WORDS = 25

# The grader's own rule (swegemma.harness.verification._extract_test_functions_from_patch),
# reproduced so that profiling does not need the image.
def required_test_functions(test_patch: str) -> list[str]:
    if not test_patch:
        return []
    added = re.findall(r'^\+\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(', test_patch, re.M)
    if added:
        return list(dict.fromkeys(added))
    removed = set(re.findall(r'^-\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(', test_patch, re.M))
    hunk = re.findall(r'^@@[^@]+@@\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\b', test_patch, re.M)
    context = re.findall(r'^ \s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(', test_patch, re.M)
    cset = set(context)
    combined = list(dict.fromkeys(hunk + context))
    return [f for f in combined if f not in removed and not (
        f not in cset and (any(r.startswith(f) for r in removed)
                           or any(c != f and c.startswith(f) for c in cset)))]


def patch_stats(patch: str) -> dict:
    files, added, removed, py_files = [], 0, 0, 0
    for line in patch.splitlines():
        if line.startswith('+++ '):
            path = line[4:].strip()
            if path == '/dev/null':
                continue
            path = path[2:] if path.startswith('b/') else path
            files.append(path)
        elif line.startswith('--- ') and line[4:].strip() == '/dev/null':
            continue
        elif line.startswith('+') and not line.startswith('+++'):
            added += 1
        elif line.startswith('-') and not line.startswith('---'):
            removed += 1
    # Deleted files show "+++ /dev/null"; count them from the "--- a/" header instead.
    for line in patch.splitlines():
        if line.startswith('--- a/'):
            path = line[6:].strip()
            if path not in files:
                files.append(path)
    py_files = sum(1 for f in files if f.endswith('.py'))
    return dict(files=len(files), py_files=py_files, added=added, removed=removed, lines=added + removed)


GITMOJI_BUG = ('🐛', '🚑', '🩹', '🔒')
GITMOJI_FEATURE = ('✨', '🔊', '🗑', '➖', '➕', '🚸', '⚡', '♻', '👷', '📝', '🎨', '🔧', '⬆', '💥')
BUG_WORDS = re.compile(r'\b(fix(es|ed|ing)?|bug|crash(es)?|broken|error|incorrect(ly)?|wrong|regression|'
                       r'fails?|failing|exception|infinite loop|hang|missing|issue|typo|avoid|prevent|handle|'
                       r'does ?n[o\']t|not work(ing)?|traceback)\b', re.I)
FEATURE_WORDS = re.compile(r'\b(add(s|ed|ing)?|support|allow(s)?|implement|introduce|new|feature|option|'
                           r'enable|deprecat\w*|drop|refactor|improve|extend|expose|perf|optimi[sz]e|update|'
                           r'make|use|rename|serialize|validate|inline|preserve|proxy)\b', re.I)


def task_kind(statement: str) -> str:
    """bug_fix | feature_or_change, from the title first (gitmoji, keywords), then the body."""
    title = statement.strip().splitlines()[0] if statement.strip() else ''
    if title.startswith(GITMOJI_BUG):
        return 'bug_fix'
    if title.startswith(GITMOJI_FEATURE):
        return 'feature_or_change'
    if BUG_WORDS.search(title):
        return 'bug_fix'
    if FEATURE_WORDS.search(title):
        return 'feature_or_change'
    body = statement[len(title):]
    if re.search(r'\[[xX]\]\s*Bug fix', body) or BUG_WORDS.search(body[:600]):
        return 'bug_fix'
    return 'feature_or_change'


def task_metrics(record: dict) -> dict:
    statement = record['problem_statement']
    words = len(statement.split())
    p = patch_stats(record['patch'])
    t = patch_stats(record['test_patch'])
    return dict(
        instance_id=record['instance_id'], repo=record['repo'],
        statement_words=words, thin=words <= THIN_WORDS, kind=task_kind(statement),
        patch_files=p['files'], patch_py_files=p['py_files'], patch_lines=p['lines'],
        patch_added=p['added'], patch_removed=p['removed'],
        test_files=t['files'], required_tests=len(required_test_functions(record['test_patch'])),
    )


def bucket(value: float, edges: list[float]) -> str:
    for lo, hi in zip(edges, edges[1:]):
        if lo <= value < hi:
            return f'[{lo},{hi})'
    return f'>={edges[-1]}'


WORD_EDGES = [0, 11, 26, 51, 101, 201]
LINE_EDGES = [0, 6, 16, 41, 101, 251]
FILE_EDGES = [1, 2, 3, 5]
TEST_EDGES = [0, 1, 2, 4, 8]


def summarize(rows: list[dict]) -> dict:
    import statistics
    from collections import Counter

    def dist(key, edges):
        c = Counter(bucket(r[key], edges) for r in rows)
        return {k: round(v / len(rows), 3) for k, v in sorted(c.items(), key=lambda kv: float(kv[0].strip('[>=').split(',')[0]))}

    def q(key):
        vals = sorted(r[key] for r in rows)
        return dict(min=vals[0], p25=vals[len(vals) // 4], median=statistics.median(vals),
                    p75=vals[(3 * len(vals)) // 4], max=vals[-1], mean=round(statistics.mean(vals), 1))

    return dict(
        n=len(rows), repos=dict(Counter(r['repo'] for r in rows).most_common()),
        thin_fraction=round(sum(r['thin'] for r in rows) / len(rows), 3),
        kind=dict((k, round(v / len(rows), 3)) for k, v in Counter(r['kind'] for r in rows).items()),
        statement_words=q('statement_words'), statement_words_buckets=dist('statement_words', WORD_EDGES),
        patch_lines=q('patch_lines'), patch_lines_buckets=dist('patch_lines', LINE_EDGES),
        patch_files=q('patch_files'), patch_files_buckets=dist('patch_files', FILE_EDGES),
        required_tests=q('required_tests'), required_tests_buckets=dist('required_tests', TEST_EDGES),
        test_files=q('test_files'),
    )
