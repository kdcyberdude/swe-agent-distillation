"""Original episode with explicit independently proven agent SyntaxError classification."""
from pathlib import Path
import types

import e2b_next_TRAIN8_episode_resume_20261008 as original
from e2b_next_TRAIN8_episode_resume_20261008 import SOURCE, SOURCE_SHA, UPSTREAM, UPSTREAM_SHA, BASE, HEAD, TREE, SNAPSHOT_SHA, verify_snapshot_reset, require, sha

ORIGINAL_SHA = '74d7fe7a224533f1799767738500dcb83ff224f9767bb9fd6ba7e6ea6841b171'


def module_source():
    require(sha(original.__file__) == ORIGINAL_SHA, 'Original task8 episode source changed')
    source = original.module_source()
    seams = [
        ('from contextlib import contextmanager', 'from e2b_next_TRAIN8_syntax_grade_resume_20261008 import classify, BASELINE, CLEANUP\nfrom contextlib import contextmanager'),
        ("require(verification.get('pytest_exit_code') == 1,", "require(verification.get('pytest_exit_code') == 1 or classify(verification, task, patch, run_dir, runner.command),"),
        ('        RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, PARTITION, snapshot, density_path,',
         "        RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, PARTITION, snapshot, density_path, BASELINE, CLEANUP,\n        Path(__import__('e2b_next_TRAIN8_syntax_grade_resume_20261008').__file__),"),
        ('    for call in density:\n', "    if verification.get('agent_source_syntax_classification'):\n        link = verification['agent_source_syntax_classification']; links[link['path']] = link['sha256']\n    for call in density:\n"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique classification episode seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous classification episode inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Original episode/q/tool/grader source inverse differs')
    return changed


def prepared():
    namespace = {'__name__': '_TRAIN8_source_syntax_episode', '__file__': str(Path(__file__).resolve()),
        'verify_snapshot_reset': verify_snapshot_reset, 'ORIGINAL_EPISODE': SOURCE, 'UPSTREAM_EVIDENCE': UPSTREAM}
    exec(compile(module_source(), str(SOURCE)+':qualified-agent-syntax-grade', 'exec'), namespace)
    return types.SimpleNamespace(**namespace)


def collect_attempt(**kwargs):
    return prepared().collect_attempt(**kwargs)
