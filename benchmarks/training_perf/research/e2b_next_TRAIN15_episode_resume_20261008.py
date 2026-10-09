"""Exact published TRAIN15 fast-import snapshot reset, preserving upstream task metadata.

The imported commit hash differs because published history was reconstructed;
the source-pinned upstream Git tree is identical. Original runner, actor
capture, protected task guards, tools, grader and reward semantics stay intact.
"""
import json
from pathlib import Path
from types import SimpleNamespace

from e2b_public_episode_v1 import require, sha

SOURCE = Path(__file__).with_name('e2b_public_episode_v1.py')
SOURCE_SHA = 'e9b2411a09bfe79cbc049e59ac89327825b763533e088f64fb894f43576ea418'
UPSTREAM = Path(__file__).with_name('e2b-next-TRAIN15-upstream-commit-resume-20261008-v1.json')
UPSTREAM_SHA = '6f25fca22c076417de4b6558faf088c1a4118573e4f9c91e8262ce673da69cfc'
BASE = 'c595fa95068dd2c5095d25446b2f0571bc0b3995'
HEAD = 'e5b0f2c1d395f609a0f654a0d2bf860fd80a1f6c'
TREE = '5b5de5d00c2076222004226e800486916d713484'
SNAPSHOT_SHA = '6e70935bd690ef22152b1c34ba2654acd1d6078fc975d7dcf1071e7921816e52'


def verify_snapshot_reset(task, identity, workspace, head, command):
    require(sha(UPSTREAM) == UPSTREAM_SHA, 'Authoritative upstream commit evidence changed')
    upstream = json.loads(UPSTREAM.read_text())
    require(task['instance_id'] == 'rich_3942' and task['base_commit'] == BASE
            and identity['snapshot_sha256'] == SNAPSHOT_SHA and upstream['sha'] == BASE
            and upstream['tree']['sha'] == TREE, 'Exact TRAIN task/upstream tree/snapshot required')
    require(head.returncode == 0 and head.stdout.strip() == HEAD, 'Published snapshot HEAD differs')
    tree = command(['git', 'rev-parse', 'HEAD^{tree}'], cwd=workspace)
    status = command(['git', 'status', '--porcelain=v1', '--untracked-files=all', '--ignored'], cwd=workspace)
    require(tree.returncode == status.returncode == 0 and tree.stdout.strip() == TREE and not status.stdout,
            'Published snapshot tree or fresh index/worktree differs')
    return {'schema': 'published_fast_import_snapshot_reset_v2', 'base_commit': BASE,
            'snapshot_head': HEAD, 'snapshot_tree': TREE, 'upstream_tree': TREE,
            'upstream_commit_source': {'path': str(UPSTREAM), 'sha256': UPSTREAM_SHA},
            'fresh_index_worktree_clean': True,
            'scope': 'Exact published snapshot SHA checked before extraction; rewritten HEAD and unchanged upstream tree checked before actor/tool work. Task base_commit is preserved.'}


def module_source():
    require(sha(SOURCE) == SOURCE_SHA, 'Original public episode source changed')
    code = SOURCE.read_text()
    replacements = (
        ("        require(head.returncode == 0 and head.stdout.strip() == task['base_commit'], 'Fresh task reset differs from original commit')",
         '        reset = verify_snapshot_reset(task, identity, workspace, head, runner.command)', 1),
        ("{'base_commit': head.stdout.strip(), 'snapshot_sha256': identity['snapshot_sha256'],",
         "{**reset, 'snapshot_sha256': identity['snapshot_sha256'],", 1),
        ('        RUNNER, Path(__file__), PARTITION, snapshot, density_path,',
         "        RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, PARTITION, snapshot, density_path,\n        Path(__import__('e2b_next_TRAIN15_image_alias_resume_20261008').__file__), run_dir/'Docker-image-alias-gate.json',", 1),
        ('    run_dir.mkdir(parents=True, exist_ok=False)\n',
         "    run_dir.mkdir(parents=True, exist_ok=False)\n    (run_dir/'Docker-image-alias-gate.json').write_text(json.dumps(runner._TRAIN15_IMAGE_ALIAS_EVIDENCE, indent=2)+'\\n')\n", 1),
    )
    for before, after, count in replacements:
        require(code.count(before) == count, 'Original episode seam changed: '+before)
        code = code.replace(before, after)
    return code


def prepared():
    namespace = {'__name__': '_e2b_published_snapshot_episode_v2', '__file__': str(Path(__file__).resolve()),
                 'verify_snapshot_reset': verify_snapshot_reset, 'ORIGINAL_EPISODE': SOURCE, 'UPSTREAM_EVIDENCE': UPSTREAM}
    exec(compile(module_source(), str(SOURCE)+':published-snapshot-reset', 'exec'), namespace)
    return SimpleNamespace(**namespace)


def collect_attempt(**kwargs): return prepared().collect_attempt(**kwargs)
