"""Exact published TRAIN31 fast-import snapshot reset, preserving upstream task metadata.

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
UPSTREAM = Path(__file__).with_name('e2b-next-TRAIN31-upstream-commit-resume-20261009-v1.json')
UPSTREAM_SHA = 'e1e0cfb781b5176de5eacf502dd77f4b6b5c7685f8e24656c65f754f4f43b1f3'
BASE = '0bdc3ca3732e3742e094bea2b320e9774659ac38'
HEAD = '8704f8553a3721c8d1bb7f2a1c82b93212d2d429'
TREE = 'e6c67f698b67516d88aec1641b788d0dafa8cffe'
SNAPSHOT_SHA = '3d41f5bc2078d5273755832584039823e20aa05c6c8528b93da61a628b3cbeb2'


def verify_snapshot_reset(task, identity, workspace, head, command):
    require(sha(UPSTREAM) == UPSTREAM_SHA, 'Authoritative upstream commit evidence changed')
    upstream = json.loads(UPSTREAM.read_text())
    require(task['instance_id'] == 'fastapi_9425' and task['base_commit'] == BASE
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
         "        RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, PARTITION, snapshot, density_path,\n        Path(__import__('e2b_next_TRAIN31_image_alias_resume_20261009_v1').__file__), run_dir/'Docker-image-alias-gate.json',", 1),
        ('    run_dir.mkdir(parents=True, exist_ok=False)\n',
         "    run_dir.mkdir(parents=True, exist_ok=False)\n    (run_dir/'Docker-image-alias-gate.json').write_text(json.dumps(runner._TRAIN31_IMAGE_ALIAS_EVIDENCE, indent=2)+'\\n')\n", 1),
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
