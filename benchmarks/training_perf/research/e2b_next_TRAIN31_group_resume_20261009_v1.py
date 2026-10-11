"""Original SMALL v3 TRAIN31 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'fastapi_9425'
PRESPEC = HERE/'baseline32k-small-grpo-task31-selection-v1.json'
PRESPEC_SHA = '6b02e73176e7fc6b890700ec6e7a2cfd84e4c9b936f1b35d7c5df60cfe74a1e4'
RESET = HERE/'e2b-next-TRAIN31-snapshot-reset-evidence-resume-20261009-v1.json'
RESET_SHA = '20d92bc435439dce6baaea572325c452fb20bab35974f47d948ad297d07020f9'
SNAPSHOT_SHA = '3d41f5bc2078d5273755832584039823e20aa05c6c8528b93da61a628b3cbeb2'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task31 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN31 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 31
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 32768
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 3300,
        'Original task31/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task31-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
