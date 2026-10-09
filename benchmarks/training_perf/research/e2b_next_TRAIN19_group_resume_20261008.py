"""Original SMALL v3 TRAIN19 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'rich_4070'
PRESPEC = HERE/'e2b-next-TRAIN19-independent-selection-resume-20261008-prespec-v1.json'
PRESPEC_SHA = '61325dad858fb5b2c638b66fdb186b7239d6c6b35ffb5e959331f1b2ed3804ad'
RESET = HERE/'e2b-next-TRAIN19-snapshot-reset-evidence-resume-20261008-v1.json'
RESET_SHA = '049e532a47818f95208512c07df7ade1a622617d425b5410e69e454c183a5cb8'
SNAPSHOT_SHA = 'd98b9e30af5d0b278016d5306a9ae33dc9636e808f90929cc6ab1204f8cd2b2d'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task19 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN19 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 19
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 8192
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 1200,
        'Original task19/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task19-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
