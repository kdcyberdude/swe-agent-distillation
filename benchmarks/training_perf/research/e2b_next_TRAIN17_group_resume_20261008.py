"""Original SMALL v3 TRAIN17 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'requests_7205'
PRESPEC = HERE/'e2b-next-e2b-next-TRAIN17-independent-selection-resume-20261008-conditional-prespec-v1.json'
PRESPEC_SHA = 'b8da7c172eb22005d2ff7f456c6c11bea81e0efc69952aea58594512cabef57a'
RESET = HERE/'e2b-next-TRAIN17-snapshot-reset-evidence-resume-20261008-v1.json'
RESET_SHA = 'b0f24028bd5d2a5836f4bb442025dafa5a9a39a2b637f8fc8c17ed73ab9b3cb7'
SNAPSHOT_SHA = '42dc3d360f842a5c7a66d0008ac05447fcd807dc33ee8cc18d2f2d4876283106'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task17 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN17 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 17
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 8192
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 1200,
        'Original task17/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task17-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
