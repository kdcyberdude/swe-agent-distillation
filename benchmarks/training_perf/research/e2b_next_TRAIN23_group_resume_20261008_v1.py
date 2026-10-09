"""Original SMALL v3 TRAIN23 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'fastapi_15023'
PRESPEC = HERE/'e2b-next-TRAIN23-independent-selection-resume-20261008-prespec-v1.json'
PRESPEC_SHA = 'ccc1cc2ee1cb9582c5a253a4dd2dd24251865f6cd8da76e385934b3304e43251'
RESET = HERE/'e2b-next-TRAIN23-snapshot-reset-evidence-resume-20261008-v1.json'
RESET_SHA = '889b79d026daf91d04eb19bb561a9273b277da570217a53916f1367c5a169882'
SNAPSHOT_SHA = 'b3873cfe6c959e13ef6d655648ab1cf4931d096af69debf70550ecfdf4146ccf'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task23 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN23 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 23
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 8192
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 1200,
        'Original task23/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task23-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
