"""Original SMALL v3 TRAIN28 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'fastapi_13537'
PRESPEC = HERE/'e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json'
PRESPEC_SHA = 'cbcec6e48bab23727adcb06a9a4f53867e30ccdf3762f4ab2348c608f4d86b9b'
RESET = HERE/'e2b-next-TRAIN28-snapshot-reset-evidence-resume-20261009-v1.json'
RESET_SHA = '90d2e190e76c179acefb7c7b1697cc86bcfe6947c0ae00ef63920e996849541d'
SNAPSHOT_SHA = '8b343478bbf8c89247effd611e24c139d256deb20693db15a160d7af60ffa3c9'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task28 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN28 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 28
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 8192
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 1200,
        'Original task28/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task28-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
