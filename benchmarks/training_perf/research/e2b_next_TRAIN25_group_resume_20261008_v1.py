"""Original SMALL v3 TRAIN25 binding; arithmetic and six-record geometry unchanged."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'fastapi_14361'
PRESPEC = HERE/'e2b-next-TRAIN25-independent-selection-resume-20261008-prespec-v1.json'
PRESPEC_SHA = 'e0153b40b7c16c5a4fa9a47ae04160a1d49e962eb2f3678d7c06731900ced3e4'
RESET = HERE/'e2b-next-TRAIN25-snapshot-reset-evidence-resume-20261008-v1.json'
RESET_SHA = '59823e3e7063d2a49f741f26e107ac2a9eac8b1172d1ac35f4cbd26e5d6c693c'
SNAPSHOT_SHA = 'f23db16d3302d32fd72676605938fbdc9a78f31d9861e642c81b15e6ef990bec'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA and sha(RESET) == RESET_SHA, 'Root independent task25 selection/reset changed')
    spec, reset = json.loads(PRESPEC.read_text()), json.loads(RESET.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent original TRAIN25 selection source changed')
    require(packet['source_sha256'].get(str(RESET)) == RESET_SHA and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA and reset['task_id'] == TASK
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 25
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA and packet['learner_sequence_max'] == 8192
        and packet['episode_timeout_seconds'] == 120 and packet['parent_timeout_seconds'] == 1200,
        'Original task25/snapshot/seeds/limits differ')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node); before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original geometry task seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__+':unchanged-task25-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
