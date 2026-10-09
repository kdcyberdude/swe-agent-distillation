"""Original SMALL v3 TRAIN8 task binding and unchanged six-record geometry."""
import ast
import json
from pathlib import Path

import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require, sha, policy, SEEDS

HERE = Path(__file__).resolve().parent
TASK = 'requests_7505'
PRESPEC = HERE / 'e2b-next-TRAIN8-independent-selection-resume-20261008-prespec-v1.json'
PRESPEC_SHA = '882b1a627c6a64f59deb16820947af6016d59897c1e0c5aaf1d5b65fb01d2887'
RESET = HERE / 'e2b-next-TRAIN8-snapshot-reset-evidence-resume-20261008-v1.json'
SNAPSHOT_SHA = 'c5f3493e63b57edf44e592729b271fbf5e8aa2ed7da3fc7828f5a9821d3bab99'


def task_gate(packet):
    require(sha(PRESPEC) == PRESPEC_SHA, 'Independent original SMALL TRAIN8 prespec changed')
    spec = json.loads(PRESPEC.read_text())
    for path, digest in spec['sources'].items():
        require(sha(path) == digest, 'Independent TRAIN8 selection source changed')
    reset = json.loads(RESET.read_text())
    require(packet['source_sha256'].get(str(RESET)) == sha(RESET)
        and reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
        and reset['snapshot']['sha256'] == SNAPSHOT_SHA
        and spec['instance_id'] == packet['task_id'] == TASK and spec['task_number'] == 8
        and spec['seeds'] == packet['seeds'] == SEEDS and spec['group_size'] == 6
        and packet['identity']['snapshot_sha256'] == SNAPSHOT_SHA
        and packet['learner_sequence_max'] == 8192 and packet['episode_timeout_seconds'] == 120
        and packet['parent_timeout_seconds'] == 1200, 'Original task8/reset/seeds/limits changed')
    return spec


def geometry_source():
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    source = ast.get_source_segment(source, node)
    before = "row['task_id'] == 'fastapi_14301'"
    require(source.count(before) == 1, 'Original task geometry seam changed')
    return source.replace(before, "row['task_id'] == TASK")


def geometry(row, index, identity, cycle_id):
    scope = {**vars(basis), 'TASK': TASK}
    exec(compile(geometry_source(), __file__ + ':original-task8-geometry', 'exec'), scope)
    return scope['geometry'](row, index, identity, cycle_id)
