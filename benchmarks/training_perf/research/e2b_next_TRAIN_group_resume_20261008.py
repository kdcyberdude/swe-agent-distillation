"""Task7-only record geometry; actual actor epochs remain unmodified."""
import ast
import json
from pathlib import Path
import types
from e2b_graph_cycle_resume_epoch_group_resume_20261008 import require,sha,policy,SEEDS
import e2b_graph_cycle_resume_epoch_group_resume_20261008 as basis
HERE=Path(__file__).resolve().parent
TASK='fastapi_13786'
PRESPEC=HERE/'e2b-next-TRAIN-group-resume-20261008-prespec-v1.json'
PRESPEC_SHA='dcc6096f50ada6d5db12babed99822e2e922e0844a5a4787de103b11a21b7aef'


def task_gate(packet):
    require(sha(PRESPEC)==PRESPEC_SHA,'Independent original protected nextTRAIN prespec changed')
    spec=json.loads(PRESPEC.read_text());reset=json.loads(Path(spec['snapshot_reset_evidence']['path']).read_text())
    require(sha(spec['snapshot_reset_evidence']['path'])==spec['snapshot_reset_evidence']['sha256']
            and spec['instance_id']==TASK and spec['task_number']==7 and spec['seeds']==SEEDS
            and packet['task_id']==TASK and packet['seeds']==SEEDS
            and packet['identity']['snapshot_sha256']==reset['snapshot']['sha256']
            and packet['learner_sequence_max']==8192 and packet['episode_timeout_seconds']==120
            and packet['parent_timeout_seconds']==1200,'New group task/seeds/source/budget differs')
    for path,digest in spec['source_sha256'].items():require(sha(path)==digest,'Independent TRAIN selector source changed')
    return spec


def geometry_source():
    raw=Path(basis.__file__).read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='geometry')
    code=ast.get_source_segment(raw,node);before="row['task_id'] == 'fastapi_14301'"
    require(code.count(before)==1,'Unique original task-specific record seam changed')
    return code.replace(before,"row['task_id'] == TASK")


def geometry(row,index,identity,cycle_id):
    scope={**vars(basis),'TASK':TASK};exec(compile(geometry_source(),__file__+':original-task7-geometry','exec'),scope)
    return scope['geometry'](row,index,identity,cycle_id)
