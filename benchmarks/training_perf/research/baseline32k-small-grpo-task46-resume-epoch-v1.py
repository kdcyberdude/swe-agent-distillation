"""Default-off exact paid TRAIN46 prefix0-4 continuation; only index5 is new.

The frozen original epoch validator, actor-q binding and parent collection seam
are reused in a private module. Only task, prefix boundaries and receipt labels
change. Real recovery manifests and source closure remain root prerequisites.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'baseline32k-small-grpo-cycle-resume-epoch-v1.py'
SOURCE_SHA = '94b56323428c2fa6712e36bd7d5645c6596372b14cc26ba401c60d0146bfb0fc'
_MODULE = None
EDITS = (
    ("'baseline32k_small_GRPO_actual_prefix01_epoch_resume_v1'",
     "'baseline32k_small_GRPO_task46_actual_prefix04_epoch_resume_v1'"),
    ("'ACTUAL_PREFIX01_RETAINED_NATIVE_CLASSIFICATION_QUALIFIED'",
     "'ACTUAL_TASK46_PREFIX04_RETAINED_NATIVE_CLASSIFICATION_QUALIFIED'"),
    ("value['completed_indices'] == [0, 1] and value['pending_indices'] == [2, 3, 4, 5]",
     "value['completed_indices'] == [0, 1, 2, 3, 4] and value['pending_indices'] == [5]"),
    ("== 'fastapi_9425'", "== 'requests_7309'"),
    ('Only the actual closed same-policy task31 prefix may continue',
     'Only the actual closed same-policy task46 prefix may continue'),
    ("len(rows) == 2 and rows[0]['actor_identity'] == rows[1]['actor_identity'] == value['actual_old_actor_identity']",
     "len(rows) == 5 and all(row['actor_identity'] == value['actual_old_actor_identity'] for row in rows)"),
    ('    if attempt < 2:', '    if attempt < 5:'),
    ("result['new_tool_attempts'] = 4", "result['new_tool_attempts'] = 1"),
    ("'retained_indices': [0, 1], 'new_indices': [2, 3, 4, 5]",
     "'retained_indices': [0, 1, 2, 3, 4], 'new_indices': [5]"),
    ('        if index >= 2:', '        if index >= 5:'),
)


def source():
    original = SOURCE.read_text()
    if hashlib.sha256(original.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original epoch helper changed')
    changed = original
    for before, after in EDITS:
        if changed.count(before) != 1:
            raise ValueError('One exact task46 prefix metadata seam required: '+before)
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):
        if inverse.count(after) != 1:
            raise ValueError('Task46 metadata source inverse changed')
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Complete original epoch source inverse required')
    ast.parse(changed)
    return changed


def module():
    global _MODULE
    if _MODULE is None:
        value = ModuleType('_baseline32k_task46_original_epoch_private')
        value.__file__ = str(Path(__file__).resolve())
        exec(compile(source(), str(SOURCE)+':task46-prefix04-metadata-only', 'exec'), value.__dict__)
        _MODULE = value
    return _MODULE


def bind_core(api, packet):
    return module().bind_core(api, packet)


def bind_parent(runtime, packet):
    return module().bind_parent(runtime, packet)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"prefix_recollected":false,"new_indices":[5]}')
