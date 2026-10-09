"""Unchanged typed BASE epoch binder; fresh two-export admission route only."""
import ast
import hashlib
from pathlib import Path

PRIOR=Path(__file__).with_name('grpo31_base_epoch_group_resume_20261008.py')
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='43a7b1527da1875691043af27e6852b5bba2e64b215069d36a6870ce606155fe':
    raise ValueError('Frozen original partial BASE binder changed')
_tree=ast.parse(PRIOR.read_text())
REPLACEMENTS={
    'grpo31-base-epoch-group-resume-20261008-preparation-v1.json':'grpo31-base-epoch-group-resume-20261008-preparation-v2.json',
    'grpo31-base-epoch-group-resume-20261008-admitted-plan-v2.json':'grpo31-base-epoch-group-resume-20261008-admitted-plan-v3.json'}
SEAMS={key:0 for key in REPLACEMENTS}
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact fresh two-export binder route changed')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
