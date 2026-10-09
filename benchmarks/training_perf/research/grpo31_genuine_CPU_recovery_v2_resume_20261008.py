"""Exact retained held manifest flags; unchanged archived CPU recovery mathematics."""
import ast
import copy
import hashlib
from pathlib import Path

PRIOR=Path(__file__).with_name('grpo31_genuine_CPU_recovery_resume_20261008.py')
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='859f232d09f6fe244333a8d99e35cce0308bc24a852d039e5b3ca294c80371fc':
    raise ValueError('Frozen original recovery source changed')


def recovery_tree(tree):
    derived,seams=_prior_recovery_tree(tree)
    changed=dict(manifest_dispatch_held=0,manifest_default_off_held=0)
    fn=next(n for n in derived.body if isinstance(n,ast.FunctionDef) and n.name=='archive_gate')
    for node in ast.walk(fn):
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='require' and len(node.args)==2 and isinstance(node.args[1],ast.Constant) and node.args[1].value=='Exact queued manifest admission additions':
            for leaf in ast.walk(node.args[0]):
                if isinstance(leaf,ast.Compare) and ast.unparse(leaf)=="job['dispatch_admitted'] is True":
                    leaf.comparators[0].value=False;changed['manifest_dispatch_held']+=1
                if isinstance(leaf,ast.Compare) and ast.unparse(leaf)=="job['default_off'] is False":
                    leaf.comparators[0].value=True;changed['manifest_default_off_held']+=1
    if any(count!=1 for count in changed.values()):raise ValueError('Exact held manifest flag boundary changed')
    return ast.fix_missing_locations(derived),dict(seams,**changed)


_tree=ast.parse(PRIOR.read_text())
REPLACEMENTS={
    'grpo31-genuine-CPU-recovery-resume-20261008-preparation-v1.json':'grpo31-genuine-CPU-recovery-resume-20261008-preparation-v2.json',
    'grpo31-genuine-CPU-recovery-resume-20261008-admitted-plan-v2.json':'grpo31-genuine-CPU-recovery-resume-20261008-admitted-plan-v3.json'}
SEAMS={key:0 for key in REPLACEMENTS};SEAMS['recovery_helper']=0
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.FunctionDef) and node.name=='recovery_tree':node.name='_prior_recovery_tree';SEAMS['recovery_helper']+=1
if any(count!=1 for count in SEAMS.values()):raise ValueError('Exact append-only recovery routes differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
