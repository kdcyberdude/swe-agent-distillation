"""Strict seed1 readout with exact held-manifest and actual seed1 affinity routing."""
import ast
import copy
import hashlib
import inspect
from pathlib import Path

PRIOR_SEED1=Path(__file__).with_name('grpo31_base_epoch_group_readout_resume_20261008.py')
if hashlib.sha256(PRIOR_SEED1.read_bytes()).hexdigest()!='0130da4a85e9e70594734a74158e89dd5df98ed11d2a1301705d1e91892ee6fb':
    raise ValueError('Frozen seed1 reader changed')


def correct_archive(tree):
    """Actual manifest preserves held flags; explicit dispatch is separately bound."""
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='archive_gate')
    seams=0
    for node in ast.walk(fn):
        if isinstance(node,ast.BoolOp) and ast.unparse(node)=="set(job) - set(prepared_manifest) == {'dispatch_allowed'} and job['dispatch_admitted'] is True and (job['default_off'] is False)":
            replacement=ast.parse("set(job)-set(prepared_manifest)=={'dispatch_allowed'} and job['dispatch_admitted'] is False and job['default_off'] is True and prepared_manifest['dispatch_admitted'] is False and prepared_manifest['default_off'] is True and job['dispatch_allowed'] is True",mode='eval').body
            node.__dict__.clear();node.__dict__.update(replacement.__dict__);seams+=1
    if seams!=1:raise ValueError('Exact held-manifest admission seam changed')
    return tree


_source_tree=ast.parse(PRIOR_SEED1.read_text());SOURCE_SEAMS=dict(archive=0,CPU_preparation=0,CPU_admission=0)
for node in ast.walk(_source_tree):
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_tree' for t in node.targets) and ast.unparse(node.value)=='copy.deepcopy(prior._tree)':
        node.value=ast.Call(func=ast.Name(id='correct_archive',ctx=ast.Load()),args=[node.value],keywords=[]);SOURCE_SEAMS['archive']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v1.json':
        node.value='grpo31-base-epoch-group-seed1-resume-20261008-readout-preparation-v2.json';SOURCE_SEAMS['CPU_preparation']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31-base-epoch-group-seed1-resume-20261008-readout-admitted-plan-v2.json':
        node.value='grpo31-base-epoch-group-seed1-resume-20261008-readout-admitted-plan-v3.json';SOURCE_SEAMS['CPU_admission']+=1
if set(SOURCE_SEAMS.values())!={1}:raise ValueError('Exact append-only reader routing seams changed')
_source_tree.body=[n for n in _source_tree.body if not(isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")]
exec(compile(ast.fix_missing_locations(_source_tree),__file__,'exec'),globals())

_affinity_tree=ast.parse(inspect.getsource(episode_affinity_gate));AFFINITY_SEAMS=dict(bounded=0,requested=0,manifest=0)
for node in ast.walk(_affinity_tree):
    if isinstance(node,ast.keyword) and node.arg in ('bounded_attempt_index','requested_attempt_index') and isinstance(node.value,ast.Constant) and node.value.value==0:
        node.value.value=1;AFFINITY_SEAMS['bounded' if node.arg=='bounded_attempt_index' else 'requested']+=1
    if isinstance(node,ast.Compare) and ast.unparse(node)=="manifest['bounded_attempt_index'] != 0":
        node.comparators[0].value=1;AFFINITY_SEAMS['manifest']+=1
if set(AFFINITY_SEAMS.values())!={1}:raise ValueError('Exact seed1 preguard affinity routing seams changed')
exec(compile(ast.fix_missing_locations(_affinity_tree),__file__,'exec'),globals())


if __name__=='__main__':main()
