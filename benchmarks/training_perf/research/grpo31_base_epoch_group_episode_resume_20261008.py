"""Original seed1 episode; sole canonical kwdefaults repair, six seed rows intact."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_episode_entry_v3_resume_20261008 as prior

PRIOR=Path(prior.__file__).resolve()
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='cc838d91ac0822d451ddf81590075a55679175cd62b3681f3280cc99d56b0fc0':
    raise ValueError('Frozen genuine episode source changed')


def repaired_validator_tree(source):
    tree=ast.parse(source)
    fn=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_episode'))
    original=copy.deepcopy(fn);count=0
    for index,node in enumerate(fn.body):
        if isinstance(node,ast.Assign) and ast.unparse(node).startswith('prepare = FunctionType('):
            fn.body.insert(index+1,ast.parse('prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__').body[0]);count+=1;break
    if count!=1:raise ValueError('Exactly canonical previously proven kwdefaults repair required')
    restored=copy.deepcopy(fn);restored.body=[n for n in restored.body
        if not (isinstance(n,ast.Assign) and ast.unparse(n)=='prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__')]
    if ast.dump(restored,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Original canonical validation body changed beyond kwdefaults')
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))


def fixed_group_namespace(original,common):
    namespace=prior.group_namespace(original,common)
    source=Path(original.__file__).resolve()
    if source!=prior.GROUP:raise ValueError('Exact original group collector required')
    exec(compile(repaired_validator_tree(source.read_text()),str(source),'exec'),namespace)
    if namespace['run_attempt'].__code__ is not original.run_attempt.__code__:
        raise ValueError('Original attempt code must remain unchanged')
    return namespace


_tree=copy.deepcopy(prior._tree);SEAMS=dict(index=0,namespace=0,truthful_scope=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Compare) and ast.unparse(node)=="args.index == manifest['bounded_attempt_index'] == 0":
        node.comparators[-1].value=1;SEAMS['index']+=1
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='group_namespace':
        node.func.id='fixed_group_namespace';SEAMS['namespace']+=1
    if isinstance(node,ast.keyword) and node.arg=='source_function_code_unchanged':
        node.value=ast.Constant(False);SEAMS['truthful_scope']+=1
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and any(k.arg=='source_function_code_unchanged' for k in node.keywords):
        node.keywords.extend([ast.keyword(arg='canonical_validator_kwdefaults_repaired',value=ast.Constant(True)),
            ast.keyword(arg='original_run_attempt_code_unchanged',value=ast.Constant(True)),
            ast.keyword(arg='original_validator_AST_exact_after_repair_removal',value=ast.Constant(True)),
            ast.keyword(arg='case_CURRENT_export_required_before_partial_handoff',value=ast.Constant(True))])
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact seed1/canonical repair scope seams changed')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
