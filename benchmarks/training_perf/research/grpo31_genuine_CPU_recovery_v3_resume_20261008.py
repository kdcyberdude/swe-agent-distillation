"""BASE-only archived join avoids an unreachable updated-policy import; math unchanged."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_CPU_recovery_v2_resume_20261008 as prior
V2=Path(prior.__file__)
if hashlib.sha256(V2.read_bytes()).hexdigest()!='ffeb11bdb4fb29d2c7cca22805c28ba8239ff27fc8d30ac6abdad7656e67528e':
    raise ValueError('Frozen held-manifest recovery source changed')
V1=V2.with_name('grpo31_genuine_CPU_recovery_resume_20261008.py')
if hashlib.sha256(V1.read_bytes()).hexdigest()!='859f232d09f6fe244333a8d99e35cce0308bc24a852d039e5b3ca294c80371fc':
    raise ValueError('Frozen canonical CPU recovery changed')


def base_join_tree(source):
    tree=ast.parse(source);fn=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_join'))
    removed=[]
    for index in range(len(fn.body)-1,-1,-1):
        node=fn.body[index]
        if isinstance(node,ast.Import) and ast.unparse(node)=='import postupdate27_sync_probe_v2 as updated_join':
            removed.append(fn.body.pop(index))
    if len(removed)!=1:raise ValueError('Exactly unreachable updated-policy import required')
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),removed[0]


def base_native_join(pp1,binding,body,response):
    # Guard precedes all imports and source execution; updated branch has no namespace.
    if binding['policy']['version']!='base':raise ValueError('Archived recovery permits original BASE policy only')
    source=Path(pp1.__file__).resolve()
    if source!=ADAPTERS/'single5090_native_policy_verify_v1.py':raise ValueError('Exact original PP1 join source required')
    tree,_=base_join_tree(source.read_text())
    namespace=dict(pp1.__dict__)
    exec(compile(tree,str(source),'exec'),namespace)
    return namespace['native_join'](binding,body,response)


def recovery_tree(tree):return prior.recovery_tree(tree)


_tree=ast.parse(V1.read_text())
REPLACEMENTS={
    'grpo31-genuine-CPU-recovery-resume-20261008-preparation-v1.json':'grpo31-genuine-CPU-recovery-resume-20261008-preparation-v3.json',
    'grpo31-genuine-CPU-recovery-resume-20261008-admitted-plan-v2.json':'grpo31-genuine-CPU-recovery-resume-20261008-admitted-plan-v4.json'}
SEAMS={key:0 for key in REPLACEMENTS};SEAMS.update(original_helper=0,BASE_join_call=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.FunctionDef) and node.name=='recovery_tree':node.name='_v1_recovery_tree_unused';SEAMS['original_helper']+=1
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='pp1.native_join':
        node.func=ast.Name(id='base_native_join',ctx=ast.Load());node.args.insert(0,ast.Name(id='pp1',ctx=ast.Load()));SEAMS['BASE_join_call']+=1
if any(count!=1 for count in SEAMS.values()):raise ValueError('Exact BASE-only recovery source routing differs')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
