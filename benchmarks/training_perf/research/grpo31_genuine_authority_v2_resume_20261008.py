"""Same genuine authority and native gates; bounded episode numeric namespace."""
import ast
import copy
import hashlib
from pathlib import Path

PRIOR_SOURCE=Path(__file__).with_name('grpo31_genuine_authority_resume_20261008.py')
if hashlib.sha256(PRIOR_SOURCE.read_bytes()).hexdigest()!='91c1643a2abcb21fafdda8954ac20f92678b636b5f512ad337ee12923bff9679':
    raise ValueError('Frozen genuine authority changed')


def numeric_route(tree):
    tree=copy.deepcopy(tree);count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='single5090_capacity_numeric_v2':
            node.names[0].name='grpo31_genuine_numeric_resume_20261008';count+=1
    if count!=2:raise ValueError('Exact install and capacity numeric routes differ')
    return ast.fix_missing_locations(tree),count


_source_tree=ast.parse(PRIOR_SOURCE.read_text());SOURCE_SEAMS=dict(packet=0,numeric_route=0)
for node in ast.walk(_source_tree):
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-source-packet-v1.json':
        node.value='grpo31-genuine-episode-resume-20261008-source-packet-v2.json';SOURCE_SEAMS['packet']+=1
for index,node in enumerate(_source_tree.body):
    if isinstance(node,ast.Expr) and ast.unparse(node).startswith('exec(compile(_tree,'):
        _source_tree.body[index:index]=ast.parse('_tree,NUMERIC_SEAMS=numeric_route(_tree)').body
        SOURCE_SEAMS['numeric_route']+=1;break
if any(value!=1 for value in SOURCE_SEAMS.values()):raise ValueError('Exact source authority routing differs')
exec(compile(ast.fix_missing_locations(_source_tree),__file__,'exec'),globals())
