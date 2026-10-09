"""Original numeric observer with a bounded genuine-episode recording budget."""
import ast
import copy
import hashlib
from pathlib import Path
import sys

ADAPTERS=Path(__file__).resolve().parents[3]/'grpo_workstation_lab/adapters'
sys.path.insert(0,str(ADAPTERS))
import single5090_capacity_numeric_v2 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()!='ee6aede29c50cf29c9145674b65085dc7fa200c72834c6d19d843bd37e700fd0':
    raise ValueError('Frozen namespace-only numeric observer changed')

RECORD_LIMIT=131072
BYTE_LIMIT=160*2**20
_tree=copy.deepcopy(prior._tree)
SEAMS=dict(counter=0,global_counter=0,count_limit=0,byte_guard=0,byte_accounting=0)
for index,node in enumerate(_tree.body):
    if isinstance(node,ast.Assign) and ast.unparse(node)=='_sequence = 0':
        _tree.body[index+1:index+1]=ast.parse('_recorded_bytes=0').body;SEAMS['counter']+=1;break
for node in _tree.body:
    if not isinstance(node,ast.FunctionDef) or node.name!='record':continue
    for child in ast.walk(node):
        if isinstance(child,ast.Global) and child.names==['_sequence']:
            child.names.append('_recorded_bytes');SEAMS['global_counter']+=1
        if isinstance(child,ast.Compare) and ast.unparse(child)=='_sequence >= 256':
            child.comparators[0].value=RECORD_LIMIT;SEAMS['count_limit']+=1
    for index,statement in enumerate(node.body):
        if isinstance(statement,ast.Assign) and ast.unparse(statement).startswith('fd = os.open('):
            node.body[index:index]=ast.parse("if _recorded_bytes+len(raw)>BYTE_LIMIT: raise ValueError('Bounded genuine numeric recording byte budget differs')").body
            SEAMS['byte_guard']+=1;break
    for index,statement in enumerate(node.body):
        if isinstance(statement,ast.AugAssign) and ast.unparse(statement)=='_sequence += 1':
            node.body[index+1:index+1]=ast.parse('_recorded_bytes += len(raw)').body;SEAMS['byte_accounting']+=1;break
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact numeric count/byte seams differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
ROOT=ADAPTERS.parents[1]
GPU=None
