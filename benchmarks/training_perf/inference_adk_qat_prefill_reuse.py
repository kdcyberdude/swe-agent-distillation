"""Reuse native kernels with wider query tiles for real global prefills."""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap

NATIVE_SHA='65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def transform(source):
    tree=ast.parse(textwrap.dedent(source));original=copy.deepcopy(tree)
    blocks=[node for node in tree.body[0].body if isinstance(node,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id=='BLOCK_M' for t in node.targets)]
    launches=[node for node in ast.walk(tree) if isinstance(node,ast.AnnAssign) and
              isinstance(node.target,ast.Name) and node.target.id=='launch_num_warps']
    if len(blocks)!=1 or len(launches)!=1 or ast.unparse(launches[0].value)!='None':
        raise ValueError('Native query tile/warp declaration changed')
    condition=ast.parse('max_seqlen_q >= 64 and head_size == 512 and window_size == (-1, -1)',mode='eval').body
    old_block,old_warps=blocks[0].value,launches[0].value
    blocks[0].value=ast.IfExp(test=copy.deepcopy(condition),body=ast.Constant(32),orelse=old_block)
    launches[0].value=ast.IfExp(test=copy.deepcopy(condition),body=ast.Constant(4),orelse=old_warps)
    derived=copy.deepcopy(ast.fix_missing_locations(tree))
    blocks[0].value=old_block;launches[0].value=old_warps
    if ast.dump(tree,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared native host/arithmetic change')
    return derived


def host_source(source):
    if hashlib.sha256(source.encode()).hexdigest()!=NATIVE_SHA:
        raise ValueError('Native attention source changed')
    host=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='unified_attention')
    return ast.get_source_segment(source,host)


def build(native):
    source=Path(inspect.getsourcefile(native)).read_text()
    host=host_source(source);namespace=dict(native.__globals__)
    exec(compile(transform(host),'<qat-prefill-reuse-host>','exec'),namespace)
    return namespace[native.__name__]


def cpu_controls(path):
    source=path.read_text();host=host_source(source)
    compile(transform(host),'<CPU-native-host-inversion>','exec')
    try:host_source(source+'\n# source drift\n')
    except ValueError:pass
    else:raise ValueError('Unpinned native source accepted')
    return dict(passed=True,variant=[32,4,'native3stages'],complete_native_AST_restored=True,
        source_drift_rejected=True,GPU_initialized=False)
