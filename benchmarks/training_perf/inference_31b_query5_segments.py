"""Use the native16-segment kernel for singleton31B global five-query groups."""
import ast
import copy
import inspect
from pathlib import Path

from inference_adk_qat_prefill_reuse import host_source

GUARD = ('max_seqlen_q == 5 and head_size == 512 and window_size == (-1, -1) '
    'and num_query_heads == 32 and num_kv_heads == 4 and num_seqs == 1')


def transform(source):
    original = ast.parse(source)
    tree = copy.deepcopy(original)
    assignments = {node.targets[0].id:node for node in tree.body[0].body
        if isinstance(node,ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0],ast.Name)
        and node.targets[0].id in ('use_3d','TILE_SIZE_DECODE')}
    assert set(assignments) == {'use_3d','TILE_SIZE_DECODE'}
    selection = ast.parse(GUARD,mode='eval').body
    expression = assignments['use_3d'].value
    assert isinstance(expression,ast.UnaryOp) and isinstance(expression.op,ast.Not)
    assert isinstance(expression.operand,ast.BoolOp) and isinstance(expression.operand.op,ast.Or)
    clauses = expression.operand.values
    positions = [i for i,node in enumerate(clauses) if ast.unparse(node) == 'max_seqlen_q > 1']
    assert len(positions) == 1
    index = positions[0]
    restriction = clauses[index]
    clauses[index] = ast.BoolOp(op=ast.And(),values=[restriction,
        ast.UnaryOp(op=ast.Not(),operand=copy.deepcopy(selection))])
    tile = assignments['TILE_SIZE_DECODE']
    old_tile = tile.value
    tile.value = ast.IfExp(test=selection,body=ast.Constant(32),orelse=old_tile)
    candidate = copy.deepcopy(ast.fix_missing_locations(tree))
    clauses[index],tile.value = restriction,old_tile
    assert ast.dump(tree,include_attributes=False) == ast.dump(original,include_attributes=False)
    return candidate


def build(native):
    source = host_source(Path(inspect.getsourcefile(native)).read_text())
    namespace = dict(native.__globals__)
    exec(compile(transform(source),'<31B-singleton-q5-native-segments16>','exec'),namespace)
    return namespace[native.__name__]
