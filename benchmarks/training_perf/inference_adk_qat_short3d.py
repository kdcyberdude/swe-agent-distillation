"""Reuse pinned native Triton kernels for short speculative query groups."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap

NATIVE_SHA = '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def transform(source, *, grouped=False):
    """Change only the host query-length guard and empty-segment reduction input."""
    tree = ast.parse(textwrap.dedent(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'use_3d' for t in node.targets)]
    if len(assignments) != 1:
        raise ValueError('Require one native 3D dispatch assignment')
    guards = [node for node in ast.walk(assignments[0].value) if isinstance(node, ast.Compare)
              and isinstance(node.left, ast.Name) and node.left.id == 'max_seqlen_q'
              and len(node.ops) == 1 and isinstance(node.ops[0], ast.Gt)
              and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant)
              and node.comparators[0].value == 1]
    if len(guards) != 1:
        raise ValueError('Native short-query dispatch guard changed')
    guards[0].comparators[0].value = 5
    if grouped:
        blocks = [node for node in tree.body[0].body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'BLOCK_M' for t in node.targets)]
        warps = [node for node in ast.walk(tree) if isinstance(node, ast.AnnAssign)
                 and isinstance(node.target, ast.Name) and node.target.id == 'launch_num_warps']
        if len(blocks) != 1 or len(warps) != 1 or not isinstance(warps[0].value, ast.Constant) or warps[0].value.value is not None:
            raise ValueError('Native query-block/launch tuning changed')
        # Eight queries per block reuse each KV tile across the complete
        # speculative group; eight warps bound the larger output accumulator.
        condition = ast.parse('1 < max_seqlen_q <= 5 and head_size == 512 and window_size == (-1, -1)',mode='eval').body
        blocks[0].value = ast.IfExp(test=condition,body=ast.Constant(64),orelse=blocks[0].value)
        warps[0].value = ast.IfExp(test=condition,body=ast.Constant(8),orelse=warps[0].value)
    reductions = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Name) and node.test.id == 'use_3d'
                  and any(isinstance(child, ast.Name) and child.id == 'reduce_segments'
                          for statement in node.body for child in ast.walk(statement))]
    if len(reductions) != 1:
        raise ValueError('Require one native 3D reduction')
    # A fully masked future segment has zero mass. Its native M=0 must not
    # dominate real negative logits and underflow every valid segment.
    reductions[0].body.insert(0, ast.parse(
        'softmax_segm_max.masked_fill_(softmax_segm_expsum == 0, float("-inf"))').body[0])
    return ast.fix_missing_locations(tree)


def build(native, *, grouped=False):
    if hashlib.sha256(Path(inspect.getsourcefile(native)).read_bytes()).hexdigest() != NATIVE_SHA:
        raise ValueError('Require the pinned native unified-attention source')
    namespace = dict(native.__globals__)
    exec(compile(transform(inspect.getsource(native),grouped=grouped), '<qat-short3d-host>', 'exec'), namespace)
    return namespace[native.__name__]
