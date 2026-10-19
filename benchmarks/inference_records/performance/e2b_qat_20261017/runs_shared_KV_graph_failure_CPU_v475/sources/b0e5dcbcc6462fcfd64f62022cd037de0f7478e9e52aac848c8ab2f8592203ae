"""Operation-only native two-segment attention for global five-query groups."""
import ast
import copy
import inspect
from pathlib import Path

import inference_adk_qat_prefill_reuse as prefill
import inference_adk_qat_query5_tile as query5


def transform(source):
    original=query5.transform(source)
    tree=copy.deepcopy(original)
    selection=ast.parse('max_seqlen_q == 5 and head_size == 512 and window_size == (-1, -1)',mode='eval').body
    assignments={node.targets[0].id:node for node in tree.body[0].body
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
        and node.targets[0].id in ('use_3d','TILE_SIZE_DECODE')}
    if set(assignments)!=set(('use_3d','TILE_SIZE_DECODE')):
        raise ValueError('Native segmented dispatch or KV tile declaration changed')
    dispatch=assignments['use_3d']
    guards=[node for node in ast.walk(dispatch) if isinstance(node,ast.Compare)
        and ast.unparse(node)=='max_seqlen_q > 1']
    if len(guards)!=1:
        raise ValueError('Require the original single-query host restriction')
    restriction=guards[0]
    for node in ast.walk(dispatch):
        if isinstance(node,ast.BoolOp) and restriction in node.values:
            offset=node.values.index(restriction)
            node.values[offset]=ast.BoolOp(op=ast.And(),values=[restriction,
                ast.UnaryOp(op=ast.Not(),operand=copy.deepcopy(selection))])
            owner=node
            break
    else:
        raise ValueError('Unexpected native segmented dispatch expression')
    tile=assignments['TILE_SIZE_DECODE']
    original_tile=tile.value
    tile.value=ast.IfExp(test=copy.deepcopy(selection),body=ast.Constant(32),orelse=original_tile)
    candidate=copy.deepcopy(ast.fix_missing_locations(tree))
    owner.values[offset]=restriction
    tile.value=original_tile
    if ast.dump(tree,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared host or kernel change')
    return candidate


def wrap(function):
    def call(**kwargs):
        if kwargs.get('max_seqlen_q')==5 and tuple(kwargs.get('window_size',()))==(-1,-1):
            q,k,v=kwargs['q'],kwargs['k'],kwargs['v']
            if (tuple(q.shape[-2:])==(8,512) and tuple(k.shape[-3:])==(16,1,512)
                    and k.shape==v.shape and all(str(t.dtype)=='torch.bfloat16' for t in (q,k,v))):
                required=q.shape[0]*8*2
                buffers=[kwargs.get(name) for name in
                    ('softmax_segm_output','softmax_segm_max','softmax_segm_expsum')]
                if any(buffer is None for buffer in buffers):
                    raise ValueError('Require preallocated original FP32 segment buffers')
                if (buffers[0].numel()<required*512 or any(t.numel()<required for t in buffers[1:])
                        or any(str(t.dtype)!='torch.float32' for t in buffers)):
                    raise ValueError('Insufficient original FP32 segment capacity')
                kwargs['num_par_softmax_segments']=2
        return function(**kwargs)
    return call


def build(native):
    source=Path(inspect.getsourcefile(native)).read_text()
    namespace=dict(native.__globals__)
    exec(compile(transform(prefill.host_source(source)),'<query5-native-split2-host>','exec'),namespace)
    return wrap(namespace[native.__name__])
