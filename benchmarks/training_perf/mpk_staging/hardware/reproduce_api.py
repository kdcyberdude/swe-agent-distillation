"""Execute exact pinned graph-builder methods without importing Torch/CUDA.

Fake tensors/graph record construction only; this is not device compilation or math.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage/python/mirage/mpk/persistent_kernel.py')
EXPECTED = '5b36dcbdddd34cf7e12c5aba5840582e315ef19b0c101f5c423381e8ba15b5f3'

class Tensor:
    def __init__(self, *shape): self.shape = shape; self.num_dims = len(shape)
    def dim(self, i): return self.shape[i]
class Graph:
    def __init__(self, *args): self.tasks = []
    def new_input(self, *args): pass
    def customized(self, *args): pass
    def register_task(self, graph, name, params=None): self.tasks.append((name, params))

def load_methods():
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED, 'Pinned source changed'
    tree = ast.parse(raw)
    methods = [n for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body
               if isinstance(n, ast.FunctionDef) and n.name in
               {'linear_layer', 'paged_attention_layer', '_resolve_kv_block_size'}]
    cls = ast.ClassDef(name='Methods', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), cls], type_ignores=[])
    ns = {'TBGraph': Graph, 'CyTBGraph': Graph, '_page_stride_rows': lambda k,v:k.dim(1)}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), 'exec'), ns)
    return ns['Methods']

def reproduce():
    results = []
    for cc in (89,100,120):
        for op in ('linear', 'paged_full', 'paged_sliding'):
            obj = load_methods()(); obj.target_cc=cc; obj.kn_graph=Graph()
            obj.max_seq_length=32768; obj.max_num_pages=2048
            obj.max_num_batched_requests=1; obj.max_tokens_per_request=4
            window = 512 if op == 'paged_sliding' else 0
            obj.kv_groups=[SimpleNamespace(block_size=16, window_size=window)]
            try:
                if op == 'linear':
                    obj.linear_layer(Tensor(1,1536), Tensor(1536,1536),Tensor(1,1536),(24,1,1),(128,1,1))
                else:
                    obj.paged_attention_layer(Tensor(1,3072),Tensor(2048,16,1,256),Tensor(2048,16,1,256),Tensor(256),Tensor(256),None,None,Tensor(1,2048),(1,1,1),(128,1,1),window_size=window)
                results.append(dict(cc=cc,op=op,status='graph_registered_only', tasks=obj.kn_graph.tasks))
            except AssertionError as exc:
                results.append(dict(cc=cc,op=op,status='assertion',error=str(exc),tasks=obj.kn_graph.tasks))
    assert [(r['cc'],r['op']) for r in results if r['status']=='assertion'] == [(89,'paged_sliding'),(120,'linear'),(120,'paged_sliding')]
    return dict(source=str(SOURCE),sha256=EXPECTED,results=results,scope='Exact Python API construction; no GPU/device compilation/math verification')

if __name__ == '__main__': print(json.dumps(reproduce(), indent=2))
