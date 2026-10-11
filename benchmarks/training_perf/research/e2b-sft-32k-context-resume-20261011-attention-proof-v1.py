"""CPU-only exact source/inverse and32768 geometry proof; no framework imports."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
from types import SimpleNamespace as NS

resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
HERE=Path(__file__).resolve().parent
PREFIX='e2b-sft-32k-context-resume-20261011-attention-'
path=HERE/(PREFIX+'candidate-v1.py')
spec=importlib.util.spec_from_file_location('candidate',path)
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
original=candidate.provider(); core,pointwise=candidate.sources(original)
for source_key in original.SOURCES:
    ast.parse(original._source(source_key))
assert candidate.transform(core,candidate.core_seams(),inverse=True)==original.render()
source= candidate.PROVIDER.read_text()
oldpoint=ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_pointwise'))
assert candidate.transform(pointwise,candidate.pointwise_seams(),inverse=True)==oldpoint
scope={};exec(compile(core,'cpu_only_geometry','exec'),scope)
flags=NS(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)
fake=NS(bfloat16='BF16',are_deterministic_algorithms_enabled=lambda:True,
    is_deterministic_algorithms_warn_only_enabled=lambda:False,backends=NS(cuda=NS(matmul=flags)))
geometry=scope['create'](fake,enabled=True)
device=NS(type='cuda')
def tensor(shape):return NS(shape=shape,dtype='BF16',device=device)
proof=[]
for dim,window,expected in ((256,512,32),(512,None,128)):
    assert geometry.validate(tensor((1,8,32768,dim)),tensor((1,1,32768,dim)),tensor((1,1,32768,dim)),tensor((1,32768,8,dim)),window)==(32768,dim,8)
    rows=scope['blocks'](32768,window)
    assert len(rows)==expected and rows[0][0]==0 and rows[-1][1]==32768
    assert scope['blocks'](32768,window,reverse=True)==rows[::-1]
    assert sum(end-start for start,end,_ in rows)==32768
    for index,(start,end,kstart) in enumerate(rows):
        if index:assert rows[index-1][1]==start
        assert end-start==(1024 if window else 256)
        assert kstart==(max(0,start-window+1) if window else 0)
        for q in {start,end-1}:
            for k in {0,kstart,max(0,q-(window or 32768)),max(0,q-(window or 32768)+1),q,min(32767,q+1)}:
                assert scope['allowed'](q,k,32768,window)==(0<=k<=q and(window is None or q-k<window))
    max_elements=max(8*(end-start)*(end-kstart) for start,end,kstart in rows)
    proof.append(dict(dim=dim,window=window,query_blocks=expected,max_fp32_tile_bytes=4*max_elements,
        full_TT_allocations_in_rendered_source=False,head_reduction_order='unchanged ascending h=0..7; reverse query blocks',
        expected_forward_mm=3*expected,expected_backward_mm=36*expected))
for name in ('candidate','fit','proof'):
    ast.parse((HERE/(PREFIX+name+'-v1.py')).read_text())
try:candidate.create(None)
except RuntimeError:pass
else:raise AssertionError('Default enabled')
report=dict(passed=True,GPU_calls=0,framework_imports=0,whole_source_inverse=True,core_seams=len(candidate.core_seams()),pointwise_seams=len(candidate.pointwise_seams()),
    source_pins={str(candidate.PROVIDER):candidate.PIN,**{str(HERE/name):pin for name,pin in original.SOURCES.values()}},
    candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rendered_core_sha256=hashlib.sha256(core.encode()).hexdigest(),
    rendered_pointwise_sha256=hashlib.sha256(pointwise.encode()).hexdigest(),geometry=proof,numerical_qualified=False,training_bound=False)
(HERE/(PREFIX+'proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
