"""Default-off same original actor/identity/cleanup; new private observer routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-batch-root-proposals-v3.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='6a2e7e04929d73f8c8275e58225ac5a2026531ff75fdb8235bc264b9d53f806a':raise ValueError('Frozen reviewed original control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

_head_proposal_before=_compiled
_head_pairs=(("P='baseline32k-vllm-batch-'","P='baseline32k-vllm-head-gap-'"),
    ("P+'preparation-v2.json'","P+'preparation-v1.json'"),
    ("P+'parent-preparation-v3.json'","P+'parent-preparation-v1.json'"),
    ("P+'dispatch-preparation-v3.json'","P+'dispatch-preparation-v1.json'"))
for _a,_b in _head_pairs:
    require(_compiled.count(_a)==1,'One head-gap proposal route')
    _compiled=_compiled.replace(_a,_b)
_head_inverse=_compiled
for _a,_b in reversed(_head_pairs):_head_inverse=_head_inverse.replace(_b,_a)
require(_head_inverse==_head_proposal_before,'All original boot/stat/model/authority proposal guards preserved')
P='baseline32k-vllm-head-gap-'
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose')
_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':head_gap_proposals','exec'),globals())

if __name__=='__main__':main()
