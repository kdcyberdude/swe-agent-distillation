"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-root-proposals-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='76626a47b1e03cb51341ff602a2a8131197ceaf0fd2dd4bdc93a3e4acb4193c7':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

_guard_before2=_compiled
_guard_pairs2=tuple(("P+'"+name+"-v1.json'","P+'"+name+"-v2.json'") for name in ('preparation','parent-preparation','dispatch-preparation'))
for _a,_b in _guard_pairs2:
    require(_compiled.count(_a)==1,'One observer-v2 metadata route')
    _compiled=_compiled.replace(_a,_b)
_guard_inverse2=_compiled
for _a,_b in reversed(_guard_pairs2):_guard_inverse2=_guard_inverse2.replace(_b,_a)
require(_guard_inverse2==_guard_before2,'All original proposal gates unchanged')
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose');_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':warmup_v2_metadata','exec'),globals())

if __name__=='__main__':main()
