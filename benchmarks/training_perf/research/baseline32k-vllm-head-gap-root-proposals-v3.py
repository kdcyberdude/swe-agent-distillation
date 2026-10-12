"""Default-off same frozen v2 control; v3 provider routes only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve();_prior=_physical.with_name('baseline32k-vllm-head-gap-root-proposals-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='0df6c041a70cfc3e0e81611d8cb5e87dde4c3018953a29602a2c13b5a0d180ff':raise ValueError('Frozen v2 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

_guard_before3=_compiled
_guard_pairs3=tuple(("P+'"+name+"-v2.json'","P+'"+name+"-v3.json'") for name in ('preparation','parent-preparation','dispatch-preparation'))
for _a,_b in _guard_pairs3:
    require(_compiled.count(_a)==1,'One actual lifecycle v3 metadata route')
    _compiled=_compiled.replace(_a,_b)
_guard_inverse3=_compiled
for _a,_b in reversed(_guard_pairs3):_guard_inverse3=_guard_inverse3.replace(_b,_a)
require(_guard_inverse3==_guard_before3,'All original proposal guards unchanged')
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose');_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':lifecycle_v3_metadata','exec'),globals())

if __name__=='__main__':main()
