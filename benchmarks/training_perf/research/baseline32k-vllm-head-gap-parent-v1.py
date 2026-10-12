"""Default-off same original actor/identity/cleanup; new private observer routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-batch-parent-v3.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='fa2a421e261b9b49151b95153b3fd9825c5750207c4b6bdfe1bad38b848c2951':raise ValueError('Frozen reviewed original control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

_parent_before=_compiled
_parent_old="PREFIX = 'baseline32k-vllm-batch-'"
_parent_new="PREFIX = 'baseline32k-vllm-head-gap-'"
require(_compiled.count(_parent_old)==1,'One parent namespace route')
_compiled=_compiled.replace(_parent_old,_parent_new)
require(_compiled.replace(_parent_new,_parent_old)==_parent_before,'Whole admitted boot/cleanup parent inverse')
_tree=ast.parse(_compiled);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v1.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    _new=_old.replace('180','240') if _name=='authority' else _old
    require(_name!='authority' or _new.replace('240','180')==_old,'Whole authority timeout inverse')
    exec(compile(_new,str(_physical)+':head_gap_'+_name,'exec'),globals())

if __name__=='__main__':main()
