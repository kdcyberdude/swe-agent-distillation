"""Same fresh identities/actor proposals, using the new strict-epoch parent."""
import ast
import hashlib
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-batch-root-proposals-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='de52be1b18603b8cce5e4b33d94904cfbc448f332c7b33b32a18de10d5aec0b7':
    raise ValueError('Frozen original identity/stat/model proposal gates')
_tree=ast.parse(_raw)
_tree.body.pop()
exec(compile(_tree,str(_physical),'exec'),globals())
_v2_compiled=_compiled
_pairs3=(("P+'parent-preparation-v2.json'","P+'parent-preparation-v3.json'"),
    ("P+'dispatch-preparation-v2.json'","P+'dispatch-preparation-v3.json'"))
for _before,_after in _pairs3:
    require(_compiled.count(_before)==1,'One exact parent metadata route')
    _compiled=_compiled.replace(_before,_after)
_inverse3=_compiled
for _before,_after in reversed(_pairs3):
    _inverse3=_inverse3.replace(_after,_before)
require(_inverse3==_v2_compiled,'Original proposal inverse except strict-epoch parent metadata routes')
_function=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose')
_function.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_function],type_ignores=[])),
    str(_physical)+':v3_metadata_proposals','exec'),globals())

if __name__=='__main__':
    main()
