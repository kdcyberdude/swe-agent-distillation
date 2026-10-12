"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-assembly-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='b16c640c0462ec8863a1f3fe67a63e9262acc9bd2cb777970313d8d655b28fb3':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/(PREFIX+'preparation-v2.json');WORKER=HERE/(PREFIX+'worker-v2.py');SITE=HERE/(PREFIX+'site-v2.py')
_route2=_runtime_route_old.replace("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v2.py'")
require(_route2.replace("PREFIX+'runtime-v2.py'","PREFIX+'runtime-v1.py'")==_runtime_route_old,'Whole runtime provider inverse')
exec(compile(_route2,str(_physical)+':observer_v2_provider','exec'),globals())

if __name__=='__main__':main()
